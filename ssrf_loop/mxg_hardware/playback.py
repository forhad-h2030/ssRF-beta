"""MXG AM+FM playback for the GUI: one pass per profile; RF stays on dark between profiles, off after idle_off_s."""
from __future__ import annotations

import threading
import time

import numpy as np

from ssrf_loop.mxg_hardware.monitor import Monitor
from ssrf_loop.mxg_hardware.mxg_driver import MxgDriver, MxgError
from ssrf_loop.mxg_hardware.mxg_profile import (
    BinTiming, DriveError, build_waveforms, choose_level, one_run, profile_to_drive, program_arrays_to_profile)
from ssrf_loop.mxg_hardware.rf_calibration import load_calibration, load_scope_settings, save_fm_offset


class MxgPlaybackError(RuntimeError):
    pass


_lock = threading.Lock()
_mxg = None  # MxgDriver, kept open between profiles
_cal = None
_idle = None  # threading.Timer: RF off after setup.idle_off_s without a profile
_last_error = ''
DRY_RUN = False  # tcp_server --dry-run: no hardware, the MXG commands printed
_monitor = None  # Monitor on scope_settings.json's monitor_port: each profile played, for the scope window
_count = 0  # profiles played, for the scope window (#n)
_scope = None  # scope_settings.json, read with the monitor


def stop_playback():
    """RF off; the MXG and the card released."""
    global _mxg, _monitor
    with _lock:
        _cancel_idle()
        if _mxg is not None:
            _mxg.__exit__(None, None, None)
            _mxg = None
        if _monitor:  # the port freed (fastrf may use it); a scope window reconnects at the next profile
            _monitor.close()
        _monitor = None


def play_power_profile(freq, powers, u_max, seconds, *, bin_us=10.0, step_us=0.0, mxg_address=None,
                       async_run=True, on_out=None):
    """One pass of the inferred program, then RF dark until the next. seconds (RF on time) is not used here.
    on_out() is called once the pass is out, before the card stop."""
    global _last_error
    setup, cal = load_calibration() if _mxg is None else (_mxg.setup, _cal)
    if mxg_address and '::' in str(mxg_address) and str(mxg_address) != setup.mxg_address:  # not a VISA address: the json's
        stop_playback()
        setup, cal = load_calibration()
        setup.mxg_address = str(mxg_address)
    try:
        rows = program_arrays_to_profile(freq, powers, u_max, setup)
    except DriveError as exc:
        raise MxgPlaybackError(str(exc)) from exc
    timing = BinTiming(bin_us=float(bin_us), step_us=float(step_us))
    label = f'AM/FM {len(rows)} bins, one pass @ {setup.center_mhz:g} MHz'

    def _run():
        global _last_error
        try:
            _play(rows, timing, setup, cal, on_out)
        except Exception as exc:  # any failure: RF off, MXG and card released; the next profile reconnects
            _last_error = str(exc) if isinstance(exc, (MxgError, DriveError)) else f'{type(exc).__name__}: {exc}'
            print(f'MXG: {_last_error}')
            stop_playback()

    _last_error = ''
    if async_run:
        threading.Thread(target=_run, name='mxg-playback', daemon=True).start()
        return label
    _run()
    if _last_error:
        raise MxgPlaybackError(_last_error)
    return label


def _play(rows, timing, setup, cal, on_out=None):
    global _mxg, _cal, _idle
    with _lock:
        _cancel_idle()
        if _mxg is None:
            mxg = MxgDriver(setup, DRY_RUN).__enter__()
            try:
                mxg.configure_mxg(choose_level(rows, setup, cal), cal)
            except Exception:
                mxg.__exit__(None, None, None)
                raise
            _mxg, _cal = mxg, cal
        level = choose_level(rows, setup, cal, _mxg.level)
        drive = profile_to_drive(rows, timing, setup, cal, level)
        lead = setup.lead_dark_us if _mxg.rf_on else setup.lead_us
        t_rf_on = time.time()
        _mxg.play_once(one_run(*build_waveforms(drive, cal, setup), setup, cal, lead), level)
        if on_out:
            on_out()
        _mxg.finish(rf_off=False)  # the last sample is dark (AM down, FM parked): RF stays on until the next
        _publish(drive, timing, t_rf_on)
        _idle = threading.Timer(float(setup.idle_off_s), _idle_off)
        _idle.daemon = True
        _idle.start()


def _publish(drive, timing, t_rf_on):
    """The profile just played, to the scope windows (if any are connected). Never waits."""
    global _monitor, _count, _scope
    _count += 1
    if _monitor is None:
        sc = _scope = load_scope_settings()
        try:
            _monitor = Monitor(sc['monitor_port'], sc.get('monitor_host', '127.0.0.1'),
                               {'generator': 'mxg', 'mode': 'ssRF-beta playback', 'dry_run': DRY_RUN}, _command)
        except OSError as exc:  # the port is taken (fastrf running?): no scope window, the drive goes on
            print(f'monitor port {sc["monitor_port"]} not open ({exc}): no scope window')
            _monitor = False
    if not _monitor or not _monitor.listening:
        return
    sc, bins = _scope, drive.bins
    bin_s = [b.dwell_us * 1e-6 for b in bins]
    _monitor.send({'cmd': 'profile', 'n': _count, 'source': 'ssRF-beta', 'generator': 'mxg', 'repeat': False,
                   'freq_mhz': [round(b.freq_mhz, 6) for b in bins], 'dbm': [round(b.power_dbm, 3) for b in bins],
                   'level_dbm': round(max(b.power_dbm for b in bins), 3), 'bin_s': bin_s,
                   'settle_s': float(timing.step_us) * 1e-6, 'reach_s': 60e-6 + sum(bin_s), 't_rf_on': t_rf_on,
                   'loss_db': sc['loss_db'], 'trigger_db': sc['trigger_db'], 'search_khz': sc['search_khz'],
                   'ok_db': sc['ok_db'], 'ok_khz': sc['ok_khz']})


def _command(m):
    """A scope window's command: "fm_correct" takes the median frequency error as the new FM offset."""
    if m.get('cmd') != 'fm_correct':
        return None
    errs = [e for e in m.get('err_khz') or [] if e is not None]
    try:
        with _lock:
            if _mxg is None or len(errs) < 3:
                raise MxgError('no MXG open' if _mxg is None else 'fewer than 3 bins with a measured frequency')
            old = _cal.fm_offset_khz
            new = old + float(np.median(errs))
            _mxg.set_fm_offset(_cal, new)
        save_fm_offset(new, f'scope window: median of {len(errs)} bins, {old:+.2f} -> {new:+.2f} kHz')
        return {'cmd': 'note', 'text': f'FM offset {old:+.2f} -> {new:+.2f} kHz, saved'}
    except Exception as exc:
        return {'cmd': 'note', 'text': f'FM offset not changed: {exc}'}


def _idle_off():
    with _lock:
        if _mxg is not None and _mxg.rf_on:
            _mxg.finish(rf_off=True)


def _cancel_idle():
    global _idle
    if _idle is not None:
        _idle.cancel()
        _idle = None

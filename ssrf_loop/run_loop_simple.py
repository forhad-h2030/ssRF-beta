"""The instrument loop without the window: LabVIEW spectrum -> RF model -> generator, then the P/Q model.

Waits on the NMR socket; each new spectrum (the newest, older queued ones are dropped) runs the RF model,
sends the program at once, then runs P/Q. One status line per spectrum; --log adds a csv row.
--input sim (default): LabVIEW's spectrum only sets the pace; the models read the simulated sample, which then
gets the RF program, so the power profile stays realistic. --input real: the models read LabVIEW's spectrum.
Times per spectrum: wait (arrival to start), RF model, send, P/Q, the cycle (time since the last arrival) and, in MXG
mode, the margin: this spectrum's sweep start minus the end of the RF pass before it (negative: RF still on).

    python -m ssrf_loop.run_loop_simple                   # MXG mode, NMR port 5200, log in loop.csv
    python -m ssrf_loop.run_loop_simple --port 5100 --log ''   # another port, no log
    python -m ssrf_loop.run_loop_simple --every 10           # print and log every 10th spectrum
    python -m ssrf_loop.run_loop_simple --count 300            # stop after 300 spectra
    python -m ssrf_loop.run_loop_simple --input real           # the models read LabVIEW's spectrum
    python -m ssrf_loop.run_loop_simple --cut 0.05             # play only bins above 5 % of the peak power
    python -m ssrf_loop.run_loop_simple --mode tcp --gen-addr 127.0.0.1:5100
"""
import argparse
import csv
import re
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ssrf_realtime.presets import DEFAULT

from ssrf_loop.constants import DEFAULT_GEN_ADDR, LSTM_WEIGHTS, RF_PROFILE_WEIGHTS
from ssrf_loop import rf_profile
from ssrf_loop.engine import LoopEngine
from ssrf_loop.mxg_hardware import playback
from ssrf_loop.mxg_hardware.mxg_driver import MxgDriver
from ssrf_loop.generator import GEN_MODE_MXG, GENERATOR_SEND_MODES, stop_generator_output
from ssrf_loop.nmr import NmrListener, parse_nmr_payload
from ssrf_loop.sim import snapshot

LOG_COLS = ['n', 'time', 'dropped', 'points', 'bins', 'cycle_ms', 'wait_ms', 'rf_ms', 'send_ms', 'pq_ms', 'total_ms',
            'drive_ms', 'prep_ms', 'load_ms', 'mxg_ms', 'play_ms', 'stop_ms', 'rest_ms', 'margin_ms', 'P', 'Q', 'sent',
            'error']
PARTS = ('prep', 'load', 'mxg', 'play', 'stop', 'rest')  # RF gen. = their sum
NAN = float('nan')


class Margin:
    """Sweep start minus the end of the RF pass before it. LabVIEW stamps its own clock; the offset to ours is the
    fastest delivery seen (arrival - send), so a margin reads at most a fraction of a ms high.

    Attaches from outside, so nmr.py, playback.py and mxg_driver.py stay as they are: the listener's line handler
    keeps the ';sweep start,send time' LabVIEW appends to a TRIG; the playback's pass and the driver's play_once and
    finish give RF gen. in parts (prepare, card load, MXG level, play, card stop, rest) and the RF end (play done)."""

    def __init__(self, listener):
        self.rf_end, self.offset, self.last, self.values, self.stamps = None, float('inf'), None, [], None
        self.drive_ms, self.parts, self._t0, self._trig = NAN, {}, 0.0, 0.0  # RF gen. total and parts; TRIG arrival
        push, play, once, fin = listener._push, playback._play, MxgDriver.play_once, MxgDriver.finish

        def _push(blob):
            text = (blob.decode('ascii', 'replace') if isinstance(blob, (bytes, bytearray)) else str(blob)).strip()
            if text.startswith('TRIG'):
                self._trig = time.perf_counter()
            elif text.startswith(';'):
                self.stamps = self._trig, text[1:]  # with its own TRIG's arrival, whatever the loop is doing
            push(blob)

        def _once(drv, wave, level):
            parts = {'prep': (time.perf_counter() - self._t0) * 1e3}
            r = once(drv, wave, level)
            self._dark = time.perf_counter()  # the pass is out: RF dark
            self._parts = dict(parts, load=r['load_ms'], mxg=r['mxg_wait_ms'] or 0.0, play=r['card_ms'])
            return r

        def _finish(drv, rf_off=True):
            t = time.perf_counter()
            fin(drv, rf_off)
            self._parts['stop'] = (time.perf_counter() - t) * 1e3

        def _play(*args):
            self._t0, self._parts, self._dark = time.perf_counter(), {}, None
            play(*args)
            total = (time.perf_counter() - self._t0) * 1e3
            parts = {k: self._parts.get(k, 0.0) for k in PARTS[:-1]}
            parts['rest'] = total - sum(parts.values())  # level write, scope feed, idle timer
            self.parts, self.drive_ms = parts, total
            self.rf_end = self._dark or time.perf_counter()

        listener._push, playback._play, MxgDriver.play_once, MxgDriver.finish = _push, _play, _once, _finish
        self._orig = play, once, fin

    def detach(self):
        playback._play, MxgDriver.play_once, MxgDriver.finish = self._orig

    def update(self, rf_end):
        stamps = self.stamps
        if not stamps or stamps is self.last:
            return NAN
        self.last = stamps
        try:
            sweep, sent = (float(x) for x in stamps[1].split(',')[:2])
        except ValueError:
            return NAN
        self.offset = min(self.offset, stamps[0] - sent)
        if rf_end is None:
            return NAN
        m = (sweep + self.offset - rf_end) * 1e3
        self.values.append(m)
        return m


def newest(listener):
    """The newest queued spectrum and how many older ones were dropped."""
    last, n = None, 0
    while (p := listener.take()) is not None:
        last, n = p, n + 1
    return last, max(n - 1, 0)


def step(eng, payload, axis, sim):
    """One spectrum: RF model, send, P/Q (the engine's own order). Returns the log row.
    sim: the models read the simulated sample (as the GUI's 'simulated sample' input), which then gets the program."""
    t0 = time.perf_counter()
    if sim:
        freq, y = (np.asarray(v, float) for v in snapshot(eng.model))
    else:
        freq, y = parse_nmr_payload(payload, None, axis)
    before, sent = eng.program, {}

    def send():
        t = time.perf_counter()
        eng.send()
        sent['at'] = time.perf_counter()
        sent['ms'], sent['err'] = (sent['at'] - t) * 1e3, eng.err

    err = eng._apply_models(y, y, freq, enqueue=False, raise_on_error=False, on_program=send)
    if sim and eng.program is not before and eng.program is not None:
        eng._accept({'powers': eng.program['powers'].copy(), 'duration': eng.program['duration']})
    p, q = eng.pq if eng.pq else (NAN, NAN)
    bins = re.search(r'(\d+) bins', eng.sent or '')  # MXG label; tcp: the bins above the cut that were sent
    bins = int(bins.group(1)) if bins else (rf_profile.trim_rf_program(eng.program, eng.rf_bounds[0])['powers'].size
                                           if eng.sent and eng.program is not None else '')
    return {
        'points': y.size, 'bins': bins, 'rf_ms': round((eng.pulse_dt or 0) * 1e3, 2), 'send_ms': round(sent.get('ms', 0.0), 2),
        'pq_ms': round((eng.pq_dt or 0) * 1e3, 2), 'total_ms': round((time.perf_counter() - t0) * 1e3, 2),
        'P': round(p, 5), 'Q': round(q, 5), 'sent': eng.sent, '_sent_at': sent.get('at'),
        'error': '; '.join(e for e in (err, sent.get('err', '')) if e),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=5200, help='NMR port LabVIEW sends to (default 5200)')
    ap.add_argument('--mode', choices=GENERATOR_SEND_MODES, default=GEN_MODE_MXG)
    ap.add_argument('--cut', type=float, default=rf_profile.RF_BIN_POWER_CUT_REL,
                    help='bins below this fraction of u_max are not played (default: constants.RF_BIN_POWER_CUT_REL)')
    ap.add_argument('--input', choices=('sim', 'real'), default='sim',
                    help="the models' input: the simulated sample (default) or LabVIEW's spectrum")
    ap.add_argument('--gen-addr', default=DEFAULT_GEN_ADDR, help='tcp mode: the tcp_server address')
    ap.add_argument('--log', default='loop.csv', help="csv file, one row per spectrum (default loop.csv; '' for none)")
    ap.add_argument('--every', type=int, default=1, help='print and log every Nth spectrum (the summary counts all)')
    ap.add_argument('--count', type=int, default=0, help='stop after this many spectra (default: run until Ctrl+C)')
    ap.add_argument('--material', default=DEFAULT)
    ap.add_argument('--polarization', type=Path, default=LSTM_WEIGHTS)
    ap.add_argument('--rf-profile', type=Path, default=RF_PROFILE_WEIGHTS)
    a = ap.parse_args(argv)

    rf_profile.RF_BIN_POWER_CUT_REL = a.cut  # read by the send's trim and by the simulated sample's burn
    eng = LoopEngine(a.material, a.polarization, a.rf_profile)
    axis = snapshot(eng.model)[0]  # the frequency axis the GUI uses, for the parser
    arrived, arrival = threading.Event(), [0.0]

    def on_arrival():
        arrival[0] = time.perf_counter()
        arrived.set()

    eng.apply_cfg({'gen_send_mode': a.mode, 'gen_addr': a.gen_addr})  # the engine: models and send only
    nmr = NmrListener()
    nmr.on_arrival = on_arrival
    margin = Margin(nmr)  # before the listener starts
    nmr.start(a.port)
    log = open(a.log, 'a', newline='') if a.log else None
    writer = csv.DictWriter(log, LOG_COLS) if log else None
    if log and log.tell() == 0:
        writer.writeheader()
    print(f'waiting for LabVIEW on :{a.port}, generator {a.mode}, model input {a.input}, bin cut {a.cut:g}; '
          'Ctrl+C stops', flush=True)

    n, prev = 0, None
    try:
        while not a.count or n < a.count:
            arrived.wait(1.0)
            arrived.clear()
            if nmr.error():
                print('NMR listen:', nmr.error(), flush=True)
            payload, dropped = newest(nmr)
            if payload is None:
                continue
            n += 1
            t_arr, start, rf_end, drive, parts = (arrival[0], time.perf_counter(), margin.rf_end, margin.drive_ms,
                                                  margin.parts)  # the pass before
            try:
                row = step(eng, payload, axis, a.input == 'sim')
            except ValueError as exc:
                row = {'error': str(exc)}
            if a.input == 'sim':  # the sample evolves (and plays the program) up to now; after the RF, off its path
                eng._advance_physics(time.monotonic())
            if a.mode != GEN_MODE_MXG and row.get('sent'):  # tcp: the server answers once the pass has played
                margin.rf_end, margin.drive_ms = row.pop('_sent_at'), row['send_ms']
            row.pop('_sent_at', None)
            cycle = (t_arr - prev) * 1e3 if prev else NAN
            prev = t_arr
            stale = n <= 2 or dropped or start - t_arr > 0.02  # MXG warm-up, or a backlog pairs the wrong pass
            m = margin.update(None if stale else rf_end)
            row.update(n=n, time=f'{time.time():.3f}', dropped=dropped, cycle_ms=round(cycle, 1),
                       wait_ms=round((start - t_arr) * 1e3, 2), drive_ms=round(drive, 2), margin_ms=round(m, 2),
                       **{f'{k}_ms': round(v, 2) for k, v in parts.items()})
            if n % a.every:
                continue
            print(f"#{n} {row.get('points', 0)} pts {row.get('bins', '?')} bins | wait {row['wait_ms']:.1f} + RF {row.get('rf_ms', 0):.1f} + send {row.get('send_ms', 0):.1f}"
                  f" + P/Q {row.get('pq_ms', 0):.1f} = {row.get('total_ms', 0):.1f} ms | cycle {cycle:.0f} ms"
                  f" | RF gen {drive:.1f}{' (' + ' '.join(f'{k} {v:.1f}' for k, v in parts.items()) + ')' if parts else ''}"
                  f" | margin {m:+.1f} ms"
                  f" | P {row.get('P', NAN):.4f} Q {row.get('Q', NAN):.4f}"
                  f"{f' | dropped {dropped}' if dropped else ''}{f' | ' + row['error'] if row.get('error') else ''}",
                  flush=True)
            if writer:
                writer.writerow(row)
                log.flush()
    except KeyboardInterrupt:
        pass
    finally:
        margin.detach()
        v = margin.values
        if v:
            print(f'\nmargin (sweep start - RF end) over {len(v)} cycles: median {statistics.median(v):+.1f} ms, '
                  f'min {min(v):+.1f}, max {max(v):+.1f}; RF still on at sweep start in {sum(x < 0 for x in v)}',
                  flush=True)
        stop_generator_output(a.mode)
        nmr.stop()
        if log:
            log.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())

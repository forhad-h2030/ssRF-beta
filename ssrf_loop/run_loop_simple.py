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
from ssrf_loop.generator import GEN_MODE_MXG, GENERATOR_SEND_MODES, stop_generator_output
from ssrf_loop.nmr import NmrListener, parse_nmr_payload
from ssrf_loop.sim import snapshot

LOG_COLS = ['n', 'time', 'dropped', 'points', 'bins', 'cycle_ms', 'wait_ms', 'rf_ms', 'send_ms', 'pq_ms', 'total_ms',
            'drive_ms', 'margin_ms', 'sim_ms', 'P', 'Q', 'sent', 'error']
NAN = float('nan')


class Margin:
    """Sweep start minus the end of the RF pass before it. LabVIEW stamps its own clock; the offset to ours is the
    fastest delivery seen (arrival - send), so a margin reads at most a fraction of a ms high.

    Attaches from outside, so nmr.py and playback.py stay as they are: the listener's line handler keeps the
    ';sweep start,send time' LabVIEW appends to a TRIG, and the playback's pass function notes when a pass ended."""

    def __init__(self, listener):
        self.rf_end, self.offset, self.last, self.values, self.stamps = None, float('inf'), '', [], ''
        self.drive_ms = NAN  # the playback thread, start to RF dark (build, load the NI card, play)
        push, play = listener._push, playback._play

        def _push(blob):
            text = (blob.decode('ascii', 'replace') if isinstance(blob, (bytes, bytearray)) else str(blob)).strip()
            if text.startswith(';'):
                self.stamps = text[1:]
            push(blob)

        def _play(*args):
            t0 = time.perf_counter()
            play(*args)
            self.rf_end = time.perf_counter()
            self.drive_ms = (self.rf_end - t0) * 1e3

        listener._push, playback._play, self._play = _push, _play, play

    def detach(self):
        playback._play = self._play

    def update(self, t_arr, rf_end):
        stamps = self.stamps
        if not stamps or stamps == self.last:
            return NAN
        self.last = stamps
        try:
            sweep, sent = (float(x) for x in stamps.split(',')[:2])
        except ValueError:
            return NAN
        self.offset = min(self.offset, t_arr - sent)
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
        sent['ms'], sent['err'] = (time.perf_counter() - t) * 1e3, eng.err

    err = eng._apply_models(y, y, freq, enqueue=False, raise_on_error=False, on_program=send)
    if sim and eng.program is not before and eng.program is not None:
        eng._accept({'powers': eng.program['powers'].copy(), 'duration': eng.program['duration']})
    p, q = eng.pq if eng.pq else (NAN, NAN)
    bins = re.search(r'(\d+) bins', eng.sent or '')
    return {
        'points': y.size, 'bins': int(bins.group(1)) if bins else '', 'rf_ms': round((eng.pulse_dt or 0) * 1e3, 2), 'send_ms': round(sent.get('ms', 0.0), 2),
        'pq_ms': round((eng.pq_dt or 0) * 1e3, 2), 'total_ms': round((time.perf_counter() - t0) * 1e3, 2),
        'P': round(p, 5), 'Q': round(q, 5), 'sent': eng.sent,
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
            t_arr, start, rf_end, drive = arrival[0], time.perf_counter(), margin.rf_end, margin.drive_ms  # the pass before
            try:
                row = step(eng, payload, axis, a.input == 'sim')
            except ValueError as exc:
                row = {'error': str(exc)}
            if a.input == 'sim':  # the sample evolves (and plays the program) up to now; after the RF, off its path
                t = time.perf_counter()
                eng._advance_physics(time.monotonic())
                row['sim_ms'] = round((time.perf_counter() - t) * 1e3, 2)
            cycle = (t_arr - prev) * 1e3 if prev else NAN
            prev = t_arr
            stale = n <= 2 or dropped or start - t_arr > 0.02  # MXG warm-up, or a backlog pairs the wrong pass
            m = margin.update(t_arr, None if stale else rf_end)
            row.update(n=n, time=f'{time.time():.3f}', dropped=dropped, cycle_ms=round(cycle, 1),
                       wait_ms=round((start - t_arr) * 1e3, 2), drive_ms=round(drive, 2), margin_ms=round(m, 2))
            if n % a.every:
                continue
            print(f"#{n} {row.get('points', 0)} pts {row.get('bins', '?')} bins | wait {row['wait_ms']:.1f} + RF {row.get('rf_ms', 0):.1f} + send {row.get('send_ms', 0):.1f}"
                  f" + P/Q {row.get('pq_ms', 0):.1f} = {row.get('total_ms', 0):.1f} ms | cycle {cycle:.0f} ms"
                  f" | RF gen {drive:.1f} | margin {m:+.1f} ms"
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

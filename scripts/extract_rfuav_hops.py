"""Turn raw RFUAV IQ of a DJI Mavic 3 Pro into a per-slot hop table.

    python -m scripts.extract_rfuav_hops "<dir with VTSBW=10/ and VTSBW=20/>"

Input: the unpacked ``DJI MAVIC3 PRO.rar`` of the RFUAV dataset (complex64, 100 MS/s,
centre 5.8 GHz; https://huggingface.co/datasets/kitofrank/RFUAV). Output:
``data/rfuav_mavic3pro_hops.csv``, which is what ``fhew.realdata`` and Experiment 44 read,
so nobody has to download the 5 GB archive to re-run the evaluation.

What it does, in order:

1. **Slot grid.** The control link sends two bursts per 10 ms frame, 6 ms and 4 ms apart.
   The two phases are read off the bursts of the first second (mode of start time modulo
   10 ms); a slow clock drift is followed from burst to burst.
2. **Continuity.** Both recordings lose samples part-way through: the burst timing, constant
   to tens of microseconds until then, starts to jump by random amounts. Time (and so the
   number of missed hops) is unknown across a jump, so the table stops where the bursts
   leave the slot grid. Nothing after it is used.
3. **Channel energies.** In every slot the mean power in 2 MHz around each 3 MHz raster
   channel, over the middle 0.41 ms of the burst, in dB over that channel's noise floor.
4. **Burst timing.** Start, duration and centre frequency of the strongest channel's burst,
   used only for the time-frequency overlap score.

No label is edited by hand.
"""

from __future__ import annotations

import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

from fhew.realdata import CHANNEL0_MHZ, HOP_THRESHOLD_DB, N_CHANNELS, RASTER_MHZ, TABLE

FS = 100e6
NFFT = 1024
FRAME_MS = NFFT / FS * 1e3                 # 10.24 us
NB = NFFT // 4                             # 390.6 kHz bins are ample for 3 MHz channels
BIN_MHZ = FS / 1e6 / NB
FREQ = -FS / 2e6 + (np.arange(NB) + 0.5) * BIN_MHZ
CENTRES = CHANNEL0_MHZ + RASTER_MHZ * np.arange(N_CHANNELS)
PERIOD_MS = 10.0
BURST_MS = 0.5
OFF_GRID_MS = 0.3
CYCLE = 12                                 # slots in one pattern cycle (60 ms, RFUAV Table 4)
LOST_MAX = 3


def spectrogram(files: list[Path], block: int = 20000) -> np.ndarray:
    """Power, (frames, NB), of consecutive IQ chunks treated as one recording."""
    win = np.hanning(NFFT).astype(np.float32)
    out = []
    for f in files:
        x = np.memmap(f, dtype=np.complex64, mode="r")
        n = len(x) // NFFT
        for b in range(0, n, block):
            k = min(block, n - b)
            s = np.asarray(x[b * NFFT:(b + k) * NFFT]).reshape(k, NFFT) * win
            p = np.abs(np.fft.fftshift(sfft.fft(s, axis=1, workers=2), axes=1)) ** 2
            out.append(p.reshape(k, NB, 4).mean(2).astype(np.float32))
    return np.concatenate(out)


def control_bursts(rel: np.ndarray) -> np.ndarray:
    """(start_ms, duration_ms, centre_MHz) of isolated bursts shaped like a control hop."""
    lab, _ = ndimage.label(rel > 10 ** 2.8, structure=np.ones((3, 3)))
    out = []
    for sl in ndimage.find_objects(lab):
        dur = (sl[0].stop - sl[0].start) * FRAME_MS
        bw = (sl[1].stop - sl[1].start) * BIN_MHZ
        if 0.4 <= dur <= 0.65 and 1.5 <= bw <= 4.8:
            out.append((sl[0].start * FRAME_MS, dur,
                        float(FREQ[sl[1]].mean())))
    return np.array(sorted(out))


def slot_phases(bursts: np.ndarray) -> np.ndarray:
    """The two burst phases inside the 10 ms frame, from the first second."""
    ph = bursts[bursts[:, 0] < 1000, 0] % PERIOD_MS
    h, e = np.histogram(ph, bins=100, range=(0, PERIOD_MS))
    first = int(h.argmax())
    away = np.abs((np.arange(100) - first + 50) % 100 - 50) > 10
    second = int(np.where(away, h, 0).argmax())
    out = [float(np.median(ph[np.abs(ph - (e[i] + 0.05)) < 0.2])) for i in (first, second)]
    return np.array(sorted(out))


def onset(chan: np.ndarray, t: float) -> float | None:
    """Start time (ms) of a hop at slot time ``t``, or None if there is none.

    A hop is a burst in one channel: ``HOP_THRESHOLD_DB`` over the floor through the slot
    and at least 10 dB down both just before and just after it.
    """
    a = int(round(t / FRAME_MS))
    w = chan[a + 5:a + 45].mean(0)
    top = int(w.argmax())
    lo, hi = max(0, a - 30), a + 85
    x = chan[lo:hi, top]
    if (w[top] < 10 ** (HOP_THRESHOLD_DB / 10) or len(x) < hi - lo
            or max(x[:max(1, a - lo - 10)].mean(), x[-20:].mean()) > w[top] / 10):
        return None
    return (lo + int(np.argmax(x > w[top] / 10))) * FRAME_MS


def slot_starts(phases: np.ndarray, chan: np.ndarray) -> np.ndarray:
    """Slot start times up to where the recording's clock jumps, following slow drift.

    A few empty slots prove nothing (some hops are out of band). A jump shows as the hops
    leaving the grid for good: at most ``LOST_MAX`` of them on the grid in a whole 12-slot
    pattern cycle, where an intact stretch has seven or more. The table then ends at the
    last hop of the last intact cycle.
    """
    total = len(chan) * FRAME_MS
    drift, starts, hit = 0.0, [], []
    for k in range(int(total // PERIOD_MS)):
        for p in phases:
            t = k * PERIOD_MS + p + drift
            if t + 1.0 > total:
                break
            t0 = onset(chan, t)
            ok = t0 is not None and abs(t0 - t) <= OFF_GRID_MS
            starts.append(t)
            hit.append(ok)
            if ok:
                drift += 0.1 * (t0 - t)
            if len(hit) >= CYCLE and sum(hit[-CYCLE:]) <= LOST_MAX:
                run = np.convolve(hit, np.ones(CYCLE), "valid")
                last = int(np.nonzero(run >= CYCLE // 2)[0][-1]) + CYCLE - 1
                while not hit[last]:
                    last -= 1
                return np.array(starts[:last + 1])
    return np.array(starts)


def extract(files: list[Path], capture: str) -> list[dict]:
    p = spectrogram(files)
    floor = np.percentile(p, 20, axis=0)
    rel = p / floor
    chan = np.stack([rel[:, np.abs(FREQ - c) < 1.0].mean(1) for c in CENTRES], 1)
    # 20th-percentile floor -> mean noise power, so that a noise-only channel reads 0 dB
    chan /= np.median(chan, axis=0)
    starts = slot_starts(slot_phases(control_bursts(rel)), chan)
    rows = []
    for s, t in enumerate(starts):
        a = int(round(t / FRAME_MS))
        w = chan[a + 5:a + 45]
        db = 10 * np.log10(w.mean(0))
        top = int(db.argmax())
        row = {"capture": capture, "slot": s, "t_ms": f"{t:.3f}", "channel": "",
               "start_ms": "", "dur_ms": "", "fc_mhz": ""}
        if db[top] > HOP_THRESHOLD_DB:
            lo = max(0, a - 30)
            on = np.nonzero(chan[lo:a + 85, top] > 10 ** (db[top] / 10) / 10)[0]
            band = np.abs(FREQ - CENTRES[top]) < 2.5
            q = rel[a + 5:a + 45][:, band].mean(0)
            q = np.where(q > q.max() / 30, q, 0)
            row.update(channel=top, start_ms=f"{(lo + on[0]) * FRAME_MS:.3f}",
                       dur_ms=f"{(on[-1] - on[0] + 1) * FRAME_MS:.3f}",
                       fc_mhz=f"{(q * FREQ[band]).sum() / q.sum():.2f}")
        row.update({f"e{c:02d}": f"{v:.1f}" for c, v in enumerate(db)})
        rows.append(row)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=TABLE)
    args = ap.parse_args(argv)
    jobs = []
    for sub, capture in (("VTSBW=10", "pack1"), ("VTSBW=20", "pack2")):
        files = sorted((args.root / sub).glob("*.iq"),
                       key=lambda f: int(re.search(r"_(\d+)-", f.name).group(1)))
        if not files:
            raise SystemExit(f"no .iq files in {args.root / sub}")
        jobs.append((files, capture))
    with ProcessPoolExecutor(2) as pool:
        results = list(pool.map(extract, *zip(*jobs)))
    rows = []
    for (_, capture), r in zip(jobs, results):
        print(f"{capture}: {len(r)} continuous slots ({float(r[-1]['t_ms']) / 1e3:.2f} s), "
              f"{sum(x['channel'] != '' for x in r)} with an in-band hop")
        rows += r
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

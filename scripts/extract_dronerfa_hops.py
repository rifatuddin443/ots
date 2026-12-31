"""Turn raw DroneRFa recordings of a DJI Phantom 3 into a per-slot hop table.

    python -m scripts.extract_dronerfa_hops <recording.mat> [<recording.mat> ...]

Input: ``T0001_D??_S????.mat`` files of DroneRFa (HDF5; ``RF0_I``/``RF0_Q`` at 100 MS/s,
centre 2.44 GHz; https://www.scidb.cn/en/detail?dataSetId=34f0a91e8a544904998b8fdc44477380).
Output: ``data/dronerfa_phantom3_hops.csv``, read by ``fhew.realdata`` and Experiment 45.

1. **Stretches.** DroneRFa was recorded capture-store-capture-store: only 10 million samples
   (0.1 s) at a time are continuous, and the time lost in between is unknown. Every stretch is
   handled on its own.
2. **Slot grid.** The link sends one 1.8 ms burst every 7.0 ms. The grid phase of a stretch is
   the one that puts most narrowband energy in the slots.
3. **Channel energies.** Per slot and 2.048 MHz raster channel, the *median* over the burst of
   the power in 1.6 MHz, in dB over the noise floor. The median ignores Wi-Fi and Bluetooth
   bursts shorter than half the slot.
4. **Label.** The strongest channel that is ``PHANTOM3.threshold_db`` over the floor and
   ``CONTRAST_DB`` over the channels two steps either side of it (a hop is narrow, Wi-Fi is not).

Slot length, burst length and raster were read off one recording, ``T0001_D00_S0000``, which
is kept out of the evaluation. No label is edited by hand.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import fft as sfft

from fhew.realdata import PHANTOM3, narrowband

FS = 100e6
NFFT = 1024
FRAME_MS = NFFT / FS * 1e3
STRETCH = 10_000_000                       # samples between interruptions
NB = NFFT // 4
FREQ = -FS / 2e6 + (np.arange(NB) + 0.5) * FS / 1e6 / NB


def spectrogram(path: Path, block: int = 8000) -> np.ndarray:
    """Power, (frames, NB), of the 2.44 GHz receiver."""
    import h5py

    win = np.hanning(NFFT).astype(np.float32)
    out = []
    with h5py.File(path, "r") as f:
        i, q = f["RF0_I"], f["RF0_Q"]
        n = i.shape[1] // NFFT
        for b in range(0, n, block):
            s = slice(b * NFFT, min(b + block, n) * NFFT)
            x = (i[0, s].astype(np.float32) + 1j * q[0, s].astype(np.float32))
            p = np.abs(np.fft.fftshift(sfft.fft(x.reshape(-1, NFFT) * win, axis=1), axes=1)) ** 2
            out.append(p.reshape(len(p), NB, 4).mean(2).astype(np.float32))
    return np.concatenate(out)


def channel_power(p: np.ndarray) -> np.ndarray:
    """(frames, channels) power relative to each channel's noise floor."""
    centres = PHANTOM3.channel0_mhz + PHANTOM3.raster_mhz * np.arange(PHANTOM3.n_channels)
    c = np.stack([p[:, np.abs(FREQ - f) < 0.8].mean(1) for f in centres], 1)
    return c / np.median(c, axis=0)


def slot_energy(c: np.ndarray, t_ms: float) -> np.ndarray:
    a = int(round(t_ms / FRAME_MS))
    n = int(round(PHANTOM3.hop_ms / FRAME_MS))
    return 10 * np.log10(np.median(c[a + 8:a + n - 8], axis=0))


def stretch_grid(c: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Slot starts inside ``[t0, t1)``: the phase whose slots hold the most hop energy."""
    best, best_phase = -1.0, 0.0
    for phase in np.arange(0.0, PHANTOM3.slot_ms, 0.1):
        t = np.arange(t0 + phase, t1 - PHANTOM3.hop_ms, PHANTOM3.slot_ms)
        e = np.array([slot_energy(c, x) for x in t])
        score = np.where(narrowband(e, PHANTOM3), e, 0.0).max(1).sum() / len(t)
        if score > best + 1e-9:
            best, best_phase = score, phase
    # centre the grid on the plateau of near-best phases
    ok = []
    for phase in best_phase + np.arange(-1.0, 1.05, 0.1):
        t = np.arange(t0 + phase, t1 - PHANTOM3.hop_ms, PHANTOM3.slot_ms)
        t = t[t >= t0]
        e = np.array([slot_energy(c, x) for x in t])
        ok.append((phase, np.where(narrowband(e, PHANTOM3), e, 0.0).max(1).sum() / len(t)))
    good = [ph for ph, s in ok if s >= 0.97 * best]
    t = np.arange(t0 + float(np.mean(good)), t1 - PHANTOM3.hop_ms, PHANTOM3.slot_ms)
    return t[t >= t0]


def extract(path: Path) -> list[dict]:
    c = channel_power(spectrogram(path))
    total = len(c) * FRAME_MS
    rows, slot = [], 0
    step = STRETCH / FS * 1e3
    for k in range(int(round(total / step))):
        t1 = min((k + 1) * step, total)
        if t1 - k * step < 0.9 * step:
            break                                  # a last, partial stretch
        for t in stretch_grid(c, k * step, t1):
            e = slot_energy(c, t)
            nb = np.where(narrowband(e[None], PHANTOM3)[0], e, -np.inf)
            top = int(nb.argmax())
            row = {"capture": path.stem, "stretch": k, "slot": slot, "t_ms": f"{t:.2f}",
                   "channel": top if np.isfinite(nb[top]) else ""}
            row.update({f"e{i:02d}": f"{v:.1f}" for i, v in enumerate(e)})
            rows.append(row)
            slot += 1
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=PHANTOM3.table)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for path, r in zip(args.files, pool.map(extract, args.files)):
            print(f"{path.stem}: {r[-1]['stretch'] + 1} stretches, {len(r)} slots, "
                  f"{sum(x['channel'] != '' for x in r)} with a hop")
            rows += r
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

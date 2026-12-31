"""From a raw IQ recording to the observation stream the rest of ``fhew`` reads.

Everything else in this repository starts from :class:`~fhew.sensor.Observation`
objects produced by a simulator. This module produces the same objects from a
recorded signal, so the bank, the next-channel predictor and the conformal sets can
be run on a real frequency hopper. The stages are:

1. **Spectrogram** (:func:`spectrogram`): averaged power in time/frequency cells, read
   from disk in chunks (a 120 MS/s recording is about 0.5 GB per second).
2. **Bursts** (:func:`detect_bursts`): connected regions of the spectrogram above the
   noise floor of their own frequency bin, each with a start, a length, a centre
   frequency, a bandwidth and an energy.
3. **Channel grid** (:func:`estimate_channel_grid`): where bursts appear in frequency
   gives the channel spacing and ``M``.
4. **Slot timing** (:func:`estimate_slot_timing`): when the channel changes gives the hop
   period. The slot grid is *fixed*, so a missed hop is an empty slot, which is what the
   sensor-aware likelihood expects. How far the emitter strays from the grid is
   measured, not assumed.
5. **Reference sequence**: the strongest channel in each slot, ``-1`` for an empty slot.

What the result does and does not say:

* The grid, the timing and the noise floor are estimated from the whole recording.
  They stand in for the reconnaissance prior (the simulated experiments are simply told
  ``M`` and the slot clock). No per-slot channel leaks into them.
* The reference is read from the same detections the bank sees. On the recording as
  measured, a detected hop is therefore right by construction, and only empty slots and
  extra detections test the sensor model. To test a lossy sensor, pass the *reference*
  sequence through :class:`~fhew.sensor.SensorModel`.

When a second transmitter shares the band, or two are interleaved, the caller says which
one to follow (:func:`extract_recordings`); nothing in the signal alone settles that.

Defaults follow the 2.4 GHz files of the Tampere drone recordings (Zenodo 4264467):
interleaved 16-bit I/Q, 120 MS/s, centred on 2.44 GHz.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from fhew.channels import ChannelSet
from fhew.sensor import Detection, Observation, SensorModel

EMPTY = -1          #: reference value of a slot in which no hop was detected


class RecordingError(ValueError):
    """The recording cannot be turned into a slotted hop sequence."""


# ------------------------------------------------------------------- reading IQ
@dataclass(frozen=True)
class IQFormat:
    """How to read a headerless interleaved int16 IQ file."""

    sample_rate: float = 120e6
    center_hz: float = 2.44e9
    byte_order: str = "little"        # "little" | "big"
    swap_iq: bool = False             # True if the file stores Q before I
    offset_bytes: int = 0             # header to skip, if any

    @property
    def dtype(self) -> np.dtype:
        if self.byte_order not in ("little", "big"):
            raise ValueError("byte_order must be 'little' or 'big'")
        return np.dtype("<i2" if self.byte_order == "little" else ">i2")


def open_iq(path: str | Path, fmt: IQFormat = IQFormat()) -> np.ndarray:
    """Memory-map a recording as an ``(n_samples, 2)`` int16 array (nothing is loaded)."""
    path = Path(path)
    n = (path.stat().st_size - fmt.offset_bytes) // 4
    if n <= 0:
        raise RecordingError(f"{path.name}: no IQ samples")
    return np.memmap(path, dtype=fmt.dtype, mode="r", offset=fmt.offset_bytes, shape=(n, 2))


def inspect_iq(path: str | Path, fmt: IQFormat = IQFormat(), n: int = 1_000_000) -> dict:
    """Cheap sanity numbers for a file, to catch a wrong format before trusting it.

    ``byte_order_ok`` compares the sample-to-sample roughness of the two byte orders:
    read the wrong way round, the noisy low byte becomes the high byte.
    """
    x = open_iq(path, fmt)
    # contiguous blocks spread over the file, so roughness between neighbours is real
    starts = np.linspace(0, max(0, len(x) - 4096), max(1, min(n // 4096, len(x) // 4096)),
                         dtype=np.int64)
    s = np.concatenate([np.asarray(x[a:a + 4096]) for a in starts]).astype(fmt.dtype)
    swapped = s.byteswap()
    rms, rms_swapped = (float(np.sqrt(np.mean(np.square(a.astype(np.float64)))))
                        for a in (s, swapped))
    return {
        "file": Path(path).name,
        "bytes": Path(path).stat().st_size,
        "samples": int(len(x)),
        "seconds": len(x) / fmt.sample_rate,
        "rms": rms,
        "rms_dbfs": 20 * np.log10(max(rms, 1e-9) / 32768.0),
        "clipped_fraction": float(np.mean(np.abs(s.astype(np.int32)) >= 32767)),
        "dc": [float(v) for v in s.astype(np.float64).mean(axis=0)],
        "byte_order_ok": rms <= rms_swapped,
    }


# ------------------------------------------------------------------- spectrogram
@dataclass
class Spectrogram:
    power: np.ndarray        # (n_frames, n_bins) float32, linear
    dt: float                # seconds per frame
    freqs: np.ndarray        # (n_bins,) absolute Hz, ascending
    n_avg: int = 1           # FFTs averaged per frame (sets the spread of the noise)
    quantisation: float = 2.0 / 12.0      # power of int16 rounding noise in one cell

    @property
    def df(self) -> float:
        return float(self.freqs[1] - self.freqs[0])

    @property
    def duration(self) -> float:
        return self.power.shape[0] * self.dt

    def noise_floor(self, quantile: float = 0.1) -> np.ndarray:
        """Median noise power of each bin, read off a *low* quantile in time.

        The median itself fails when a signal holds a bin for more than half the time: a
        DJI video downlink does (70 % duty), and it would hide every hop sent in its gaps.
        For white noise a frame is Gamma distributed with ``n_avg`` as its shape, which
        converts the quantile back to the median. In a bin that is busy most of the time
        the quantile falls among fewer quiet frames, and the floor reads up to 3 dB high.
        """
        from scipy.stats import gamma

        scale = gamma.ppf(0.5, self.n_avg) / gamma.ppf(quantile, self.n_avg)
        low = np.quantile(self.power, quantile, axis=0) * scale
        return np.maximum(low, self.quantisation).astype(np.float32)


def spectrogram(iq: np.ndarray, fmt: IQFormat = IQFormat(), *, df_hz: float = 125e3,
                dt_s: float = 35e-6, max_seconds: float | None = None,
                chunk_frames: int = 4096) -> Spectrogram:
    """Averaged-periodogram spectrogram, computed in chunks.

    ``df_hz`` and ``dt_s`` are targets: the FFT length is the nearest power of two and
    ``dt_s`` is reached by averaging whole FFTs.
    """
    from scipy import fft as sfft

    nfft = 1 << max(4, int(round(np.log2(fmt.sample_rate / df_hz))))
    navg = max(1, int(round(dt_s * fmt.sample_rate / nfft)))
    n = len(iq)
    if max_seconds is not None:
        n = min(n, int(max_seconds * fmt.sample_rate))
    block = nfft * navg
    frames = n // block
    if frames < 8:
        raise RecordingError("recording too short for a spectrogram")
    win = np.hanning(nfft + 1)[:-1].astype(np.float32)
    win /= np.sqrt(np.sum(win ** 2))                       # white noise of power s2 -> s2
    out = np.empty((frames, nfft), dtype=np.float32)
    i_col, q_col = (1, 0) if fmt.swap_iq else (0, 1)
    for a in range(0, frames, chunk_frames):
        b = min(frames, a + chunk_frames)
        raw = np.asarray(iq[a * block:b * block])
        z = raw[:, i_col].astype(np.float32) + 1j * raw[:, q_col].astype(np.float32)
        Z = sfft.fft(z.reshape(-1, nfft) * win, axis=1, workers=-1)
        P = (Z.real ** 2 + Z.imag ** 2).reshape(b - a, navg, nfft).mean(axis=1)
        out[a:b] = np.fft.fftshift(P, axes=1)
    freqs = fmt.center_hz + (np.arange(nfft) - nfft // 2) * (fmt.sample_rate / nfft)
    return Spectrogram(power=out, dt=block / fmt.sample_rate, freqs=freqs, n_avg=navg)


# ------------------------------------------------------------------------ bursts
@dataclass(frozen=True)
class Burst:
    """One transmission: a connected region of the spectrogram."""

    t_start: float
    t_end: float
    f_hz: float              # power-weighted centre frequency
    bw_hz: float             # width holding the central 90 % of the power
    snr_db: float            # mean in-burst power over the noise floor
    energy: float            # total excess energy (arbitrary linear unit)
    truncated: bool = False  # touches the start or end of the recording

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


@dataclass(frozen=True)
class BurstConfig:
    """Burst-detector settings; every rejection they cause is counted and reported."""

    snr_db: float = 12.0           # a cell must exceed its own bin's noise floor by this
    gate_db: float = 20.0          # ... and be within this of the strongest cell at that time
    file_gate_db: float = 30.0     # bursts this far below the file's typical one are strays
    min_duration_s: float = 100e-6
    max_bandwidth_hz: float = 6e6  # wider bursts are video / Wi-Fi, not control hops
    close_hz: float = 400e3        # bridge spectral gaps inside one burst
    close_s: float = 100e-6        # bridge fades inside one burst


def _edges(e: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Per row of ``e``: the frequencies that hold the central 90 % of its power."""
    cum = np.cumsum(e, axis=-1, dtype=np.float64)
    total = np.maximum(cum[..., -1:], 1e-30)
    return np.stack([f[np.argmax(cum >= q * total, axis=-1)] for q in (0.05, 0.95)], axis=-1)


def _split_at_steps(track: np.ndarray, width: int, min_step: float) -> list[tuple[int, int]]:
    """Cut a ``(frame, feature)`` track where it jumps; return the frame ranges."""
    n = track.shape[0]
    step = np.zeros(n)
    for t in range(width, n - width + 1):
        step[t] = np.abs(np.median(track[t:t + width], axis=0)
                         - np.median(track[t - width:t], axis=0)).sum()
    cuts = [0]
    while n and step.max() > min_step:
        t = int(step.argmax())
        cuts.append(t)
        step[max(0, t - width):t + width + 1] = 0.0
    cuts = sorted(cuts) + [n]
    return list(zip(cuts[:-1], cuts[1:]))


def detect_bursts(spec: Spectrogram, cfg: BurstConfig = BurstConfig()
                  ) -> tuple[list[Burst], dict]:
    """Find transmissions; return them in time order, and what was left out.

    The noise floor is set per frequency bin, so a steady spur (the receiver's DC line,
    for one) is part of the floor. The relative gate removes what a very strong clean
    signal drags along at the same instant: window sidelobes, the IQ image and
    adjacent-channel splatter, all of which clear a 12 dB threshold easily when the signal
    itself is at 50 dB. Wide signals are left out but described under ``"wideband"``,
    because a video link sharing the band is worth knowing about.
    """
    from scipy import ndimage as ndi

    P = spec.power
    floor = spec.noise_floor()
    X = P - floor
    dc = P.shape[1] // 2
    # The DC line is LO leakage. Bridge it from its neighbours: blanking it would split a
    # channel that happens to sit on the centre frequency into two.
    for j, w in ((dc - 1, 0.25), (dc, 0.5), (dc + 1, 0.75)):
        X[:, j] = (1 - w) * X[:, dc - 2] + w * X[:, dc + 2]
    peak = X.max(axis=1, keepdims=True)
    mask = (X > floor * (10 ** (cfg.snr_db / 10) - 1)) & (X > peak * 10 ** (-cfg.gate_db / 10))

    def odd(cells: float) -> int:
        return max(1, 2 * int(round(cells / 2)) + 1)

    wide = odd(cfg.close_hz / spec.df)
    long = odd(cfg.close_s / spec.dt)
    pad = max(wide, long)
    padded = np.pad(mask, pad)                       # closing must not erode at the edges
    padded = ndi.binary_closing(padded, np.ones((1, wide), bool))
    padded = ndi.binary_closing(padded, np.ones((long, 1), bool))
    mask = padded[pad:-pad, pad:-pad]
    # a transmitter switching on splatters over the band for a frame or two
    run = max(1, min(3, int(cfg.min_duration_s // spec.dt)))
    mask = ndi.binary_opening(mask, np.ones((run, 1), bool))

    labels, _ = ndi.label(mask)
    rejected = {"too_short": 0, "too_wide": 0, "too_weak": 0}
    wide_bursts = []
    bursts: list[Burst] = []
    n_frames = P.shape[0]
    for k, (ts, fs) in enumerate(ndi.find_objects(labels), start=1):
        cells = labels[ts, fs] == k
        e = np.where(cells, np.maximum(X[ts, fs], 0.0), 0.0)
        f = spec.freqs[fs]
        power = e.sum(axis=1, dtype=np.float64)

        def width(a: int, b: int) -> float:
            lo, hi = _edges(e[a:b].sum(axis=0), f)
            return float(hi - lo + spec.df)

        # with no idle time, a hop to a neighbouring channel touches the burst before it
        centre = (e @ (f - f[0]) / np.maximum(power, 1e-30))[:, None]
        pieces = []
        for a, b in _split_at_steps(centre, run, max(cfg.close_hz, 0.5 * width(0, len(e)))):
            bw = width(a, b)
            parts = [(a, b)]
            if bw > cfg.max_bandwidth_hz:
                # a hop sent in a gap of a wide signal too short to separate the two
                parts = [(a + i, a + j) for i, j in
                         _split_at_steps(_edges(e[a:b], f), 2 * run, 0.5 * bw)]
            strongest = max(power[i:j].mean() for i, j in parts)
            for i, j in parts:
                # ... but not the wide signal's own carrier, faintly there before and after
                if power[i:j].mean() < strongest * 10 ** (-cfg.gate_db / 10):
                    rejected["too_weak"] += 1
                else:
                    pieces.append((i, j))
        for a, b in pieces:
            # time the burst by its full-power part: some transmitters put out a faint
            # carrier first, which is above the threshold only on the quieter channels
            full = np.flatnonzero(power[a:b] >= 0.1 * np.median(power[a:b]))
            a, b = a + int(full[0]), a + int(full[-1]) + 1
            t0, t1, bw = ts.start + a, ts.start + b, width(a, b)
            if (b - a) * spec.dt < cfg.min_duration_s:
                rejected["too_short"] += 1
                continue
            prof = e[a:b].sum(axis=0, dtype=np.float64)
            total = float(prof.sum())
            centre_hz = float((prof * f).sum() / total)
            if bw > cfg.max_bandwidth_hz:
                rejected["too_wide"] += 1
                wide_bursts.append((centre_hz, bw, (b - a) / n_frames))
                continue
            noise = float((cells[a:b] * floor[fs]).sum(dtype=np.float64))
            bursts.append(Burst(
                t_start=t0 * spec.dt, t_end=t1 * spec.dt, f_hz=centre_hz, bw_hz=bw,
                snr_db=float(10 * np.log10(total / noise)), energy=total * spec.dt,
                truncated=bool(t0 == 0 or t1 == n_frames)))
    if bursts:
        level = np.array([b.energy / b.duration for b in bursts])
        strong = level >= np.quantile(level, 0.75) * 10 ** (-cfg.file_gate_db / 10)
        rejected["too_weak"] += int((~strong).sum())
        bursts = [b for b, keep in zip(bursts, strong) if keep]
    bursts.sort(key=lambda b: b.t_start)
    diag = {"rejected": rejected, "wideband": None}
    if wide_bursts:
        w = np.array(wide_bursts)
        diag["wideband"] = {"center_hz": float(np.median(w[:, 0])), "bandwidth_hz": float(
            np.median(w[:, 1])), "duty": float(w[:, 2].sum())}
    return bursts, diag


# ---------------------------------------------------------- comb fitting (shared)
def _fit_comb(x: np.ndarray, p_min: float, p_max: float, *, near_best: float
              ) -> tuple[float, float, float]:
    """Fit ``x_k = phase + n_k * period`` for unknown integers ``n_k``.

    Returns ``(period, phase, coherence)``. The coherence
    ``R(p) = |mean exp(2 pi i x_k / p)|`` is 1 for a perfect comb, but a comb of period
    ``p`` is also one of period ``p/2, p/3, ...``, so the *largest* period whose
    coherence reaches ``near_best`` of the best is taken, then refined by least squares.
    """
    x = np.asarray(x, dtype=np.float64)
    x0 = x.min()
    y = x - x0
    span = max(y.max(), p_max)
    step = 1.0 / (8.0 * span)
    f = np.arange(1.0 / p_max, 1.0 / p_min + step, step)
    R = np.empty(f.size)
    for a in range(0, f.size, 2048):
        R[a:a + 2048] = np.abs(np.exp(2j * np.pi * f[a:a + 2048, None] * y).mean(axis=1))
    i = int(np.flatnonzero(R >= near_best * R.max())[0])
    while i + 1 < f.size and R[i + 1] > R[i]:
        i += 1
    period = 1.0 / f[i]
    phase = float(np.angle(np.exp(2j * np.pi * y / period).mean()) / (2 * np.pi) * period)
    for _ in range(5):
        n = np.round((y - phase) / period)
        r = y - phase - n * period
        ok = np.abs(r) <= 0.25 * period
        if ok.sum() < 2 or np.ptp(n[ok]) == 0:
            break
        period, phase = np.polyfit(n[ok], y[ok], 1)
    coherence = float(np.abs(np.exp(2j * np.pi * (y - phase) / period).mean()))
    return float(period), float(phase + x0), coherence


# ------------------------------------------------------------------ channel grid
@dataclass(frozen=True)
class ChannelGrid:
    """The hop channel plan recovered from burst frequencies, lowest channel first."""

    centers_hz: tuple[float, ...]
    counts: tuple[int, ...]            # bursts seen on each channel
    uniform: bool                      # evenly spaced comb (else ranked clusters)
    spacing_hz: float                  # comb spacing (else the smallest gap)
    residual_hz: float                 # rms distance of a burst from its channel centre

    @property
    def M(self) -> int:  # noqa: N802 - the paper's notation
        return len(self.centers_hz)

    @property
    def occupied(self) -> int:
        return int(np.count_nonzero(self.counts))

    def assign(self, f_hz: float) -> int:
        """Nearest channel, or ``-1`` when the burst sits between channels."""
        d = np.abs(np.asarray(self.centers_hz) - f_hz)
        c = int(np.argmin(d))
        return c if d[c] <= 0.35 * self.spacing_hz else -1


def _clusters(f: np.ndarray, resolution: float) -> list[np.ndarray]:
    """Split sorted frequencies at the first clear jump in the size of their gaps."""
    f = np.sort(f)
    gaps = np.diff(f)
    ranked = np.sort(np.maximum(gaps, resolution))
    jumps = np.flatnonzero(ranked[1:] >= 2.5 * ranked[:-1])
    if jumps.size == 0:                               # all gaps alike
        if ranked[-1] <= 2 * resolution:
            return [f]                                # every burst on one channel
        if ranked[0] > 2 * resolution:
            return [f[i:i + 1] for i in range(f.size)]        # every burst on its own
        raise RecordingError("burst frequencies are spread continuously: no channel grid")
    tol = float(np.sqrt(ranked[jumps[0]] * ranked[jumps[0] + 1]))
    return np.split(f, np.flatnonzero(gaps > tol) + 1)


def estimate_channel_grid(freqs_hz: Sequence[float], resolution_hz: float) -> ChannelGrid:
    """Recover the channel plan (and so ``M``) from burst centre frequencies.

    Bursts are first grouped into occupied channels. If those lie on an evenly spaced
    comb, the grid is the comb from the lowest to the highest occupied channel: a
    position no burst visited still counts towards ``M``, because modular hop rules need
    the true index. Otherwise the occupied channels are numbered in frequency order.
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    if f.size < 2:
        raise RecordingError("not enough bursts to find a channel grid")
    groups = _clusters(f, resolution_hz)
    if len(groups) < 2:
        raise RecordingError("all bursts are on one channel: this emitter does not hop")
    size = np.array([len(g) for g in groups])
    centre = np.array([float(np.median(g)) for g in groups])
    # a group far rarer than the rest may be an outlier, and must not set the spacing
    solid = centre[size >= max(1.0, 0.1 * np.median(size))]
    min_gap = float(np.diff(solid).min()) if solid.size > 1 else float(np.diff(centre).min())

    p_min = max(2 * resolution_hz, min_gap / 6)
    # Up to the typical gap, not the smallest: one stray burst between two channels halves
    # the smallest gap.
    p_max = 1.1 * float(np.median(np.diff(solid))) if solid.size > 1 else 0.0
    in_solid = f[np.abs(f[:, None] - solid).min(axis=1) <= 0.35 * min_gap]
    combs = []
    while solid.size >= 3 and p_min < p_max:
        # strict: with a handful of channels a wrong, wider spacing often fits to 0.9
        spacing, phase, coh = _fit_comb(in_solid, p_min, p_max, near_best=0.95)
        n = np.round((in_solid - phase) / spacing).astype(int)
        r = in_solid - phase - n * spacing
        near = np.abs(r) <= 0.25 * spacing
        lo, M = int(n[near].min()), int(np.ptp(n[near]) + 1)
        rms = float(np.sqrt(np.mean(r[near] ** 2)))
        # random frequencies would sit 0.29 spacings away; a comb that is mostly holes
        # is a numerical coincidence rather than a channel plan
        if coh >= 0.75 and rms <= 0.15 * spacing and solid.size >= 0.25 * M:
            combs.append(ChannelGrid(
                tuple(float(phase + (lo + c) * spacing) for c in range(M)),
                tuple(int(v) for v in np.bincount(n[near] - lo, minlength=M)), True,
                float(spacing), rms))
        # A channel used twice that falls between the teeth means the comb is too coarse:
        # an emitter that favours every second channel fits double the spacing almost
        # perfectly. Look for a finer comb that holds every channel.
        miss = np.abs(solid - phase - np.round((solid - phase) / spacing) * spacing)
        repeated = np.array([np.sum(np.abs(f - c) <= 0.35 * min_gap) >= 2 for c in solid])
        if combs and not np.any((miss > 0.25 * spacing) & repeated):
            return combs[-1]
        p_max = 0.9 * spacing
    if combs:
        return combs[0]
    r = np.concatenate([g - np.median(g) for g in groups])
    return ChannelGrid(tuple(centre.tolist()), tuple(int(v) for v in size), False,
                       float(np.diff(centre).min()), float(np.sqrt(np.mean(r ** 2))))


# ------------------------------------------------------------------- slot timing
@dataclass(frozen=True)
class SlotTiming:
    """The fixed slot grid, and how far the emitter strays from it."""

    period_s: float               # one slot per hop
    phase_s: float                # nominal start of a burst in slot 0
    on_time_s: float              # median burst length
    coherence: float              # 1 = perfectly periodic
    jitter_rms_s: float           # rms distance of a hop start from the grid
    jitter_p95_s: float
    jitter_max_s: float
    off_grid_fraction: float      # hop starts more than a quarter slot away
    resolution_s: float           # spectrogram frame: the floor of the jitter figures

    @property
    def duty(self) -> float:
        return self.on_time_s / self.period_s


def estimate_slot_timing(bursts: Sequence[Burst], channel: Sequence[int], resolution_s: float,
                         *, period_s: float | None = None) -> SlotTiming:
    """Hop period and phase from the instants at which the channel changes.

    Using channel *changes* rather than all burst starts means an emitter that sends
    several bursts per hop still gets one slot per hop. ``period_s`` overrides the
    search when the hop rate is known.
    """
    ch = np.asarray(channel)
    start = np.array([b.t_start for b in bursts])
    change = np.flatnonzero(np.r_[True, ch[1:] != ch[:-1]])
    change = np.array([i for i in change if not bursts[i].truncated], dtype=int)
    if change.size < 4:
        raise RecordingError("fewer than four channel changes: cannot time the slots")
    x = start[change]
    on = float(np.median([b.duration for b in bursts]))
    if period_s is None:
        p_max = 1.25 * float(np.median(np.diff(x)))
        p_min = min(max(0.9 * on, 4 * resolution_s), 0.5 * p_max)
    else:
        p_min, p_max = 0.98 * period_s, 1.02 * period_s
    # lenient: jitter that is not Gaussian must not promote a fraction of the period
    period, phase, coh = _fit_comb(x, p_min, p_max, near_best=0.85)
    r = np.abs(x - phase - np.round((x - phase) / period) * period)
    near = r <= 0.25 * period
    kept = r[near] if near.any() else r
    first = np.floor((start.min() - phase) / period + 0.5)
    return SlotTiming(
        period_s=period, phase_s=float(phase + first * period), on_time_s=on, coherence=coh,
        jitter_rms_s=float(np.sqrt(np.mean(kept ** 2))),
        jitter_p95_s=float(np.quantile(kept, 0.95)), jitter_max_s=float(r.max()),
        off_grid_fraction=float(1.0 - near.mean()), resolution_s=float(resolution_s))


# --------------------------------------------------------------- the slotted stream
@dataclass
class HopRecording:
    """A recording reduced to a slotted hop stream, small enough to save as JSON."""

    name: str
    source: str                                    # "recording" | "synthetic"
    grid: ChannelGrid
    timing: SlotTiming
    slots: list[list[tuple[int, float]]]           # per slot: (channel, energy in dB)
    info: dict = field(default_factory=dict)
    #: channels held by another transmitter: observed, but never taken as the true hop
    other_emitter: tuple[int, ...] = ()

    # ------------------------------------------------------------------ contents
    @property
    def M(self) -> int:  # noqa: N802
        return self.grid.M

    @property
    def n_slots(self) -> int:
        return len(self.slots)

    def channels(self) -> ChannelSet:
        return ChannelSet.of_size(self.M)

    def reference(self) -> np.ndarray:
        """The strongest channel of each slot; :data:`EMPTY` where no hop was detected.

        Channels in ``other_emitter`` do not count, however strong.
        """
        return np.array([max(s, key=lambda d: d[1])[0] if s else EMPTY
                         for s in self._hop_candidates()], dtype=np.int64)

    def _hop_candidates(self) -> list[list[tuple[int, float]]]:
        return [[d for d in s if d[0] not in self.other_emitter] for s in self.slots]

    def observations(self) -> list[Observation]:
        """The measured stream: every detected channel of every slot, truth not marked."""
        return [Observation(slot=t, n_channels=self.M, detections=tuple(
                    Detection(slot=t, channel=c, power=e) for c, e in sorted(s)))
                for t, s in enumerate(self.slots)]

    # ------------------------------------------------------------------- quality
    def quality(self) -> dict:
        n = max(1, self.n_slots)
        margins = []
        hops = self._hop_candidates()
        for s in hops:
            if len(s) > 1:
                top = sorted((e for _, e in s), reverse=True)
                margins.append(top[0] - top[1])
        return {
            "n_slots": self.n_slots,
            "hops_detected": int(sum(bool(s) for s in hops)),
            "empty_fraction": sum(not s for s in hops) / n,
            "multi_channel_fraction": sum(len(s) > 1 for s in self.slots) / n,
            # slots whose "strongest channel" is nearly a tie, so the reference is weak
            "ambiguous_fraction": sum(m < 3.0 for m in margins) / n,
            "hops_per_channel": sum(bool(s) for s in hops) / max(1, self.grid.occupied),
        }

    def problems(self) -> list[str]:
        """Reasons not to treat this as a slotted single-emitter hopper (empty if fine)."""
        q, t, out = self.quality(), self.timing, []
        if self.grid.occupied < 3:
            out.append(f"only {self.grid.occupied} channels occupied")
        if q["hops_detected"] < 30:
            out.append(f"only {q['hops_detected']} hops detected")
        if q["empty_fraction"] > 0.5:
            out.append(f"{q['empty_fraction']:.0%} of slots are empty: the slot period is "
                       "probably wrong or the hop schedule is not uniform")
        if q["ambiguous_fraction"] > 0.1:
            out.append(f"{q['ambiguous_fraction']:.0%} of slots have two near-equal channels: "
                       "more than one emitter, or a slot longer than the hop")
        if not self.grid.uniform and q["hops_per_channel"] < 1.5:
            out.append("no even channel spacing, and hardly any channel is visited twice")
        if t.coherence < 0.7:
            out.append(f"hop starts are not periodic (coherence {t.coherence:.2f})")
        return out

    # ---------------------------------------------------------------------- JSON
    def to_dict(self) -> dict:
        return {"schema": "hops-v1", "name": self.name, "source": self.source,
                "grid": asdict(self.grid), "timing": asdict(self.timing),
                "slots": [[[c, round(e, 2)] for c, e in s] for s in self.slots],
                "other_emitter": list(self.other_emitter), "info": self.info}

    @classmethod
    def from_dict(cls, d: dict) -> "HopRecording":
        if d.get("schema") != "hops-v1":
            raise RecordingError("not a hops-v1 file")
        g = dict(d["grid"])
        g["centers_hz"], g["counts"] = tuple(g["centers_hz"]), tuple(g["counts"])
        return cls(name=d["name"], source=d["source"], grid=ChannelGrid(**g),
                   timing=SlotTiming(**d["timing"]),
                   slots=[[(int(c), float(e)) for c, e in s] for s in d["slots"]],
                   info=dict(d.get("info", {})),
                   other_emitter=tuple(d.get("other_emitter", ())))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "HopRecording":
        return cls.from_dict(json.loads(Path(path).read_text()))


def slot_bursts(bursts: Sequence[Burst], channel: Sequence[int], timing: SlotTiming
                ) -> list[list[tuple[int, float]]]:
    """Put each burst in the slot holding its midpoint; add up energy per channel.

    Slots are laid out so that an on-time burst sits in the middle, which leaves the
    whole idle time of the slot as tolerance for jitter. An emitter with almost no idle
    time that hops to the channel it is already on shows one long burst; that burst also
    counts in every other slot it fills for at least half an on-time.
    """
    T = timing.period_s
    origin = timing.phase_s - max(0.0, 0.5 * (T - timing.on_time_s))
    acc: dict[int, dict[int, float]] = {}
    for c, b in zip(channel, bursts):
        a, z = (b.t_start - origin) / T, (b.t_end - origin) / T       # in slots
        home = int(np.floor(0.5 * (a + z)))
        for i in range(int(np.floor(a)), int(np.floor(z)) + 1):
            part = min(z, i + 1) - max(a, i)
            if i == home or part * T >= 0.5 * timing.on_time_s:
                slot = acc.setdefault(i, {})
                slot[int(c)] = slot.get(int(c), 0.0) + b.energy * part / (z - a)
    return [[(c, float(10 * np.log10(e))) for c, e in acc.get(i, {}).items()]
            for i in range(min(acc), max(acc) + 1)]


def find_schedule(occupied: Sequence[bool], max_frame: int = 16) -> tuple[int, list[int]] | None:
    """Find the repeating frame of an emitter that hops at uneven, but fixed, intervals.

    Two hops per 10 ms frame, 6 and 4 ms apart, put every hop on a 2 ms raster and leave
    60 % of it empty by design. Those raster slots say nothing about missed hops, so they
    are dropped: this returns ``(frame, active)``, the smallest frame in which each raster
    position is either used at least 80 % of the time or never. A hop missed at an active
    position still leaves an empty slot. ``None`` if the raster is full or has no such frame.
    """
    occ = np.asarray(occupied, dtype=bool)
    if occ.mean() > 0.8:
        return None
    for frame in range(2, min(max_frame, occ.size // 6) + 1):
        rate = np.array([occ[p::frame].mean() for p in range(frame)])
        if np.all((rate >= 0.8) | (rate == 0.0)):
            return frame, [int(p) for p in np.flatnonzero(rate > 0)]
    return None


def select_pairs(bursts: Sequence[Burst], gap_s: float, take: str, tol_s: float = 1e-4
                 ) -> list[Burst]:
    """Keep one side of every pair of bursts that start exactly ``gap_s`` apart.

    Separates two interleaved hop sequences when one transmitter answers the other after
    a fixed delay. ``take`` is ``"first"`` or ``"second"``.
    """
    if take not in ("first", "second"):
        raise ValueError("take must be 'first' or 'second'")
    start = np.array([b.t_start for b in bursts])
    i, j = np.nonzero(np.abs(start[None, :] - start[:, None] - gap_s) <= tol_s)
    return [bursts[k] for k in sorted(set((i if take == "first" else j).tolist()))]


def extract_recordings(paths: Iterable[str | Path], fmt: IQFormat = IQFormat(), *,
                       name: str | None = None, source: str = "recording",
                       cfg: BurstConfig = BurstConfig(), df_hz: float = 125e3,
                       dt_s: float = 35e-6, max_seconds: float | None = None,
                       hop_period_s: float | None = None,
                       other_emitter_hz: Sequence[float] = (),
                       pair: tuple[float, str] | None = None) -> list[HopRecording]:
    """Run the whole front end on one emitter's recording(s).

    Several files of the same emitter share one channel grid. If their hop sequences
    overlap they are joined into one stream; if not, one stream per file is returned,
    because gluing unrelated stretches together would invent a hop that never happened.

    ``other_emitter_hz`` lists frequencies on which a second transmitter was seen. Its
    bursts stay in the observations, as the interference they are, but are never the
    reference hop and do not set the slot clock. ``pair = (gap_s, take)`` follows one of two
    interleaved transmitters (see :func:`select_pairs`).
    """
    paths = [Path(p) for p in paths]
    if not paths:
        raise RecordingError("no files given")
    per_file = []
    for p in paths:
        spec = spectrogram(open_iq(p, fmt), fmt, df_hz=df_hz, dt_s=dt_s, max_seconds=max_seconds)
        bursts, diag = detect_bursts(spec, cfg)
        if pair is not None:
            n = len(bursts)
            bursts = select_pairs(bursts, *pair)
            diag["rejected"]["not_in_pair"] = n - len(bursts)
        if len(bursts) < 4:
            raise RecordingError(f"{p.name}: {len(bursts)} narrowband bursts found "
                                 f"(rejected: {diag['rejected']})")
        per_file.append((p, bursts, diag, spec.df, spec.dt, spec.duration))

    grid = estimate_channel_grid([b.f_hz for _, bs, *_ in per_file for b in bs], per_file[0][3])
    others = tuple(sorted({grid.assign(f) for f in other_emitter_hz} - {-1}))
    out = []
    for p, bursts, diag, _, dt, seconds in per_file:
        ch = [grid.assign(b.f_hz) for b in bursts]
        on_grid = [(b, c) for b, c in zip(bursts, ch) if c >= 0]
        kept, ch = [b for b, _ in on_grid], [c for _, c in on_grid]
        hops = [(b, c) for b, c in on_grid if c not in others]
        if not hops:
            raise RecordingError(f"{p.name}: every burst is on another emitter's channel")
        timing = estimate_slot_timing(*zip(*hops), dt, period_s=hop_period_s)
        slots = slot_bursts(kept, ch, timing)
        is_hop = np.array([any(c not in others for c, _ in s) for s in slots])
        first, last = np.flatnonzero(is_hop)[[0, -1]]
        slots, is_hop = slots[first:last + 1], is_hop[first:last + 1]
        schedule = find_schedule(is_hop)
        if schedule is not None:
            frame, active = schedule
            slots = [s for t, s in enumerate(slots) if t % frame in active]
            schedule = {"raster_s": timing.period_s, "frame_s": frame * timing.period_s,
                        "hops_at_s": [p * timing.period_s for p in active]}
        label = name or p.stem
        out.append(HopRecording(
            name=label if len(paths) == 1 else f"{label}[{p.stem}]", source=source, grid=grid,
            timing=timing, slots=slots, other_emitter=others,
            info={"files": [p.name], "seconds": seconds, "sample_rate": fmt.sample_rate,
                  "center_hz": fmt.center_hz, "bursts": len(kept),
                  "rejected": {**diag["rejected"], "off_grid": len(bursts) - len(kept)},
                  "wideband": diag["wideband"], "schedule": schedule,
                  "burst_bw_hz": float(np.median([b.bw_hz for b in kept])),
                  "burst_snr_db": float(np.median([b.snr_db for b in kept]))}))
    while len(out) > 1:
        for i, j in ((i, j) for i in range(len(out)) for j in range(i + 1, len(out))):
            joined = join_recordings(out[i], out[j])
            if joined is not None:
                joined.name = name or joined.name
                out = [r for k, r in enumerate(out) if k not in (i, j)] + [joined]
                break
        else:
            break
    return out


# ------------------------------------------------------------- sequence analysis
def _agreement(a: np.ndarray, b: np.ndarray) -> tuple[int, int, int]:
    """``(matches, comparable slots, distinct channels matched)`` of two aligned stretches."""
    ok = (a != EMPTY) & (b != EMPTY)
    same = ok & (a == b)
    return int(same.sum()), int(ok.sum()), int(np.unique(a[same]).size)


def join_recordings(a: HopRecording, b: HopRecording, *, min_overlap: int = 12,
                    min_match: float = 0.95) -> HopRecording | None:
    """Join two recordings of one emitter where their hop sequences overlap.

    The overlap must hold ``min_overlap`` comparable slots on at least four distinct
    channels and agree on ``min_match`` of them; by chance, unrelated sequences on ``M``
    channels do so with probability about ``M ** -min_overlap`` per alignment. Returns
    ``None`` if no alignment qualifies or the slot periods differ by more than 5 % (an
    emitter with an unsteady clock shows a slightly different mean period in each file).
    """
    if (a.grid.centers_hz != b.grid.centers_hz
            or abs(a.timing.period_s / b.timing.period_s - 1) > 0.05):
        return None
    ra, rb = a.reference(), b.reference()
    best = None
    for d in range(-(rb.size - min_overlap), ra.size - min_overlap + 1):
        lo, hi = max(0, d), min(ra.size, d + rb.size)
        m, n, distinct = _agreement(ra[lo:hi], rb[lo - d:hi - d])
        if n >= min_overlap and distinct >= 4 and m >= min_match * n:
            if best is None or m > best[0]:
                best = (m, d, n)
    if best is None:
        return None
    m, d, n = best
    start, stop = min(0, d), max(ra.size, d + rb.size)
    slots = []
    for t in range(start, stop):
        s = a.slots[t] if 0 <= t < ra.size else []
        slots.append(s if s else (b.slots[t - d] if 0 <= t - d < rb.size else []))
    info = {**a.info, "files": a.info.get("files", []) + b.info.get("files", []),
            "seconds": a.info.get("seconds", 0) + b.info.get("seconds", 0),
            "joined": {"overlap_slots": n, "matches": m, "slots": [ra.size, rb.size]}}
    return HopRecording(name=a.name, source=a.source, grid=a.grid, timing=a.timing,
                        slots=slots, info=info, other_emitter=a.other_emitter)


def find_cycle(reference: Sequence[int], *, min_overlap: int = 12, min_match: float = 0.95
               ) -> dict | None:
    """Smallest lag at which the hop sequence repeats itself, or ``None``.

    Only *observed* repetition counts: at least ``min_overlap`` comparable slots over four
    distinct channels, ``min_match`` of them equal. A recording that holds a single pass
    of its cycle returns ``None``, since nothing in it shows where the cycle closes.
    """
    r = np.asarray(reference)
    for lag in range(1, r.size - min_overlap + 1):
        m, n, distinct = _agreement(r[:-lag], r[lag:])
        if n >= min_overlap and distinct >= 4 and m >= min_match * n:
            return {"period": lag, "compared": n, "matches": m}
    return None


def fold_cycle(reference: Sequence[int], period: int) -> np.ndarray:
    """One cycle, by majority over its repeats; :data:`EMPTY` where never observed."""
    r = np.asarray(reference)
    out = np.full(period, EMPTY, dtype=np.int64)
    for i in range(period):
        seen = r[i::period]
        seen = seen[seen != EMPTY]
        if seen.size:
            out[i] = np.bincount(seen).argmax()
    return out


def fit_sensor(observations: Sequence[Observation]) -> SensorModel:
    """``(P_d, P_fa)`` for the likelihood, from detection *counts* only.

    An empty slot is read as a miss and every detection beyond the first as a false
    alarm. Both are kept off 0 and 1, so one odd slot cannot rule a hypothesis out.
    """
    k = np.array([len(o.detections) for o in observations])
    M = observations[0].n_channels
    p_d = float(np.clip(np.mean(k > 0), 0.5, 0.995))
    p_fa = float(np.clip(np.maximum(k - 1, 0).sum() / (k.size * max(1, M - 1)), 1e-4, 0.2))
    return SensorModel(p_d=p_d, p_fa=p_fa)


def resense(reference: Sequence[int], channels: ChannelSet, sensor: SensorModel,
            rng: np.random.Generator) -> list[Observation]:
    """Pass a recorded hop sequence through a simulated lossy sensor.

    Like :meth:`SensorModel.observe`, except that a slot whose true hop is unknown
    (:data:`EMPTY`) can only produce false alarms.
    """
    out = []
    for t, c in enumerate(np.asarray(reference)):
        hit = rng.random(channels.size) < sensor.p_fa
        if c != EMPTY:
            hit[c] = rng.random() < sensor.p_d
        out.append(Observation(slot=t, n_channels=channels.size, detections=tuple(
            Detection(slot=t, channel=int(k)) for k in np.flatnonzero(hit))))
    return out


# -------------------------------------------------------- synthetic recordings
def write_synthetic_iq(path: str | Path, sequence: Sequence[int], *,
                       fmt: IQFormat = IQFormat(), first_hz: float, spacing_hz: float,
                       period_s: float, on_s: float, bandwidth_hz: float = 1e6,
                       snr_db: float = 40.0, jitter_s: float = 0.0, start_s: float = 0.0,
                       video_hz: float | None = None, seed: int = 0) -> Path:
    """Render a known hop sequence to an int16 IQ file, to test the front end.

    Each hop is a random-data FSK burst (``EMPTY`` renders as silence). The file has the
    faults of a real receiver that the detector must survive: white noise, a DC line, an
    IQ image at -35 dB and start-time jitter. ``video_hz`` adds what the Inspire 2
    recording turned out to hold: a 10 MHz video downlink at that frequency, as strong as
    the hops, that fills the idle time of every slot. ``snr_db`` is the hop power over the
    noise within ``bandwidth_hz``.
    """
    rng = np.random.default_rng(seed)
    fs = fmt.sample_rate
    amp = 6000.0
    sigma = amp / np.sqrt(2 * 10 ** (snr_db / 10) * bandwidth_hz / fs)   # per I and Q
    n_total, n_on = int((start_s + len(sequence) * period_s) * fs), int(on_s * fs)
    n_video = int(0.85 * (period_s - on_s) * fs) if video_hz is not None else 0
    tail = n_on + n_video + int(0.1 * period_s * fs)       # reach of a slot past its start
    sps = max(2, int(fs / (0.6 * bandwidth_hz)))
    ramp = np.minimum(1.0, np.minimum(np.arange(n_on), np.arange(n_on)[::-1]) / (5e-6 * fs))
    starts = [max(0, int((start_s + t * period_s + 0.5 * (period_s - on_s)
                          + rng.normal(0.0, jitter_s)) * fs)) for t in range(len(sequence))]

    def hop(c: int) -> np.ndarray:
        sym = rng.choice([-1.0, 1.0], n_on // sps + 1)
        f = (first_hz + c * spacing_hz - fmt.center_hz
             + np.repeat(sym, sps)[:n_on] * 0.25 * bandwidth_hz)
        return (amp * ramp * np.exp(2j * np.pi * np.cumsum(f) / fs)).astype(np.complex64)

    def video() -> np.ndarray:
        W = np.fft.fft(rng.normal(size=n_video) + 1j * rng.normal(size=n_video))
        W[np.abs(np.fft.fftfreq(n_video, 1 / fs) - (video_hz - fmt.center_hz)) > 5e6] = 0
        w = np.fft.ifft(W)
        return (w * amp / np.sqrt(np.mean(np.abs(w) ** 2))).astype(np.complex64)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    chunk = max(1, int(round(8 * period_s * fs)))
    carry = np.zeros(tail, dtype=np.complex64)
    i = 0
    with path.open("wb") as fh:
        for a in range(0, n_total, chunk):
            n = min(n_total, a + chunk) - a
            x = np.zeros(n + tail, dtype=np.complex64)
            x[:tail] = carry
            while i < len(starts) and starts[i] < a + n:
                s0 = max(starts[i] - a, 0)
                if sequence[i] != EMPTY:
                    x[s0:s0 + n_on] += hop(int(sequence[i]))
                if n_video:
                    v0 = s0 + n_on + int(0.05 * (period_s - on_s) * fs)
                    x[v0:v0 + n_video] += video()
                i += 1
            carry = x[n:].copy()
            y = x[:n] + 10 ** (-35 / 20) * np.conj(x[:n]) + (40 + 25j)
            iq = np.stack([y.real, y.imag], axis=1)
            iq += rng.standard_normal(iq.shape, dtype=np.float32) * sigma
            if fmt.swap_iq:
                iq = iq[:, ::-1]
            fh.write(np.clip(np.round(iq), -32768, 32767).astype(fmt.dtype).tobytes())
    return path

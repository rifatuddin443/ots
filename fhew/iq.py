"""From raw IQ to the observation stream: the front end the simulator abstracts away.

Everything else in ``fhew`` starts from :class:`~fhew.sensor.Observation` objects and a
*known* channel set, slot clock and sensor. A recording has none of those. This module
recovers them from complex baseband samples (RFUAV's format: interleaved ``float32`` I/Q
at 100 MS/s), in five steps that each stand alone:

1. :func:`spectrogram` -- averaged STFT power, read chunk by chunk from disk;
2. :func:`find_bursts` -- time-frequency blobs above a per-bin noise floor;
3. :func:`hop_track` -- the bursts of the one frequency-hopping emitter (a video link,
   Wi-Fi and Bluetooth share the band), merged into one event per hop;
4. :func:`channelise` -- the channel raster behind the measured centre frequencies;
5. :func:`channel_energy` / :func:`detect` -- a per-slot, per-channel energy detector on
   the *raw samples*, optionally with white noise added, giving real observations.

What the reference is, and is not. Step 3 on the recording as captured (high SNR) is the
*reference* hop sequence predictions are scored against. It is a measurement and not a
transmitter log: nobody published these radios' hop tables. The slot times of the
reference are also handed to the detector of step 5, i.e. slot synchronisation is
assumed, exactly as the simulator assumes it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy import ndimage, stats

from fhew.sensor import Detection, Observation


# --------------------------------------------------------------------- reading
class IQFile:
    """Random access to an interleaved I/Q recording without loading it.

    ``path`` may be a list of files that continue one another: RFUAV ships each capture
    as consecutive one-second pieces.
    """

    def __init__(self, path, fs: float, *, dtype="<f4"):
        paths = [path] if isinstance(path, (str, Path)) else list(path)
        self.paths, self.fs = [Path(p) for p in paths], float(fs)
        self._raw = [np.memmap(p, dtype=dtype, mode="r") for p in self.paths]
        self._start = np.concatenate([[0], np.cumsum([r.size // 2 for r in self._raw])])

    def __len__(self) -> int:
        return int(self._start[-1])

    @property
    def duration(self) -> float:
        return len(self) / self.fs

    def read(self, start: int, n: int) -> np.ndarray:
        out = []
        for k, raw in enumerate(self._raw):
            a = max(0, start - self._start[k])
            b = min(self._start[k + 1], start + n) - self._start[k]
            if a < b:
                out.append(np.array(raw[2 * a:2 * b], dtype=np.float32).view(np.complex64))
        return np.concatenate(out) if out else np.empty(0, dtype=np.complex64)


class IQArray:
    """The same interface over samples already in memory (tests, synthetic IQ)."""

    def __init__(self, x: np.ndarray, fs: float):
        self.x, self.fs = np.asarray(x, dtype=np.complex64), float(fs)

    def __len__(self) -> int:
        return self.x.size

    @property
    def duration(self) -> float:
        return len(self) / self.fs

    def read(self, start: int, n: int) -> np.ndarray:
        return self.x[start:start + n]


# ----------------------------------------------------------------- spectrogram
@dataclass
class Spectrogram:
    power: np.ndarray            # (frames, bins), linear, bins in ascending frequency
    dt: float                    # seconds per frame
    freqs: np.ndarray            # baseband bin centres (Hz)
    t0: float = 0.0

    @property
    def df(self) -> float:
        return float(self.freqs[1] - self.freqs[0])


def spectrogram(iq, *, nfft: int = 1024, avg: int = 5, start_s: float = 0.0,
                dur_s: float | None = None, workers: int = 4) -> Spectrogram:
    """Averaged periodogram: ``avg`` consecutive Hann-windowed ``nfft`` blocks per frame."""
    block = nfft * avg
    first = int(start_s * iq.fs)
    n = len(iq) - first if dur_s is None else min(len(iq) - first, int(dur_s * iq.fs))
    frames = n // block
    win = np.hanning(nfft).astype(np.float32)
    win /= np.sqrt(np.sum(win ** 2))
    out = np.empty((frames, nfft), dtype=np.float32)
    step = max(1, 2 ** 24 // block)                       # ~16M samples at a time
    for i in range(0, frames, step):
        k = min(step, frames - i)
        x = iq.read(first + i * block, k * block).reshape(k * avg, nfft) * win
        X = sfft.fft(x, axis=1, workers=workers)
        P = (X.real ** 2 + X.imag ** 2).reshape(k, avg, nfft).mean(axis=1)
        out[i:i + k] = np.fft.fftshift(P, axes=1)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / iq.fs))
    return Spectrogram(out, block / iq.fs, freqs, t0=first / iq.fs)


def noise_floor(power: np.ndarray, avg: int, *, q: float = 0.2) -> np.ndarray:
    """Per-bin noise power from the ``q``-quantile over time.

    A low quantile rather than the median, because a video link can occupy a bin for more
    than half the recording. Rescaled by the same quantile of the averaged-periodogram
    (gamma) law, so it is unbiased on noise alone. A bin that is occupied nearly always
    has no noise-only frames at all; the running lower envelope across frequency pulls
    such bins back to their neighbours' level.
    """
    lo = np.quantile(power[:: max(1, len(power) // 4000)], q, axis=0)
    floor = lo / (stats.gamma.ppf(q, avg) / avg)
    width = max(3, len(floor) // 4)
    envelope = ndimage.percentile_filter(floor, 30, size=width, mode="nearest")
    return np.minimum(floor, 2.0 * envelope).astype(np.float32)


# ---------------------------------------------------------------------- bursts
@dataclass(frozen=True)
class Burst:
    """One time-frequency blob (times in s, frequencies in Hz, baseband)."""

    t: float
    dur: float
    fc: float
    bw: float
    snr_db: float                # mean in-band power over the noise floor


def find_bursts(sg: Spectrogram, avg: int, *, thr_db: float = 9.0, dyn_db: float = 22.0,
                min_dur_s: float = 1.5e-4, min_bw_hz: float = 2e5,
                fill_hz: float = 6e5) -> list[Burst]:
    """Connected components of the spectrogram above the noise floor.

    A cell counts when it clears the floor by ``thr_db`` *and* sits within ``dyn_db`` of
    the strongest cell of its frame. The second test removes what a strong burst drags
    along -- edge splatter, the receiver's mirror image, intermodulation -- which at the
    40+ dB capture SNRs of RFUAV is itself far above the floor.
    """
    floor = noise_floor(sg.power, avg)
    rel = sg.power / floor
    peak = rel.max(axis=1, keepdims=True)
    mask = (rel > 10 ** (thr_db / 10)) & (rel > peak * 10 ** (-dyn_db / 10))
    k = max(1, int(round(fill_hz / sg.df)))
    mask = ndimage.binary_closing(mask, structure=np.ones((1, k)))
    k = max(1, int(round(min_bw_hz / sg.df)))
    mask = ndimage.binary_opening(mask, structure=np.ones((1, k)))
    mask = ndimage.binary_opening(mask, structure=np.ones((2, 1)))
    lab, n = ndimage.label(mask)
    out = []
    for i, (st, sf) in enumerate(ndimage.find_objects(lab), start=1):
        dur = (st.stop - st.start) * sg.dt
        if dur < min_dur_s:
            continue
        blob = np.where(lab[st, sf] == i, rel[st, sf], 0.0)
        # Occupied band from the time-averaged spectrum, so ragged edges do not count.
        spec = blob.mean(axis=0)
        occ = np.nonzero(spec > spec.max() * 10 ** -1.2)[0]
        f = sg.freqs[sf]
        lo, hi = f[occ[0]] - sg.df / 2, f[occ[-1]] + sg.df / 2
        snr = blob[:, occ[0]:occ[-1] + 1].mean() - 1.0
        out.append(Burst(t=sg.t0 + st.start * sg.dt, dur=dur, fc=(lo + hi) / 2, bw=hi - lo,
                         snr_db=float(10 * np.log10(max(snr, 1e-3)))))
    return sorted(out, key=lambda b: b.t)


# ------------------------------------------------------------------- hop track
@dataclass
class HopTrack:
    """The hop events of one emitter, in time order."""

    t: np.ndarray
    dur: np.ndarray
    fc: np.ndarray
    bw: np.ndarray
    snr_db: np.ndarray
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.t)


def merge_split(bursts: list[Burst], *, gap_hz: float = 1.5e6, overlap: float = 0.6
                ) -> list[Burst]:
    """Rejoin the halves of a burst whose spectrum has a notch.

    OFDM control bursts have empty carriers around DC, so one hop shows up as two blobs
    side by side in frequency at the same instant (visible in RFUAV's own examples).
    """
    out: list[Burst] = []
    used = [False] * len(bursts)
    for i, a in enumerate(bursts):
        if used[i]:
            continue
        for j in range(i + 1, len(bursts)):
            b = bursts[j]
            if b.t > a.t + a.dur:
                break
            if used[j]:
                continue
            ov = min(a.t + a.dur, b.t + b.dur) - max(a.t, b.t)
            gap = abs(a.fc - b.fc) - (a.bw + b.bw) / 2
            if (ov > overlap * max(a.dur, b.dur) and gap < gap_hz
                    and max(a.bw, b.bw) < 1.6 * min(a.bw, b.bw)
                    and abs(a.snr_db - b.snr_db) < 5):
                lo = min(a.fc - a.bw / 2, b.fc - b.bw / 2)
                hi = max(a.fc + a.bw / 2, b.fc + b.bw / 2)
                t = min(a.t, b.t)
                a = Burst(t, max(a.t + a.dur, b.t + b.dur) - t, (lo + hi) / 2, hi - lo,
                          (a.snr_db + b.snr_db) / 2)
                used[j] = True
        out.append(a)
    return sorted(out, key=lambda b: b.t)


def _regularity(t: np.ndarray, width: float = 1.5e-4) -> float:
    """Share of the hop intervals explained by the three commonest interval lengths."""
    dt = np.sort(np.diff(t))
    left, total = dt, 0
    for _ in range(3):
        if not len(left):
            break
        n = np.searchsorted(left, left + width, side="right") - np.arange(len(left))
        i = int(np.argmax(n))
        total += int(n[i])
        left = np.delete(left, slice(i, i + int(n[i])))
    return total / max(1, len(dt))


def hop_track(bursts: list[Burst], *, max_bw_hz: float = 9e6, tol_dur: float = 0.25,
              tol_bw: float = 0.25, df: float = 1e5, min_channels: int = 3,
              min_regularity: float = 0.8) -> HopTrack:
    """Pick out the hopping emitter: many alike bursts that move in frequency, on a clock.

    A hopping control link repeats one waveform, so its bursts agree in duration and
    bandwidth while their centre frequency keeps changing. Each burst in turn seeds a
    group of its look-alikes (tolerances are relative, plus one and a half ``df`` bins of
    measurement grain); groups confined to a few frequencies (video, Wi-Fi) are dropped.

    Level is deliberately *not* a hard criterion. A radio with two antennas alternates
    between levels 10-20 dB apart on one hop table (FlySky NV 14 and EL 18 do), so every
    group is tried both whole and split by level, and the version with the most hops on a
    regular clock wins. A group with no clock at all (``min_regularity``) is interference.
    """
    empty = [np.empty(0)] * 5
    bs = [b for b in merge_split(bursts) if b.bw <= max_bw_hz]
    if not bs:
        return HopTrack(*empty, info={"n_bursts": 0})
    X = np.array([[b.t, b.dur, b.fc, b.bw, b.snr_db] for b in bs])

    def group(k, tol_level):
        d, w, lev = X[k, 1], X[k, 3], X[k, 4]
        for _ in range(3):                                # re-centre on the group median
            g = ((np.abs(X[:, 1] - d) < tol_dur * d + 7e-5)
                 & (np.abs(X[:, 3] - w) < tol_bw * w + 1.5 * df)
                 & (np.abs(X[:, 4] - lev) < tol_level))
            if not g.any():
                break
            d, w, lev = np.median(X[g, 1]), np.median(X[g, 3]), np.median(X[g, 4])
        return g

    def one_at_a_time(T):
        """Two look-alikes at once cannot both be this emitter: keep the stronger."""
        keep: list[int] = []
        for i in range(len(T)):
            if keep and T[i, 0] < T[keep[-1], 0] + 0.5 * T[keep[-1], 1]:
                if T[i, 4] > T[keep[-1], 4]:
                    keep[-1] = i
                continue
            keep.append(i)
        return T[keep]

    best, best_score, seen = None, 0.0, set()
    for k in range(0, len(X), max(1, len(X) // 200)):
        for tol_level in (6.0, 40.0):
            g = group(k, tol_level)
            key = g.tobytes()
            if key in seen or g.sum() < 10:
                continue
            seen.add(key)
            if len(np.unique(np.round(X[g, 2] / 5e5))) < min_channels:
                continue
            T = one_at_a_time(X[g])
            reg = _regularity(T[:, 0])
            score = len(T) * reg ** 2
            if reg >= min_regularity and score > best_score:
                best, best_score = (T, int(g.sum()) - len(T), tol_level), score
    if best is None:
        return HopTrack(*empty, info={"n_bursts": len(bs)})
    T, dropped, tol_level = best
    return HopTrack(*T.T, info={"n_bursts": len(bs), "n_simultaneous_dropped": dropped,
                                "levels_merged": tol_level > 6.0,
                                "regularity": round(_regularity(T[:, 0]), 3)})


# --------------------------------------------------------------------- raster
@dataclass
class Raster:
    """Channel plan recovered from the centre frequencies of the hops."""

    freqs: np.ndarray            # centre frequency of every channel
    step: float                  # nan when the hops sit on no uniform grid
    index: np.ndarray            # channel index of every hop
    rms_hz: float                # residual of the hops about their channels
    n_used: int                  # distinct channels that actually occur

    @property
    def size(self) -> int:
        return len(self.freqs)


def channelise(fc: np.ndarray, *, tol_hz: float = 3e5, steps_hz=None, max_size: int = 128,
               min_used: float = 0.5) -> Raster:
    """Recover the channel raster: the coarsest uniform grid the hops sit on.

    Hops are first grouped into distinct frequencies (gaps above ``tol_hz``), then every
    candidate spacing is fitted and the *largest* one whose residual is small -- both
    absolutely and against the spacing itself -- wins. A finer grid always fits too, but
    it only adds channels the emitter never visits. The fit tolerates a few channels whose
    measured centre is off the grid (up to 0.45 of a step) rather than halving the step. If nothing fits, or the hops use less
    than ``min_used`` of the grid (a radio that picked three channels out of eighty: any
    fine grid passes through three points), the channels are simply the distinct
    frequencies in order and ``step`` is reported as ``nan``.
    """
    fc = np.asarray(fc, dtype=float)
    order = np.argsort(fc)
    lab = np.empty(len(fc), dtype=int)
    lab[order] = np.concatenate([[0], np.cumsum(np.diff(fc[order]) > tol_hz)])
    centres = np.array([np.median(fc[lab == k]) for k in range(lab.max() + 1)])
    jitter = float(np.sqrt(np.mean((fc - centres[lab]) ** 2)))
    if len(centres) >= 3:
        cand = np.arange(5e5, 2.5e7, 5e3) if steps_hz is None else np.asarray(steps_hz, float)
        for step in cand[::-1]:
            z = (centres - centres[0]) / step
            phase = np.angle(np.mean(np.exp(2j * np.pi * z))) / (2 * np.pi)
            idx = np.round(z - phase)
            size = int(idx.max() - idx.min()) + 1
            if (size > min(max_size, len(centres) / min_used)
                    or len(np.unique(idx)) < len(centres)):
                continue
            A = np.c_[idx, np.ones(len(idx))]             # refine the spacing itself
            (s, f0), *_ = np.linalg.lstsq(A, centres, rcond=None)
            off = np.abs(centres - A @ (s, f0))           # a few channels may sit off-grid
            if (np.percentile(off, 85) < min(0.08 * s, max(1.5 * jitter, 1e5))
                    and off.max() < 0.45 * s):
                lo = int(idx.min())
                index = (idx[lab] - lo).astype(int)
                f0 = float(f0 + lo * s)
                res = fc - (f0 + s * index)
                return Raster(f0 + s * np.arange(size), float(s), index,
                              float(np.sqrt(np.mean(res ** 2))), len(centres))
    return Raster(centres, float("nan"), lab, jitter, len(centres))


# ------------------------------------------------------------------ slot clock
@dataclass
class HopClock:
    """The radio's hop timing: ``slot`` of every hop and the start time of every slot."""

    slot: np.ndarray             # slot number of each observed hop (gaps = missed hops)
    t_slot: np.ndarray           # start time of every slot, missed ones included
    frame_s: float               # timing frame (nan when none was found)
    per_frame: int               # hops per frame
    on: np.ndarray               # which of the given hops keep the clock


def _fold(t: np.ndarray, k: int, tol_s: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Best timing frame with ``k`` hops: its length, its phases, each hop's phase."""
    n, span = len(t), t[-1] - t[0]
    lag = np.sort(t[k:] - t[:-k])
    # the commonest k-hop interval; a miss inside the frame only makes others longer
    width = np.searchsorted(lag, lag + 1.2e-4, side="right") - np.arange(len(lag))
    i = int(np.argmax(width))
    guess = float(np.median(lag[i:i + int(width[i])]))
    grid = guess + np.arange(-6e-5, 6e-5, max(0.2 * tol_s * guess / span, 2e-9))
    best = (-1.0, guess)
    for sub in np.array_split(grid, max(1, len(grid) * n // 2_000_000)):
        z = np.exp(2j * np.pi * (t - t[0]) / sub[:, None])
        r = sum(np.abs((z ** h).mean(axis=1)) for h in (1, 2, 3, 4))
        j = int(np.argmax(r))
        best = max(best, (float(r[j]), float(sub[j])))
    frame = best[1]
    ph = np.mod(t - t[0], frame)

    def away(x, c):                                        # distance on the circle
        d = np.abs(x - c)
        return np.minimum(d, frame - d)

    phases, left = [], ph
    for _ in range(k):
        if not len(left):
            break
        near = np.array([(away(left, c) < tol_s).sum() for c in left])
        c0 = left[np.argmax(near)]
        rel = (left - c0 + frame / 2) % frame - frame / 2
        c = float((c0 + np.median(rel[np.abs(rel) < tol_s])) % frame)
        phases.append(c)
        left = left[away(left, c) >= tol_s]
    return frame, np.sort(phases), ph


def hop_clock(t: np.ndarray, *, max_per_frame: int = 6, tol_s: float = 1.6e-4,
              coverage: float = 0.9) -> HopClock:
    """Number the hops, leaving a slot empty wherever one was missed.

    Real links do not hop on an even clock: FlySky's EL 18 repeats 1.4 / 1.4 / 2.7 ms and
    DJI alternates near 4 and 6 ms. There a missed hop can look exactly like a regular
    long gap, so intervals alone cannot number the slots. The timing does repeat with a
    short *frame*, though. For ``k = 1, 2, ..`` hops per frame, the frame length is
    searched for the one that folds the hop times onto ``k`` phases, and the smallest
    ``k`` that leaves about as few slots empty as any is the clock: too small a ``k``
    counts a structural pause as a miss every frame. Bursts off the clock are flagged in
    ``on``. Without any clock, consecutive hops are consecutive slots.
    """
    t = np.asarray(t, dtype=float)
    n = len(t)
    every = np.ones(n, dtype=bool)
    if n < 20:
        return HopClock(np.arange(n), t.copy(), float("nan"), 0, every)
    fits = []
    for k in range(1, max_per_frame + 1):
        frame, phases, ph = _fold(t, k, tol_s)
        if len(phases) < k:
            continue
        # frame boundary in the widest quiet stretch, so jitter never crosses it
        gaps = np.diff(np.concatenate([phases, [phases[0] + frame]]))
        j = int(np.argmax(gaps))
        cut = (phases[j] + gaps[j] / 2) % frame
        rel, prel = np.mod(ph - cut, frame), np.sort(np.mod(phases - cut, frame))
        d = np.abs(np.subtract.outer(rel, prel))
        on = d.min(axis=1) < tol_s
        f = np.floor((t - t[0] - cut) / frame).astype(int)
        slot = f * k + d.argmin(axis=1)
        frames = f[on].max() - f[on].min() + 1
        share = np.bincount(d.argmin(axis=1)[on], minlength=k) / frames
        if on.mean() >= coverage:
            fits.append((k, frame, cut, prel, slot, on, share.min()))
    best = max((f[-1] for f in fits), default=0.0)
    for k, frame, cut, prel, slot, on, share in fits:
        if share < max(0.33, 0.9 * best):
            continue
        idx = np.nonzero(on)[0]                            # one hop per slot, the first
        idx = idx[np.concatenate([[True], np.diff(np.maximum.accumulate(slot[idx])) > 0])]
        on = np.zeros(n, dtype=bool)
        on[idx] = True
        first, last = slot[idx[0]], slot[idx[-1]]
        s = np.arange(first, last + 1)
        t_slot = t[0] + cut + (s // k) * frame + prel[s % k]
        t_slot[slot[idx] - first] = t[idx]
        return HopClock(slot[idx] - first, t_slot, frame, k, on)
    return HopClock(np.arange(n), t.copy(), float("nan"), 0, every)


def settle(track: HopTrack, *, tol_hz: float = 3e5) -> tuple[HopTrack, HopClock]:
    """Drop the look-alike bursts that are not this emitter, then number its hops.

    Two tests, both blind to the hop *order*: a burst must keep the radio's clock, and
    its frequency must recur (one visit where the others are visited ten or more times is
    a stray). ``info`` counts what each removed.
    """
    def take(tr, m):
        return HopTrack(tr.t[m], tr.dur[m], tr.fc[m], tr.bw[m], tr.snr_db[m], dict(tr.info))

    f = np.sort(track.fc)
    edge = np.concatenate([[True], np.diff(f) > tol_hz])
    n = np.bincount(np.cumsum(edge) - 1)
    visits = n[np.cumsum(edge) - 1][np.argsort(np.argsort(track.fc, kind="stable"))]
    stray = visits < 0.1 * np.median(n[n > 1]) if (n > 1).any() else np.zeros(len(f), bool)
    out = take(track, ~stray)
    clock = hop_clock(out.t)
    off = int((~clock.on).sum())
    out = take(out, clock.on)
    out.info.update(n_stray_frequency=int(stray.sum()), n_off_clock=off)
    return out, clock


# -------------------------------------------------------------------- detector
def snr_for_pd(p_d: float, n_dof: int, p_fa: float) -> float:
    """In-channel SNR (dB) at which the energy detector reaches ``p_d``."""
    thr = stats.chi2.isf(p_fa, 2 * n_dof)
    grid = np.arange(-40.0, 30.0, 0.05)
    pd = stats.ncx2.sf(thr, 2 * n_dof, 2 * n_dof * 10 ** (grid / 10))
    return float(grid[np.argmax(pd >= p_d)])


def cell_dof(fs: float, bw: float, integrate_s: float, nfft: int) -> tuple[int, int]:
    """STFT blocks and bins summed into one channel-slot energy."""
    return max(1, int(integrate_s * fs / nfft)), max(1, int(round(bw * nfft / fs)))


def channel_energy(iq, t: np.ndarray, freqs: np.ndarray, bw: float, *,
                   integrate_s: float, snr_db: float | None = None,
                   ref_snr_db: float | None = None, floor: float | None = None,
                   nfft: int = 1024, rng: np.random.Generator | None = None,
                   offset_s: float = 0.0) -> tuple[np.ndarray, int]:
    """Energy in every channel during every slot, from the raw samples.

    ``snr_db`` asks for a target in-channel SNR: complex white noise is added to the STFT
    so that a hop the reference measured at ``ref_snr_db`` over a noise power of ``floor``
    per bin lands there. The samples are Hann-windowed first, which keeps a strong hop out
    of its neighbours' channels; the added noise is not, so it stays white.
    Returns the ``(slots, channels)`` energies and the number of complex noise samples
    summed into each (the energy detector's degrees of freedom are twice that).
    """
    df = iq.fs / nfft
    blocks, k = cell_dof(iq.fs, bw, integrate_s, nfft)
    f_bin = np.round(np.asarray(freqs) / df).astype(int)
    cols = (f_bin[:, None] + np.arange(k) - k // 2) % nfft
    sigma2 = 0.0
    if snr_db is not None:
        signal = floor * 10 ** (ref_snr_db / 10)
        sigma2 = max(0.0, signal / 10 ** (snr_db / 10) - floor)
    rng = rng or np.random.default_rng(0)
    win = np.hanning(nfft).astype(np.float32)
    win /= np.sqrt(np.sum(win ** 2))
    E = np.full((len(t), len(freqs)), np.nan)
    for i, ti in enumerate(t):
        x = iq.read(int((ti + offset_s) * iq.fs), blocks * nfft)
        if x.size < blocks * nfft:
            continue
        X = sfft.fft(x.reshape(blocks, nfft) * win, axis=1)
        if sigma2 > 0:
            X = X + np.sqrt(sigma2 / 2) * (rng.standard_normal(X.shape)
                                           + 1j * rng.standard_normal(X.shape))
        P = (X.real ** 2 + X.imag ** 2).sum(axis=0)
        E[i] = P[cols].sum(axis=1)
    return E, blocks * k


def cfar_noise(E: np.ndarray, n_dof: int) -> np.ndarray:
    """Noise power per summed sample in each channel: the median over slots, rescaled.

    A hopper sits in any one channel for a small share of the slots, so the median is a
    noise-only cell; a channel a video link occupies throughout raises its own threshold.
    """
    return np.nanmedian(E, axis=0) / (stats.chi2.ppf(0.5, 2 * n_dof) / 2)


def detect(E: np.ndarray, n_dof: int, *, p_fa: float, noise=None,
           freqs: np.ndarray | None = None, bw: float | None = None,
           dyn_db: float = 22.0) -> np.ndarray:
    """Threshold channel energies at a design false-alarm rate; returns a boolean mask.

    ``noise`` is the noise power per summed sample (default: :func:`cfar_noise`). When
    the channels overlap (raster finer than the signal), a hop also lights its
    neighbours, so only the strongest channel within one bandwidth is kept. Channels more
    than ``dyn_db`` below the strongest of their slot are ignored, as in
    :func:`find_bursts`: a 45 dB signal leaks past any threshold set just over the noise.
    """
    noise = cfar_noise(E, n_dof) if noise is None else noise
    thr = stats.chi2.isf(p_fa, 2 * n_dof) / 2 * noise
    hit = (E > thr) & (E > E.max(axis=1, keepdims=True) * 10 ** (-dyn_db / 10))
    if freqs is not None and bw is not None:
        near = np.abs(np.subtract.outer(freqs, freqs)) < 0.9 * bw
        best = np.stack([np.where(near[c], E, -np.inf).max(axis=1)
                         for c in range(E.shape[1])], axis=1)
        hit &= E >= best
    return hit


def calibrate_sensor(mask: np.ndarray) -> tuple[float, float]:
    """``(P_d, P_fa)`` from detection counts alone -- no reference, no channel truth.

    One emitter plus independent false alarms gives two equations in two unknowns: the
    mean detections per slot, ``P_d + (M-1) P_fa``, and the share of slots with any,
    ``1 - (1-P_d)(1-P_fa)^(M-1)``.
    """
    M = mask.shape[1]
    mean, some = float(mask.sum(axis=1).mean()), float(mask.any(axis=1).mean())
    # only rates for which the first equation leaves P_d a probability
    lo, hi = max(1e-3, (mean - 1) / (M - 1)), max(2e-3, mean / (M - 1))
    q = np.linspace(lo, max(lo, hi), 4000)
    p = np.clip(mean - (M - 1) * q, 0.0, 1.0)
    i = int(np.argmin(np.abs(1 - (1 - p) * (1 - q) ** (M - 1) - some)))
    return float(np.clip(p[i], 0.1, 0.99)), float(q[i])


def observations(mask: np.ndarray, start_slot: int = 0) -> list[Observation]:
    """Detection masks (slots x channels) as the bank's observation stream."""
    M = mask.shape[1]
    return [Observation(slot=start_slot + i, n_channels=M, detections=tuple(
        Detection(slot=start_slot + i, channel=int(c)) for c in np.nonzero(row)[0]))
        for i, row in enumerate(mask)]


# --------------------------------------------------------------- synthetic IQ
def synth_iq(channels: np.ndarray, *, fs: float = 20e6, f0: float = -8e6, step: float = 1e6,
             bw: float = 7e5, dwell_s: float = 5e-4, gaps_s=(1.5e-3,), snr_db: float = 25.0,
             video: tuple[float, float] | None = None, split: bool = False,
             seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A known frequency hopper in noise, to validate the front end end to end.

    ``gaps_s`` are the hop-to-hop intervals, cycled; ``video=(centre, bandwidth)`` adds a
    bursty wideband link; ``split`` notches the middle of every hop. ``snr_db`` is the
    in-band SNR. Returns the samples and the true hop start times.
    """
    rng = np.random.default_rng(seed)
    gaps = np.resize(np.asarray(gaps_s, dtype=float), len(channels))
    t = 1e-3 + np.concatenate([[0.0], np.cumsum(gaps)[:-1]])
    n = int((t[-1] + gaps[-1] + 1e-3) * fs)
    x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)

    def band(m, width, notch=0.0):
        """White noise filtered to ``width`` Hz with unit power per occupied Hz-cell."""
        X = rng.standard_normal(m) + 1j * rng.standard_normal(m)
        f = np.fft.fftfreq(m, 1 / fs)
        X = np.where((np.abs(f) <= width / 2) & (np.abs(f) >= notch / 2), X, 0) / np.sqrt(2)
        return np.fft.ifft(X) * np.sqrt(m)

    amp = 10 ** (snr_db / 20)
    m = int(dwell_s * fs)
    tt = np.arange(m) / fs
    for ti, c in zip(t, channels):
        i = int(ti * fs)
        x[i:i + m] += (amp * band(m, bw, 0.45 * bw if split else 0.0)
                       * np.exp(2j * np.pi * (f0 + step * c) * tt)).astype(np.complex64)
    if video:
        fv, bv = video
        i = 0
        while i < n:
            m = min(n - i, int(rng.uniform(2e-3, 5e-3) * fs))
            tv = np.arange(m) / fs
            x[i:i + m] += (amp * band(m, bv) * np.exp(2j * np.pi * fv * tv)).astype(np.complex64)
            i += m + int(rng.uniform(5e-4, 1.5e-3) * fs)
    return x, t

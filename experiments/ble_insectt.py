"""Real BLE hop sequences from the InSecTT single-channel sniff dataset.

The InSecTT BLE Channel Sniff Dataset (Karoliny et al., SAL / JKU, CC-BY 4.0)
records three BLE connections per measurement set with a sniffer parked on one
data channel (channel 22). Each connection's CSV lists the timestamps of the
packets the sniffer caught on that channel. It does **not** list the channel
of every hop, which is what the fhew predictor consumes.

This module rebuilds the full hop sequence of each connection from those
single-channel sightings, using the two channel-selection algorithms of the
Bluetooth Core Specification (Vol 6, Part B, 4.5.8):

* **CSA#1**: ``unmapped_{k+1} = (unmapped_k + hop) mod 37``, then unused
  channels are remapped to ``used[unmapped mod N]``. Periodic with period 37.
* **CSA#2**: a keyed 16-bit permutation of the connection event counter (three
  rounds of byte bit-reversal + multiply-add), keyed by the channel identifier
  ``AA[31:16] xor AA[15:0]``, then mapped as above with
  ``used[floor(N * prn_e / 2**16)]``.

Reconstruction steps for one connection:

1. group packets into connection events (packets of one event are < 3 ms apart);
2. find the connection interval (the BLE grid of 1.25 ms multiples) that puts
   every event on an integer event index, and refine it by least squares (this
   absorbs the clock offset between the master and the sniffer);
3. search the algorithm's unknown state (CSA#2: the 16-bit event-counter offset;
   CSA#1: the hop increment and the phase) for the values that put *every*
   observed event on channel 22.

The fit is checked, not assumed: ``match`` is the fraction of observed events the
reconstruction puts on channel 22 (1.0 means every sighting is explained), and
``p_d`` is the fraction of the reconstruction's channel-22 events the sniffer
actually caught (its measured detection probability).

One identifiability limit is reported rather than hidden: under CSA#1, when no
unused channel remaps onto channel 22 (a full map, or the ``0x1FFFFFFC00`` map),
channel 22 recurs exactly every 37 events whatever the hop increment, so all 12
increments (5..16) fit the capture equally well. Those connections are returned
with every consistent increment.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

N_DATA_CHANNELS = 37
SNIFFED_CHANNEL = 22
CSA1_HOPS = tuple(range(5, 17))          # hopIncrement is drawn from 5..16

# Per-set connection configuration, from the dataset README (Nr -> CSA,
# connection interval in ms, channel map). The README does not say which access
# address is which Nr; :func:`assign_connections` matches them on CSA + interval.
README_CONFIG = {
    1: {1: (1, 18.75, 0x1FFFFFFC00), 2: (2, 12.50, 0x1E00E00700), 3: (2, 7.50, 0x1FFFFFFC00)},
    2: {1: (1, 7.50, 0x1E00E00700), 2: (2, 7.50, 0x1E00E00700), 3: (2, 7.50, 0x1E00E00700)},
    3: {1: (1, 7.50, 0x1FFFFFFFFF), 2: (2, 7.50, 0x1FFFFFFFFF), 3: (2, 18.75, 0x1E00E00700)},
}
CHANNEL_MAPS = (0x1FFFFFFFFF, 0x1FFFFFFC00, 0x1E00E00700)


# --------------------------------------------------------- channel selection
def used_channels(chmap: int) -> np.ndarray:
    """Sorted data-channel indices whose bit is set in the 37-bit channel map."""
    return np.array([c for c in range(N_DATA_CHANNELS) if (chmap >> c) & 1], dtype=np.int64)


def _remap(unmapped: np.ndarray, used: np.ndarray, remap_index: np.ndarray) -> np.ndarray:
    mask = np.zeros(N_DATA_CHANNELS, dtype=bool)
    mask[used] = True
    return np.where(mask[unmapped], unmapped, used[remap_index])


def csa1_channels(hop: int, phase: int, chmap: int, n: int) -> np.ndarray:
    """CSA#1 data channels for event indices ``0..n-1`` (``phase`` = unmapped at 0)."""
    used = used_channels(chmap)
    unmapped = (phase + hop * np.arange(n, dtype=np.int64)) % N_DATA_CHANNELS
    return _remap(unmapped, used, unmapped % len(used))


_REV8 = np.array([int(f"{b:08b}"[::-1], 2) for b in range(256)], dtype=np.int64)


def channel_identifier(access_address: int) -> int:
    return ((access_address >> 16) ^ access_address) & 0xFFFF


def csa2_channels(access_address: int, chmap: int, counters: np.ndarray) -> np.ndarray:
    """CSA#2 data channels for the given 16-bit connection event counters."""
    chid = channel_identifier(access_address)
    x = (np.asarray(counters, dtype=np.int64) & 0xFFFF) ^ chid
    for _ in range(3):
        x = _REV8[x & 0xFF] | (_REV8[x >> 8] << 8)       # PERM
        x = (17 * x + chid) & 0xFFFF                       # MAM
    prn_e = x ^ chid
    used = used_channels(chmap)
    return _remap(prn_e % N_DATA_CHANNELS, used, (len(used) * prn_e) >> 16)


# ------------------------------------------------------------------- loading
@dataclass
class Trace:
    """One BLE connection as the single-channel sniffer saw it."""

    sniffer: str                 # 'hackrf' or 'ubertooth'
    set_id: int
    access_address: str
    packet_times: np.ndarray     # seconds
    event_times: np.ndarray      # first packet of each connection event

    @property
    def name(self) -> str:
        return f"{self.sniffer}/set_{self.set_id}/{self.access_address}"


def group_events(times: np.ndarray, gap: float = 0.003) -> np.ndarray:
    """Packets less than ``gap`` seconds apart belong to one connection event."""
    t = np.asarray(times, dtype=np.float64)
    keep = np.ones(t.size, dtype=bool)
    keep[1:] = np.diff(t) > gap
    return t[keep]


def _dataset_files(root: str | Path) -> dict[str, str]:
    """``dataset_*/set_*/<file>`` -> text, from the release zip or an unpacked copy.

    Only the small ``.csv`` / ``.json`` files are read; the zip is never unpacked.
    """
    root = Path(root)
    want = (".csv", ".json")
    out: dict[str, str] = {}
    if root.suffix.lower() == ".zip":
        with zipfile.ZipFile(root) as z:
            for name in z.namelist():
                parts = name.split("/")
                for i, p in enumerate(parts):
                    if p.startswith("dataset_") and name.endswith(want):
                        out["/".join(parts[i:])] = z.read(name).decode("utf-8")
                        break
    else:
        for path in root.rglob("dataset_*/set_*/*"):
            if path.suffix in want:
                out[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
    if not out:
        raise FileNotFoundError(f"no dataset_*/set_* files found in {root}")
    return out


def load_traces(root: str | Path) -> list[Trace]:
    """Every connection under ``dataset_{hackrf,ubertooth}/set_*`` (zip or folder)."""
    files = _dataset_files(root)
    out: list[Trace] = []
    for sniffer in ("hackrf", "ubertooth"):
        metas = sorted(k for k in files
                       if k.startswith(f"dataset_{sniffer}/") and k.endswith("/metadata.json"))
        for meta_key in metas:
            set_dir = meta_key.rsplit("/", 1)[0]
            meta = json.loads(files[meta_key])
            if int(meta.get("sniffed_ch", SNIFFED_CHANNEL)) != SNIFFED_CHANNEL:
                raise ValueError(f"{set_dir}: sniffed channel is not {SNIFFED_CHANNEL}")
            for aa in meta["AA"]:
                rows = csv.DictReader(io.StringIO(files[f"{set_dir}/{aa}.csv"]))
                times = np.sort(np.array([float(r["t_a"]) for r in rows]))
                out.append(Trace(sniffer, int(set_dir.split("_")[-1]), aa,
                                 times, group_events(times)))
    return out


# ------------------------------------------------------------ reconstruction
def event_indices(event_times: np.ndarray, interval: float) -> np.ndarray:
    """Integer event index of each sighting, accumulating rounded gaps."""
    steps = np.rint(np.diff(event_times) / interval).astype(np.int64)
    return np.concatenate([[0], np.cumsum(steps)])


@dataclass
class IntervalFit:
    interval_ms: float           # nominal connection interval (README grid)
    clock_ratio: float           # sniffer seconds per true second (HackRF ~0.9957)
    n: np.ndarray                # integer event index of each sighting
    frac_p99: float              # 99th pct |gap/interval - round(gap/interval)|
    frac_max: float
    doubtful_gaps: int           # gaps more than 0.25 interval off the grid


def fit_interval(event_times: np.ndarray, candidates_ms, *,
                 p99_tol: float = 0.15, max_clock_error: float = 0.01) -> IntervalFit:
    """Pick the largest candidate interval that puts the sightings on an integer
    event grid, after estimating the sniffer's clock ratio.

    Timing alone cannot separate an interval from its multiples when channel 22
    recurs every 37 events (CSA#1), so the candidates are the README intervals.
    The HackRF timestamps run ~0.45 % slow and jitter by ~0.3 ms, so each gap is
    rounded on the ratio-corrected interval and judged by its fractional part.
    The clock correction is capped at 1 %: a larger one would let a wrong
    interval absorb the 37-event period (37 x 7.5 ms ~ 14.8 x 18.75 ms).
    """
    g = np.diff(np.asarray(event_times, dtype=np.float64))
    best = None
    for ms in sorted(candidates_ms):
        nominal = ms * 1e-3
        k0 = np.rint(g / nominal)
        if np.any(k0 < 1):
            continue
        ratio = float(np.median(g / (k0 * nominal)))
        if abs(ratio - 1.0) > max_clock_error:
            continue
        step = nominal * ratio
        k = np.rint(g / step)
        if np.any(k < 1):
            continue
        frac = np.abs(g / step - k)
        p99 = float(np.quantile(frac, 0.99))
        if p99 < p99_tol:
            n = np.concatenate([[0], np.cumsum(k.astype(np.int64))])
            best = IntervalFit(ms, ratio, n, p99, float(frac.max()), int((frac > 0.25).sum()))
    if best is None:
        raise ValueError("no README connection interval fits the sightings")
    return best


@dataclass
class Fit:
    csa: int
    chmap: int
    match: float                 # fraction of sightings the reconstruction puts on ch 22
    params: list[dict]           # every parameter set that reaches `match`
    expected_hits: int = 0       # ch-22 events the reconstruction predicts
    p_d: float = float("nan")    # caught / expected ch-22 events (measured detection prob.)
    strays: int = 0              # sightings the reconstruction puts on another channel


def fit_csa2(access_address: int, chmap: int, n: np.ndarray) -> Fit:
    table = csa2_channels(access_address, chmap, np.arange(65536))
    on22 = (table == SNIFFED_CHANNEL)
    best, offsets = -1, []
    for start in range(0, 65536, 4096):
        e0 = np.arange(start, start + 4096)[:, None]
        score = on22[(e0 + n[None, :]) & 0xFFFF].sum(axis=1)
        top = int(score.max())
        if top > best:
            best, offsets = top, list(e0[score == top, 0])
        elif top == best:
            offsets += list(e0[score == top, 0])
    span = np.arange(int(n[-1]) + 1)
    expected = max(int(on22[(e + span) & 0xFFFF].sum()) for e in offsets)
    return Fit(2, chmap, best / n.size, [{"counter_offset": int(e)} for e in offsets],
               expected_hits=expected, p_d=best / expected, strays=int(n.size - best))


def fit_csa1(chmap: int, n: np.ndarray) -> Fit:
    best, params = -1, []
    for hop in CSA1_HOPS:
        for phase in range(N_DATA_CHANNELS):
            seq = csa1_channels(hop, phase, chmap, int(n[-1]) + 1)
            score = int((seq[n] == SNIFFED_CHANNEL).sum())
            if score > best:
                best, params = score, [{"hop": hop, "phase": phase}]
            elif score == best:
                params.append({"hop": hop, "phase": phase})
    expected = int((csa1_channels(params[0]["hop"], params[0]["phase"], chmap,
                                  int(n[-1]) + 1) == SNIFFED_CHANNEL).sum())
    return Fit(1, chmap, best / n.size, params, expected_hits=expected,
               p_d=best / expected, strays=int(n.size - best))


@dataclass
class Connection:
    """A reconstructed BLE connection: every hop's channel, plus fit diagnostics."""

    trace: Trace
    readme_nr: int
    csa: int
    interval_ms: float
    chmap: int
    n_events: int                       # events spanned by the capture
    sightings: int                      # events the sniffer caught on ch 22
    fit: Fit
    timing: IntervalFit
    all_fits: dict = field(default_factory=dict)   # (csa, chmap) -> match, for the report

    @property
    def used(self) -> np.ndarray:
        return used_channels(self.chmap)

    def sequences(self) -> list[tuple[dict, np.ndarray]]:
        """Every hop sequence consistent with the capture (one, except for an
        unidentifiable CSA#1 hop increment, where it is one per increment)."""
        out = []
        if self.csa == 2:
            p = self.fit.params[0]
            seq = csa2_channels(int(self.trace.access_address, 16), self.chmap,
                                p["counter_offset"] + np.arange(self.n_events))
            out.append((p, seq))
        else:
            seen = set()
            for p in self.fit.params:            # one phase per hop is enough
                if p["hop"] in seen:
                    continue
                seen.add(p["hop"])
                out.append((p, csa1_channels(p["hop"], p["phase"], self.chmap, self.n_events)))
        return out


def reconstruct(trace: Trace, *, min_match: float = 0.95) -> Connection:
    config = README_CONFIG[trace.set_id]
    timing = fit_interval(trace.event_times, {cfg[1] for cfg in config.values()})
    n = timing.n
    aa = int(trace.access_address, 16)
    fits = {}
    for chmap in CHANNEL_MAPS:
        fits[(2, chmap)] = fit_csa2(aa, chmap, n)
        fits[(1, chmap)] = fit_csa1(chmap, n)
    # The README gives each connection's CSA, interval and map; the interval
    # narrows the candidates, the data pick the CSA, and the chosen configuration
    # must explain nearly every sighting. Leftover sightings are phantom
    # detections (measured false alarms), not refitted away with another map.
    cands = [(nr, cfg) for nr, cfg in config.items() if cfg[1] == timing.interval_ms]
    nr, (csa, _, chmap) = max(cands, key=lambda c: fits[(c[1][0], c[1][2])].match)
    if fits[(csa, chmap)].match < min_match:
        raise ValueError(f"{trace.name}: the README configuration explains only "
                         f"{fits[(csa, chmap)].match:.1%} of the sightings")
    return Connection(trace, nr, csa, timing.interval_ms, chmap, int(n[-1]) + 1, int(n.size),
                      fits[(csa, chmap)], timing,
                      {f"CSA{k[0]} {hex(k[1])}": {"match": round(v.match, 4), "p_d": round(v.p_d, 3)}
                       for k, v in fits.items()})

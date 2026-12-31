"""Real hop sequences: DJI Mavic 3 Pro (RFUAV) and DJI Phantom 3 (DroneRFa) control links.

**Mavic 3 Pro.**

``data/rfuav_mavic3pro_hops.csv`` holds one row per hop slot of the two RFUAV captures of a
DJI Mavic 3 Pro (written by ``scripts/extract_rfuav_hops.py``; provenance in the matching
``.source.json``). This module turns it into the :class:`~fhew.sensor.Observation` stream
every predictor in the package consumes.

Two things differ from the simulator and matter when reading results:

* **There is no ground-truth hop log.** The "true" channel of a slot is the strongest
  channel in it, which is safe at the captures' native SNR (typically 35-50 dB) but is still a
  measurement.
* **Some hops are outside the recording.** The link hops over more than the 100 MHz that was
  recorded, so about one slot in six is empty at any SNR. Such a slot has no in-band truth:
  it is fed to the predictor as an empty observation and never scored.

Lower SNRs come from :func:`detect`: adding white noise to a burst of known energy makes the
energy detector's statistic exactly non-central chi-square, so detections can be drawn from
the measured energies without going back to the IQ.

**Phantom 3** (:data:`PHANTOM3`, :func:`load_stretches`). ``data/dronerfa_phantom3_hops.csv``,
written by ``scripts/extract_dronerfa_hops.py``. DroneRFa is continuous for only 0.1 s at a
time, about 14 hops, with unknown gaps in between, so the unit here is the *stretch*. The
whole 2.4 GHz band was recorded: a slot without a label is a missed hop, not one out of band.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from fhew.sensor import Detection, Observation

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TABLE = DATA_DIR / "rfuav_mavic3pro_hops.csv"
SOURCE = DATA_DIR / "rfuav_mavic3pro_hops.source.json"

N_CHANNELS = 32
CHANNEL0_MHZ = -48.5           # centre of channel 0 relative to the 5.8 GHz tuning
RASTER_MHZ = 3.0
HOP_BW_MHZ = 2.4
HOP_MS = 0.53
#: a channel counts as occupied this far above its noise floor
HOP_THRESHOLD_DB = 10.0
#: weaker responses this far below the strongest are its IQ image / spectral leakage
IMAGE_REJECTION_DB = 20.0
#: time-bandwidth product of the energy measurement (2 MHz x 0.41 ms)
TIME_BANDWIDTH = 820


@dataclass(frozen=True)
class Link:
    """How a control link looks to the receiver: channel raster, slot timing, detector."""

    name: str
    table: Path
    n_channels: int
    channel0_mhz: float         # centre of channel 0 relative to the tuning
    raster_mhz: float
    slot_ms: float
    hop_ms: float
    threshold_db: float


#: read off one recording (T0001_D00_S0000) that the evaluation leaves out. The hops step by
#: +15 channels modulo 37 there, hence 37 channels, of which the link uses 1..36.
PHANTOM3 = Link("DJI Phantom 3", DATA_DIR / "dronerfa_phantom3_hops.csv", n_channels=37,
                channel0_mhz=-36.6, raster_mhz=2.048, slot_ms=7.0, hop_ms=1.8,
                threshold_db=3.0)
#: three more recordings, first used to judge the channel-count search (Experiment 46)
PHANTOM3_HOLDOUT = replace(PHANTOM3, table=DATA_DIR / "dronerfa_phantom3_holdout_hops.csv")
#: a hop stands this far above the channels two steps either side of it; Wi-Fi does not
CONTRAST_DB = 3.0


def narrowband(energy_db: np.ndarray, link: Link) -> np.ndarray:
    """(slots, channels) mask of channels holding a narrowband burst."""
    e = np.pad(energy_db, ((0, 0), (2, 2)), constant_values=-np.inf)
    side = np.maximum(e[:, :-4], e[:, 4:])
    local = np.maximum(e[:, 1:-3], e[:, 3:-1])
    return ((energy_db > link.threshold_db) & (energy_db > side + CONTRAST_DB)
            & (energy_db >= local))


@dataclass
class Stretch:
    """One continuous 0.1 s of a DroneRFa recording."""

    recording: str
    index: int
    truth: np.ndarray           # strongest narrowband channel per slot, -1 if none was found
    energy_db: np.ndarray       # (slots, channels)

    def __len__(self) -> int:
        return len(self.truth)

    def detections(self) -> np.ndarray:
        return narrowband(self.energy_db, PHANTOM3)


def load_stretches(link: Link = PHANTOM3) -> dict[str, list[Stretch]]:
    """Recording name -> its stretches in order."""
    groups: dict[tuple, list] = {}
    with open(link.table, newline="") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault((r["capture"], int(r["stretch"])), []).append(r)
    out: dict[str, list[Stretch]] = {}
    for (name, k), rs in groups.items():
        out.setdefault(name, []).append(Stretch(
            name, k, np.array([int(r["channel"]) if r["channel"] != "" else -1 for r in rs]),
            np.array([[float(r[f"e{c:02d}"]) for c in range(link.n_channels)] for r in rs])))
    return out


@dataclass
class Capture:
    """The continuous part of one recording, one entry per hop slot."""

    name: str
    t_ms: np.ndarray            # nominal slot start
    truth: np.ndarray           # strongest in-band channel, -1 if no hop was in band
    energy_db: np.ndarray       # (slots, N_CHANNELS), dB over the noise floor
    start_ms: np.ndarray        # measured burst start / duration / centre (nan if none)
    dur_ms: np.ndarray
    fc_mhz: np.ndarray

    def __len__(self) -> int:
        return len(self.truth)


def load_captures(path: str | Path | None = None) -> dict[str, Capture]:
    with open(path or TABLE, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for name in dict.fromkeys(r["capture"] for r in rows):
        rs = [r for r in rows if r["capture"] == name]

        def col(key):
            return np.array([float(r[key]) if r[key] != "" else np.nan for r in rs])

        out[name] = Capture(
            name=name, t_ms=col("t_ms"),
            truth=np.array([int(r["channel"]) if r["channel"] != "" else -1 for r in rs]),
            energy_db=np.array([[float(r[f"e{c:02d}"]) for c in range(N_CHANNELS)]
                                for r in rs]),
            start_ms=col("start_ms"), dur_ms=col("dur_ms"), fc_mhz=col("fc_mhz"))
    return out


def source_info() -> dict:
    return json.loads(SOURCE.read_text())


def native_detections(cap: Capture) -> np.ndarray:
    """(slots, channels) detection mask at the recording's own SNR."""
    e = cap.energy_db
    return (e > HOP_THRESHOLD_DB) & (e > e.max(1, keepdims=True) - IMAGE_REJECTION_DB)


def detect(cap: Capture, snr_db: float, p_fa: float, rng: np.random.Generator) -> np.ndarray:
    """Detection mask after adding white noise so that the *median* hop has ``snr_db``.

    The burst-to-burst power differences of the recording are kept. Each channel is an
    energy detector over ``TIME_BANDWIDTH`` complex samples with its threshold set for
    ``p_fa`` per channel per slot.
    """
    from scipy import stats

    lin = np.maximum(10 ** (cap.energy_db / 10) - 1.0, 0.0)     # signal over native noise
    hop = lin.max(1)[cap.truth >= 0]
    snr = lin * 10 ** (snr_db / 10) / np.median(hop)
    n2 = 2 * TIME_BANDWIDTH
    stat = rng.noncentral_chisquare(n2, n2 * snr)
    return stat > stats.chi2.isf(p_fa, n2)


def to_observations(mask: np.ndarray, *, empty_as: int | None = None) -> list[Observation]:
    """Detection masks as an observation stream.

    ``empty_as`` reports an empty slot as a detection on that (otherwise unused) channel:
    "the hop was not in my band" as a symbol of its own. Only sensible when misses are rare.
    """
    M = mask.shape[1]
    out = []
    for t, row in enumerate(mask):
        ch = np.nonzero(row)[0]
        if len(ch) == 0 and empty_as is not None:
            ch = [empty_as]
        out.append(Observation(slot=t, n_channels=M,
                               detections=tuple(Detection(slot=t, channel=int(c)) for c in ch)))
    return out


def overlap_score(cap: Capture, slots: np.ndarray, channels) -> dict:
    """Time-frequency overlap of predicted hops with the measured ones.

    ``channels[i]`` is the channel predicted for ``slots[i]`` (-1 = no hop expected). A
    predicted hop is a nominal rectangle on the slot grid, a real one the measured rectangle;
    ``iou`` is intersection over union of the two sets of rectangles across all the slots,
    ``dice`` the corresponding F-measure.
    """
    inter = a_pred = a_true = 0.0
    for s, c in zip(slots, channels):
        real = cap.truth[s] >= 0
        if real:
            a_true += cap.dur_ms[s] * HOP_BW_MHZ
        if c < 0:
            continue
        a_pred += HOP_MS * HOP_BW_MHZ
        if real:
            dt = (min(cap.t_ms[s] + HOP_MS, cap.start_ms[s] + cap.dur_ms[s])
                  - max(cap.t_ms[s], cap.start_ms[s]))
            df = HOP_BW_MHZ - abs(CHANNEL0_MHZ + RASTER_MHZ * c - cap.fc_mhz[s])
            inter += max(dt, 0.0) * max(df, 0.0)
    union = a_pred + a_true - inter
    return {"iou": inter / union if union else float("nan"),
            "dice": 2 * inter / (a_pred + a_true) if a_pred + a_true else float("nan")}

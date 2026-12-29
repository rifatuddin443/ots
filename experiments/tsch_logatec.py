"""Loader for the LOG-a-TEC 6TiSCH traces (real IEEE 802.15.4 TSCH channel hopping).

Dataset: "6TiSCH traces in real-world network deployment", Morano, Javornik,
Gradasevic, Svigelj and Hrovat, Zenodo record 7468518 (v.1, CC-BY 4.0). Fifteen
Contiki-NG devices of the LOG-a-TEC outdoor testbed (Jozef Stefan Institute,
Ljubljana) ran one 6TiSCH network for five days in November 2022; every device
logged every timeslot it took part in, one ``TSCH-LOG`` line per slot::

    [10:21:20.143644]: [INFO: TSCH-LOG  ] {asn 00.003b453d link  0   7   0  0  0 ch 15} uc-1-0 tx ...

The braces hold the absolute slot number (ASN), the link (slotframe handle,
slotframe size, burst count, timeslot, channel offset) and the radio channel
the slot used. TSCH hops by the standard rule
``channel = hopping_sequence[(ASN + channel_offset) mod len(hopping_sequence)]``,
so the logs give the real hop sequence directly; nothing has to be rebuilt.

What the logs show (checked by :func:`hopping_law`, not assumed): the network ran
the 6TiSCH minimal schedule, one shared cell (timeslot 0, channel offset 0) in a
7-slot slotframe, hopping over channels 11, 15, 20 and 26 with
``channel = (11, 15, 20, 26)[ASN mod 4]``. Seen one slotframe at a time, that is a
fixed 4-step cycle. The observation stream is sparse: a slotframe shows a
detection only when some device actually transmitted in it.

The zip is read in place; nothing is extracted.
"""

from __future__ import annotations

import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HOP_CHANNELS = (11, 15, 20, 26)      # README: "TSCH was using 4 channels (11, 15, 20, 26)"
SLOTFRAME = 7                        # minimal-schedule slotframe, read from the link field
ROOT_NODE = 89                       # README: the root was 192.168.12.89

COLUMNS = ("dev", "order", "t", "asn", "sf_handle", "sf_size", "burst", "timeslot", "choff",
           "ch", "kind", "bc", "ftype", "st", "ntx")
KIND_TX, KIND_RX, KIND_OTHER = 0, 1, 2

_LINE = re.compile(
    r"^\[(\d\d):(\d\d):(\d\d(?:\.\d+)?)\]: \[INFO: TSCH-LOG\s*\] "
    r"\{asn ([0-9a-f]{2})\.([0-9a-f]{8}) link\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+) ch\s+(\d+)\} ?(.*)$")
_KIND = re.compile(r"^(uc|bc)-(\d+)-(\d+) (tx|rx)\b")
_STATUS = re.compile(r"\bst (\d+)\s+(\d+)")


def parse_log(text: str, dev: int = -1, order: int = -1) -> list[tuple]:
    """Every ``TSCH-LOG`` slot line of one log file, as rows in :data:`COLUMNS` order.

    ``t`` is wall-clock seconds (Unix time) from the file's date header and each
    line's time of day, rolled over at midnight; NaN when the file has no header.
    ``kind`` is 0 for a TX slot, 1 for RX, 2 for anything else (a missed or
    unparsable reception); ``st``/``ntx`` are a TX slot's status and attempt count.
    """
    lines = text.splitlines()
    base = np.nan
    for line in lines[:3]:
        try:
            day = datetime.strptime(line.strip()[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        base = day.replace(hour=0, minute=0, second=0).timestamp()
        break
    rows, prev, shift = [], None, 0.0
    for line in lines:
        m = _LINE.match(line)
        if not m:
            continue
        tod = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
        if prev is not None and tod < prev - 43200:
            shift += 86400.0
        prev = tod
        asn = (int(m[4], 16) << 32) | int(m[5], 16)
        rest = m[12]
        k = _KIND.match(rest)
        if k:
            kind, bc, ftype = (KIND_TX if k[4] == "tx" else KIND_RX), int(k[1] == "bc"), int(k[2])
        else:
            kind, bc, ftype = KIND_OTHER, -1, -1
        s = _STATUS.search(rest) if kind == KIND_TX else None
        st, ntx = (int(s[1]), int(s[2])) if s else (-1, -1)
        rows.append((dev, order, base + shift + tod, asn, int(m[6]), int(m[7]), int(m[8]),
                     int(m[9]), int(m[10]), int(m[11]), kind, bc, ftype, st, ntx))
    return rows


def _members(path: Path) -> list[str]:
    if path.is_dir():
        return sorted(str(p) for p in path.rglob("*_node_*.txt"))
    with zipfile.ZipFile(path) as z:
        return [i.filename for i in z.infolist()
                if i.filename.endswith(".txt") and "/node_" in i.filename]


def _parse_member(args) -> list[tuple]:
    path, name = args
    parts = name.replace("\\", "/").split("/")
    dev, order = int(parts[-2].split("_")[1]), int(parts[-1].split("_")[0])
    if Path(path).is_dir():
        text = Path(name).read_text(encoding="utf-8", errors="replace")
    else:
        with zipfile.ZipFile(path) as z:
            text = z.read(name).decode("utf-8", "replace")
    return parse_log(text, dev, order)


def load_slots(path: str | Path, *, workers: int | None = None,
               cache: str | Path | None = None) -> dict[str, np.ndarray]:
    """All slot rows of the release zip (or unpacked folder) as column arrays.

    With ``cache`` the parsed table is kept as a compressed ``.npz`` and reused.
    """
    if cache is not None and Path(cache).exists():
        with np.load(cache) as f:
            return {c: f[c] for c in COLUMNS}
    path = Path(path)
    names = _members(path)
    rows: list[tuple] = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_parse_member, [(str(path), n) for n in names], chunksize=4):
            rows.extend(r)
    a = np.asarray(rows, dtype=np.float64).reshape(-1, len(COLUMNS))
    out = {c: (a[:, i] if c == "t" else a[:, i].astype(np.int64)) for i, c in enumerate(COLUMNS)}
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **out)
    return out


def main_epoch(t: np.ndarray, asn: np.ndarray, *, max_asn: float = 1e9,
               tol_s: float = 300.0) -> tuple[np.ndarray, dict]:
    """Rows of the network run that most rows belong to.

    The ASN restarts when the network re-forms, so rows from different runs can
    share an ASN. Within one run wall-clock time is linear in the ASN
    (``t = t_start + ASN * slot``); the run is found by an iterated least-squares
    fit on the rows whose implied start time is the most common, and the rows
    within ``tol_s`` seconds of that line are kept. Corrupt lines (an ASN beyond
    ``max_asn``) never count.
    """
    t = np.asarray(t, dtype=np.float64)
    a = np.asarray(asn, dtype=np.float64)
    ok = np.isfinite(t) & (a < max_asn)
    t0 = t - a * 0.010
    bins = np.round(t0[ok] / 3600.0)
    vals, counts = np.unique(bins, return_counts=True)
    mode = vals[np.argmax(counts)]
    sel = ok & (np.abs(np.round(t0 / 3600.0) - mode) <= 3)
    for tol in (3600.0, 900.0, tol_s):
        slope, icept = np.polyfit(a[sel], t[sel], 1)
        sel = ok & (np.abs(t - (icept + slope * a)) < tol)
    return sel, {"slot_s": float(slope), "t_start": float(icept),
                 "asn_min": int(a[sel].min()), "asn_max": int(a[sel].max()),
                 "rows": int(sel.sum()), "rows_dropped": int((~sel).sum())}


def hopping_law(asn: np.ndarray, ch: np.ndarray, choff: np.ndarray | None = None,
                n: int = len(HOP_CHANNELS)) -> tuple[tuple[int, ...], float]:
    """The hopping sequence ``seq[(ASN + choff) mod n]`` that most slots follow, and
    the fraction of slots that follow it."""
    key = (np.asarray(asn) + (0 if choff is None else np.asarray(choff))) % n
    ch = np.asarray(ch)
    seq, agree = [], 0
    for r in range(n):
        vals, counts = np.unique(ch[key == r], return_counts=True)
        if counts.size == 0:
            seq.append(-1)
            continue
        seq.append(int(vals[np.argmax(counts)]))
        agree += int(counts.max())
    return tuple(seq), agree / max(len(ch), 1)


def slot_channel(k: np.ndarray, sequence=HOP_CHANNELS, slotframe: int = SLOTFRAME,
                 timeslot: int = 0, choff: int = 0) -> np.ndarray:
    """The channel the shared cell uses in slotframe ``k`` under the TSCH rule."""
    k = np.asarray(k, dtype=np.int64)
    return np.asarray(sequence)[(k * slotframe + timeslot + choff) % len(sequence)]


def streams(slots: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, dict]:
    """Per-slotframe transmission streams of the shared cell.

    ``network`` is a passive listener that hears every logged device; ``node_<n>``
    hears one device's own transmissions. Each stream gives the slotframes
    ``k = ASN // SLOTFRAME`` in which a transmission was logged and the channel it
    used, one row per distinct (slotframe, channel) pair; ``multi`` counts the
    slotframes that show more than one channel (none, if the cell hops as TSCH
    says it does).
    """
    base = (mask & (slots["kind"] == KIND_TX) & (slots["timeslot"] == 0)
            & (slots["sf_size"] == SLOTFRAME) & np.isin(slots["ch"], HOP_CHANNELS))
    out = {}

    def build(sel):
        k = slots["asn"][sel] // SLOTFRAME
        c = slots["ch"][sel]
        order = np.lexsort((c, k))
        k, c = k[order], c[order]
        new = np.ones(k.size, dtype=bool)
        new[1:] = (k[1:] != k[:-1]) | (c[1:] != c[:-1])
        k, c = k[new], c[new]
        return {"k": k, "ch": c, "multi": int(np.sum(k[1:] == k[:-1]))}

    out["network"] = build(base)
    for dev in sorted(set(slots["dev"][base].tolist())):
        out[f"node_{dev}"] = build(base & (slots["dev"] == dev))
    return out

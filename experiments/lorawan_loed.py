"""Loader for LoED, the LoRaWAN at the Edge Dataset (real LoRaWAN uplink channel choice).

Dataset: Bhatia, Breza, Marfievici and McCann, "Dataset: LoED: The LoRaWAN at the
Edge Dataset", DATA '20; Zenodo record 4121430 (CC-BY 4.0). Nine gateways in
central London logged every LoRa frame they received from 2019 to 2020, one CSV per
day (``LoED_LoRaWAN_at_edge_dataset/dd_mm_yyyy.csv``)::

    time,device_address,physical_payload,gateway,crc_status,frequency,spreading_factor,
    bandwidth,code_rate,rssi,snr,size,mtype,fcnt,fport
    2020-07-06T00:00:08.602314Z,26012e98,QJgu...,0000024b0b031c97,1,868100000,12,125,4/5,-97,...

A LoRaWAN end device picks the channel of every uplink itself (EU868: three default
channels 868.1/868.3/868.5 MHz, plus up to five more the network adds, here
867.1-867.9 MHz). The gateway log gives, for each received data uplink, the device
address, the 16-bit frame counter FCnt and the channel. FCnt counts uplinks, so it is
the hop index: an FCnt no gateway heard is a real miss, and the observation stream is
real at both ends (real channel choice, real losses). Nothing is rebuilt.

What the loader does (each step checked in the tests):

1. keep data uplinks (MType 010 unconfirmed / 100 confirmed) with a good CRC on a
   125 kHz EU868 channel;
2. merge the gateways: the same (device, FCnt, channel) within two seconds is one
   transmission; a repeat of an FCnt later on is a retransmission and is dropped
   (only the first transmission of each frame is the hop);
3. split each device address into segments on any FCnt step outside ``1..MAX_GAP``
   (mod 2^16), because a reset, a rejoin or two devices sharing an ABP address all
   show up as a backward or a wild jump.

The channel is reported as the LoRaWAN EU868 channel ID (:data:`CHANNEL_ID`), the
order a device's MAC keeps its channel list in.

:func:`loramac_channel` and :func:`recover_state` implement the channel choice of
Semtech's LoRaMac-node stack, ``enabledChannels[randr(0, n - 1)]`` with the stack's
own ``rand1()`` (``next = next * 1103515245 + 12345`` in 32-bit arithmetic, returned
``% 2147483647``). Many LoED devices follow it exactly; exp53 uses it as the
known-rule reference.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: EU868 channel ID of each 125 kHz uplink frequency (Hz): the three default channels,
#: then the five that The Things Network's CFList adds, in the order a device stores them.
CHANNEL_ID = {868100000: 0, 868300000: 1, 868500000: 2, 867100000: 3, 867300000: 4,
              867500000: 5, 867700000: 6, 867900000: 7}
FREQ_MHZ = {v: k / 1e6 for k, v in CHANNEL_ID.items()}
DATA_UP = {"010", "100"}           # unconfirmed / confirmed data up
MERGE_S = 2.0                      # same frame at two gateways: arrival within this
MAX_GAP = 64                       # FCnt steps 1..MAX_GAP continue a segment
COLUMNS = ("dev", "t", "fcnt", "ch", "sf", "n_gw", "retx")


def _read_day(raw: bytes):
    import pandas as pd

    df = pd.read_csv(io.BytesIO(raw), dtype=str, usecols=[
        "time", "device_address", "gateway", "crc_status", "frequency",
        "spreading_factor", "bandwidth", "mtype", "fcnt"])
    df = df[(df.crc_status == "1") & df.mtype.isin(DATA_UP) & (df.bandwidth == "125")]
    f = pd.to_numeric(df.frequency, errors="coerce")
    df = df[f.isin(list(CHANNEL_ID))]
    t = pd.to_datetime(df.time, format="ISO8601", utc=True)
    # Seconds since the epoch. Do not cast to int64 and divide by 1e9: the datetime64
    # resolution is nanoseconds on pandas 2 but follows the input (microseconds for
    # these strings) on pandas 3, which would shrink every time by 1000x.
    seconds = (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    return (df.device_address.map(lambda s: int(s, 16)).to_numpy(np.int64),
            seconds.to_numpy(np.float64),
            pd.to_numeric(df.fcnt).to_numpy(np.int64),
            pd.to_numeric(df.frequency).map(CHANNEL_ID).to_numpy(np.int64),
            pd.to_numeric(df.spreading_factor).to_numpy(np.int64),
            df.gateway.to_numpy())


def merge_gateways(dev, t, fcnt, ch, sf, gw) -> dict[str, np.ndarray]:
    """One row per transmission; repeated FCnts later on are flagged as retransmissions.

    Rows of the same device, FCnt and channel that arrive within :data:`MERGE_S`
    seconds are one transmission heard by several gateways (``n_gw`` counts them).
    """
    o = np.lexsort((t, dev))
    dev, t, fcnt, ch, sf, gw = dev[o], t[o], fcnt[o], ch[o], sf[o], gw[o]
    same = np.zeros(len(dev), dtype=bool)
    same[1:] = ((dev[1:] == dev[:-1]) & (fcnt[1:] == fcnt[:-1]) & (ch[1:] == ch[:-1])
                & (t[1:] - t[:-1] < MERGE_S))
    start = np.nonzero(~same)[0]
    n_gw = np.diff(np.append(start, len(dev)))
    dev, t, fcnt, ch, sf = dev[start], t[start], fcnt[start], ch[start], sf[start]
    retx = np.zeros(len(dev), dtype=bool)
    retx[1:] = (dev[1:] == dev[:-1]) & (fcnt[1:] == fcnt[:-1])
    return {"dev": dev, "t": t, "fcnt": fcnt, "ch": ch, "sf": sf, "n_gw": n_gw, "retx": retx}


def load_uplinks(path: str | Path, *, cache: str | Path | None = None) -> dict[str, np.ndarray]:
    """Every distinct data-uplink transmission in the release zip, as column arrays.

    With ``cache`` the merged table is kept as a compressed ``.npz`` and reused.
    """
    if cache is not None and Path(cache).exists():
        with np.load(cache) as f:
            return {c: f[c] for c in COLUMNS}
    parts = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(n for n in z.namelist()
                           if n.endswith(".csv") and not n.startswith("__MACOSX")):
            parts.append(_read_day(z.read(name)))
    cols = [np.concatenate([p[i] for p in parts]) for i in range(6)]
    out = merge_gateways(*cols)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **out)
    return out


@dataclass
class Segment:
    """One device's uninterrupted FCnt run: hop ``k`` is FCnt ``fcnt0 + k``."""

    dev: int
    fcnt0: int
    k: np.ndarray          # hop index of every observed uplink (0 = first one)
    ch: np.ndarray         # its EU868 channel ID
    t: np.ndarray          # its arrival time (Unix s)
    sf: int                # the most common spreading factor
    retx: int              # retransmissions dropped inside the segment

    @property
    def span(self) -> int:
        return int(self.k[-1]) + 1

    @property
    def p_d(self) -> float:
        return self.k.size / self.span

    @property
    def name(self) -> str:
        return f"{self.dev:08x}@{self.fcnt0}"


def segments(up: dict[str, np.ndarray], *, max_gap: int = MAX_GAP) -> list[Segment]:
    """Split every device address into FCnt runs (steps of 1..max_gap, mod 2^16)."""
    keep = ~up["retx"]
    dev, t, fc, ch, sf = (up[c][keep] for c in ("dev", "t", "fcnt", "ch", "sf"))
    retx_dev = up["dev"][up["retx"]]
    retx_t = up["t"][up["retx"]]
    out = []
    bounds = np.nonzero(np.diff(dev))[0] + 1
    for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(dev)]):
        step = (np.diff(fc[a:b]) % 65536)
        cut = np.nonzero((step < 1) | (step > max_gap))[0] + 1
        for s0, s1 in zip(np.r_[0, cut], np.r_[cut, b - a]):
            i = slice(a + s0, a + s1)
            k = np.r_[0, np.cumsum(np.diff(fc[i]) % 65536)].astype(np.int64)
            d = int(dev[a])
            tt = t[i]
            in_seg = (retx_dev == d) & (retx_t >= tt[0]) & (retx_t <= tt[-1])
            out.append(Segment(dev=d, fcnt0=int(fc[a + s0]), k=k, ch=ch[i].astype(np.int64),
                               t=tt, sf=int(np.bincount(sf[i]).argmax()),
                               retx=int(in_seg.sum())))
    return out


# --------------------------------------------- LoRaMac-node channel choice
LCG_A, LCG_C = 1103515245, 12345
RAND_LOCAL_MAX = 2147483647
_U32 = np.uint32


def lcg_jump(n: int) -> tuple[int, int]:
    """(A, C) with ``state_{t+n} = A * state_t + C (mod 2^32)`` for rand1's LCG."""
    A, C = 1, 0
    a, c = LCG_A, LCG_C
    while n:
        if n & 1:
            A, C = (A * a) & 0xFFFFFFFF, (C * a + c) & 0xFFFFFFFF
        a, c = (a * a) & 0xFFFFFFFF, (c * a + c) & 0xFFFFFFFF
        n >>= 1
    return A, C


def loramac_channel(state, n_channels: int):
    """The index into ``enabledChannels`` that ``randr(0, n - 1)`` returns when rand1's
    state (after its update) is ``state``."""
    s = np.asarray(state, dtype=np.uint64)
    return ((s % RAND_LOCAL_MAX) % n_channels).astype(np.int64)


def loramac_sequence(state0: int, n_channels: int, k: np.ndarray) -> np.ndarray:
    """Channel index at hop offsets ``k`` (one rand1 call per uplink), hop 0 at ``state0``."""
    out = np.empty(len(k), dtype=np.int64)
    for i, n in enumerate(np.asarray(k, dtype=np.int64)):
        A, C = lcg_jump(int(n))
        out[i] = int(((A * state0 + C) & 0xFFFFFFFF) % RAND_LOCAL_MAX) % n_channels
    return out


try:                                      # optional: a compiled search is ~20x faster
    import numba as _numba
except ImportError:                       # pragma: no cover - numpy fallback below
    _numba = None

if _numba is not None:
    @_numba.njit(cache=True, nogil=True)
    def _search_nb(A, C, want, n, max_keep):          # pragma: no cover - compiled
        m = 2147483647
        out = np.empty(max_keep, np.int64)
        cnt = 0
        # residue class idx0 below m, residue class (idx0 + m) % n at or above m
        r_lo = want[0]
        r_hi = (want[0] + m) % n
        first_hi = m + ((r_hi - m % n) % n)
        for lo, hi, start in ((0, m, r_lo), (m, 1 << 32, first_hi)):
            s = start
            while s < hi:
                ok = True
                for i in range(1, A.shape[0]):
                    x = (A[i] * s + C[i]) & 0xFFFFFFFF
                    if (x % m) % n != want[i]:
                        ok = False
                        break
                if ok:
                    out[cnt] = s
                    cnt += 1
                    if cnt == max_keep:
                        return out[:cnt]
                s += n
        return out[:cnt]


def recover_state(k: np.ndarray, idx: np.ndarray, n_channels: int, *,
                  chunk: int = 1 << 23, max_keep: int = 64) -> list[int]:
    """Every 32-bit rand1 state at hop ``k[0]`` that reproduces all observed indices.

    ``k`` are hop offsets (FCnt steps; a missed uplink still drew a number) and ``idx``
    the observed channel indices. Exhaustive over the 2^32 states, filtered one
    observation at a time, so the cost is about one pass over 2^32 / n states. Returns
    at most ``max_keep`` survivors (an empty list means the rule does not fit).
    """
    k = np.asarray(k, dtype=np.int64) - int(k[0])
    idx = np.asarray(idx, dtype=np.int64)
    n = int(n_channels)
    jumps = [lcg_jump(int(x)) for x in k]
    if _numba is not None:
        A = np.array([a for a, _ in jumps], dtype=np.int64)
        C = np.array([c for _, c in jumps], dtype=np.int64)
        return [int(v) for v in _search_nb(A, C, idx, n, max_keep)]
    out: list[int] = []
    # (s % m) % n == idx[0] needs s % n == idx[0] (s < m) or (idx[0] + m) % n (s >= m),
    # so only those two residue classes are enumerated.
    for r in sorted({int(idx[0]), int(idx[0] + RAND_LOCAL_MAX) % n}):
        count = ((1 << 32) - r + n - 1) // n
        for j0 in range(0, count, chunk):
            j = np.arange(j0, min(j0 + chunk, count), dtype=np.uint64)
            s = (j * np.uint64(n) + np.uint64(r)).astype(_U32)
            s = s[((s % _U32(RAND_LOCAL_MAX)) % _U32(n)) == idx[0]]
            for (A, C), want in zip(jumps[1:], idx[1:]):
                if s.size == 0:
                    break
                x = s * _U32(A) + _U32(C)               # uint32 arithmetic wraps mod 2^32
                s = s[((x % _U32(RAND_LOCAL_MAX)) % _U32(n)) == want]
            out.extend(int(v) for v in s[: max_keep - len(out)])
            if len(out) >= max_keep:
                return out
    return out


def device_channel_list(ch_ids: np.ndarray) -> np.ndarray:
    """The device's enabled channel IDs in the order its MAC keeps them (ascending ID)."""
    return np.unique(np.asarray(ch_ids, dtype=np.int64))

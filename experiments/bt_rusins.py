"""Real classic-Bluetooth (BR/EDR) hopping, every hop observed: the Rusins wearable dataset.

Dataset: Rusins, Tiscenko, Dobelis, Blumbergs, Nesenbergs and Paikens, "Wearable
Device Bluetooth/BLE Physical Layer Dataset", Data 9(4):53, 2024 (CC-BY-SA;
https://pubfaili.edi.lv/wearsecdata, metadata at github.com/edi-riga/Wearable_device_dataset).
A USRP X310 recorded the whole 2.4 GHz band (100 MS/s, centre 2441.5 MHz) in an
RF-isolated room while a Samsung Galaxy S20 FE found, paired with, streamed to and
disconnected from one wearable. The authors channelised each recording into twenty
5 MHz files and released, per recording, a ``*.feather.json`` list of every burst
they detected, with the 5 MHz file it fell in (``index_25``, ``index_5``), its offset
inside that file (``local_freq``, kHz), its start sample (``left``, at 5 MS/s) and,
where the access code decoded, the 24-bit LAP (``lap``, in air bit order).

Unlike exp50 nothing is rebuilt: a burst's channel is its measured frequency
(``2402 + ch`` MHz, :func:`channel_of`) and its slot is its measured start time on the
625 us slot grid, so every hop in the stream is one the receiver actually saw.

What the loader does, each step checked in the tests:

1. every burst gets its channel from its frequency (on the 1 MHz raster to within
   0.25 MHz for 97-100% of bursts) and its LAP; bursts with the general inquiry
   access code (GIAC, LAP 0x9E8B33) and access-code-only ID packets (inquiry and
   page) are not connection traffic and are dropped;
2. a piconet's connection traffic is every burst carrying the master's LAP (master
   and slave packets both use the master's access code); one stream per LAP;
3. slots are counted by accumulating rounded gaps between bursts (625 us), so the
   receiver's clock offset never builds up; a burst seen in two overlapping 5 MHz
   files is one detection.

The channelised files leave a gap of about 3 MHz between each group of five (and at
the band edges), so 15 of the 79 channels are never seen: a real partial-band
sensor. :func:`hop_basic` is the BR/EDR basic hop-selection kernel (Bluetooth Core
spec, Vol 2 Part B 2.6) and :func:`find_clock` recovers the master clock from observed
hops, given the master's address; exp54 uses them to check that the streams follow
the standard rule.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: centre (MHz) of the 5 MHz channelised file ``index_25 * 5 + index_5`` (from top.yaml)
CF5_MHZ = (2477.5, 2474.5, 2471.5, 2468.5, 2465.5, 2457.5, 2454.5, 2451.5, 2448.5, 2445.5,
           2437.5, 2434.5, 2431.5, 2428.5, 2425.5, 2417.5, 2414.5, 2411.5, 2408.5, 2405.5)
N_CHANNELS = 79
SLOT_S = 625e-6
FS_5 = 5e6                       # sample rate of the 5 MHz files (``left`` is in these)
GIAC_LAP = 0x9E8B33
RASTER_TOL_MHZ = 0.25


def lap_from_bits(bits: str | None) -> int:
    """LAP as an integer from the decoder's air-order bit string (LSB first); -1 if absent."""
    return int(bits[::-1], 2) if bits else -1


def channel_of(index_25: int, index_5: int, local_freq_khz: float) -> tuple[int, float]:
    """BR/EDR channel (0-78) of a burst and its distance (MHz) from the 1 MHz raster."""
    f = CF5_MHZ[index_25 * 5 + index_5] + local_freq_khz / 1000.0
    ch = int(round(f)) - 2402
    return ch, abs(f - round(f))


def load_packets(path: str | Path) -> dict[str, np.ndarray]:
    """Every burst of one ``*.feather.json`` as column arrays, in time order."""
    rows = json.loads(Path(path).read_text())
    if not rows:
        return {k: np.zeros(0) for k in ("t", "ch", "off", "lap", "is_id", "length")}
    ch_off = [channel_of(p["index_25"], p["index_5"], p["local_freq"]) for p in rows]
    out = {
        "t": np.array([p["left"] / FS_5 for p in rows]),
        "ch": np.array([c for c, _ in ch_off], dtype=np.int64),
        "off": np.array([o for _, o in ch_off]),
        "lap": np.array([lap_from_bits(p["lap"]) for p in rows], dtype=np.int64),
        "is_id": np.array([bool(p["packet_id"]) for p in rows]),
        "length": np.array([p["length"] for p in rows], dtype=np.int64),
    }
    o = np.argsort(out["t"], kind="stable")
    return {k: v[o] for k, v in out.items()}


def slot_indices(t: np.ndarray, *, iters: int = 4) -> np.ndarray:
    """Slot index of each burst on one global slot grid (first burst's slot = 0).

    The recorder's clock runs some ppm off the piconet's, so the grid is fitted:
    ``t = t0 + T * k`` by least squares on the bursts that sit on it (residual under a
    quarter slot), iterated from accumulated rounded gaps. Each burst is then rounded
    on its own, so one burst with a bad start time cannot shift the rest.
    """
    t = np.asarray(t, dtype=np.float64)
    if t.size < 3:
        return np.round((t - t[0]) / SLOT_S).astype(np.int64) if t.size else np.zeros(0, np.int64)
    k = np.r_[0, np.cumsum(np.round(np.diff(t) / SLOT_S))]
    good = np.ones(t.size, dtype=bool)
    for _ in range(iters):
        T, t0 = np.polyfit(k[good], t[good], 1)
        x = (t - t0) / T
        k = np.round(x)
        good = np.abs(x - k) < 0.25
    k = k - k[0]
    return k.astype(np.int64)


@dataclass
class Stream:
    """One piconet's connection traffic: hop ``k`` is slot ``k`` after its first burst."""

    recording: str
    lap: int
    k: np.ndarray          # slot of every detection (sorted; a slot may repeat)
    ch: np.ndarray         # its channel
    t0: float              # time of slot 0 in the recording (s)

    @property
    def span(self) -> int:
        return int(self.k[-1]) + 1 if self.k.size else 0

    @property
    def n_slots(self) -> int:
        return int(np.unique(self.k).size)

    @property
    def name(self) -> str:
        return f"{self.recording}/{self.lap:06X}"


def connection_streams(pk: dict[str, np.ndarray], recording: str = "",
                       min_slots: int = 300) -> list[Stream]:
    """One stream per LAP with at least ``min_slots`` occupied slots of non-ID,
    non-inquiry bursts on the raster; duplicate (slot, channel) detections merged."""
    sel = (~pk["is_id"]) & (pk["lap"] >= 0) & (pk["lap"] != GIAC_LAP) & (pk["off"] <= RASTER_TOL_MHZ)
    out = []
    for lap in np.unique(pk["lap"][sel]):
        m = sel & (pk["lap"] == lap)
        t, ch = pk["t"][m], pk["ch"][m]
        k = slot_indices(t)
        kc = np.unique(np.stack([k, ch], axis=1), axis=0)
        if np.unique(kc[:, 0]).size >= min_slots:
            out.append(Stream(recording, int(lap), kc[:, 0].astype(np.int64),
                              kc[:, 1].astype(np.int64), float(t[0])))
    return out


def load_metadata(path: str | Path) -> dict[str, dict]:
    """Recording name -> wearable model, addresses and timeline (``data/rusins_devices.json``)."""
    return json.loads(Path(path).read_text())["recordings"]


def address28(bd_addr: str) -> int:
    """The 28 address bits the hop kernel uses (UAP bits 3-0, then the LAP)."""
    b = [int(x, 16) for x in bd_addr.split(":")]
    uap, lap = b[2], (b[3] << 16) | (b[4] << 8) | b[5]
    return ((uap << 24) | lap) & 0xFFFFFFF


# ----------------------------------------------- BR/EDR basic hop selection
_I1 = (0, 2, 1, 3, 0, 1, 0, 3, 1, 0, 2, 1, 0, 1)
_I2 = (1, 3, 2, 4, 4, 3, 2, 4, 4, 3, 4, 3, 3, 2)
BANK = np.array([(2 * i) % N_CHANNELS for i in range(N_CHANNELS)], dtype=np.int64)


def _kernel_inputs(address: int) -> tuple[int, int, int, int, int]:
    a = address
    a1 = (a >> 23) & 0x1F
    b = (a >> 19) & 0x0F
    c1 = ((a >> 4) & 0x10) | ((a >> 3) & 0x08) | ((a >> 2) & 0x04) | ((a >> 1) & 0x02) | (a & 0x01)
    d1 = (a >> 10) & 0x1FF
    e = (((a >> 7) & 0x40) | ((a >> 6) & 0x20) | ((a >> 5) & 0x10) | ((a >> 4) & 0x08)
         | ((a >> 3) & 0x04) | ((a >> 2) & 0x02) | ((a >> 1) & 0x01))
    return a1, b, c1, d1, e


def _perm5(z, p_high, p_low):
    """The kernel's 5-bit butterfly permutation, vectorised over numpy arrays."""
    z = np.asarray(z, dtype=np.int64).copy()
    for i in range(13, -1, -1):
        ctrl = ((p_low >> i) & 1) if i < 9 else ((p_high >> (i - 9)) & 1)
        b1, b2 = (z >> _I1[i]) & 1, (z >> _I2[i]) & 1
        diff = (b1 ^ b2) & ctrl
        z ^= (diff << _I1[i]) | (diff << _I2[i])
    return z


def hop_basic(clock, address: int, *, same_channel: bool = False) -> np.ndarray:
    """Connection-state channel for master clock ``clock`` (CLK27-0) in a piconet whose
    master has the 28-bit ``address``: basic hopping over 79 channels.

    ``same_channel`` is adaptive hopping's same-channel mechanism with every channel in
    use: a slave slot (CLK1 = 1) reuses the channel of the master slot before it. (With
    channels marked unused, AFH would also remap those hops; no stream here needs it.)
    """
    clk = np.asarray(clock, dtype=np.int64)
    if same_channel:
        clk = clk & ~np.int64(2)
    a1, b, c1, d1, e = _kernel_inputs(address)
    x = (clk >> 2) & 0x1F
    y1 = (clk >> 1) & 1
    a = (a1 ^ (clk >> 21)) & 0x1F
    c = (c1 ^ (clk >> 16)) & 0x1F
    d = (d1 ^ (clk >> 7)) & 0x1FF
    f = ((clk >> 3) & 0x1FFFFF0) % N_CHANNELS
    perm = _perm5(((x + a) % 32) ^ b, (y1 * 0x1F) ^ c, d)
    return BANK[(perm + e + f + (y1 << 5)) % N_CHANNELS]


try:                                      # the 2^27 clock search is compiled when it can be
    import numba as _numba
except ImportError:                       # pragma: no cover
    _numba = None

if _numba is not None:
    _I1A, _I2A = np.array(_I1, dtype=np.int64), np.array(_I2, dtype=np.int64)

    @_numba.njit(cache=True, nogil=True)
    def _hop1(clk, a1, b, c1, d1, e, i1, i2, bank, same):  # pragma: no cover - compiled
        if same:
            clk = clk & ~2
        x = (clk >> 2) & 0x1F
        y1 = (clk >> 1) & 1
        a = (a1 ^ (clk >> 21)) & 0x1F
        c = ((c1 ^ (clk >> 16)) & 0x1F) ^ (y1 * 0x1F)
        d = (d1 ^ (clk >> 7)) & 0x1FF
        f = ((clk >> 3) & 0x1FFFFF0) % 79
        z = ((x + a) % 32) ^ b
        for i in range(13, -1, -1):
            ctrl = ((d >> i) & 1) if i < 9 else ((c >> (i - 9)) & 1)
            if ctrl:
                b1 = (z >> i1[i]) & 1
                b2 = (z >> i2[i]) & 1
                if b1 != b2:
                    z ^= (1 << i1[i]) | (1 << i2[i])
        return bank[(z + e + f + (y1 << 5)) % 79]

    @_numba.njit(cache=True, nogil=True)
    def _clock_search(k, ch, a1, b, c1, d1, e, i1, i2, bank, same, tol, max_keep):  # pragma: no cover
        out = np.empty(max_keep, np.int64)
        cnt = 0
        for m in range(1 << 27):
            c0 = 2 * m
            bad = 0
            for j in range(k.shape[0]):
                if _hop1((c0 + 2 * k[j]) & 0xFFFFFFF, a1, b, c1, d1, e, i1, i2, bank, same) != ch[j]:
                    bad += 1
                    if bad > tol:
                        break
            if bad <= tol:
                out[cnt] = c0
                cnt += 1
                if cnt == max_keep:
                    break
        return out[:cnt]


def find_clock(k: np.ndarray, ch: np.ndarray, address: int, *, same_channel: bool = False,
               tol: int = 0, max_keep: int = 16) -> list[int]:
    """Every master clock (CLK27-0 at slot 0, CLK0 = 0) under which the kernel
    (:func:`hop_basic`) puts each observed slot ``k`` on its observed channel ``ch``,
    allowing ``tol`` wrong detections. Exhaustive over the 2^27 clocks."""
    k = np.asarray(k, dtype=np.int64)
    ch = np.asarray(ch, dtype=np.int64)
    a1, b, c1, d1, e = _kernel_inputs(address)
    if _numba is not None:
        return [int(v) for v in _clock_search(k, ch, a1, b, c1, d1, e, _I1A, _I2A, BANK,
                                              bool(same_channel), int(tol), max_keep)]
    out: list[int] = []                   # numpy fallback: a few minutes
    for base in range(0, 1 << 27, 1 << 22):
        c0 = 2 * np.arange(base, base + (1 << 22), dtype=np.int64)
        bad = np.zeros(c0.size, dtype=np.int64)
        for kj, cj in zip(k, ch):
            bad += hop_basic((c0 + 2 * kj) & 0xFFFFFFF, address, same_channel=same_channel) != cj
            c0, bad = c0[bad <= tol], bad[bad <= tol]
            if c0.size == 0:
                break
        out.extend(int(v) for v in c0[: max_keep - len(out)])
        if len(out) >= max_keep:
            break
    return out


def recover_rule(k: np.ndarray, ch: np.ndarray, address: int, *, n_fit: int = 16, tol: int = 1,
                 starts=(0.1, 0.5)) -> dict | None:
    """The kernel mode and master clock that explain most detections of a stream.

    Clocks are searched on ``n_fit`` single-detection slots at each fraction of the
    stream in ``starts``, in both modes (basic hopping, and AFH's same-channel
    mechanism), allowing ``tol`` wrong detections; every candidate is then scored on
    all detections and the best kept. Returns None when no clock is found.
    """
    k, ch = np.asarray(k), np.asarray(ch)
    single = np.r_[True, k[1:] != k[:-1]] & np.r_[k[:-1] != k[1:], True]
    idx = np.nonzero(single)[0]
    if idx.size < n_fit:
        return None
    best = None
    for frac in starts:
        i0 = idx[int(frac * (idx.size - n_fit)):][:n_fit]
        for same in (False, True):
            for c in find_clock(k[i0] - k[i0[0]], ch[i0], address, same_channel=same, tol=tol):
                c0 = (c - 2 * int(k[i0[0]])) & 0xFFFFFFF
                clk = (c0 + 2 * k) & 0xFFFFFFF
                hb = hop_basic(clk, address) == ch
                ha = hop_basic(clk, address, same_channel=True) == ch
                score = float((hb | ha).mean())
                if best is None or score > best["either"]:
                    best = {"clock0": int(c0), "fit_mode": "afh" if same else "basic",
                            "basic": float(hb.mean()), "afh": float(ha.mean()), "either": score}
    return best


def afh_switch(k: np.ndarray, ch: np.ndarray, address: int, clock0: int) -> dict:
    """Where the stream changes from basic hopping to AFH's same-channel mechanism.

    Only slave slots (CLK1 = 1) tell the two apart. Returns the slot after which the
    AFH prediction fits best (None if one mode fits throughout) and the share of
    detections the switched rule explains.
    """
    k, ch = np.asarray(k), np.asarray(ch)
    clk = (clock0 + 2 * k) & 0xFFFFFFF
    hb = hop_basic(clk, address) == ch
    ha = hop_basic(clk, address, same_channel=True) == ch
    # matches of a rule that is basic before detection i and AFH from i on
    score = np.r_[0, np.cumsum(hb)] + np.r_[np.cumsum(ha[::-1])[::-1], 0]
    i = int(np.argmax(score))
    switched = 0 < i < k.size
    return {"switch_slot": int(k[i]) if switched else None, "explained": float(score[i] / k.size),
            "basic_only": float(hb.mean()), "afh_only": float(ha.mean())}

"""Experiment 74: CaM with real hop sequences and real detectors, self-blanking emulated.

No dataset here contains a jammer, so the jammer's self-blanking is **applied in software
to the recorded detections**: the hops and the detections are the recording's, and on
each slot the detections on the channels the jammer funds are removed (binary blanking).
exp68 panel A asked whether CaM keeps full-stream coverage under self-blanking on
simulated hoppers and a simulated sensor. This asks the same with the simulation taken
out wherever a recording allows it, and turns the section into a test of Proposition 14:
the sensor parameters are *estimated*, so CaM is run with the point estimate (nominal),
with the Proposition 14 box built from the estimate's confidence interval (robust), and
with the rates measured against the reference (oracle).

**Emitters** (replayed with :class:`fhew.replay.TapeEmitter`; all bundled in ``data/``)

* ``Tampere DJI (constant step)`` -- the eight Tampere DJI links of exp47 that step by a
  fixed amount (48-72 hops each).
* ``Mavic Pro (sweep)`` -- the Tampere DJI Mavic Pro link (200 hops).
* ``RFUAV DJI (changing tables)`` -- the five RFUAV DJI records of exp44.
* ``Futaba (affine)`` -- the four RFUAV Futaba records (an exact affine map mod M).
* ``BLE CSA#2 (keyed)`` -- the CSPRNG-like control. With ``--ble-data`` (the InSecTT
  v1.1.1 zip, Zenodo 7152044) these are the 12 recorded CSA#2 connections of exp50, first
  ``BLE_EVENTS`` events each: hops rebuilt from the channel-22 sightings, the mask's
  channel-22 column the sniffer's own, and the other channels simulated at each
  connection's measured rates (the sniffer never listened there). Without it, the hops are
  generated from the CSA#2 rule (:func:`experiments.ble_insectt.csa2_channels`) with random
  access addresses and a simulated detector (``BLE_SENSOR``). Either way BLE stays out of
  the pooled real-detector statistics.

A replayed recording does not react to the jam. The adaptive case stays with exp68's
simulated reactive LFSR.

**Detections.** The recording's own per-slot detection mask: the exp44 front end for
RFUAV at its three noise conditions (``captured``, ``noisy`` -8.6 dB, ``very_noisy``
-11.8 dB), :mod:`fhew.recordings` for Tampere (``native``). A slot whose reference is
``-1`` (no hop in the band) is replayed as an out-of-band hop: it cannot be covered, and
it counts as a miss in the full-stream metrics.

**Sensor parameters are estimated.** The first ``HOLDOUT`` of each recording is held out
and never jammed: ``P_d`` (hits / in-band hops) and ``P_fa`` (false alarms / off-hop
cells) are measured there against the reference. The nominal design uses that point; the
box is the two Clopper-Pearson intervals at ``1 - BOX_DELTA / 2`` each (joint level at
least ``1 - BOX_DELTA``), used with the least-favourable-corner design of Proposition 14
(exp70). The oracle uses the rates measured on the engagement stretch itself. Every arm
but the oracle gives the same point estimate to the predictor.

**Arms.** ``ideal (no blanking)`` (clean labels, nothing blanked), ``naive`` (blanked, ACI
on the surviving clean labels), ``look-through 1/5``, ``IPW`` (blanked, every slot's clean
label weighted by one over the running share of clean slots: the missing-at-random
correction, :meth:`fhew.duel.OTSJammer._ipw_step`), ``CaM nominal``, ``CaM robust``,
``CaM oracle``. Conformal plan, every set channel funded, ``alpha = 0.1``, ``gamma = 0.03``.

**Seeds.** The jammer has no internal randomisation, so a seed is a **start offset**: the
engagement stretch is rotated cyclically to start at a random slot (30 distinct offsets
per link; one splice per run). For BLE the seed also redraws the simulated detections.

**Assumption A1** (detections independent across slots and channels given the hop) is
checked per link on the whole recording: lag-1 autocorrelation of misses (consecutive
in-band slots) and of the false-alarm count, same-channel false-alarm persistence
(``P(FA_j at t+1 | FA_j at t) / P(FA)``, 1 under A1), and the share of false alarms next
to the hop (leakage) against its value under A1. exp64's Gilbert-Elliott sensor is the
simulation comparison.

**Metrics and statistics.** Full-stream coverage, in-band coverage, worst 50-slot
coverage, mean tones, denial, and (CaM) anytime-bound violations against the in-band and
the full-stream miss rate. Per link (mean over seeds), then the mean over links with a
bootstrap CI; paired tests against ``CaM robust`` over links (Wilcoxon signed-rank on the
per-link means, RFUAV conditions averaged first so each link counts once), Holm-adjusted
over the whole family (:mod:`fhew.stats`).

**Prediction, written before the first real-data run** (exp74's first design; it carries
over). Under binary blanking an out-of-band hop reads like a covered one
(:mod:`fhew.replay`), so CaM drives the *in-band* miss rate over all slots to ``alpha``:
in-band coverage ``1 - alpha / (1 - pi)`` and full-stream coverage ``1 - alpha - pi`` for
an out-of-band share ``pi``, with the anytime bound holding for the in-band miss rate and
failing for the full-stream one when ``pi`` is more than a few points.
"""

from __future__ import annotations

import gzip
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from experiments.cam_jobs import duel_job
from fhew.logging_utils import load_json, save_json
from fhew.stats import holm, mean_ci, paired_test

NAME = "exp74_cam_real"
ALPHA = 0.1
GAMMA = 0.03
N_SEEDS = 30
HOLDOUT = 0.25
HOLDOUT_MIN = 12
BOX_DELTA = 0.05
BLE_SENSOR = (0.9, 0.01)
BLE_LINKS = 3
BLE_EVENTS = 400
DATA = Path(__file__).resolve().parent.parent / "data"
RFUAV_DIR = DATA / "rfuav_hops"
TAMPERE_DIR = DATA / "tampere" / "hops"
REFERENCE_ARM = "CaM robust"
A1_FLAG = 0.2                     # |lag-1 autocorrelation| above this is reported as large

BINARY = {"kind": "binary"}
ARMS = {
    "ideal (no blanking)": {},
    "naive": {"si": BINARY, "calibrate_on": "clean"},
    "look-through 1/5": {"look_through": 5, "calibrate_on": "look_through"},
    "IPW": {"si": BINARY, "calibrate_on": "ipw"},
    "CaM nominal": {"si": BINARY, "calibrate_on": "cam"},
    "CaM robust": {"si": BINARY, "calibrate_on": "cam", "cam_robust": True,
                   "robust_design": "corner"},
    "CaM oracle": {"si": BINARY, "calibrate_on": "cam"},
}
CAM_ARMS = ("CaM nominal", "CaM robust", "CaM oracle")
GROUPS = ("Tampere DJI (constant step)", "Mavic Pro (sweep)", "RFUAV DJI (changing tables)",
          "Futaba (affine)", "BLE CSA#2 (keyed)")
METRICS = ("coverage", "coverage_inband", "worst_window_coverage", "set_size",
           "band_share", "denied_frac", "cam_cs_violated", "cam_cs_violated_inband")
#: the paired-test family. ``denied_frac`` was added after the first full run (look-through's
#: coverage counts its silent slots, so denial is the metric that charges for them)
TESTED = ("coverage", "coverage_inband", "worst_window_coverage", "band_share", "denied_frac")


@dataclass
class Link:
    group: str
    name: str
    M: int
    tape: np.ndarray                                   # channel per slot, -1 = out of band
    masks: dict[str, np.ndarray] = field(default_factory=dict)  # condition -> detections
    simulated_sensor: tuple[float, float] | None = None  # BLE: detections drawn per seed
    #: BLE recorded: ``(channel, detected per slot)``, the sniffer's own column of the mask
    real_column: tuple[int, np.ndarray] | None = None


# ------------------------------------------------------------------ loading
def tampere_links() -> list[Link]:
    from fhew.recordings import HopRecording
    out = []
    for p in sorted(TAMPERE_DIR.glob("DJI_*.hops.json")):
        rec = HopRecording.load(p)
        if rec.problems():
            continue
        group = "Mavic Pro (sweep)" if "mavic_pro" in rec.name else "Tampere DJI (constant step)"
        mask = np.stack([o.detection_mask() for o in rec.observations()])
        out.append(Link(group, rec.name, rec.M, np.asarray(rec.reference(), np.int64),
                        {"native": mask}))
    return out


def rfuav_links() -> list[Link]:
    out = []
    for p in sorted(RFUAV_DIR.glob("*.json.gz")):
        rec = json.loads(gzip.decompress(p.read_bytes()))
        if rec.get("excluded"):
            continue
        model = rec["model"]
        if model.startswith("DJI"):
            group = "RFUAV DJI (changing tables)"
        elif model.startswith("FUTABA"):
            group = "Futaba (affine)"
        else:
            continue
        M, n = int(rec["M"]), int(rec["n_slots"])
        masks = {}
        for cond, s in rec["sensors"].items():
            m = np.zeros((n, M), dtype=bool)
            for t, hits in enumerate(s["hits"]):
                m[t, hits] = True
            masks[cond] = m
        out.append(Link(group, model, M, np.asarray(rec["true"], np.int64), masks))
    return out


def ble_links(n_links: int = BLE_LINKS, n_events: int = BLE_EVENTS) -> list[Link]:
    from experiments.ble_insectt import N_DATA_CHANNELS, csa2_channels
    rng = np.random.default_rng(74)
    chmap = (1 << N_DATA_CHANNELS) - 1
    out = []
    for i in range(n_links):
        aa = int(rng.integers(1, 2 ** 32))
        start = int(rng.integers(0, 65536 - n_events))
        tape = csa2_channels(aa, chmap, np.arange(start, start + n_events)).astype(np.int64)
        out.append(Link("BLE CSA#2 (keyed)", f"CSA#2 AA={aa:08x}", N_DATA_CHANNELS, tape,
                        {"simulated": None}, simulated_sensor=BLE_SENSOR))
    return out


#: InSecTT v1.1.1 (Zenodo record 7152044), the archive exp50 reads
INSECTT_MD5 = "7c3b781528f0c792df174dcf5838fb9b"
SNIFF_CHANNEL = 22


def ble_recorded_links(archive: str | Path, n_events: int = BLE_EVENTS) -> list[Link]:
    """The CSA#2 connections of the InSecTT capture, first ``n_events`` events each.

    The hop sequence is exp50's reconstruction from the channel-22 sightings (checked: it
    must explain at least 95 % of them). The detection mask's channel-22 column is the
    sniffer's own (real sightings, misses and strays); the other 36 channels were never
    recorded, so they are simulated at the connection's measured rates (``p_d`` on channel
    22 and strays per event).
    """
    from concurrent.futures import ProcessPoolExecutor

    from experiments import ble_insectt as B
    traces = B.load_traces(archive)
    with ProcessPoolExecutor() as pool:
        conns = list(pool.map(B.reconstruct, traces))
    out = []
    for c in conns:
        if c.csa != 2:
            continue
        seq = np.asarray(c.sequences()[0][1][:n_events], dtype=np.int64)
        idx = np.asarray(c.timing.n, dtype=np.int64)
        col = np.zeros(seq.size, dtype=bool)
        col[idx[idx < seq.size]] = True
        rates_ = (float(min(c.fit.p_d, 1.0)), float(c.fit.strays / c.n_events))
        out.append(Link("BLE CSA#2 (keyed)", f"BLE {c.trace.name}", B.N_DATA_CHANNELS, seq,
                        {"ch22 real": None}, simulated_sensor=rates_,
                        real_column=(SNIFF_CHANNEL, col)))
    return out


def load_links(groups=GROUPS, ble_data: str | Path | None = None) -> list[Link]:
    ble = ble_recorded_links(ble_data) if ble_data else ble_links()
    links = tampere_links() + rfuav_links() + ble
    return [lk for lk in links if lk.group in groups]


def link_mask(link: Link, tape: np.ndarray, cond: str, seed_index: int) -> np.ndarray:
    """The detection mask of one run: recorded, or simulated (BLE) with its real column."""
    if link.simulated_sensor is None:
        return link.masks[cond][:tape.size]
    rng = np.random.default_rng([74, seed_index, sum(map(ord, link.name))])
    mask = simulate_mask(tape, link.M, link.simulated_sensor, rng)
    if link.real_column is not None:
        ch, col = link.real_column
        mask[:, ch] = col[:tape.size]
    return mask


def simulate_mask(tape: np.ndarray, M: int, sensor, rng: np.random.Generator) -> np.ndarray:
    """Bernoulli detections (BLE control only): the hop at ``P_d``, others at ``P_fa``."""
    pd, pfa = sensor
    mask = rng.random((tape.size, M)) < pfa
    inb = np.flatnonzero(tape >= 0)
    mask[inb, tape[inb]] = rng.random(inb.size) < pd
    return mask


# --------------------------------------------------------------- sensor rates
def counts(tape: np.ndarray, mask: np.ndarray) -> dict:
    """Hits / in-band hops and false alarms / off-hop cells, against the reference."""
    inb = np.flatnonzero(tape >= 0)
    hits = int(mask[inb, tape[inb]].sum())
    fa = int(mask.sum()) - hits
    cells = int(mask.size) - inb.size
    return {"hits": hits, "hops": int(inb.size), "fa": fa, "cells": cells}


def rates(c: dict) -> tuple[float, float]:
    return (c["hits"] / c["hops"] if c["hops"] else float("nan"),
            c["fa"] / c["cells"] if c["cells"] else float("nan"))


def clopper_pearson(k: int, n: int, level: float) -> tuple[float, float]:
    from scipy import stats
    if n == 0:
        return 0.0, 1.0
    a = 1.0 - level
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def operating_point(p_d: float, p_fa: float) -> tuple[float, float]:
    """A valid believed point: ``1e-4 <= P_fa``, ``P_fa + 0.05 <= P_d <= 0.99``
    (``P_d < 1`` keeps a slot with no detection possible under every in-band hop)."""
    pfa = float(np.clip(p_fa, 1e-4, 0.5))
    return float(np.clip(p_d, pfa + 0.05, 0.99)), pfa


def sensor_box(c: dict, delta: float = BOX_DELTA) -> tuple[tuple, tuple]:
    """Proposition 14 box: per-parameter Clopper-Pearson at ``1 - delta/2``."""
    level = 1.0 - delta / 2
    pd_lo, pd_hi = clopper_pearson(c["hits"], c["hops"], level)
    fa_lo, fa_hi = clopper_pearson(c["fa"], c["cells"], level)
    pd_lo = max(pd_lo, fa_hi + 0.01)          # every corner a valid sensor (P_fa < P_d)
    return (pd_lo, max(pd_hi, pd_lo)), (fa_lo, fa_hi)


def split(n: int) -> int:
    """Length of the held-out stretch at the start of a recording."""
    return max(HOLDOUT_MIN, int(math.ceil(HOLDOUT * n)))


# ------------------------------------------------------------------ A1 check
def _lag1(x: np.ndarray) -> float:
    if x.size < 3 or np.std(x[:-1]) == 0 or np.std(x[1:]) == 0:
        return float("nan")
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def a1_check(tape: np.ndarray, mask: np.ndarray) -> dict:
    """Departures from A1 on one recording (truth = the reference)."""
    M = mask.shape[1]
    inb = tape >= 0
    hopmask = np.zeros_like(mask)
    hopmask[np.flatnonzero(inb), tape[inb]] = True
    fa = mask & ~hopmask
    miss = np.where(inb, ~mask[np.arange(tape.size), np.maximum(tape, 0)], False)
    both = inb[:-1] & inb[1:]
    m0, m1 = miss[:-1][both].astype(float), miss[1:][both].astype(float)
    miss_lag1 = (float(np.corrcoef(m0, m1)[0, 1])
                 if m0.size > 2 and m0.std() > 0 and m1.std() > 0 else float("nan"))
    p_fa = fa.sum() / max(1, (~hopmask).sum())
    prev = fa[:-1]
    persist = (float((prev & fa[1:]).sum() / prev.sum() / p_fa)
               if prev.sum() > 0 and p_fa > 0 else float("nan"))
    # leakage: false alarms within one channel of the hop, against A1's expectation
    near = np.zeros_like(mask)
    rows = np.flatnonzero(inb)
    for off in (-1, 1):
        cols = tape[inb] + off
        ok = (cols >= 0) & (cols < M)
        near[rows[ok], cols[ok]] = True
    n_fa = int(fa.sum())
    adj = float((fa & near).sum() / n_fa) if n_fa else float("nan")
    adj_iid = float(near.sum() / max(1, (~hopmask).sum()))
    return {"miss_rate": float(miss[inb].mean()) if inb.any() else float("nan"),
            "fa_rate": float(p_fa), "miss_lag1": miss_lag1,
            "fa_count_lag1": _lag1(fa.sum(1).astype(float)),
            "fa_persistence": persist, "adjacent_fa_share": adj,
            "adjacent_fa_share_iid": adj_iid, "n_fa": n_fa,
            "n_miss": int(miss.sum()), "n_hops": int(inb.sum())}


def exp64_reference(n: int = 200_000, seed: int = 64) -> dict:
    """Lag-1 autocorrelation of misses under exp64's Gilbert-Elliott sensor."""
    from experiments.exp64_robustness import _ge_mean_pd
    rng = np.random.default_rng(seed)
    p_g2b, p_b2g, pd_good, pd_bad = 0.15, 0.4, 0.95, 0.3
    bad = np.zeros(n, dtype=bool)
    u = rng.random(n)
    for t in range(1, n):
        bad[t] = (u[t] < p_g2b) if not bad[t - 1] else (u[t] >= p_b2g)
    miss = rng.random(n) >= np.where(bad, pd_bad, pd_good)
    return {"miss_lag1": _lag1(miss.astype(float)), "mean_p_d": _ge_mean_pd(pd_good, pd_bad),
            "p_g2b": p_g2b, "p_b2g": p_b2g, "p_d_good": pd_good, "p_d_bad": pd_bad}


# ---------------------------------------------------------------------- jobs
def _offsets(link: Link, n_eval: int, n_seeds: int) -> list[int]:
    rng = np.random.default_rng([74, n_eval, sum(map(ord, link.name))])
    perm = rng.permutation(n_eval)
    return [int(perm[i % n_eval]) for i in range(n_seeds)]


def unit_setup(link: Link, cond: str, seed_index: int, n_seeds: int,
               length: int | None = None) -> dict:
    """The held-out estimate, box, oracle and rotated engagement stretch of one run."""
    tape = link.tape if length is None else link.tape[:length]
    mask = link_mask(link, tape, cond, seed_index)
    h = split(tape.size)
    held = counts(tape[:h], mask[:h])
    ev_tape, ev_mask = tape[h:], mask[h:]
    off = _offsets(link, ev_tape.size, n_seeds)[seed_index]
    ev_tape, ev_mask = np.roll(ev_tape, -off), np.roll(ev_mask, -off, axis=0)
    point = rates(held)
    if not np.isfinite(point[0]):
        raise ValueError(f"{link.name}: no in-band hop in the held-out stretch")
    box = sensor_box(held)
    truth = rates(counts(ev_tape, ev_mask))
    inside = (box[0][0] <= truth[0] <= box[0][1]) and (box[1][0] <= truth[1] <= box[1][1])
    return {"tape": ev_tape, "mask": ev_mask, "held": held, "offset": off,
            "point": operating_point(*point), "box": box,
            "oracle": operating_point(*truth), "engagement_rates": truth,
            "box_contains_truth": bool(inside)}


def build_jobs(links: list[Link], n_seeds: int, length: int | None = None):
    jobs = []
    for lk in links:
        for cond in lk.masks:
            for s in range(n_seeds):
                u = unit_setup(lk, cond, s, n_seeds, length)
                base = {"tape": u["tape"].tolist(), "mask": u["mask"], "M": lk.M,
                        "alpha": ALPHA, "gamma": GAMMA, "window": int(u["tape"].size),
                        "seed": s}
                for arm, kw in ARMS.items():
                    job = {**base, **kw, "true_sensor": u["point"]}
                    if arm == "CaM robust":
                        job["robust_box"] = u["box"]
                    if arm == "CaM oracle":
                        job["true_sensor"] = u["oracle"]
                    jobs.append(((lk.group, lk.name, cond, arm, s), job))
    return jobs


def inband_fa_rate(tape: np.ndarray, mask: np.ndarray) -> float:
    """False alarms per off-hop cell on the slots whose reference hop is in band."""
    inb = tape >= 0
    hop = np.zeros_like(mask)
    hop[np.flatnonzero(inb), tape[inb]] = True
    return float((mask & ~hop)[inb].sum() / max(1, (~hop)[inb].sum()))


#: the follow-up (run after the first full run, with its prediction written first): on some
#: RFUAV links the slots the reference leaves empty still carry detections, which the oracle's
#: P_fa counts as false alarms. ``CaM oracle (in-band P_fa)`` measures P_fa on in-band slots.
FOLLOWUP_ARM = "CaM oracle (in-band P_fa)"
FOLLOWUP_PREDICTION = ("RFUAV DJI in-band bound violations fall from 78/450 (CaM oracle) to "
                       "at most the 5% level (<= 23/450); MINI4 PRO captured from 30/30 to "
                       "<= 2/30.")


def build_followup_jobs(links: list[Link], n_seeds: int):
    jobs = []
    for lk in links:
        if lk.simulated_sensor is not None or lk.group not in (
                "RFUAV DJI (changing tables)", "Futaba (affine)"):
            continue
        for cond in lk.masks:
            for s in range(n_seeds):
                u = unit_setup(lk, cond, s, n_seeds)
                sensor = operating_point(u["engagement_rates"][0],
                                         inband_fa_rate(u["tape"], u["mask"]))
                jobs.append(((lk.group, lk.name, cond, FOLLOWUP_ARM, s),
                             {"tape": u["tape"].tolist(), "mask": u["mask"], "M": lk.M,
                              "alpha": ALPHA, "gamma": GAMMA, "window": int(u["tape"].size),
                              "seed": s, "true_sensor": sensor, **ARMS["CaM oracle"]}))
    return jobs


def followup(results: dict, processes: int | None = None) -> dict:
    n_seeds = int(results["meta"]["n_seeds"])
    jobs = build_followup_jobs(load_links(), n_seeds)
    rows = run_all(jobs, processes)
    out: dict = {"prediction": FOLLOWUP_PREDICTION, "arm": FOLLOWUP_ARM, "units": {}}
    for (g, name, cond, arm, s), r in zip((k for k, _ in jobs), rows):
        keep = {k: (float(r[k]) if k in r else float("nan")) for k in KEEP}
        out["units"].setdefault(f"{name}|{cond}", {"group": g, "runs": []})["runs"].append(keep)
    for key, d in out["units"].items():
        d["mean"] = _unit_mean(d["runs"], results["links"][key.split("|")[0]]["M"])
        d["violated_inband"] = int(sum(r["cam_cs_violated_inband"] for r in d["runs"]))
    tot: dict = {}
    for d in out["units"].values():
        t = tot.setdefault(d["group"], {"violated_inband": 0, "n": 0})
        t["violated_inband"] += d["violated_inband"]
        t["n"] += len(d["runs"])
    out["totals"] = tot
    return out


def _cost(job: dict) -> float:
    slow = 2.5 if job.get("si") and job.get("calibrate_on") == "clean" else 1.0
    return len(job["tape"]) * (1.0 + job["M"] / 16.0) * slow


def run_all(jobs, processes: int | None = None) -> list[dict]:
    """Every job in one pool, costliest first; results in job order."""
    order = sorted(range(len(jobs)), key=lambda i: -_cost(jobs[i][1]))
    payload = [jobs[i][1] for i in order]
    if processes == 1:
        rows = [duel_job(j) for j in payload]
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes) as pool:
            rows = pool.map(duel_job, payload, chunksize=1)
    out: list[dict] = [{}] * len(jobs)
    for i, r in zip(order, rows):
        out[i] = r
    return out


# ------------------------------------------------------------------- reduce
KEEP = ("coverage", "coverage_inband", "oob_frac", "worst_window_coverage", "set_size",
        "denied_frac", "n_scored", "cam_cs_violated", "cam_cs_violated_inband",
        "cam_bound_final", "cam_mean_e_hat", "cam_true_miss_inband")


def _unit_mean(rows: list[dict], M: int) -> dict:
    out = {}
    for k in KEEP:
        v = np.array([float(r[k]) for r in rows if k in r], dtype=float)
        if v.size:
            out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    out["band_share"] = out["set_size"] / M
    out["n_runs"] = len(rows)
    return out


def _link_level(units: dict, links_meta: dict) -> dict:
    """``{link: {arm: metric means}}``, each link's conditions averaged."""
    per_link: dict = {}
    for (name, cond), arms in units.items():
        for arm, r in arms.items():
            per_link.setdefault(name, {}).setdefault(arm, []).append(r)
    return {name: {arm: {k: float(np.nanmean([r.get(k, np.nan) for r in rs]))
                         for k in METRICS}
                   for arm, rs in arms.items()}
            for name, arms in per_link.items()}


def summarise(results: dict) -> dict:
    meta = results["links"]
    units = {(u["link"], u["condition"]): u["arms"] for u in results["units"]}
    # per group x condition: mean over links with a bootstrap CI
    table: dict = {}
    for (name, cond), arms in units.items():
        g = meta[name]["group"]
        for arm, r in arms.items():
            table.setdefault(g, {}).setdefault(cond, {}).setdefault(arm, []).append(r)
    by_group = {g: {cond: {arm: {k: mean_ci([r[k] for r in rs if np.isfinite(r.get(k, np.nan))])
                                 for k in METRICS}
                           for arm, rs in arms.items()}
                       for cond, arms in conds.items()}
                for g, conds in table.items()}
    # recorded links only (BLE is simulated): link level, then paired tests vs CaM robust
    rec_units = {k: v for k, v in units.items() if meta[k[0]]["group"] != "BLE CSA#2 (keyed)"}
    links = _link_level(rec_units, meta)
    names = sorted(links)
    pooled = {arm: {k: mean_ci([links[n][arm][k] for n in names
                                if np.isfinite(links[n][arm][k])]) for k in METRICS}
              for arm in ARMS}
    tests = []
    for arm in ARMS:
        if arm == REFERENCE_ARM:
            continue
        for k in TESTED:
            a = [links[n][arm][k] for n in names]
            b = [links[n][REFERENCE_ARM][k] for n in names]
            t = paired_test(a, b)
            tests.append({"arm": arm, "metric": k, **t})
    adj = holm([t["p_wilcoxon"] if np.isfinite(t["p_wilcoxon"]) else 1.0 for t in tests])
    for t, p in zip(tests, adj):
        t["p_holm"] = float(p)
    # CS violations over runs, per arm, per group
    viol = {}
    for u in results["units"]:
        g = meta[u["link"]]["group"]
        for arm in CAM_ARMS:
            runs = u["runs"][arm]
            d = viol.setdefault(g, {}).setdefault(arm, {"full": 0, "inband": 0, "n": 0})
            d["full"] += int(sum(r["cam_cs_violated"] for r in runs))
            d["inband"] += int(sum(r["cam_cs_violated_inband"] for r in runs))
            d["n"] += len(runs)
    box_ok = {}
    for name, L in meta.items():
        for cond, c in L["conditions"].items():
            d = box_ok.setdefault(L["group"], {"inside": 0.0, "n": 0})
            d["inside"] += c["box_contains_truth"]
            d["n"] += 1
    return {"by_group": by_group, "pooled_recorded_links": pooled,
            "box_contains_engagement_rates": box_ok, "n_recorded_links":
            len(names), "tests_vs_" + REFERENCE_ARM.replace(" ", "_"): tests,
            "cs_violations": viol}


def compute(*, n_seeds: int = N_SEEDS, quick: bool = False, groups=GROUPS,
            processes: int | None = None, ble_data: str | Path | None = None, **_) -> dict:
    length = None
    if quick:
        n_seeds, length = 3, 200
    links = load_links(groups, ble_data)
    jobs = build_jobs(links, n_seeds, length)
    t0 = time.time()
    rows = run_all(jobs, processes)
    runs: dict = {}
    for (g, name, cond, arm, s), r in zip((k for k, _ in jobs), rows):
        keep = {k: (float(r[k]) if k in r else float("nan")) for k in KEEP}
        keep["seed"] = s
        runs.setdefault((name, cond), {}).setdefault(arm, []).append(keep)
    lmeta = {}
    for lk in links:
        tape = lk.tape if length is None else lk.tape[:length]
        h = split(tape.size)
        conds = {}
        for cond in lk.masks:
            u = unit_setup(lk, cond, 0, n_seeds, length)
            full_mask = link_mask(lk, tape, cond, 0)
            inside = [unit_setup(lk, cond, s, n_seeds, length)["box_contains_truth"]
                      for s in range(n_seeds)] if lk.simulated_sensor is not None else (
                [u["box_contains_truth"]] * n_seeds)
            conds[cond] = {"held_out": u["held"], "point": u["point"], "box": u["box"],
                           "oracle": u["oracle"], "engagement_rates": u["engagement_rates"],
                           "box_contains_truth": float(np.mean(inside)),
                           "a1": a1_check(tape, full_mask),
                           "simulated": lk.simulated_sensor is not None}
        lmeta[lk.name] = {"group": lk.group, "M": lk.M, "n_slots": int(tape.size),
                          "held_out_slots": h, "engagement_slots": int(tape.size - h),
                          "oob_frac": float(np.mean(tape[h:] < 0)), "conditions": conds}
    results = {
        "meta": {"alpha": ALPHA, "gamma": GAMMA, "n_seeds": n_seeds, "holdout": HOLDOUT,
                 "holdout_min": HOLDOUT_MIN, "box_delta": BOX_DELTA, "ble_sensor": BLE_SENSOR,
                 "arms": list(ARMS), "reference_arm": REFERENCE_ARM, "quick": quick,
                 "length_cap": length, "n_jobs": len(jobs), "a1_flag": A1_FLAG,
                 "ble_source": ble_source(ble_data),
                 "exp64_reference": exp64_reference()},
        "links": lmeta,
        "units": [{"link": name, "condition": cond,
                   "arms": {arm: _unit_mean(rs, lmeta[name]["M"]) for arm, rs in arms.items()},
                   "runs": arms}
                  for (name, cond), arms in runs.items()],
    }
    results["summary"] = summarise(results)
    results["meta"]["seconds"] = round(time.time() - t0, 1)
    return results


def ble_source(ble_data) -> dict:
    if not ble_data:
        return {"kind": "generated", "what": "CSA#2 rule, random access addresses, "
                f"simulated detector {BLE_SENSOR}, {BLE_LINKS} links of {BLE_EVENTS} events"}
    import hashlib
    md5 = hashlib.md5(Path(ble_data).read_bytes()).hexdigest()
    return {"kind": "recorded", "archive": Path(ble_data).name, "md5": md5,
            "md5_matches_zenodo": md5 == INSECTT_MD5,
            "what": "InSecTT BLE Channel Sniff Dataset v1.1.1 (Zenodo 7152044, CC-BY 4.0): "
                    f"the CSA#2 connections, first {BLE_EVENTS} events each; hops rebuilt "
                    f"from the channel-{SNIFF_CHANNEL} sightings (exp50); channel "
                    f"{SNIFF_CHANNEL} of the mask is the sniffer's, the other channels are "
                    "simulated at each connection's measured rates"}


def merge_group(results: dict, new: dict, group: str) -> dict:
    """Replace one link family of stored ``results`` with a fresh run of it."""
    keep = {n for n, L in results["links"].items() if L["group"] != group}
    results["links"] = {**{n: results["links"][n] for n in keep}, **new["links"]}
    results["units"] = ([u for u in results["units"] if u["link"] in keep]
                        + new["units"])
    results["meta"]["ble_source"] = new["meta"]["ble_source"]
    results["meta"].setdefault("reruns", []).append(
        {"group": group, "n_jobs": new["meta"]["n_jobs"], "seconds": new["meta"]["seconds"]})
    results["meta"]["n_jobs"] = int(results["meta"]["n_jobs"])
    results["summary"] = summarise(results)
    return results


# --------------------------------------------------------------------- plot
def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    P = style.PALETTE
    acol = {"ideal (no blanking)": P["grey"], "naive": P["vermillion"],
            "look-through 1/5": P["orange"], "IPW": P["purple"], "CaM nominal": P["sky"],
            "CaM robust": P["blue"], "CaM oracle": P["green"]}
    S = results["summary"]["by_group"]
    rows = [(g, c) for g in GROUPS if g in S for c in S[g]]
    labels = [f"{g.split(' (')[0]} | {c}" for g, c in rows]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    w = 0.8 / len(ARMS)
    for ax, key, xlabel, line in (
            (axes[0, 0], "coverage_inband", "in-band coverage (mean over links, 95% CI)",
             1 - ALPHA),
            (axes[0, 1], "band_share", "mean tones / channels", None),
            (axes[1, 0], "coverage", "full-stream coverage (out-of-band = miss)", 1 - ALPHA)):
        for i, arm in enumerate(ARMS):
            yy = y + (len(ARMS) / 2 - i - 0.5) * w
            m = [S[g][c][arm][key]["mean"] for g, c in rows]
            lo = [m_ - S[g][c][arm][key]["ci"][0] for m_, (g, c) in zip(m, rows)]
            hi = [S[g][c][arm][key]["ci"][1] - m_ for m_, (g, c) in zip(m, rows)]
            ax.errorbar(m, yy, xerr=[lo, hi], fmt="o", ms=3.5, color=acol[arm], lw=1,
                        label=arm)
        if line is not None:
            ax.axvline(line, color="k", ls=":", lw=1)
        ax.set_yticks(y, labels, fontsize=8)
        ax.set_xlabel(xlabel)
    axes[0, 0].set_title("A. Recorded hops and detections, blanking emulated")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    axes[0, 1].set_title("B. Tones")
    axes[1, 0].set_title("C. Full stream")
    # D: A1 -- miss autocorrelation vs CaM robust in-band coverage
    ax = axes[1, 1]
    gm = {"Tampere DJI (constant step)": "o", "Mavic Pro (sweep)": "D",
          "RFUAV DJI (changing tables)": "s", "Futaba (affine)": "^",
          "BLE CSA#2 (keyed)": "x"}
    for u in results["units"]:
        L = results["links"][u["link"]]
        a1 = L["conditions"][u["condition"]]["a1"]
        x = a1["miss_lag1"]
        if not np.isfinite(x):
            x = 0.0
        for arm, col in (("CaM nominal", P["sky"]), ("CaM robust", P["blue"])):
            ax.scatter(x, u["arms"][arm]["coverage_inband"], color=col,
                       marker=gm[L["group"]], s=24)
    ref = results["meta"]["exp64_reference"]["miss_lag1"]
    ax.axvline(ref, color=P["vermillion"], ls="--", lw=1,
               label=f"exp64 Gilbert-Elliott sensor ({ref:.2f})")
    ax.axhline(1 - ALPHA, color="k", ls=":", lw=1)
    h = [plt.Line2D([], [], color="k", marker=m, ls="") for m in gm.values()]
    h += [plt.Line2D([], [], color=P["sky"], marker="o", ls=""),
          plt.Line2D([], [], color=P["blue"], marker="o", ls=""),
          plt.Line2D([], [], color=P["vermillion"], ls="--")]
    ax.legend(h, [g.split(" (")[0] for g in gm] + ["CaM nominal", "CaM robust",
                                                     "exp64 bursty sensor"], fontsize=7)
    ax.set_xlabel("lag-1 autocorrelation of misses (0 where no miss)")
    ax.set_ylabel("in-band coverage")
    ax.set_title("D. Assumption A1: correlated misses")
    fig.tight_layout()
    return style.save(fig, path)


def _ci(d: dict, nd: int = 3) -> str:
    if not np.isfinite(d.get("mean", np.nan)):
        return "--"
    return f"{d['mean']:.{nd}f} [{d['ci'][0]:.{nd}f}, {d['ci'][1]:.{nd}f}]"


def report(results: dict) -> str:
    """Markdown tables, every number read from ``results`` (the run's JSON)."""
    m, S, L = results["meta"], results["summary"], results["links"]
    out = [f"<!-- generated by `python -m experiments.{NAME} --plot-only` from "
           f"results/{NAME}.json; do not edit by hand -->", "",
           f"{m['n_seeds']} start offsets per link and detector condition, alpha = "
           f"{m['alpha']}, gamma = {m['gamma']}, held-out share {m['holdout']} "
           f"(at least {m['holdout_min']} slots), box level 1 - {m['box_delta']}. "
           "Means over links with 95% bootstrap CIs.", "",
           f"BLE rows: {m.get('ble_source', {}).get('what', 'spec-generated CSA#2, simulated detector')}."
           + (f" Archive MD5 {m['ble_source']['md5']} (matches Zenodo: "
              f"{m['ble_source']['md5_matches_zenodo']})." if m.get('ble_source', {}).get('md5')
              else ""), ""]
    # 1. by group x condition
    out += ["### By link family and detector condition", "",
            "| Family | Detector | Arm | Links | In-band coverage | Full-stream coverage | "
            "Worst 50-slot | Tones / M | Bound violated (in-band) | Bound violated (full) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for g in GROUPS:
        for cond, arms in S["by_group"].get(g, {}).items():
            for arm, r in arms.items():
                cs_in = (f"{r['cam_cs_violated_inband']['mean']:.2f}" if arm in CAM_ARMS
                         else "--")
                cs = f"{r['cam_cs_violated']['mean']:.2f}" if arm in CAM_ARMS else "--"
                out.append(f"| {g} | {cond} | {arm} | {r['coverage']['n']} | "
                           f"{_ci(r['coverage_inband'])} | {_ci(r['coverage'])} | "
                           f"{_ci(r['worst_window_coverage'])} | {_ci(r['band_share'], 2)} | "
                           f"{cs_in} | {cs} |")
    # 2. pooled recorded links + tests
    P = S["pooled_recorded_links"]
    out += ["", f"### Recorded links pooled ({S['n_recorded_links']} links, RFUAV "
            "conditions averaged per link)", "",
            "| Arm | In-band coverage | Full-stream coverage | Worst 50-slot | Tones / M |",
            "|---|---|---|---|---|"]
    for arm, r in P.items():
        out.append(f"| {arm} | {_ci(r['coverage_inband'])} | {_ci(r['coverage'])} | "
                   f"{_ci(r['worst_window_coverage'])} | {_ci(r['band_share'], 2)} |")
    key = "tests_vs_" + REFERENCE_ARM.replace(" ", "_")
    out += ["", f"### Paired tests against {REFERENCE_ARM} (Wilcoxon over links, Holm over "
            f"all {len(S[key])} tests)", "",
            "| Arm | Metric | Arm minus CaM robust | 95% CI | p (Wilcoxon) | p (Holm) |",
            "|---|---|---|---|---|---|"]
    for t in S[key]:
        out.append(f"| {t['arm']} | {t['metric']} | {t['diff']:+.3f} | "
                   f"[{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] | {t['p_wilcoxon']:.3g} | "
                   f"{t['p_holm']:.3g} |")
    # 3. anytime-bound violations, counted over runs
    out += ["", "### Anytime-bound violations, counted over runs", "",
            "| Family | Arm | Runs | Violated, in-band miss rate | Violated, full-stream |",
            "|---|---|---|---|---|"]
    for g in GROUPS:
        for arm, d in S["cs_violations"].get(g, {}).items():
            out.append(f"| {g} | {arm} | {d['n']} | {d['inband']} | {d['full']} |")
    # 4. per link: estimates, box, A1, and the three CaM designs
    units = {(u["link"], u["condition"]): u["arms"] for u in results["units"]}
    out += ["", "### Per link", "",
            "| Family | Link | Detector | M | Engagement slots | Out-of-band | Held-out (P_d, P_fa) "
            "| Box | Engagement (P_d, P_fa) | Box holds it | Miss lag-1 | FA-count lag-1 | "
            "FA persistence | Adjacent FA (A1) | CaM nominal in-band cov | CaM robust "
            "in-band cov | CaM oracle in-band cov | Tones/M nominal, robust |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def f(x, nd=2):
        return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"

    for name, lk in L.items():
        for cond, c in lk["conditions"].items():
            a1, arms = c["a1"], units[(name, cond)]
            (pl, ph), (fl, fh) = c["box"]
            out.append(
                f"| {lk['group'].split(' (')[0]} | {name} | {cond} | {lk['M']} | "
                f"{lk['engagement_slots']} | {f(lk['oob_frac'])} | "
                f"({c['point'][0]:.3f}, {c['point'][1]:.4f}) | "
                f"[{pl:.2f}, {ph:.2f}] x [{fl:.4f}, {fh:.4f}] | "
                f"({c['engagement_rates'][0]:.3f}, {c['engagement_rates'][1]:.4f}) | "
                f"{f(c['box_contains_truth'])} | {f(a1['miss_lag1'])} | "
                f"{f(a1['fa_count_lag1'])} | {f(a1['fa_persistence'], 1)} | "
                f"{f(a1['adjacent_fa_share'])} ({f(a1['adjacent_fa_share_iid'])}) | "
                f"{f(arms['CaM nominal']['coverage_inband'], 3)} | "
                f"{f(arms['CaM robust']['coverage_inband'], 3)} | "
                f"{f(arms['CaM oracle']['coverage_inband'], 3)} | "
                f"{f(arms['CaM nominal']['band_share'])}, {f(arms['CaM robust']['band_share'])} |")
    F = results.get("followup_inband_fa")
    if F:
        out += ["", f"### Follow-up: {F['arm']}", "",
                "Run after the first full run, to test why CaM oracle failed on RFUAV DJI. "
                f"Prediction, written before it ran: {F['prediction']}", "",
                "| Link | Detector | Bound violated (in-band) | In-band coverage | Tones / M |",
                "|---|---|---|---|---|"]
        for key, d in F["units"].items():
            name, cond = key.split("|")
            out.append(f"| {name} | {cond} | {d['violated_inband']} / {len(d['runs'])} | "
                       f"{d['mean']['coverage_inband']:.3f} | {d['mean']['band_share']:.2f} |")
        out += [""] + [f"- {g}: {t['violated_inband']} of {t['n']} runs violated the in-band "
                       "bound." for g, t in F["totals"].items()]
    ref = m["exp64_reference"]
    out += ["", f"exp64's Gilbert-Elliott sensor (p_g2b = {ref['p_g2b']}, p_b2g = {ref['p_b2g']}, "
            f"P_d {ref['p_d_good']} / {ref['p_d_bad']}) has a miss lag-1 autocorrelation of "
            f"{ref['miss_lag1']:.2f}. 'FA persistence' is P(FA on j at t+1 | FA on j at t) / "
            "P(FA): 1 under A1. 'Adjacent FA' is the share of false alarms next to the hop, "
            "with its value under A1 in brackets.", ""]
    return "\n".join(out)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=N_SEEDS)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--processes", type=int, default=None)
    p.add_argument("--report", default=None, help="write the Markdown tables here")
    p.add_argument("--followup", action="store_true",
                   help="run the in-band P_fa follow-up on the stored results")
    p.add_argument("--ble-data", default=None,
                   help="InSecTT v1.1.1 zip (Zenodo 7152044): recorded CSA#2 links")
    p.add_argument("--merge-ble", action="store_true",
                   help="rerun only the BLE family and merge it into the stored results")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.merge_ble:
        g = "BLE CSA#2 (keyed)"
        results = load_json(jpath)
        new = compute(n_seeds=int(results["meta"]["n_seeds"]), groups=(g,),
                      processes=args.processes, ble_data=args.ble_data)
        results = merge_group(results, new, g)
        save_json(results, jpath)
    elif args.plot_only or args.followup:
        results = load_json(jpath)
        results["summary"] = summarise(results)   # re-derived from the stored runs
        if args.followup:
            t0 = time.time()
            results["followup_inband_fa"] = followup(results, args.processes)
            results["followup_inband_fa"]["seconds"] = round(time.time() - t0, 1)
        save_json(results, jpath)
    else:
        results = compute(n_seeds=args.n_seeds, quick=args.quick, processes=args.processes)
        save_json(results, jpath)
    if args.report:
        Path(args.report).write_text(report(results))
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig} ({results['meta'].get('seconds')} s)")
    S = results["summary"]
    for g, conds in S["by_group"].items():
        for cond, arms in conds.items():
            for arm, r in arms.items():
                print(f"  {g[:22]:22s} {cond:10s} {arm:20s} n={r['coverage']['n']:2d} "
                      f"cov={r['coverage']['mean']:.3f} cov_in={r['coverage_inband']['mean']:.3f}"
                      f" ww={r['worst_window_coverage']['mean']:.3f}"
                      f" tones/M={r['band_share']['mean']:.2f}"
                      + (f" csv_in={r['cam_cs_violated_inband']['mean']:.2f}"
                         f" csv={r['cam_cs_violated']['mean']:.2f}" if arm in CAM_ARMS else ""))
    key = "tests_vs_" + REFERENCE_ARM.replace(" ", "_")
    print(f"  paired vs {REFERENCE_ARM} over {S['n_recorded_links']} recorded links (Holm):")
    for t in S[key]:
        print(f"    {t['arm']:20s} {t['metric']:22s} diff={t['diff']:+.3f} "
              f"[{t['ci'][0]:+.3f},{t['ci'][1]:+.3f}] p_holm={t['p_holm']:.3g}")


if __name__ == "__main__":
    main()

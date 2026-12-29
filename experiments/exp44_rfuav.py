"""Experiment 44: OTS on real radios -- the RFUAV recordings.

Every other experiment draws its hop sequence from ``fhew.generators`` and its detections
from the sensor model. Here both come from over-the-air recordings of commercial drone
controllers (RFUAV, arXiv:2503.09033; 100 MS/s IQ), through :mod:`fhew.iq`:

1. the recording as captured gives the **reference** hop sequence and channel raster;
2. an energy detector on the raw samples, with white noise added down to a target SNR,
   gives the **observations** -- real interference, real video links, no simulated
   detections;
3. OTS and the baselines see only those observations; the reference scores them.

No ground truth exists for *which algorithm* a radio runs, so identification accuracy
cannot be measured. What can be checked is the dangerous error: a bank that declares an
exact algebraic break (LFSR, LCG, weak seed) and then fails to predict that radio.

Baselines are the ones a sceptic would reach for first. ``repeat`` predicts whatever came
``P`` slots ago, for the lag ``P <= 64`` that has matched best so far: it is the whole
story for a radio that cycles a fixed table, so OTS only earns its keep above it.
Several radios send a few bursts on each channel before moving, where ``stay`` (the last
channel again) already looks good; ``change`` therefore scores the subset of slots on
which the channel actually changes, where ``stay`` is always wrong.

``ots`` is given the sensor rates estimated from detection counts alone
(:func:`fhew.iq.calibrate_sensor`; the reference plays no part); ``ots_design`` is given
the detector's design point instead, which real interference makes wrong.

Two more checks need no algorithm ground truth either. :func:`structure` reads the
reference itself: its repeat period and the best exact affine rule ``x -> a x + c (mod
q)``, so a claimed algebraic break can be compared with what the radio does. The switch
panel runs :class:`~fhew.tracker.SwitchTracker` on the captured stream and compares its
alarms with :func:`pattern_breaks`, the slots where the reference's repeating table stops
holding.

The literature panel (:func:`literature_panel`) adds the hop predictors of the
FH-prediction papers (:mod:`experiments.rfuav_baselines`: TCN, TCN-GRU, CNN-LSTM with
transfer learning, CNN with temporal attention and a hop-index prior, a phase-space
Transformer, and Bluetooth LE parameter recovery) under those papers' protocol: train
on the first half of a recording, predict the second half.

Usage::

    python -m experiments.exp44_rfuav --extract DIR --model "FLYSKY FS I6X"  # unpacked RAR
    python -m experiments.exp44_rfuav                 # score data/rfuav_hops/*.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from experiments import rfuav_baselines as LB
from experiments import style
from experiments.exp23_prediction_baselines import PPM, Markov1
from fhew import iq as Q
from fhew.channels import ChannelSet
from fhew.config import build_bank, prediction_expert_specs
from fhew.conformal import ConformalChannelPredictor
from fhew.logging_utils import load_json, save_json
from fhew.metrics import bootstrap_ci
from fhew.predict import ChannelPredictor
from fhew.sensor import SensorModel
from fhew.tracker import (POWER_OF_TWO_FAMILIES, SwitchTracker, is_power_of_two,
                          tracker_bank_specs)

NAME = "exp44_rfuav"
HOPS_DIR = Path(__file__).resolve().parent.parent / "data" / "rfuav_hops"

FS = 100e6
#: sensor conditions: the recording as captured, and noise added until the detector's
#: textbook P_d on the radio's weakest fifth of hops falls to 0.9 and 0.3 (set per radio,
#: because the same SNR is easy for a wide signal and hard for a narrow one). The average
#: hop is stronger, so the measured P_d reported with every result is higher.
SENSORS = {"captured": None, "noisy": 0.9, "very_noisy": 0.3}
P_FA = 0.01                              # the detector's design point, per channel
INTEGRATE_S = 1e-3                       # sensing time: at most this much of the dwell
WINDOW = 120                             # slots per engagement, as in exp14
METHODS = ("ots", "ots_design", "repeat", "ppm", "markov1", "stay", "occupancy")


# ------------------------------------------------------------------ extraction
def pack_files(path: Path) -> list[Path]:
    """The one-second pieces of an unpacked recording that follow one another.

    RFUAV names them ``pack1_0-1s.iq``, ``pack1_1-2s.iq``, ...; an archive lists them
    alphabetically (``10-11s`` before ``2-3s``), so a partial download can have holes.
    """
    if path.is_file():
        return [path]
    pieces = {}
    for f in path.rglob("*.iq"):
        m = re.search(r"pack(\d+)_(\d+)-(\d+)s", f.name)
        if m:
            pieces[tuple(int(g) for g in m.groups())] = f
    out: list[Path] = []
    follow = None
    for (pack, a, b), f in sorted(pieces.items()):
        if out and (pack, a) != follow:
            break
        out.append(f)
        follow = (pack, b)
    return out


def extract(iq, model: str, *, nfft: int = 1024, avg: int = 5, max_bw_hz: float = 9e6,
            seed: int = 0) -> dict:
    """One recording -> its hop track, channel raster and detection masks (a small dict)."""
    sg = Q.spectrogram(iq, nfft=nfft, avg=avg)
    bursts = Q.find_bursts(sg, avg)
    track = Q.hop_track(bursts, max_bw_hz=max_bw_hz, df=sg.df)
    rec = {"model": model, "fs": iq.fs, "seconds": round(iq.duration, 3),
           "n_bursts": len(bursts), "n_hops": len(track)}
    if len(track) >= 20:
        track, clock = Q.settle(track)
        ras = Q.channelise(track.fc)
    if len(track) < 20 or ras.n_used < 3:
        rec["excluded"] = ("no frequency hopping on a regular clock found" if len(track) < 20
                           else "control bursts stay on one frequency")
        return rec
    slot, T = clock.slot, len(clock.t_slot)
    true = np.full(T, -1)
    true[slot] = ras.index
    bw, dwell = float(np.median(track.bw)), float(np.median(track.dur))
    floor = float(np.median(Q.noise_floor(sg.power, avg)))
    # The added noise is set from the *weakest* antenna of a two-antenna radio.
    ref_snr = float(np.percentile(track.snr_db, 20))
    integrate = min(INTEGRATE_S, 0.8 * dwell)
    rec.update({
        "n_hops": len(track), "n_slots": T, "track": track.info,
        "frame_ms": None if np.isnan(clock.frame_s) else round(clock.frame_s * 1e3, 4),
        "hops_per_frame": clock.per_frame, "t_slot": np.round(clock.t_slot, 6).tolist(),
        "true": true.tolist(), "M": ras.size, "channels_used": ras.n_used,
        "raster_mhz": None if np.isnan(ras.step) else round(ras.step / 1e6, 4),
        "raster_rms_khz": round(ras.rms_hz / 1e3, 1),
        "freqs_mhz": np.round(ras.freqs / 1e6, 3).tolist(),
        "bw_mhz": round(bw / 1e6, 3), "dwell_ms": round(dwell * 1e3, 3),
        "snr_db": {f"p{q}": round(float(np.percentile(track.snr_db, q)), 1)
                   for q in (20, 50, 80)}, "sensors": {}})
    seen = true >= 0
    n_dof = int(np.prod(Q.cell_dof(iq.fs, bw, integrate, nfft)))
    for name, target in SENSORS.items():
        snr = None if target is None else Q.snr_for_pd(target, n_dof, P_FA)
        E, n = Q.channel_energy(iq, clock.t_slot, ras.freqs, bw, integrate_s=integrate,
                                snr_db=snr, ref_snr_db=ref_snr, floor=floor, nfft=nfft,
                                offset_s=0.1 * dwell, rng=np.random.default_rng(seed))
        hit = Q.detect(E, n, p_fa=P_FA, freqs=ras.freqs, bw=bw)
        on = np.zeros_like(hit)
        on[np.nonzero(seen)[0], true[seen]] = True
        rec["sensors"][name] = {
            "snr_db": round(ref_snr if snr is None else snr, 2),
            "p_d": float(hit[on].mean()), "p_fa": float(hit[seen][~on[seen]].mean()),
            "p_d_design": 0.95 if target is None else target,
            "hits": [np.nonzero(h)[0].tolist() for h in hit]}
    return rec


def save_record(rec: dict, out: Path = HOPS_DIR) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / (rec["model"].lower().replace(" ", "_") + ".json.gz")
    path.write_bytes(gzip.compress(json.dumps(rec).encode(), mtime=0))
    return path


def load_records(path: Path = HOPS_DIR) -> list[dict]:
    return [json.loads(gzip.decompress(p.read_bytes())) for p in sorted(path.glob("*.json.gz"))]


# ------------------------------------------------------------------- baselines
class Occupancy:
    """Order-0: the channel used most often so far."""

    def __init__(self, M: int):
        self.M = M
        self.reset()

    def reset(self):
        self.n = np.ones(self.M)

    def observe(self, obs):
        if len(obs.detections) == 1:
            self.n[obs.detections[0].channel] += 1

    def predict(self):
        return self.n / self.n.sum()


class Stay:
    """The last channel seen, again."""

    def __init__(self, M: int):
        self.M = M
        self.reset()

    def reset(self):
        self.p = np.full(self.M, 1.0 / self.M)

    def observe(self, obs):
        if len(obs.detections) == 1:
            self.p = np.full(self.M, 1e-3)
            self.p[obs.detections[0].channel] = 1.0

    def predict(self):
        return self.p / self.p.sum()


class Repeat:
    """Whatever came ``P`` slots ago, for the lag that has matched best so far."""

    def __init__(self, M: int, max_lag: int = 64):
        self.M, self.L = M, max_lag
        self.reset()

    def reset(self):
        self.h: list[int] = []
        self.ok, self.n = np.zeros(self.L + 1), np.zeros(self.L + 1)

    def observe(self, obs):
        c = obs.detections[0].channel if len(obs.detections) == 1 else -1
        past = np.array(self.h[-self.L:][::-1])            # past[0] is one slot ago
        if c >= 0 and len(past):
            seen = past >= 0
            self.n[1:len(past) + 1] += seen
            self.ok[1:len(past) + 1] += seen & (past == c)
        self.h.append(c)

    def predict(self):
        rate = (self.ok + 0.5) / (self.n + 1.0 + 0.5 * self.M)   # shrunk towards chance
        p = np.full(self.M, 1e-3)
        for lag in np.argsort(-rate[1:], kind="stable") + 1:
            if lag <= len(self.h) and self.h[-lag] >= 0:
                p[self.h[-lag]] = 1.0
                break
        return p / p.sum()


# ------------------------------------------------------------------ evaluation
def _specs(M: int, fn) -> list:
    """A bank for ``M`` channels, without the register experts when M is not 2^k."""
    if is_power_of_two(M):
        return fn(M)
    if fn is tracker_bank_specs:
        return fn(M)
    return [s for s in fn(M) if s.family not in POWER_OF_TWO_FAMILIES]


def stream(rec: dict, sensor: str) -> tuple[np.ndarray, list]:
    """Reference channel per slot (-1 where the reference itself missed) and observations."""
    mask = np.zeros((rec["n_slots"], rec["M"]), dtype=bool)
    for s, h in enumerate(rec["sensors"][sensor]["hits"]):
        mask[s, h] = True
    return np.asarray(rec["true"]), Q.observations(mask)


def _score(step, predict, true, obs) -> dict:
    top1, top3, change = [], [], []
    for t in range(len(obs) - 1):
        step(obs[t])
        if true[t + 1] < 0:
            continue
        order = np.argsort(-np.asarray(predict()), kind="stable")
        top1.append(order[0] == true[t + 1])
        top3.append(true[t + 1] in order[:3])
        change.append(true[t] >= 0 and true[t] != true[t + 1])
    half = len(top1) // 2
    return {"top1": float(np.mean(top1)), "top3": float(np.mean(top3)),
            "steady": float(np.mean(top1[half:])),
            "change": float(np.mean(np.array(top1)[change])) if any(change) else float("nan")}


def score_record(rec: dict, sensor: str, *, window: int = WINDOW, max_windows: int = 6
                 ) -> dict:
    """OTS and the baselines on disjoint engagements of one recording."""
    M, ch = rec["M"], ChannelSet.of_size(rec["M"])
    true, obs = stream(rec, sensor)
    s = rec["sensors"][sensor]
    p_d, p_fa = Q.calibrate_sensor(np.stack([o.detection_mask() for o in obs]))
    model = SensorModel(p_d=p_d, p_fa=p_fa)
    window = min(window, len(obs))
    starts = range(0, len(obs) - window + 1, window)
    if len(starts) > max_windows:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_windows).astype(int)]
    ots, ots_design = (ChannelPredictor(ch, m, specs=_specs(M, prediction_expert_specs),
                                        horizon=window + 8)
                       for m in (model, SensorModel(p_d=s["p_d_design"], p_fa=P_FA)))
    base = {"repeat": Repeat(M), "ppm": PPM(M), "markov1": Markov1(M),
            "stay": Stay(M), "occupancy": Occupancy(M)}
    runs = {m: [] for m in METHODS}
    experts, ids, conf = [], [], []
    for a in starts:
        tw = true[a:a + window]
        ow = [type(o)(slot=i, detections=o.detections, n_channels=M)
              for i, o in enumerate(obs[a:a + window])]
        ots.reset()
        runs["ots"].append(_score(ots.observe, ots.predict_next, tw, ow))
        experts.append(ots.dominant_expert())
        ots_design.reset()
        runs["ots_design"].append(_score(ots_design.observe, ots_design.predict_next, tw, ow))
        for m, b in base.items():
            b.reset()
            runs[m].append(_score(b.observe, b.predict, tw, ow))
        ids.append(_identify(ch, model, tw, ow))
        cp = ConformalChannelPredictor(ots, alpha=0.1)
        conf.append(_coverage(cp, tw, ow))
    out = {"M": M, "n_windows": len(runs["ots"]), "chance": 1.0 / M,
           "p_d": s["p_d"], "p_fa": s["p_fa"], "p_d_est": p_d, "p_fa_est": p_fa, "experts": experts, "identification": ids,
           "conformal": {k: float(np.mean([c[k] for c in conf])) for k in conf[0]}}
    for m in METHODS:
        out[m] = {k: float(np.nanmean([r[k] for r in runs[m]])) for k in runs[m][0]}
        out[m]["top1_ci"] = [float(v) for v in bootstrap_ci([r["top1"] for r in runs[m]])[-2:]]
    return out


def _identify(ch, model, true, obs) -> dict:
    """What the identification bank declares, and whether that claim then predicts."""
    bank = build_bank(ch, len(obs) + 8, model, _specs(ch.size, tracker_bank_specs))
    hits = []
    for t, o in enumerate(obs):
        bank.update(o)
        if bank.declared and t + 1 < len(obs) and true[t + 1] >= 0:
            hits.append(int(np.argmax(bank.predict())) == true[t + 1])
    return {"declared": bank.declared_identity() if bank.declared else None,
            "slot": int(bank.tau_stop) if bank.declared else None,
            "top1_after": float(np.mean(hits)) if hits else None}


def _coverage(cp, true, obs) -> dict:
    cov, size = [], []
    cp.reset()
    for t in range(len(obs) - 1):
        cp.observe(obs[t])
        S = cp.prediction_set()
        if t >= 5 and true[t + 1] >= 0:
            cov.append(true[t + 1] in S)
            size.append(len(S))
        nxt = obs[t + 1].detections
        if len(nxt) == 1:
            cp.calibrate(nxt[0].channel in S)
    return {"coverage": float(np.mean(cov)), "size": float(np.mean(size))}


def pattern_breaks(true: np.ndarray, *, max_period: int = 64, min_run: int = 3
                   ) -> dict:
    """Where the reference stops repeating its own table.

    The period is the lag at which the sequence matches itself best (the shortest within
    one percent of the best). Mismatches at that lag are grouped (a gap longer than one
    period starts a new group); a group of ``min_run`` or more is a break, dated by its
    first mismatch.
    """
    x = np.asarray(true)
    rates = {}
    for P in range(1, min(max_period, len(x) // 3) + 1):
        m = (x[P:] >= 0) & (x[:-P] >= 0)
        if m.sum() > 2 * P:
            rates[P] = float((x[P:] == x[:-P])[m].mean())
    if not rates:
        return {"period": None, "match": None, "breaks": []}
    top = max(rates.values())
    P = min(p for p, r in rates.items() if r >= top - 0.01)
    bad = [t + P for t in np.nonzero((x[P:] != x[:-P]) & (x[P:] >= 0) & (x[:-P] >= 0))[0]]
    groups: list[list[int]] = []
    for b in bad:
        if groups and b - groups[-1][-1] <= P:
            groups[-1].append(int(b))
        else:
            groups.append([int(b)])
    return {"period": P, "match": rates[P],
            "breaks": [g[0] for g in groups if len(g) >= min_run]}


def structure(true: np.ndarray, M: int) -> dict:
    """The reference's own structure: repeat period and best exact affine rule."""
    x = np.asarray(true)
    a, b = x[:-1], x[1:]
    ok = (a >= 0) & (b >= 0)
    a, b = a[ok], b[ok]
    best = (0.0, 0, 0, 0)
    for q in range(max(3, M - 1), M + 3):
        for m in range(1, q):
            c = np.bincount((b - m * a) % q, minlength=q)
            k = int(c.argmax())
            best = max(best, (float(c[k] / len(a)), q, m, k))
    pb = pattern_breaks(x)
    return {"period": pb["period"], "period_match": pb["match"],
            "affine": {"share": best[0], "q": best[1], "a": best[2], "c": best[3]},
            "unused_channels": sorted(set(range(M)) - set(x[x >= 0].tolist()))}


def switch_panel(rec: dict, sensor: str = "captured", *, max_slots: int = 400,
                 tol: int = 6) -> dict:
    """SwitchTracker alarms against the reference's pattern breaks.

    An alarm *finds* a break when the start slot it estimates is within ``tol`` of it;
    an alarm that finds none is false.
    """
    true, obs = stream(rec, sensor)
    true, obs = true[:max_slots], obs[:max_slots]
    p_d, p_fa = Q.calibrate_sensor(np.stack([o.detection_mask() for o in obs]))
    tr = SwitchTracker(ChannelSet.of_size(rec["M"]), SensorModel(p_d=p_d, p_fa=p_fa),
                       horizon=len(obs) + 8)
    hits = []
    for t, o in enumerate(obs[:-1]):
        tr.observe(o)
        if true[t + 1] >= 0:
            hits.append(tr.predict_top1() == true[t + 1])
    breaks = pattern_breaks(true)["breaks"]
    starts = [s for _, s in tr.switches]
    found = [b for b in breaks if any(abs(s - b) <= tol for s in starts)]
    false = [s for s in starts if not any(abs(s - b) <= tol for b in breaks)]
    return {"n_slots": len(obs), "breaks": breaks, "alarms": [list(x) for x in tr.switches],
            "detected": len(found), "false_alarms": len(false),
            # hops from the reference break to the alarm being raised
            "delay": [int(min(d - b for d, st in tr.switches if abs(st - b) <= tol))
                      for b in found],
            "top1": float(np.mean(hits))}


#: methods of the literature panel, in plotting order
LIT_METHODS = ("ots", "tcn", "tcn_gru", "cnn_lstm", "cnn_attention", "transformer",
               "ble_recovery", "repeat", "ppm")


def _online(step, predict, obs, true, start: int) -> dict:
    """Run an online predictor over the whole stream; score the hops from ``start`` on."""
    ps, tg, prev = [], [], []
    for t in range(len(obs) - 1):
        step(obs[t])
        if t + 1 >= start and true[t + 1] >= 0:
            ps.append(np.asarray(predict(), dtype=float))
            tg.append(true[t + 1])
            prev.append(true[t])
    return LB.scores(np.array(ps), np.array(tg), np.array(prev))


def literature_panel(rec: dict, *, seeds=(0, 1, 2), steps: int = 400,
                     frac: float = 0.5) -> dict:
    """The literature's trained predictors against OTS on one radio's second half.

    The networks train on the first ``frac`` of the slots (inputs: the detection maps
    of every sensor condition; labels: the reference channels). OTS, BLE recovery and
    the counters run online over the whole stream without labels; OTS is told the
    sensor rates estimated from the first part's detection counts. Everything is scored
    on the same hops.
    """
    M = rec["M"]
    true = np.asarray(rec["true"])
    obs_by = {s: stream(rec, s)[1] for s in rec["sensors"]}
    masks = {s: np.stack([o.detection_mask() for o in obs]) for s, obs in obs_by.items()}
    split = LB.make_split(masks, true, frac=frac)
    start = int(len(true) * frac)
    out = {"n_slots": len(true), "split_slot": start, "sensors": {s: {} for s in masks},
           "train": {}}
    for name in LB.MODELS:
        r = LB.evaluate_trained(name, split, true, seeds=seeds, steps=steps)
        out["train"][name] = r["train"]
        for s, v in r["sensors"].items():
            out["sensors"][s][name] = v
    ch = ChannelSet.of_size(M)
    for s, obs in obs_by.items():
        p_d, p_fa = Q.calibrate_sensor(masks[s][:start])
        ots = ChannelPredictor(ch, SensorModel(p_d=p_d, p_fa=p_fa),
                               specs=_specs(M, prediction_expert_specs), horizon=len(obs) + 8)
        online = {"ots": (ots.observe, ots.predict_next)}
        for name, b in (("ble_recovery", LB.BLERecovery(M)), ("repeat", Repeat(M)),
                        ("ppm", PPM(M))):
            online[name] = (b.observe, b.predict)
        for name, (step, pred) in online.items():
            out["sensors"][s][name] = _online(step, pred, obs, true, start)
    return out


def score_record_job(job: tuple, max_windows: int) -> dict:
    return score_record(*job, max_windows=max_windows)


def compute(records: list[dict] | None = None, *, n_seeds: int | None = None,
            max_windows: int = 6, workers: int = 4) -> dict:
    """Score every recording; ``n_seeds`` (from ``run_all``) caps engagements at n/5.

    A quick run (two engagements) also trains the literature panel's networks with one
    seed and 200 steps instead of three seeds and 400.
    """
    records = load_records() if records is None else records
    if n_seeds is not None:
        max_windows = min(max_windows, max(2, n_seeds // 5))
    quick = max_windows <= 2
    lit_seeds, lit_steps = ((0,), 200) if quick else ((0, 1, 2), 400)
    used = [r for r in records if "excluded" not in r]
    jobs = [(r, s) for r in used for s in r["sensors"]]
    with ProcessPoolExecutor(workers) as pool:
        lit = pool.map(partial(literature_panel, seeds=lit_seeds, steps=lit_steps), used)
        scores = pool.map(partial(score_record_job, max_windows=max_windows), jobs)
        switch = pool.map(switch_panel, used)
        lit, scores, switch = list(lit), list(scores), list(switch)
    out = {r["model"]: {"excluded": r["excluded"], "n_bursts": r["n_bursts"]}
           for r in records if "excluded" in r}
    for r, sw, lt in zip(used, switch, lit):
        out[r["model"]] = {
            "meta": {k: r[k] for k in ("seconds", "n_hops", "n_slots", "M", "channels_used",
                                       "raster_mhz", "frame_ms", "hops_per_frame",
                                       "bw_mhz", "dwell_ms", "snr_db")},
            "structure": structure(np.asarray(r["true"]), r["M"]), "switch": sw,
            "literature": lt, "sensors": {}}
    for (r, s), v in zip(jobs, scores):
        out[r["model"]]["sensors"][s] = v
    return summarise({"models": out, "design_p_fa": P_FA, "window": WINDOW,
                      "max_windows": max_windows, "sensors": list(SENSORS)})


#: identification labels that assert an exact algebraic break
ALGEBRAIC = ("lfsr", "filtered_lfsr", "lcg", "lcg_full", "weak_seed")


def summarise(res: dict) -> dict:
    """Pooled numbers: OTS against the best baseline, and every algebraic claim's fate.

    A claim *holds* when the bank's own forecast after declaring is right on at least
    90% of the hops that follow; otherwise it is a dangerous false break.
    """
    rows, claims = [], {}
    for name, d in res["models"].items():
        for s, v in d.get("sensors", {}).items():
            base = max(("repeat", "ppm", "markov1", "stay", "occupancy"),
                       key=lambda m: v[m]["top1"])
            rows.append((s, v["ots"]["top1"] - v[base]["top1"]))
            for i in v["identification"]:
                if i["declared"] in ALGEBRAIC and i["top1_after"] is not None:
                    c = claims.setdefault(i["declared"], {"n": 0, "held": 0, "failed": []})
                    c["n"] += 1
                    if i["top1_after"] >= 0.9:
                        c["held"] += 1
                    else:
                        c["failed"].append([name, s, round(i["top1_after"], 3)])
    res["summary"] = {
        "ots_minus_best_baseline": {s: {"mean": float(np.mean([g for t, g in rows if t == s])),
                                        "min": float(np.min([g for t, g in rows if t == s])),
                                        "max": float(np.max([g for t, g in rows if t == s]))}
                                    for s in res["sensors"]},
        "algebraic_claims": claims}
    lit = {}
    for s in res["sensors"]:
        for grp, test in (("affine", lambda n: n.startswith(("FRSKY", "FUTABA"))),
                          ("table", lambda n: not n.startswith(("FRSKY", "FUTABA")))):
            vals = [d["literature"]["sensors"][s] for n, d in res["models"].items()
                    if "literature" in d and test(n)]
            if vals:
                lit.setdefault(s, {})[grp] = {
                    m: float(np.mean([v[m]["top1"] for v in vals])) for m in LIT_METHODS}
    res["summary"]["literature_top1"] = lit
    return res


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    models = {k: v for k, v in results["models"].items() if "sensors" in v}
    names = list(models)[::-1]
    y = np.arange(len(names))
    sensors = results["sensors"]
    titles = {"captured": "as captured", "noisy": "noisy (weak hops at $P_d$=0.9)",
              "very_noisy": "very noisy (weak hops at $P_d$=0.3)"}
    marks = (("ots", "OTS", "o", style.PALETTE["blue"]),
             ("repeat", "repeat best lag", "s", style.PALETTE["orange"]),
             ("ppm", "PPM-C", "^", style.PALETTE["green"]))
    fig = plt.figure(figsize=(13, 9.6))
    grid = fig.add_gridspec(2, len(sensors), height_ratios=[3.2, 1], hspace=0.32, wspace=0.08)
    for j, s in enumerate(sensors):
        ax = fig.add_subplot(grid[0, j])
        for i, n in enumerate(names):
            v = models[n]["sensors"][s]
            ax.plot([v["chance"]] * 2, [i - 0.3, i + 0.3], color=style.PALETTE["grey"], lw=1)
            for key, lab, mk, col in marks:
                ax.plot(v[key]["top1"], i, mk, color=col, ms=7, mec="white", mew=0.8,
                        label=lab if i == 0 else None, zorder=3)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_yticks(y, names if j == 0 else [])
        ax.set_title(titles.get(s, s), fontsize=11)
        ax.set_xlabel("next-hop top-1 accuracy")
        ax.grid(axis="y", alpha=0)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.55, 0.955), fontsize=10, handlelength=1)
    fig.suptitle("Next-hop prediction on 16 real drone controllers (RFUAV recordings)",
                 x=0.55, y=0.99, fontsize=12)
    ax.text(1.0, -0.13, "grey tick: chance 1/M", transform=ax.transAxes, ha="right",
            fontsize=9, color="0.35")
    # bottom: the switch tracker on the radio with the most pattern breaks
    name = max(models, key=lambda n: (len(models[n]["switch"]["breaks"]), n))
    sw = models[name]["switch"]
    rec = next((r for r in load_records() if r["model"] == name), None)
    ax = fig.add_subplot(grid[1, :])
    if rec is not None:
        x = np.asarray(rec["true"])[: sw["n_slots"]]
        t = np.nonzero(x >= 0)[0]
        ax.plot(t, x[t], ".", color="0.3", ms=4)
    for b in sw["breaks"]:
        ax.axvline(b, color=style.PALETTE["vermillion"], lw=1.2, ls="--")
    for d, st in sw["alarms"]:
        ax.plot(st, -1.2, "^", color=style.PALETTE["blue"], ms=8, clip_on=False)
    ax.set_xlim(0, sw["n_slots"])
    ax.set_xlabel("slot (hop)")
    ax.set_ylabel("channel")
    ax.grid(alpha=0)
    ax.set_title(f"{name}, captured: dashed = where its hop table changes (reference); "
                 f"triangles = switch-tracker alarms (dated start), {sw['detected']}/"
                 f"{len(sw['breaks'])} found, {sw['false_alarms']} false",
                 fontsize=10, loc="left")
    out = style.save(fig, path)
    if any("literature" in v for v in results["models"].values()):
        plot_literature(results, Path(path).with_name(Path(path).stem + "_literature.png"))
    return out


LIT_LABELS = {"ots": "OTS\n(no training)", "tcn": "TCN", "tcn_gru": "TCN-GRU",
              "cnn_lstm": "CNN-LSTM\n(transfer)", "cnn_attention": "CNN +\nattention",
              "transformer": "Transformer\n(phase space)", "ble_recovery": "BLE\nrecovery",
              "repeat": "repeat\nbest lag"}


def plot_literature(results: dict, path: str | Path) -> Path:
    """OTS against the literature's predictors on every radio's second half (heatmap)."""
    import matplotlib.pyplot as plt

    models = {k: v for k, v in results["models"].items() if "literature" in v}
    names = list(models)
    cols = [m for m in LIT_LABELS]
    sensors = results["sensors"]
    titles = {"captured": "as captured", "noisy": "noisy", "very_noisy": "very noisy"}
    affine = [n for n in names if n.startswith(("FRSKY", "FUTABA"))]
    table = [n for n in names if n not in affine]
    rows = names + ["mean: FrSky + Futaba", "mean: FlySky, DJI, Devo"]
    fig, axes = plt.subplots(1, len(sensors), figsize=(18, 8.6), sharey=True)
    for ax, s in zip(axes, sensors):
        val = {n: [models[n]["literature"]["sensors"][s][m]["top1"] for m in cols]
               for n in names}
        grid = np.array([val[n] for n in names]
                        + [np.mean([val[n] for n in affine], axis=0),
                           np.mean([val[n] for n in table], axis=0)])
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if grid[i, j] > 0.6 else "0.15",
                        fontweight="bold" if i >= len(names) else "normal")
        ax.axhline(len(names) - 0.5, color="white", lw=4)
        ax.set_xticks(range(len(cols)), [LIT_LABELS[m] for m in cols], fontsize=8)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(rows)), rows)
        ax.set_title(titles.get(s, s), fontsize=11, pad=34)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Next-hop top-1 on the second half of each recording. Trained networks "
                 "learn from the first half (labelled); OTS, BLE recovery and repeat run "
                 "online without labels", x=0.5, y=0.995, fontsize=11)
    fig.subplots_adjust(top=0.86, wspace=0.04, left=0.1, right=0.99, bottom=0.02)
    return style.save(fig, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extract", type=Path, help="unpacked recording (directory or .iq)")
    ap.add_argument("--model", help="model name for --extract")
    ap.add_argument("--fs", type=float, default=FS)
    ap.add_argument("--out", type=Path, default=HOPS_DIR)
    ap.add_argument("--quick", action="store_true", help="two engagements per recording")
    ap.add_argument("--plot-only", action="store_true", help="re-plot results/exp44_rfuav.json")
    args = ap.parse_args(argv)
    if args.extract:
        rec = extract(Q.IQFile(pack_files(args.extract), args.fs),
                      args.model or args.extract.name)
        print(save_record(rec, args.out), {
            k: v for k, v in rec.items() if k not in ("t_slot", "true", "sensors", "freqs_mhz")},
            {k: (round(v["p_d"], 3), round(v["p_fa"], 4), v["snr_db"])
             for k, v in rec.get("sensors", {}).items()})
        return
    ap_out = Path("results")
    if args.plot_only:
        res = summarise(load_json(ap_out / f"{NAME}.json"))
    else:
        res = compute(load_records(args.out), max_windows=2 if args.quick else 6)
        save_json(res, ap_out / f"{NAME}.json")
    print(plot(res, ap_out / "figures" / f"{NAME}.png"))
    for name, r in res["models"].items():
        if "excluded" in r:
            print(f"{name:16s} excluded: {r['excluded']}")
        for s, v in r.get("sensors", {}).items():
            print(f"{name:16s} {s:>10s} M={v['M']:2d} Pd={v['p_d']:.2f} Pfa={v['p_fa']:.3f} "
                  + " ".join(f"{m}={v[m]['top1']:.2f}" for m in METHODS))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()

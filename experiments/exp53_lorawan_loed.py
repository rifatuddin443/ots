"""Experiment 53: next-channel prediction on real LoRaWAN uplinks (LoED, nine London gateways).

The third real-data test with real losses after exp50 and exp51, and the first in
which the hopper is a whole population of commercial devices nobody configured for
the test. Every LoRaWAN end device picks the channel of each uplink itself; the LoED
gateways logged the device address, the frame counter FCnt and the channel of every
uplink they heard (Bhatia et al., Zenodo 4121430, CC-BY 4.0; loader
:mod:`experiments.lorawan_loed`).

One hop is one FCnt, so the stream is real at both ends: the channels are the logged
ones, and an FCnt that no gateway heard is a real miss. Each device is one observer
(its longest uninterrupted FCnt run), windows of ``WINDOW`` FCnts start from nothing,
and every call is scored only where the next FCnt was actually heard (the channel of a
missed uplink is unknown). ``top1_steady`` is the top-1 over the scored calls in the
window's second half. The sensor model gets each window's measured share of heard
FCnts as P_d and P_fa = 0 (every row passed the CRC).

Methods: exp50's ``proposed`` (Fixed-Share + universal predictor), ``id_only``,
exp23's Markov-1 and PPM-C, the identification bank (MSPRT, delta 0.05, with H_0) and
a **known-rule reference**: Semtech's LoRaMac-node stack picks
``enabledChannels[rand1() % n]`` with a 32-bit LCG, so its hops are fully determined
by a 32-bit state. ``rule`` recovers that state by exhaustive search from the first
``FIT_N`` heard uplinks of the window's first half, then calls every later uplink by
majority over the states still consistent with what it has heard (an 8-channel
device reveals only about one bit of the state per uplink, so a few states can
survive the fit). It
applies to a device only if the rule reproduced its uplinks at the start of its run
(with one or two draws of the generator per uplink, ``DRAWS``); otherwise the device
runs another stack and ``rule`` is reported as not applicable.

The literature panel (``--literature``) adds the trained hop predictors of
:mod:`experiments.rfuav_baselines` under exp51's protocol: one ``LIT_LEN``-FCnt
segment per device, trained on its first half (heard uplinks as input and label),
scored on the second half, with OTS, Markov-1, PPM-C and the rule run online over the
whole segment.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import exp23_prediction_baselines as E23
from experiments import lorawan_loed as L
from experiments import rfuav_baselines as LB
from experiments import style
from fhew.channels import ChannelSet
from fhew.config import build_bank, identification_bank_specs, prediction_expert_specs
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.sensor import Detection, Observation, SensorModel
from fhew.sim import Episode, run_bank

NAME = "exp53_lorawan_loed"

WINDOW = 400            # FCnts per episode
N_WINDOWS = 5           # episodes per device, spread over its run
N_DEVICES = 40          # devices, most heard uplinks first
MIN_OBS = 1200          # heard uplinks in the device's run
MIN_PD = 0.5            # share of its FCnts heard
FIT_N = 40              # heard uplinks the rule reference recovers the state from
DRAWS = (1, 2)          # generator draws per uplink the rule check tries
CHECK_N = 400           # heard uplinks the rule check must reproduce exactly
LCG_SEED_MAX = 256      # exp14's enumeration ranges
WEAK_KEYSPACE = 256
NULL_MARGIN = 0.5
#: the flexible catch-all predictors are part of the none-of-the-above floor, not
#: declarable families: a real keyed hopper leaves incidental low-order structure (a
#: PRNG's short-period low bits, AFH same-channel repeats) that they fit but did not
#: generate, so the bank would otherwise name one of them instead of abstaining.
FLOOR_FAMILIES = frozenset({"markov", "chaos"})       # abstention gate (see exp54): nats/clean-hop a soft family needs over H_0
NEEDS_POW2 = {"lfsr", "filtered_lfsr"}
METHODS = ("proposed", "id_only", "markov1", "ppm", "rule")


def _pow2(m: int) -> bool:
    return m & (m - 1) == 0


def pred_specs(M: int):
    return [s for s in prediction_expert_specs(M, lcg_seed_max=LCG_SEED_MAX,
                                               weak_keyspace=WEAK_KEYSPACE)
            if _pow2(M) or s.family not in NEEDS_POW2]


def id_only_specs(M: int):
    return [s for s in identification_bank_specs(M, lcg_seed_max=LCG_SEED_MAX,
                                                 weak_keyspace=WEAK_KEYSPACE)
            if _pow2(M) or s.family not in NEEDS_POW2]


def bank_specs(M: int):
    return [s for s in identification_bank_specs(M) if _pow2(M) or s.family not in NEEDS_POW2]


# ------------------------------------------------------------ devices
def device_streams(up: dict, n_devices: int = N_DEVICES, min_obs: int = MIN_OBS,
                   min_pd: float = MIN_PD) -> list[dict]:
    """Each device's longest FCnt run, as channel indices into its own channel list."""
    best: dict[int, L.Segment] = {}
    for s in L.segments(up):
        if s.dev not in best or s.k.size > best[s.dev].k.size:
            best[s.dev] = s
    keep = [s for s in best.values()
            if s.k.size >= min_obs and s.p_d >= min_pd and len(np.unique(s.ch)) >= 3]
    keep.sort(key=lambda s: -s.k.size)
    out = []
    for s in keep[:n_devices]:
        ids = L.device_channel_list(s.ch)
        pos = {int(c): i for i, c in enumerate(ids)}
        out.append({"name": f"{s.dev:08x}", "dev": s.dev, "fcnt0": s.fcnt0,
                    "k": s.k, "idx": np.array([pos[int(c)] for c in s.ch], dtype=np.int64),
                    "ids": ids.tolist(), "M": int(len(ids)), "sf": s.sf, "retx": s.retx,
                    "span": s.span, "p_d": s.p_d, "days": float((s.t[-1] - s.t[0]) / 86400)})
    return out


def _rule_predict(states: list[int], M: int, k: np.ndarray, q: int) -> np.ndarray:
    """Channel index at hop offsets ``k`` (majority over the surviving states)."""
    votes = np.stack([L.loramac_sequence(s, M, np.asarray(k) * q) for s in states])
    return np.array([np.bincount(v, minlength=M).argmax() for v in votes.T])


def online_vote(votes: np.ndarray, truth: np.ndarray, M: int) -> np.ndarray:
    """Call each hop by majority over the hypotheses still alive, then drop those the
    heard channel contradicts (all are kept if every one is contradicted, i.e. the
    rule broke). ``votes`` is (hypotheses, hops); returns the calls."""
    alive = np.ones(votes.shape[0], dtype=bool)
    calls = np.empty(votes.shape[1], dtype=np.int64)
    for j in range(votes.shape[1]):
        calls[j] = np.bincount(votes[alive, j], minlength=M).argmax()
        ok = alive & (votes[:, j] == truth[j])
        if ok.any():
            alive = ok
    return calls


def check_rule(dev: dict) -> dict:
    """Does the LoRaMac-node rule reproduce the device's first ``CHECK_N`` heard uplinks?"""
    k, idx, M = dev["k"], dev["idx"], dev["M"]
    t0 = time.perf_counter()
    tried = []
    for q in DRAWS:
        st = L.recover_state(k[:FIT_N] * q, idx[:FIT_N], M)
        if not st:
            tried.append({"draws": q, "states": 0})
            continue
        n = min(CHECK_N, k.size)
        match = float(np.mean(_rule_predict(st[:8], M, k[:n] - k[0], q) == idx[:n]))
        tried.append({"draws": q, "states": len(st), "match": match})
        if match >= 0.99:
            return {"name": dev["name"], "fits": True, "draws": q, "match": match,
                    "tried": tried, "seconds": time.perf_counter() - t0}
    return {"name": dev["name"], "fits": False, "draws": None, "tried": tried,
            "seconds": time.perf_counter() - t0}


# ------------------------------------------------------------- worker
_MODELS: dict = {}


def _models(M: int, p_d: float, window: int):
    key = (M, p_d, window)
    if key not in _MODELS:
        if len(_MODELS) >= 3:
            _MODELS.clear()
        ch = ChannelSet.of_size(M)
        sensor = SensorModel(p_d=p_d, p_fa=0.0)
        _MODELS[key] = (
            ch, sensor,
            ChannelPredictor(ch, sensor, specs=pred_specs(M), horizon=window + 8),
            ChannelPredictor(ch, sensor, specs=id_only_specs(M), horizon=window + 8),
            build_bank(ch, window, sensor, bank_specs(M), stopping={"kind": "msprt", "delta": 0.05},
                       null_margin=NULL_MARGIN, floor_families=FLOOR_FAMILIES),
        )
    return _MODELS[key]


def _observations(pairs, length: int, M: int):
    true = np.full(length, -1, dtype=np.int64)
    for off, c in pairs:
        true[int(off)] = int(c)
    obs = [Observation(t, (Detection(t, int(true[t])),) if true[t] >= 0 else (), M)
           for t in range(length)]
    return true, obs


def _score(hits: list, slots: list, half: int) -> dict:
    hits, slots = np.asarray(hits, dtype=float), np.asarray(slots)
    late = slots >= half
    return {"top1": float(hits.mean()) if hits.size else None,
            "top1_steady": float(hits[late].mean()) if late.any() else None,
            "n_scored": int(hits.size), "n_steady": int(late.sum())}


def _online_hits(model, true, obs, *, ots: bool):
    """Observe slot t, call slot t+1; keep the calls whose next uplink was heard."""
    model.reset()
    hits, slots = [], []
    for t in range(len(obs) - 1):
        model.observe(obs[t])
        if true[t + 1] < 0:
            continue
        p = model.predict_next() if ots else model.predict()
        hits.append(int(int(np.argmax(p)) == true[t + 1]))
        slots.append(t + 1)
    return hits, slots


def _rule_hits(true, q, M, half):
    """Recover the state from the first FIT_N heard uplinks before ``half``; call the rest."""
    heard = np.nonzero(true >= 0)[0]
    fit = heard[heard < half][:FIT_N]
    if fit.size < FIT_N:
        return None, {"fit": False, "reason": "too few heard uplinks in the first half"}
    states = L.recover_state(fit * q, true[fit], M)
    if not states:
        return None, {"fit": False, "reason": "no state reproduces the first half"}
    test = heard[heard > fit[-1]]
    votes = np.stack([L.loramac_sequence(s, M, (test - fit[0]) * q) for s in states])
    hits = (online_vote(votes, true[test], M) == true[test]).astype(int)
    return (hits.tolist(), test.tolist()), {"fit": True, "states": len(states)}


def run_task(task: dict) -> dict:
    W, M, half = task["window"], task["M"], task["window"] // 2
    ch, sensor, proposed, id_only, bank = _models(M, task["p_d"], W)
    true, obs = _observations(task["obs"], W, M)
    t0 = time.perf_counter()
    out = {k: task[k] for k in ("dev", "win", "k0")}
    out["n_heard"] = int((true >= 0).sum())
    h, s = _online_hits(proposed, true, obs, ots=True)
    out["proposed"] = {**_score(h, s, half), "dominant": proposed.dominant_expert()}
    out["id_only"] = _score(*_online_hits(id_only, true, obs, ots=True), half)
    out["markov1"] = _score(*_online_hits(E23.Markov1(M), true, obs, ots=False), half)
    out["ppm"] = _score(*_online_hits(E23.PPM(M), true, obs, ots=False), half)
    if task["draws"]:
        res, info = _rule_hits(true, task["draws"], M, half)
        out["rule"] = {**(_score(*res, half) if res else {"top1": None, "top1_steady": None}), **info}
    else:
        out["rule"] = {"top1": None, "top1_steady": None, "fit": False, "reason": "rule does not fit the device"}
    ep = Episode(true_label="lorawan", true_channels=np.maximum(true, 0), observations=obs,
                 window=W, channels=ch, p_d=sensor.p_d, p_fa=0.0, seed=0, target_label="unknown")
    r = run_bank(bank, ep, eval_nexthop=False)
    out["bank"] = {"decision": r.decision_label if r.declared else "unknown",
                   "declared": bool(r.declared), "tau": int(r.tau_stop)}
    out["seconds"] = time.perf_counter() - t0
    return out


# --------------------------------------------------------- literature panel
LIT_LEN = 2000
LIT_DEVICES = 12
LIT_SEEDS = (0, 1, 2)
LIT_STEPS = 400
LIT_METHODS = ("ots", "rule", "tcn", "tcn_gru", "cnn_lstm", "cnn_attention", "transformer",
               "ppm", "markov1")


def literature_task(task: dict) -> dict:
    Lh, M = task["length"], task["M"]
    true, obs = _observations(task["obs"], Lh, M)
    start = Lh // 2
    masks = np.zeros((Lh, M), dtype=bool)
    masks[true >= 0, true[true >= 0]] = True
    t0 = time.perf_counter()
    out = {k: task[k] for k in ("dev", "k0", "length", "seeds", "steps", "M")}
    out["n_heard"] = int((true >= 0).sum())
    split = LB.make_split({"real": masks}, true, frac=0.5)
    res, train = {}, {}
    for name in LB.MODELS:
        r = LB.evaluate_trained(name, split, true, seeds=task["seeds"], steps=task["steps"])
        res[name] = r["sensors"]["real"]
        train[name] = r["train"]
    tgt = np.nonzero(true >= 0)[0]
    tgt = tgt[tgt >= start]
    p_d = max(float((true[:start] >= 0).mean()), 1e-3)

    def online(model, ots):
        ps = {}
        model.reset()
        for t in range(Lh - 1):
            model.observe(obs[t])
            if t + 1 >= start and true[t + 1] >= 0:
                ps[t + 1] = np.asarray(model.predict_next() if ots else model.predict(), dtype=float)
        return LB.scores(np.array([ps[t] for t in tgt]), true[tgt], true[tgt - 1])

    res["ots"] = online(ChannelPredictor(ChannelSet.of_size(M), SensorModel(p_d=p_d, p_fa=0.0),
                                         specs=pred_specs(M), horizon=Lh + 8), True)
    res["ppm"] = online(E23.PPM(M), False)
    res["markov1"] = online(E23.Markov1(M), False)
    if task["draws"]:
        r, info = _rule_hits(true, task["draws"], M, start)
        if r:
            hits = dict(zip(r[1], r[0]))
            res["rule"] = {"top1": float(np.mean([hits[t] for t in tgt if t in hits])),
                           "n": int(sum(t in hits for t in tgt))}
    out.update(results=res, train=train, p_d_train=p_d, seconds=time.perf_counter() - t0)
    return out


def literature_tasks(devs, rules, n_devices=LIT_DEVICES, seeds=LIT_SEEDS, steps=LIT_STEPS):
    """One LIT_LEN-FCnt segment from the middle of each device's run; every other device
    by heard uplinks, so 3- and 8-channel devices and both stacks are represented."""
    tasks = []
    for d in devs[::max(1, len(devs) // n_devices)][:n_devices]:
        if d["span"] < LIT_LEN:
            continue
        k0 = (d["span"] - LIT_LEN) // 2
        a, b = np.searchsorted(d["k"], [k0, k0 + LIT_LEN])
        tasks.append({"dev": d["name"], "k0": int(k0), "length": LIT_LEN, "M": d["M"],
                      "obs": list(zip((d["k"][a:b] - k0).tolist(), d["idx"][a:b].tolist())),
                      "draws": rules[d["name"]]["draws"], "seeds": tuple(seeds), "steps": steps})
    return tasks


def summarise_literature(rows):
    per = {r["dev"]: {**{m: r["results"].get(m) for m in LIT_METHODS}, "n_heard": r["n_heard"],
                      "M": r["M"]} for r in rows}
    groups = {}
    for key, sel in (("all", lambda r: True), ("3ch", lambda r: r["M"] == 3), ("8ch", lambda r: r["M"] == 8)):
        rs = [r for r in rows if sel(r)]
        if rs:
            groups[key] = {m: _mean([r["results"][m]["top1"] for r in rs if r["results"].get(m)])
                           for m in LIT_METHODS}
            groups[key]["devices"] = len(rs)
    return {"meta": {"length": LIT_LEN, "train_frac": 0.5, "seeds": list(rows[0]["seeds"]),
                     "steps": rows[0]["steps"],
                     "metric": "next-channel top-1 on the heard uplinks of each segment's second half",
                     "runtime_s_per_segment": float(np.mean([r["seconds"] for r in rows]))},
            "results": per, "groups": groups,
            "segments": [{k: v for k, v in r.items() if k != "train"} for r in rows]}


# --------------------------------------------------------------- experiment
def _mean(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return float(np.mean(vals)) if vals else None


def compute(data, *, cache=None, workers=None, n_devices=N_DEVICES, n_windows=N_WINDOWS,
            window=WINDOW, literature=False, lit_devices=LIT_DEVICES, lit_seeds=LIT_SEEDS,
            lit_steps=LIT_STEPS, skip_main=False) -> dict:
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    up = L.load_uplinks(data, cache=cache)
    print(f"[{NAME}] {len(up['dev']):,} distinct data uplinks ({time.time() - t0:.0f}s)")
    devs = device_streams(up, n_devices)
    print(f"[{NAME}] {len(devs)} devices; checking the LoRaMac-node rule on {workers} workers")
    with ProcessPoolExecutor(workers) as pool:
        rules = {r["name"]: r for r in pool.map(check_rule, devs)}
    print(f"[{NAME}] rule fits {sum(r['fits'] for r in rules.values())} of {len(devs)} devices")
    lit = None
    if literature:
        lt = literature_tasks(devs, rules, lit_devices, lit_seeds, lit_steps)
        print(f"[{NAME}] literature panel: {len(lt)} segments")
        with ProcessPoolExecutor(workers) as pool:
            lit = summarise_literature(list(pool.map(literature_task, lt)))
        if skip_main:
            return {"literature": lit}
    tasks, records = [], {}
    for d in devs:
        starts = np.linspace(0, d["span"] - window, n_windows).astype(np.int64)
        for w, k0 in enumerate(starts):
            a, b = np.searchsorted(d["k"], [k0, k0 + window])
            pairs = list(zip((d["k"][a:b] - k0).tolist(), d["idx"][a:b].tolist()))
            tasks.append({"dev": d["name"], "win": w, "k0": int(k0), "window": window, "M": d["M"],
                          "p_d": round(max(len(pairs) / window, 0.01), 2), "obs": pairs,
                          "draws": rules[d["name"]]["draws"]})
        records[d["name"]] = {k: d[k] for k in ("name", "ids", "M", "sf", "retx", "span", "p_d",
                                                "days", "fcnt0")}
        records[d["name"]]["heard"] = int(d["k"].size)
        records[d["name"]]["rule"] = rules[d["name"]]
        records[d["name"]]["same_as_last"] = float(np.mean(
            d["idx"][1:][np.diff(d["k"]) == 1] == d["idx"][:-1][np.diff(d["k"]) == 1]))
    tasks.sort(key=lambda t: (t["M"], t["p_d"]))
    print(f"[{NAME}] {len(tasks)} episodes on {workers} workers")
    t1 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(run_task, tasks, chunksize=2))
    print(f"[{NAME}] episodes done in {time.time() - t1:.0f}s")
    out = summarise(records, results, window)
    if lit is not None:
        out["literature"] = lit
    return out


def summarise(records, results, window) -> dict:
    by = {}
    for r in results:
        by.setdefault(r["dev"], []).append(r)
    per = {}
    for name, rows in by.items():
        agg = {m: {k: _mean([r[m][k] for r in rows]) for k in ("top1", "top1_steady")} for m in METHODS}
        agg["rule"]["fit_windows"] = int(sum(r["rule"].get("fit", False) for r in rows))
        agg["proposed"]["dominant"] = dict(Counter(r["proposed"]["dominant"] for r in rows))
        agg["bank"] = {"decisions": dict(Counter(r["bank"]["decision"] for r in rows)),
                       "declared_frac": float(np.mean([r["bank"]["declared"] for r in rows]))}
        agg["chance"] = 1.0 / records[name]["M"]
        agg["episodes"] = len(rows)
        agg["heard_per_window"] = float(np.mean([r["n_heard"] for r in rows]))
        per[name] = agg

    def group(sel):
        names = [n for n in per if sel(records[n])]
        if not names:
            return None
        g = {m: {k: _mean([per[n][m][k] for n in names]) for k in ("top1", "top1_steady")} for m in METHODS}
        g["chance"] = _mean([per[n]["chance"] for n in names])
        g["devices"] = len(names)
        dec = Counter()
        for n in names:
            dec.update(per[n]["bank"]["decisions"])
        g["bank_decisions"] = dict(dec)
        return g

    groups = {"all": group(lambda r: True),
              "3 channels": group(lambda r: r["M"] == 3),
              "8 channels": group(lambda r: r["M"] == 8),
              "LoRaMac-node rule fits": group(lambda r: r["rule"]["fits"]),
              "another stack": group(lambda r: not r["rule"]["fits"])}
    return {
        "meta": {
            "dataset": "LoED: The LoRaWAN at the Edge Dataset (Bhatia et al., Zenodo 4121430, "
                       "CC-BY 4.0), nine gateways in central London",
            "window": window, "fit_n": FIT_N, "draws_tried": list(DRAWS), "check_n": CHECK_N,
            "metric": "next-channel top-1 on heard uplinks (steady: the window's second half)",
            "chance": "1 / channels the device used",
            "runtime_s_per_episode": float(np.mean([r["seconds"] for r in results])),
        },
        "devices": records,
        "results": per,
        "groups": {k: v for k, v in groups.items() if v is not None},
    }


# --------------------------------------------------------------------- plot
COLORS = {"proposed": style.PALETTE["blue"], "id_only": style.PALETTE["orange"],
          "markov1": style.PALETTE["green"], "ppm": style.PALETTE["purple"], "rule": "#222222"}
MARKERS = {"proposed": "o", "id_only": "s", "markov1": "^", "ppm": "D", "rule": "*"}
NAMES = {"proposed": "proposed (+ universal)", "id_only": "bank only", "markov1": "Markov-1",
         "ppm": "PPM-C", "rule": "known rule (LoRaMac-node state recovered)"}


def plot(results: dict, path) -> Path:
    import matplotlib.pyplot as plt

    res, recs = results["results"], results["devices"]
    names = sorted(res, key=lambda n: (recs[n]["M"], not recs[n]["rule"]["fits"], -recs[n]["heard"]))
    fig, ax = plt.subplots(figsize=(10.5, 0.27 * len(names) + 2.2))
    y = np.arange(len(names))[::-1].astype(float)
    offs = dict(zip(METHODS, (0.28, 0.14, 0.0, -0.14, -0.28)))
    for yi, n in zip(y, names):
        ax.plot([res[n]["chance"]] * 2, [yi - 0.4, yi + 0.4], color=style.PALETTE["grey"], lw=2)
        for m in METHODS:
            v = res[n][m]["top1_steady"]
            if v is not None:
                ax.plot(v, yi + offs[m], MARKERS[m], color=COLORS[m], ms=9 if m == "rule" else 6,
                        mec="white", mew=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}  {recs[n]['M']} ch, P_d {recs[n]['p_d']:.2f}"
                        f"{'  (rule fits)' if recs[n]['rule']['fits'] else ''}" for n in names], fontsize=7.5)
    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(y[-1] - 0.7, y[0] + 0.7)
    ax.set_xlabel(f"next-channel top-1 on heard uplinks, second half of {results['meta']['window']}-FCnt windows")
    ax.set_title(f"Real LoRaWAN uplinks (LoED): {len(names)} devices", loc="left")
    handles = [plt.Line2D([], [], ls="", marker=MARKERS[m], color=COLORS[m], ms=7, label=NAMES[m]) for m in METHODS]
    handles.append(plt.Line2D([], [], color=style.PALETTE["grey"], lw=2, label="chance (1 / channels used)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return style.save(fig, path)


def report(results: dict) -> None:
    head = " ".join(f"{m[:8]:>8s}" for m in METHODS)
    print(f"\n  {'device':10s} {'M':>2s} {'P_d':>5s} {'heard':>6s} {'rule':>7s} | {head} {'chance':>7s} | bank")
    for n, rec in sorted(results["devices"].items(), key=lambda x: (x[1]["M"], -x[1]["heard"])):
        a = results["results"][n]
        vals = " ".join(f"{a[m]['top1_steady']:8.3f}" if a[m]["top1_steady"] is not None else f"{'-':>8s}"
                        for m in METHODS)
        rule = f"q={rec['rule']['draws']}" if rec["rule"]["fits"] else "no"
        print(f"  {n:10s} {rec['M']:2d} {rec['p_d']:5.2f} {rec['heard']:6d} {rule:>7s} | {vals} "
              f"{a['chance']:7.3f} | {a['bank']['decisions']}")
    print()
    for g, v in results["groups"].items():
        vals = "  ".join(f"{m} {v[m]['top1_steady']:.3f}" if v[m]["top1_steady"] is not None else f"{m} -"
                         for m in METHODS)
        print(f"  {g:24s} ({v['devices']:2d})  {vals}  chance {v['chance']:.3f}  bank {v['bank_decisions']}")


def report_literature(results: dict) -> None:
    lit = results["literature"]
    head = " ".join(f"{m[:9]:>9s}" for m in LIT_METHODS)
    print(f"\n  literature panel (top-1, second half)\n  {'device':10s} {'M':>2s} | {head}")
    for n, a in lit["results"].items():
        vals = " ".join(f"{a[m]['top1']:9.3f}" if a.get(m) else f"{'-':>9s}" for m in LIT_METHODS)
        print(f"  {n:10s} {a['M']:2d} | {vals}")
    for g, v in lit["groups"].items():
        print(f"  {g:13s} | " + " ".join(f"{v[m]:9.3f}" if v[m] is not None else f"{'-':>9s}"
                                         for m in LIT_METHODS))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", help="LoED_LoRaWAN_at_edge_dataset.zip (Zenodo 4121430)")
    p.add_argument("--cache", default=str(C.RESULTS_DIR / "cache" / "loed_uplinks.npz"))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--n-devices", type=int, default=N_DEVICES)
    p.add_argument("--n-windows", type=int, default=N_WINDOWS)
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--literature", action="store_true")
    p.add_argument("--literature-only", action="store_true")
    p.add_argument("--lit-devices", type=int, default=LIT_DEVICES)
    p.add_argument("--lit-seeds", type=int, default=len(LIT_SEEDS))
    p.add_argument("--lit-steps", type=int, default=LIT_STEPS)
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        if not args.data and not Path(args.cache).exists():
            p.error("--data is required unless the cache exists or --plot-only")
        results = compute(args.data, cache=args.cache, workers=args.workers, n_devices=args.n_devices,
                          n_windows=args.n_windows, literature=args.literature or args.literature_only,
                          lit_devices=args.lit_devices, lit_seeds=tuple(range(args.lit_seeds)),
                          lit_steps=args.lit_steps, skip_main=args.literature_only)
        if args.literature_only:
            results = {**(load_json(jpath) if jpath.exists() else {}), **results}
        save_json(results, jpath)
    if "results" in results:
        fig = plot(results, C.FIG_DIR / f"{NAME}.png")
        print(f"[{NAME}] wrote {jpath} and {fig}")
        report(results)
    if "literature" in results:
        report_literature(results)


if __name__ == "__main__":
    main()

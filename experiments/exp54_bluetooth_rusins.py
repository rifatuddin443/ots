"""Experiment 54: next-channel prediction on real classic-Bluetooth hopping, every hop observed.

The fix for exp50's main limit. exp50's BLE hops were rebuilt from a sniffer parked
on one channel, so they followed the channel-selection rule by construction. Here a
wideband receiver saw the whole band (Rusins et al., Data 2024; loader
:mod:`experiments.bt_rusins`): each detection's channel is its measured frequency and
its slot its measured start time, for 113 real BR/EDR piconets between a Samsung
Galaxy S20 FE and 32 wearables (headphones, earbuds, watches), recorded in an
RF-isolated room while they paired, streamed audio or synced, and disconnected.

Classic Bluetooth hops every 625 us slot by a keyed rule: the basic hop-selection
kernel of the master's address and its 27-bit clock (plus, once adaptive hopping is
on, the slave reusing the master's channel). The bank has no expert for it, so this is
a zero-shot test on an unseen keyed hopper, like exp50's CSA#2, but with real hops.

Ground truth is checked, not assumed: for every piconet whose master address the
metadata gives, :func:`experiments.bt_rusins.recover_rule` searches the 2^27 master
clocks and reports the share of detections the standard rule explains, and
:func:`experiments.bt_rusins.afh_switch` where the piconet switched to adaptive
hopping.

Each piconet is one observer: windows of ``WINDOW`` slots inside its active span,
starting from nothing; a call is scored only where the next slot holds exactly one
detection (a slot with no packet has no observable channel). ``top1_steady`` is the
top-1 over the scored calls in the window's second half. The sensor model gets the
window's share of occupied slots as P_d, the share of extra detections as P_fa, and
the 15 channels the recording never covers as blanked. Methods are exp53's:
``proposed``, ``id_only``, Markov-1, PPM-C, the identification bank, and the known-rule
reference ``rule`` (master address from the metadata, rule mode from the whole
piconet, clock searched on ``FIT_N`` detections spread over the window's first half,
the clocks that fit filtered online as the second half is heard).
Chance is 1/64, the channels the receiver can see.
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments import bt_rusins as B
from experiments import common as C
from experiments import exp23_prediction_baselines as E23
from experiments.exp53_lorawan_loed import online_vote
from experiments import rfuav_baselines as LB
from experiments import style
from fhew.channels import ChannelSet
from fhew.config import build_bank, identification_bank_specs, prediction_expert_specs
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.sensor import Detection, Observation, SensorModel
from fhew.sim import Episode, run_bank

NAME = "exp54_bluetooth_rusins"

M = B.N_CHANNELS
WINDOW = 800            # slots per episode (0.5 s)
N_WINDOWS = 3           # episodes per piconet
MIN_SLOTS = 300         # occupied slots for a piconet to count
MIN_DET = 80            # single-detection slots a window needs
FIT_N = 16              # detections the rule reference searches the clock on
RULE_MIN = 0.8          # the rule reference runs where the piconet-level fit explains this much
LCG_SEED_MAX = 256
WEAK_KEYSPACE = 256
NEEDS_POW2 = {"lfsr", "filtered_lfsr"}
METHODS = ("proposed", "id_only", "markov1", "ppm", "rule")
#: abstention gate: a soft family must beat the H_0 floor by this many nats per clean hop
#: before the bank declares it. Calibrated below the per-hop edge of a genuine chaotic
#: source (>= 0.68) and well above the overfit a flexible family gets on a keyed hopper
#: (~0.08); keeps the bank from naming a generator for the BR/EDR rule it has no expert for.
NULL_MARGIN = 0.5
#: the flexible catch-all predictors are part of the none-of-the-above floor, not
#: declarable families: a real keyed hopper leaves incidental low-order structure (a
#: PRNG's short-period low bits, AFH same-channel repeats) that they fit but did not
#: generate, so the bank would otherwise name one of them instead of abstaining.
FLOOR_FAMILIES = frozenset({"markov", "chaos"})
DEFAULT_META = Path(__file__).resolve().parents[1] / "data" / "rusins_devices.json"


def pred_specs():
    return [s for s in prediction_expert_specs(M, lcg_seed_max=LCG_SEED_MAX, weak_keyspace=WEAK_KEYSPACE)
            if s.family not in NEEDS_POW2]


def id_only_specs():
    return [s for s in identification_bank_specs(M, lcg_seed_max=LCG_SEED_MAX, weak_keyspace=WEAK_KEYSPACE)
            if s.family not in NEEDS_POW2]


def bank_specs():
    return [s for s in identification_bank_specs(M) if s.family not in NEEDS_POW2]


# ------------------------------------------------------------- piconets
def piconets(decoded_dir, meta: dict, min_slots: int = MIN_SLOTS):
    """Every connection stream, with its role and (when known) the master's address."""
    out, visible = [], set()
    for f in sorted(glob.glob(str(Path(decoded_dir) / "*.feather.json"))):
        rec = Path(f).name.replace(".feather.json", "")
        pk = B.load_packets(f)
        visible |= set(pk["ch"][pk["off"] <= B.RASTER_TOL_MHZ].tolist())
        m = meta.get(rec, {})
        known = {}
        for addr, role in ((m.get("bd_addr"), "wearable"), (m.get("master_bd_addr"), "phone")):
            if addr:
                known[int(addr.replace(":", "")[-6:], 16)] = (role, addr)
        for s in B.connection_streams(pk, rec, min_slots):
            role, addr = known.get(s.lap, ("unknown", None))
            out.append({"name": s.name, "recording": rec, "lap": f"{s.lap:06X}", "role": role,
                        "address": addr, "model": m.get("model"), "type": m.get("type"),
                        "scenario": m.get("scenario"), "timeline_s": m.get("timeline_s", {}),
                        "k": s.k, "ch": s.ch, "t0": s.t0, "n_slots": s.n_slots, "span": s.span})
    return out, sorted(visible)


def check_rule(p: dict) -> dict:
    """The standard rule's fit on the whole piconet (needs the master's address)."""
    t0 = time.perf_counter()
    if not p["address"]:
        return {"name": p["name"], "checked": False}
    A = B.address28(p["address"])
    r = B.recover_rule(p["k"], p["ch"], A)
    if r is None:
        return {"name": p["name"], "checked": True, "fits": False, "either": None,
                "seconds": time.perf_counter() - t0}
    sw = B.afh_switch(p["k"], p["ch"], A, r["clock0"])
    sw_s = None if sw["switch_slot"] is None else p["t0"] + sw["switch_slot"] * B.SLOT_S
    return {"name": p["name"], "checked": True, "fits": sw["explained"] >= RULE_MIN, **r, **sw,
            "switch_s": sw_s, "seconds": time.perf_counter() - t0}


def windows_of(p: dict, window: int = WINDOW, n: int = N_WINDOWS) -> list[int]:
    """Up to ``n`` window starts, evenly among those with at least MIN_DET occupied slots."""
    k = np.unique(p["k"])
    starts = np.arange(0, max(p["span"] - window, 0) + 1, window // 2)
    dense = [int(s) for s in starts if np.searchsorted(k, s + window) - np.searchsorted(k, s) >= MIN_DET]
    if len(dense) <= n:
        return dense
    return [dense[i] for i in np.linspace(0, len(dense) - 1, n).round().astype(int)]


# ------------------------------------------------------------- worker
_MODELS: dict = {}


def _models(p_d: float, p_fa: float, window: int):
    key = (p_d, p_fa, window)
    if key not in _MODELS:
        if len(_MODELS) >= 3:
            _MODELS.clear()
        ch = ChannelSet.of_size(M)
        sensor = SensorModel(p_d=p_d, p_fa=p_fa)
        _MODELS[key] = (
            ch, sensor,
            ChannelPredictor(ch, sensor, specs=pred_specs(), horizon=window + 8),
            ChannelPredictor(ch, sensor, specs=id_only_specs(), horizon=window + 8),
            build_bank(ch, window, sensor, bank_specs(), stopping={"kind": "msprt", "delta": 0.05},
                       null_margin=NULL_MARGIN, floor_families=FLOOR_FAMILIES),
        )
    return _MODELS[key]


def _observations(pairs, length: int, blind: frozenset):
    dets: dict[int, list[int]] = {}
    for off, c in pairs:
        dets.setdefault(int(off), []).append(int(c))
    true = np.full(length, -1, dtype=np.int64)
    for t, cs in dets.items():
        if len(cs) == 1:
            true[t] = cs[0]
    obs = [Observation(t, tuple(Detection(t, c) for c in dets.get(t, ())), M, blanked=blind)
           for t in range(length)]
    return true, obs


def _score(hits, slots, half: int) -> dict:
    hits, slots = np.asarray(hits, dtype=float), np.asarray(slots)
    late = slots >= half
    return {"top1": float(hits.mean()) if hits.size else None,
            "top1_steady": float(hits[late].mean()) if late.any() else None,
            "n_scored": int(hits.size), "n_steady": int(late.sum())}


def _online_hits(model, true, obs, *, ots: bool):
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


def _rule_hits(true, k0: int, address: str, same: bool, half: int):
    """Search the clock on FIT_N detections spread over the first half; call the rest.

    Over a short span the high clock bits only enter the kernel through constants, so
    many clocks fit a few nearby detections; the fit points are spread over the first
    half and every clock that fits is kept, then filtered online (:func:`online_vote`).
    """
    heard = np.nonzero(true >= 0)[0]
    first = heard[heard < half]
    if first.size < FIT_N:
        return None, {"fit": False, "reason": "too few detections in the first half"}
    fit = first[np.linspace(0, first.size - 1, FIT_N).round().astype(int)]
    A = B.address28(address)
    clocks = B.find_clock(fit - fit[0], true[fit], A, same_channel=same, tol=1, max_keep=512)
    if not clocks:
        return None, {"fit": False, "reason": "no clock fits the first half"}
    test = heard[heard >= half]
    votes = np.stack([B.hop_basic((c + 2 * (test - fit[0])) & 0xFFFFFFF, A, same_channel=same)
                      for c in clocks])
    pred = online_vote(votes, true[test], M)
    return ((pred == true[test]).astype(int).tolist(), test.tolist()), {"fit": True, "clocks": len(clocks)}


def run_task(task: dict) -> dict:
    W, half = task["window"], task["window"] // 2
    blind = frozenset(task["blind"])
    ch, sensor, proposed, id_only, bank = _models(task["p_d"], task["p_fa"], W)
    true, obs = _observations(task["obs"], W, blind)
    t0 = time.perf_counter()
    out = {k: task[k] for k in ("piconet", "win", "k0")}
    out["n_single"] = int((true >= 0).sum())
    out["n_occupied"] = int(sum(1 for o in obs if o.detections))
    h, s = _online_hits(proposed, true, obs, ots=True)
    out["proposed"] = {**_score(h, s, half), "dominant": proposed.dominant_expert()}
    out["id_only"] = _score(*_online_hits(id_only, true, obs, ots=True), half)
    out["markov1"] = _score(*_online_hits(E23.Markov1(M), true, obs, ots=False), half)
    out["ppm"] = _score(*_online_hits(E23.PPM(M), true, obs, ots=False), half)
    if task["rule_mode"]:
        res, info = _rule_hits(true, task["k0"], task["address"], task["rule_mode"] == "afh", half)
        out["rule"] = {**(_score(*res, half) if res else {"top1": None, "top1_steady": None}),
                       **info, "mode": task["rule_mode"]}
    else:
        out["rule"] = {"top1": None, "top1_steady": None, "fit": False, "reason": task["rule_reason"]}
    ep = Episode(true_label="bredr", true_channels=np.maximum(true, 0), observations=obs, window=W,
                 channels=ch, p_d=sensor.p_d, p_fa=sensor.p_fa, seed=0, target_label="unknown")
    r = run_bank(bank, ep, eval_nexthop=False)
    out["bank"] = {"decision": r.decision_label if r.declared else "unknown",
                   "declared": bool(r.declared), "tau": int(r.tau_stop)}
    out["seconds"] = time.perf_counter() - t0
    return out


# --------------------------------------------------------- literature panel
LIT_LEN = 4000
LIT_PICONETS = 10
LIT_MIN_HALF = 100      # occupied slots each half of a literature segment needs
LIT_SEEDS = (0, 1, 2)
LIT_STEPS = 400
LIT_METHODS = ("ots", "rule", "tcn", "tcn_gru", "cnn_lstm", "cnn_attention", "transformer", "ppm", "markov1")


def literature_task(task: dict) -> dict:
    Lh, start = task["length"], task["length"] // 2
    blind = frozenset(task["blind"])
    true, obs = _observations(task["obs"], Lh, blind)
    masks = np.zeros((Lh, M), dtype=bool)
    for off, c in task["obs"]:
        masks[off, c] = True
    t0 = time.perf_counter()
    out = {k: task[k] for k in ("piconet", "k0", "length", "seeds", "steps")}
    out["n_single"] = int((true >= 0).sum())
    split = LB.make_split({"real": masks}, true, frac=0.5)
    res, train = {}, {}
    for name in LB.MODELS:
        r = LB.evaluate_trained(name, split, true, seeds=task["seeds"], steps=task["steps"])
        res[name] = r["sensors"]["real"]
        train[name] = r["train"]
    tgt = np.nonzero(true >= 0)[0]
    tgt = tgt[tgt >= start]
    p_d = max(float(masks[:start].any(1).mean()), 1e-3)

    def online(model, ots):
        ps = {}
        model.reset()
        for t in range(Lh - 1):
            model.observe(obs[t])
            if t + 1 >= start and true[t + 1] >= 0:
                ps[t + 1] = np.asarray(model.predict_next() if ots else model.predict(), dtype=float)
        return LB.scores(np.array([ps[t] for t in tgt]), true[tgt], true[tgt - 1])

    res["ots"] = online(ChannelPredictor(ChannelSet.of_size(M), SensorModel(p_d=p_d, p_fa=task["p_fa"]),
                                         specs=pred_specs(), horizon=Lh + 8), True)
    res["ppm"] = online(E23.PPM(M), False)
    res["markov1"] = online(E23.Markov1(M), False)
    if task["rule_mode"]:
        r, info = _rule_hits(true, task["k0"], task["address"], task["rule_mode"] == "afh", start)
        if r:
            hits = dict(zip(r[1], r[0]))
            res["rule"] = {"top1": float(np.mean([hits[t] for t in tgt if t in hits])),
                           "n": int(sum(t in hits for t in tgt))}
    out.update(results=res, train=train, p_d_train=p_d, seconds=time.perf_counter() - t0)
    return out


def summarise_literature(rows):
    per = {r["piconet"]: {**{m: r["results"].get(m) for m in LIT_METHODS}, "n_single": r["n_single"]}
           for r in rows}
    grp = {m: _mean([r["results"][m]["top1"] for r in rows if r["results"].get(m)]) for m in LIT_METHODS}
    return {"meta": {"length": LIT_LEN, "train_frac": 0.5, "seeds": list(rows[0]["seeds"]),
                     "steps": rows[0]["steps"],
                     "metric": "next-channel top-1 on single-detection slots of each segment's second half",
                     "runtime_s_per_segment": float(np.mean([r["seconds"] for r in rows]))},
            "results": per, "groups": {"all": {**grp, "piconets": len(rows)}},
            "segments": [{k: v for k, v in r.items() if k != "train"} for r in rows]}


# --------------------------------------------------------------- experiment
def _mean(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return float(np.mean(vals)) if vals else None


def _pairs(p, k0, length):
    a, b = np.searchsorted(p["k"], [k0, k0 + length])
    return list(zip((p["k"][a:b] - k0).tolist(), p["ch"][a:b].tolist()))


def _rule_mode(rule: dict, k0: int, length: int, t0: float):
    """The kernel mode for a window: AFH once the piconet has switched (from its rule fit)."""
    if not rule.get("checked"):
        return None, "master address unknown"
    if not rule.get("fits"):
        return None, "the standard rule does not explain the piconet"
    if rule["switch_slot"] is not None:
        return ("afh" if k0 + length // 4 >= rule["switch_slot"] else "basic"), ""
    return ("afh" if rule["afh_only"] > rule["basic_only"] else "basic"), ""


def compute(decoded_dir, meta_path=DEFAULT_META, *, workers=None, n_windows=N_WINDOWS, window=WINDOW,
            literature=False, lit_piconets=LIT_PICONETS, lit_seeds=LIT_SEEDS, lit_steps=LIT_STEPS,
            skip_main=False, rules_cache=None) -> dict:
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    meta = B.load_metadata(meta_path)
    pics, visible = piconets(decoded_dir, meta)
    blind = sorted(set(range(M)) - set(visible))
    print(f"[{NAME}] {len(pics)} piconets in {len({p['recording'] for p in pics})} recordings; "
          f"{len(visible)} channels visible, blind {blind}")
    if rules_cache and Path(rules_cache).exists():
        rules = load_json(rules_cache)
    else:
        t1 = time.time()
        with ProcessPoolExecutor(workers) as pool:
            rules = {r["name"]: r for r in pool.map(check_rule, pics)}
        print(f"[{NAME}] rule checks done in {time.time() - t1:.0f}s")
        if rules_cache:
            save_json(rules, rules_cache)
    print(f"[{NAME}] the standard rule explains >= {RULE_MIN:.0%} of "
          f"{sum(bool(r.get('fits')) for r in rules.values())} of "
          f"{sum(r['checked'] for r in rules.values())} piconets with a known master")
    lit = None
    if literature:
        cand = [p for p in pics if p["span"] >= LIT_LEN]
        cand.sort(key=lambda p: -p["n_slots"])
        lt = []
        for p in cand[::max(1, len(cand) // lit_piconets)][:lit_piconets]:
            # the segment whose sparser half has the most detections (both halves must train/score)
            k = np.unique(p["k"])
            starts = np.arange(0, p["span"] - LIT_LEN + 1, LIT_LEN // 4)
            halves = [min(np.searchsorted(k, s + LIT_LEN // 2) - np.searchsorted(k, s),
                          np.searchsorted(k, s + LIT_LEN) - np.searchsorted(k, s + LIT_LEN // 2))
                      for s in starts]
            if max(halves) < LIT_MIN_HALF:
                continue
            k0 = int(starts[int(np.argmax(halves))])
            pr = _pairs(p, k0, LIT_LEN)
            extra = len(pr) - len({o for o, _ in pr})
            mode, _ = _rule_mode(rules[p["name"]], k0, LIT_LEN, p["t0"])
            lt.append({"piconet": p["name"], "k0": k0, "length": LIT_LEN, "obs": pr, "blind": blind,
                       "p_fa": round(max(extra / (LIT_LEN * M), 1e-5), 6), "rule_mode": mode,
                       "address": p["address"], "seeds": tuple(lit_seeds), "steps": lit_steps})
        print(f"[{NAME}] literature panel: {len(lt)} segments")
        with ProcessPoolExecutor(workers) as pool:
            lit = summarise_literature(list(pool.map(literature_task, lt)))
        if skip_main:
            return {"literature": lit}
    tasks, records = [], {}
    for p in pics:
        starts = windows_of(p, window, n_windows)
        rule = rules[p["name"]]
        for w, k0 in enumerate(starts):
            pr = _pairs(p, k0, window)
            occ = len({o for o, _ in pr})
            mode, why = _rule_mode(rule, k0, window, p["t0"])
            tasks.append({"piconet": p["name"], "win": w, "k0": k0, "window": window, "obs": pr,
                          "blind": blind, "p_d": round(max(occ / window, 0.01), 2),
                          "p_fa": round(max((len(pr) - occ) / (window * M), 1e-5), 5),
                          "rule_mode": mode, "rule_reason": why, "address": p["address"]})
        records[p["name"]] = {k: p[k] for k in ("name", "recording", "lap", "role", "address", "model",
                                                "type", "scenario", "timeline_s", "n_slots", "span", "t0")}
        records[p["name"]]["rule"] = rule
        records[p["name"]]["windows"] = len(starts)
    tasks.sort(key=lambda t: (t["p_d"], t["p_fa"]))
    print(f"[{NAME}] {len(tasks)} episodes on {workers} workers")
    t1 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(run_task, tasks, chunksize=1))
    print(f"[{NAME}] episodes done in {time.time() - t1:.0f}s")
    out = summarise(records, results, window, visible, blind)
    if lit is not None:
        out["literature"] = lit
    return out


def summarise(records, results, window, visible, blind) -> dict:
    by = {}
    for r in results:
        by.setdefault(r["piconet"], []).append(r)
    per = {}
    for name, rows in by.items():
        agg = {m: {k: _mean([r[m][k] for r in rows]) for k in ("top1", "top1_steady")} for m in METHODS}
        agg["rule"]["fit_windows"] = int(sum(r["rule"].get("fit", False) for r in rows))
        agg["proposed"]["dominant"] = dict(Counter(r["proposed"]["dominant"] for r in rows))
        agg["bank"] = {"decisions": dict(Counter(r["bank"]["decision"] for r in rows)),
                       "declared_frac": float(np.mean([r["bank"]["declared"] for r in rows]))}
        agg["episodes"] = len(rows)
        agg["single_per_window"] = float(np.mean([r["n_single"] for r in rows]))
        agg["occupancy"] = float(np.mean([r["n_occupied"] for r in rows])) / window
        per[name] = agg

    def group(sel):
        names = [n for n in per if sel(records[n])]
        if not names:
            return None
        g = {m: {k: _mean([per[n][m][k] for n in names]) for k in ("top1", "top1_steady")} for m in METHODS}
        g["piconets"] = len(names)
        dec = Counter()
        for n in names:
            dec.update(per[n]["bank"]["decisions"])
        g["bank_decisions"] = dict(dec)
        return g

    checked = [r["rule"] for r in records.values() if r["rule"].get("checked")]
    groups = {"all": group(lambda r: True),
              "phone is master": group(lambda r: r["role"] == "phone"),
              "wearable is master": group(lambda r: r["role"] == "wearable"),
              "master unknown": group(lambda r: r["role"] == "unknown"),
              "rule explains >= 80%": group(lambda r: bool(r["rule"].get("fits")))}
    return {
        "meta": {
            "dataset": "Wearable Device Bluetooth/BLE Physical Layer Dataset (Rusins et al., Data 9(4):53, "
                       "2024, CC-BY-SA), decoded bursts of 102 recordings",
            "M": M, "visible_channels": visible, "blind_channels": blind, "chance": 1.0 / len(visible),
            "window": window, "fit_n": FIT_N, "rule_min": RULE_MIN,
            "metric": "next-channel top-1 on single-detection slots (steady: the window's second half)",
            "rule_check": {"piconets": len(checked),
                           "explained_median": _mean([np.median([r["explained"] for r in checked if r.get("explained") is not None])]),
                           "fits": int(sum(bool(r.get("fits")) for r in checked)),
                           "switched_to_afh": int(sum(r.get("switch_slot") is not None for r in checked if r.get("fits")))},
            "runtime_s_per_episode": float(np.mean([r["seconds"] for r in results])),
        },
        "piconets": records,
        "results": per,
        "groups": {k: v for k, v in groups.items() if v is not None},
    }


# --------------------------------------------------------------------- plot
COLORS = {"proposed": style.PALETTE["blue"], "id_only": style.PALETTE["orange"],
          "markov1": style.PALETTE["green"], "ppm": style.PALETTE["purple"], "rule": "#222222"}
MARKERS = {"proposed": "o", "id_only": "s", "markov1": "^", "ppm": "D", "rule": "*"}
NAMES = {"proposed": "proposed (+ universal)", "id_only": "bank only", "markov1": "Markov-1",
         "ppm": "PPM-C", "rule": "known rule (master clock recovered)"}


def plot(results: dict, path) -> Path:
    import matplotlib.pyplot as plt

    res, recs, meta = results["results"], results["piconets"], results["meta"]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    groups = [g for g in ("phone is master", "wearable is master", "master unknown") if g in results["groups"]]
    y = np.arange(len(groups))[::-1].astype(float)
    offs = dict(zip(METHODS, (0.28, 0.14, 0.0, -0.14, -0.28)))
    for yi, g in zip(y, groups):
        names = [n for n in res if recs[n]["role"] == {"phone is master": "phone", "wearable is master": "wearable",
                                                         "master unknown": "unknown"}[g]]
        for m in METHODS:
            vals = [res[n][m]["top1_steady"] for n in names if res[n][m]["top1_steady"] is not None]
            if vals:
                axA.plot(vals, np.full(len(vals), yi + offs[m]), MARKERS[m], color=COLORS[m], alpha=0.35, ms=4)
                axA.plot(np.mean(vals), yi + offs[m], MARKERS[m], color=COLORS[m], ms=11 if m == "rule" else 8,
                         mec="white", mew=1.0)
    axA.axvline(meta["chance"], color=style.PALETTE["grey"], lw=2)
    axA.set_yticks(y)
    axA.set_yticklabels([f"{g}\n({results['groups'][g]['piconets']} piconets)" for g in groups], fontsize=9)
    axA.set_xlim(-0.02, 1.03)
    axA.set_xlabel(f"next-channel top-1, second half of {meta['window']}-slot windows (faint: one piconet)")
    axA.set_title("Real classic-Bluetooth hops, every hop observed", loc="left")
    handles = [plt.Line2D([], [], ls="", marker=MARKERS[m], color=COLORS[m], ms=7, label=NAMES[m]) for m in METHODS]
    handles.append(plt.Line2D([], [], color=style.PALETTE["grey"], lw=2, label="chance (1/64 visible channels)"))
    axA.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8)
    axA.grid(axis="y", visible=False)

    chk = [r["rule"] for r in recs.values() if r["rule"].get("checked") and r["rule"].get("explained") is not None]
    ex = np.sort([r["explained"] for r in chk])
    axB.plot(ex, np.linspace(1, 0, ex.size, endpoint=False), color="#222", lw=2,
             label="standard rule, switched at the fitted slot")
    for key, col, lab in (("basic_only", style.PALETTE["sky"], "basic hopping only"),
                          ("afh_only", style.PALETTE["orange"], "AFH same-channel only")):
        v = np.sort([r[key] for r in chk])
        axB.plot(v, np.linspace(1, 0, v.size, endpoint=False), color=col, lw=1.6, label=lab)
    axB.axvline(RULE_MIN, color="#888", ls=":", lw=1)
    axB.set_xlabel("share of a piconet's detections the rule puts on the observed channel")
    axB.set_ylabel("share of piconets with at least this much")
    axB.set_xlim(0, 1.0)
    axB.set_ylim(0, 1.02)
    axB.set_title(f"Ground truth: the BR/EDR kernel on {len(chk)} piconets", loc="left")
    axB.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    return style.save(fig, path)


def report(results: dict) -> None:
    rc = results["meta"]["rule_check"]
    print(f"\n  rule check: {rc['fits']} of {rc['piconets']} piconets with a known master explained >= "
          f"{RULE_MIN:.0%} (median {rc['explained_median']:.3f}); {rc['switched_to_afh']} switched to AFH")
    head = " ".join(f"{m[:8]:>8s}" for m in METHODS)
    print(f"  {'group':22s} {'n':>3s} | {head} (steady)  chance {results['meta']['chance']:.3f}")
    for g, v in results["groups"].items():
        vals = " ".join(f"{v[m]['top1_steady']:8.3f}" if v[m]["top1_steady"] is not None else f"{'-':>8s}"
                        for m in METHODS)
        print(f"  {g:22s} {v['piconets']:3d} | {vals}  bank {v['bank_decisions']}")


def report_literature(results: dict) -> None:
    lit = results["literature"]
    head = " ".join(f"{m[:9]:>9s}" for m in LIT_METHODS)
    print(f"\n  literature panel (top-1, second half)\n  {'piconet':58s} | {head}")
    for n, a in lit["results"].items():
        vals = " ".join(f"{a[m]['top1']:9.3f}" if a.get(m) else f"{'-':>9s}" for m in LIT_METHODS)
        print(f"  {n[:58]:58s} | {vals}")
    v = lit["groups"]["all"]
    print(f"  {'mean':58s} | " + " ".join(f"{v[m]:9.3f}" if v[m] is not None else f"{'-':>9s}" for m in LIT_METHODS))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", help="folder of the dataset's _decoded_data/*.feather.json")
    p.add_argument("--meta", default=str(DEFAULT_META))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--n-windows", type=int, default=N_WINDOWS)
    p.add_argument("--rules-cache", default=str(C.RESULTS_DIR / "cache" / "rusins_rules.json"))
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--literature", action="store_true")
    p.add_argument("--literature-only", action="store_true")
    p.add_argument("--lit-piconets", type=int, default=LIT_PICONETS)
    p.add_argument("--lit-seeds", type=int, default=len(LIT_SEEDS))
    p.add_argument("--lit-steps", type=int, default=LIT_STEPS)
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        if not args.data:
            p.error("--data is required unless --plot-only")
        results = compute(args.data, args.meta, workers=args.workers, n_windows=args.n_windows,
                          literature=args.literature or args.literature_only,
                          lit_piconets=args.lit_piconets, lit_seeds=tuple(range(args.lit_seeds)),
                          lit_steps=args.lit_steps, skip_main=args.literature_only,
                          rules_cache=args.rules_cache)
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

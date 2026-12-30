"""Experiment 29: next-channel prediction on real 6TiSCH (IEEE 802.15.4 TSCH) hopping.

The second real-data test after exp28. Fifteen Contiki-NG devices of the
LOG-a-TEC outdoor testbed ran one 6TiSCH network for five days and logged every
timeslot they took part in with its absolute slot number (ASN) and radio channel
(Morano et al., Zenodo 7468518, CC-BY 4.0; loader :mod:`experiments.tsch_logatec`).

Unlike exp28 nothing is rebuilt and nothing is simulated: the channels are the
logged ones, and so are the gaps. The network ran the 6TiSCH minimal schedule
(one shared cell per 7-slot slotframe) and hopped by the TSCH rule
``channel = (11, 15, 20, 26)[ASN mod 4]``, which the run checks on every logged
slot. One hop is one slotframe (about 69 ms); a slotframe shows a detection only
when a device actually transmitted in it, so most slotframes are empty.

Two passive observers, both synchronised to the slotframe grid (a listener learns
the ASN from any enhanced beacon):

* ``network``: hears every logged device, 200-slotframe windows (about 14 s);
* ``node_<n>``: hears one device's own transmissions, 1000-slotframe windows
  (about 69 s), because a single device transmits in only about 2% of slotframes.

Each window starts from nothing. Scores are next-channel top-1 over the last
``STEADY`` slotframes (truth from the TSCH rule, which every logged transmission
follows) and, as a check, over the slotframes in which a channel was actually
logged. The sensor model gets each observer's measured activity rate as P_d and
P_fa = 0 (no logged transmission is off the rule). Methods and expert ranges are
exp28's: ``proposed`` (Fixed-Share + universal predictor), ``id_only``, exp23's
Markov-1 and PPM-C, and the identification bank (MSPRT, delta 0.05, with H_0).

The literature panel (``--literature``, :func:`literature_task`) adds the published
hop predictors of :mod:`experiments.rfuav_baselines` under exp44's protocol: per
observer, contiguous segments of ``LIT_LEN`` slotframes; the TCN and the CNN with
attention and a hop prior train on each segment's first half (the logged detections
as input, the TSCH channel as label, the last 15% held out for early stopping) and
predict the second half; OTS, Bluetooth LE parameter recovery, Markov-1 and PPM-C run
online over the whole segment without labels and are scored on the same hops. OTS is
told the sensor rates measured on the first half.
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
from experiments import rfuav_baselines as LB
from experiments import style
from experiments import tsch_logatec as T
from fhew.channels import ChannelSet
from fhew.config import build_bank, identification_bank_specs, prediction_expert_specs
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.sensor import Detection, Observation, SensorModel
from fhew.sim import Episode, run_bank

NAME = "exp29_tsch_logatec"

M = len(T.HOP_CHANNELS)
WINDOW = {"network": 200, "node": 1000}     # slotframes per episode
N_WINDOWS = {"network": 60, "node": 12}     # episodes per observer, spread over the run
STEADY = 40              # top-1 over the last STEADY calls (exp14 / exp28)
LOCK_MARGIN = 20         # "locked" = right on every call over at least this many final slots
MAX_DET = 30             # learning curve by transmissions seen, up to this many
LCG_SEED_MAX = 256       # exp14's enumeration ranges
WEAK_KEYSPACE = 256
METHODS = ("proposed", "id_only", "markov1", "ppm")
CH_INDEX = {c: i for i, c in enumerate(T.HOP_CHANNELS)}


def pred_specs():
    return prediction_expert_specs(M, lcg_seed_max=LCG_SEED_MAX, weak_keyspace=WEAK_KEYSPACE)


def id_only_specs():
    return identification_bank_specs(M, lcg_seed_max=LCG_SEED_MAX, weak_keyspace=WEAK_KEYSPACE)


def bank_specs():
    return identification_bank_specs(M)


def kind_of(stream: str) -> str:
    return "network" if stream == "network" else "node"


# ------------------------------------------------------------------- worker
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
            ChannelPredictor(ch, sensor, specs=pred_specs()),
            ChannelPredictor(ch, sensor, specs=id_only_specs()),
            build_bank(ch, window, sensor, bank_specs(), stopping={"kind": "msprt", "delta": 0.05}),
        )
    return _MODELS[key]


def _score(hits: np.ndarray, seen: np.ndarray, observed_next: np.ndarray) -> dict:
    miss = np.nonzero(hits == 0)[0]
    lock = 0 if miss.size == 0 else int(miss[-1]) + 1
    lock = lock if lock <= len(hits) - LOCK_MARGIN else None
    by_n = np.zeros((2, MAX_DET + 1))
    n = np.minimum(seen, MAX_DET)
    np.add.at(by_n[0], n, hits)
    np.add.at(by_n[1], n, 1)
    return {"hits": hits.tolist(), "top1": float(hits.mean()),
            "top1_steady": float(hits[-STEADY:].mean()),
            "top1_observed": float(hits[observed_next].mean()) if observed_next.any() else None,
            "lock": lock, "det_before_lock": None if lock is None else int(seen[lock]),
            "by_n": by_n.tolist()}


def _predictor_hits(pred: ChannelPredictor, true, obs):
    """Same scoring as :func:`fhew.predict.predict_over_episode`, kept per slot."""
    pred.reset()
    hits = []
    for t, o in enumerate(obs):
        pred.observe(o)
        if t < len(obs) - 1:
            hits.append(int(np.argsort(pred.predict_next())[::-1][0] == true[t + 1]))
    return np.asarray(hits), pred.dominant_expert()


def _baseline_hits(model, true, obs):
    """exp23's external baselines (observe slot t, then call slot t+1)."""
    model.reset()
    hits = []
    for t, o in enumerate(obs[:-1]):
        model.observe(o)
        hits.append(int(int(np.argmax(model.predict())) == true[t + 1]))
    return np.asarray(hits)


def run_task(task: dict) -> dict:
    window = task["window"]
    ch, sensor, proposed, id_only, bank = _models(task["p_d"], task["p_fa"], window)
    true = np.array([CH_INDEX[c] for c in T.slot_channel(task["k0"] + np.arange(window))])
    dets: dict[int, list[int]] = {}
    for off, c in task["obs"]:
        dets.setdefault(int(off), []).append(int(c))
    obs = [Observation(t, tuple(Detection(t, c) for c in dets.get(t, ())), M)
           for t in range(window)]
    present = np.array([t in dets for t in range(window)])
    seen = np.cumsum(present)[:-1]                 # transmissions seen when calling slot t+1
    observed_next = present[1:]
    t0 = time.perf_counter()
    out = {k: task[k] for k in ("stream", "win", "k0")}
    out["n_detections"] = int(present.sum())
    h, dom = _predictor_hits(proposed, true, obs)
    out["proposed"] = {**_score(h, seen, observed_next), "dominant": dom}
    h, _ = _predictor_hits(id_only, true, obs)
    out["id_only"] = _score(h, seen, observed_next)
    out["markov1"] = _score(_baseline_hits(E23.Markov1(M), true, obs), seen, observed_next)
    out["ppm"] = _score(_baseline_hits(E23.PPM(M), true, obs), seen, observed_next)
    ep = Episode(true_label="tsch", true_channels=true, observations=obs, window=window,
                 channels=ch, p_d=sensor.p_d, p_fa=sensor.p_fa, seed=0, target_label="unknown")
    r = run_bank(bank, ep)
    out["bank"] = {"decision": r.decision_label, "declared": bool(r.declared), "tau": int(r.tau_stop)}
    out["seconds"] = time.perf_counter() - t0
    return out


# --------------------------------------------------------- literature panel
LIT_LEN = {"network": 4000, "node": 10000}  # slotframes per segment (about 4.6 / 11.5 min)
LIT_SEGMENTS = 3                            # segments per observer, spread over the run
LIT_SEEDS = (0, 1, 2)
LIT_STEPS = 400
#: methods of the literature panel, in plotting order (exp44's)
LIT_METHODS = ("ots", "tcn", "tcn_gru", "cnn_lstm", "cnn_attention", "transformer",
               "ble_recovery", "ppm", "markov1")


def _online(model, obs, true, start: int, *, ots: bool = False) -> dict:
    """Run an online predictor over the segment; score the hops from ``start`` on."""
    ps, tg, prev = [], [], []
    for t in range(len(obs) - 1):
        model.observe(obs[t])
        if t + 1 >= start:
            ps.append(np.asarray(model.predict_next() if ots else model.predict(), dtype=float))
            tg.append(true[t + 1])
            prev.append(true[t])
    return LB.scores(np.array(ps), np.array(tg), np.array(prev))


def literature_task(task: dict) -> dict:
    """One observer segment: the trained literature models against OTS on its second half."""
    L = task["length"]
    true = np.array([CH_INDEX[c] for c in T.slot_channel(task["k0"] + np.arange(L))])
    masks = np.zeros((L, M), dtype=bool)
    for off, c in task["obs"]:
        masks[off, c] = True
    obs = [Observation(t, tuple(Detection(t, int(c)) for c in np.nonzero(masks[t])[0]), M)
           for t in range(L)]
    start = L // 2
    t0 = time.perf_counter()
    out = {k: task[k] for k in ("stream", "seg", "k0", "length", "seeds", "steps")}
    out["n_detections"] = int(masks.any(1).sum())
    out["n_detections_train"] = int(masks[:start].any(1).sum())
    split = LB.make_split({"real": masks}, true, frac=0.5)
    res, train = {}, {}
    for name in LB.MODELS:
        r = LB.evaluate_trained(name, split, true, seeds=task["seeds"], steps=task["steps"])
        res[name] = r["sensors"]["real"]
        train[name] = r["train"]
    p_d = max(float(masks[:start].any(1).mean()), 1e-3)
    ots = ChannelPredictor(ChannelSet.of_size(M), SensorModel(p_d=p_d, p_fa=0.0),
                           specs=pred_specs(), horizon=L + 8)
    res["ots"] = _online(ots, obs, true, start, ots=True)
    for name, model in (("ble_recovery", LB.BLERecovery(M)), ("ppm", E23.PPM(M)),
                        ("markov1", E23.Markov1(M))):
        res[name] = _online(model, obs, true, start)
    out.update(results=res, train=train, p_d_train=p_d, seconds=time.perf_counter() - t0)
    return out


def literature_tasks(st: dict, k_lo: int, k_hi: int, n_segments: int = LIT_SEGMENTS,
                     seeds=LIT_SEEDS, steps: int = LIT_STEPS) -> list[dict]:
    tasks = []
    for name, s in st.items():
        L = LIT_LEN[kind_of(name)]
        for g, k0 in enumerate(np.linspace(k_lo, k_hi - L, n_segments + 2)[1:-1].astype(np.int64)):
            a, b = np.searchsorted(s["k"], [k0, k0 + L])
            pairs = [(int(k - k0), CH_INDEX[int(c)]) for k, c in zip(s["k"][a:b], s["ch"][a:b])]
            tasks.append({"stream": name, "seg": g, "k0": int(k0), "length": L, "obs": pairs,
                          "seeds": tuple(seeds), "steps": steps})
    return tasks


def summarise_literature(rows: list[dict]) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["stream"], []).append(r)
    per = {}
    for name, rs in by.items():
        per[name] = {m: {k: _mean([r["results"][m][k] for r in rs
                                   if not np.isnan(r["results"][m][k])])
                         for k in ("top1", "top3", "change")} for m in LIT_METHODS}
        per[name]["segments"] = len(rs)
        per[name]["detections_per_segment"] = float(np.mean([r["n_detections"] for r in rs]))
        per[name]["length"] = rs[0]["length"]
    nodes = [n for n in per if n != "network"]
    groups = {"network": {m: per["network"][m]["top1"] for m in LIT_METHODS},
              "nodes": {m: _mean([per[n][m]["top1"] for n in nodes]) for m in LIT_METHODS}}
    return {"meta": {"length": LIT_LEN, "segments": max(r["seg"] for r in rows) + 1,
                     "train_frac": 0.5, "seeds": list(rows[0]["seeds"]), "steps": rows[0]["steps"],
                     "metric": "next-channel top-1 on each segment's second half",
                     "runtime_s_per_segment": float(np.mean([r["seconds"] for r in rows]))},
            "results": per, "groups": groups,
            "segments": [{k: v for k, v in r.items() if k != "train"} for r in rows]}


# --------------------------------------------------------------- experiment
def compute(data: str | Path, *, workers: int | None = None, cache: str | Path | None = None,
            n_windows: dict | None = None, literature: bool = False,
            lit_segments: int = LIT_SEGMENTS, lit_seeds=LIT_SEEDS, lit_steps: int = LIT_STEPS,
            skip_main: bool = False) -> dict:
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    n_windows = {**N_WINDOWS, **(n_windows or {})}
    t0 = time.time()
    slots = T.load_slots(data, workers=workers, cache=cache)
    print(f"[{NAME}] {len(slots['asn']):,} logged slots ({time.time() - t0:.0f}s)")
    mask, epoch = T.main_epoch(slots["t"], slots["asn"])
    valid = mask & np.isin(slots["ch"], T.HOP_CHANNELS)
    tx = valid & (slots["kind"] == T.KIND_TX)
    seq_all, agree_all = T.hopping_law(slots["asn"][valid], slots["ch"][valid], slots["choff"][valid])
    seq_tx, agree_tx = T.hopping_law(slots["asn"][tx], slots["ch"][tx], slots["choff"][tx])
    link = Counter(zip(slots["sf_handle"][mask].tolist(), slots["sf_size"][mask].tolist(),
                       slots["timeslot"][mask].tolist(), slots["choff"][mask].tolist()))
    law = {"sequence_all_slots": list(seq_all), "agree_all_slots": agree_all,
           "sequence_tx": list(seq_tx), "agree_tx": agree_tx,
           "rows_off_channel_set": int((mask & ~np.isin(slots["ch"], T.HOP_CHANNELS)).sum()),
           "links": {f"handle {a} size {b} timeslot {c} choff {d}": n for (a, b, c, d), n in link.most_common(6)}}
    print(f"[{NAME}] main run: ASN {epoch['asn_min']}..{epoch['asn_max']}, slot {epoch['slot_s'] * 1e3:.3f} ms; "
          f"law {seq_all} on {agree_all:.5f} of slots, {agree_tx:.6f} of TX slots")

    st = T.streams(slots, mask)
    k_lo, k_hi = epoch["asn_min"] // T.SLOTFRAME, epoch["asn_max"] // T.SLOTFRAME
    span = k_hi - k_lo + 1
    lit = None
    if literature:
        lt = literature_tasks(st, k_lo, k_hi, lit_segments, lit_seeds, lit_steps)
        lt.sort(key=lambda t: -t["length"])
        print(f"[{NAME}] literature panel: {len(lt)} segments on {workers} workers")
        t1 = time.time()
        with ProcessPoolExecutor(workers) as pool:
            lit = summarise_literature(list(pool.map(literature_task, lt)))
        print(f"[{NAME}] literature panel done in {time.time() - t1:.0f}s")
        if skip_main:
            return {"literature": lit}
    records, tasks = {}, []
    for name, s in st.items():
        kind = kind_of(name)
        window = WINDOW[kind]
        k_obs, c_obs = s["k"], s["ch"]
        off_law = int(np.sum(T.slot_channel(k_obs) != c_obs))
        n_frames = int(np.unique(k_obs).size)
        p_d = round(n_frames / span, 4)
        p_fa = round(off_law / span, 6)
        starts = np.linspace(k_lo, k_hi - window, n_windows[kind]).astype(np.int64)
        skipped = 0
        for w, k0 in enumerate(starts):
            a, b = np.searchsorted(k_obs, [k0, k0 + window])
            if b == a:
                skipped += 1
                continue
            pairs = [(int(k - k0), CH_INDEX[int(c)]) for k, c in zip(k_obs[a:b], c_obs[a:b])]
            tasks.append({"stream": name, "win": w, "k0": int(k0), "window": window,
                          "p_d": p_d, "p_fa": p_fa, "obs": pairs})
        records[name] = {"kind": kind, "window": window, "tx_slotframes": n_frames, "p_d": p_d,
                         "p_fa": p_fa, "off_law": off_law, "multi_channel_slotframes": s["multi"],
                         "windows": int(len(starts)), "windows_skipped_empty": skipped}
    tasks.sort(key=lambda t: (t["p_d"], t["window"]))
    print(f"[{NAME}] {len(tasks)} episodes on {workers} workers")
    t1 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(run_task, tasks, chunksize=2))
    print(f"[{NAME}] episodes done in {time.time() - t1:.0f}s")
    out = summarise(records, results, law, epoch, span)
    if lit is not None:
        out["literature"] = lit
    return out


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def summarise(records, results, law, epoch, span) -> dict:
    by = {}
    for r in results:
        by.setdefault(r["stream"], []).append(r)
    per = {}
    for name, rows in by.items():
        agg = {}
        for m in METHODS:
            agg[m] = {k: _mean([r[m][k] for r in rows]) for k in ("top1", "top1_steady", "top1_observed")}
            by_n = np.sum([r[m]["by_n"] for r in rows], axis=0)
            agg[m]["by_n"] = by_n.tolist()
            agg[m]["curve"] = np.mean([r[m]["hits"] for r in rows], axis=0).tolist()
            locks = [r[m]["lock"] for r in rows]
            agg[m]["locked_frac"] = float(np.mean([x is not None for x in locks]))
            agg[m]["lock_median"] = (float(np.median([x for x in locks if x is not None]))
                                     if any(x is not None for x in locks) else None)
            dbl = [r[m]["det_before_lock"] for r in rows if r[m]["det_before_lock"] is not None]
            agg[m]["det_before_lock_median"] = float(np.median(dbl)) if dbl else None
        agg["proposed"]["dominant"] = dict(Counter(r["proposed"]["dominant"] for r in rows))
        agg["bank"] = {"decisions": dict(Counter(r["bank"]["decision"] for r in rows)),
                       "declared_frac": float(np.mean([r["bank"]["declared"] for r in rows])),
                       "tau_median": float(np.median([r["bank"]["tau"] for r in rows]))}
        agg["episodes"] = len(rows)
        agg["detections_per_window"] = float(np.mean([r["n_detections"] for r in rows]))
        per[name] = agg

    nodes = [n for n in per if n != "network"]
    group_nodes = {m: {k: _mean([per[n][m][k] for n in nodes]) for k in ("top1", "top1_steady", "top1_observed")}
                   for m in METHODS}
    for m in METHODS:
        group_nodes[m]["by_n"] = np.sum([per[n][m]["by_n"] for n in nodes], axis=0).tolist()
        group_nodes[m]["locked_frac"] = _mean([per[n][m]["locked_frac"] for n in nodes])
    dec = Counter()
    for n in nodes:
        dec.update(per[n]["bank"]["decisions"])
    group_nodes["bank_decisions"] = dict(dec)
    group_nodes["n_nodes"] = len(nodes)
    return {
        "meta": {
            "dataset": "6TiSCH traces in real-world network deployment (Morano et al., "
                       "Zenodo 7468518, v.1, CC-BY 4.0), LOG-a-TEC testbed",
            "M": M, "channels": list(T.HOP_CHANNELS), "slotframe": T.SLOTFRAME,
            "window": WINDOW, "steady": STEADY, "lock_margin": LOCK_MARGIN, "max_det": MAX_DET,
            "chance": 1.0 / M, "epoch": epoch, "slotframes_in_run": int(span), "law": law,
            "pred_experts": [s.label for s in pred_specs()],
            "id_only_experts": [s.label for s in id_only_specs()],
            "bank_experts": [s.label for s in bank_specs()],
            "metric": "next-channel top-1 accuracy per slotframe",
            "runtime_s_per_episode": float(np.mean([r["seconds"] for r in results])),
        },
        "streams": records,
        "results": per,
        "groups": {"network": {m: {k: per["network"][m][k] for k in ("top1", "top1_steady", "top1_observed")}
                               for m in METHODS},
                   "nodes": group_nodes},
    }


# --------------------------------------------------------------------- plot
COLORS = {"proposed": style.PALETTE["blue"], "id_only": style.PALETTE["orange"],
          "markov1": style.PALETTE["green"], "ppm": style.PALETTE["purple"]}
MARKERS = {"proposed": "o", "id_only": "s", "markov1": "^", "ppm": "D"}
NAMES = {"proposed": "proposed (+ universal)", "id_only": "bank only",
         "markov1": "Markov-1", "ppm": "PPM-C"}


def _label(name: str, rec: dict) -> str:
    if name == "network":
        return f"network listener   P_d {rec['p_d']:.2f}"
    n = int(name.split("_")[1])
    return f"node {n}{' (root)' if n == T.ROOT_NODE else ''}   P_d {rec['p_d']:.3f}"


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    res, recs = results["results"], results["streams"]
    names = ["network"] + sorted((n for n in res if n != "network"), key=lambda n: -recs[n]["p_d"])
    chance = results["meta"]["chance"]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 6.6), gridspec_kw={"width_ratios": [1.2, 1.0]})

    y = np.arange(len(names))[::-1].astype(float)
    offs = dict(zip(METHODS, (0.27, 0.09, -0.09, -0.27)))
    axA.axvline(chance, color=style.PALETTE["grey"], lw=2.0)
    for yi, n in zip(y, names):
        for m in METHODS:
            axA.plot(res[n][m]["top1_steady"], yi + offs[m], MARKERS[m], color=COLORS[m], ms=6.5,
                     mec="white", mew=1.0)
    axA.set_yticks(y)
    axA.set_yticklabels([_label(n, recs[n]) for n in names], fontsize=8.5)
    axA.axhline(y[0] - 0.5, color="#444", lw=0.9)
    axA.set_xlim(-0.02, 1.03)
    axA.set_ylim(y[-1] - 0.7, y[0] + 0.7)
    w = results["meta"]["window"]
    axA.set_xlabel(f"next-channel top-1 (last {STEADY} slotframes; windows of {w['network']} "
                   f"network / {w['node']} node slotframes)")
    axA.set_title("Real 6TiSCH hopping: network listener and 15 single devices", loc="left")
    handles = [plt.Line2D([], [], ls="", marker=MARKERS[m], color=COLORS[m], ms=7, label=NAMES[m])
               for m in METHODS]
    handles.append(plt.Line2D([], [], color=style.PALETTE["grey"], lw=2.0, label="chance (1/4)"))
    axA.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8.5)
    axA.grid(axis="y", visible=False)

    x = np.arange(results["meta"]["max_det"] + 1)
    for grp, ls, methods in (("network", "-", METHODS), ("nodes", "--", ("proposed", "ppm"))):
        for m in methods:
            if grp == "network":
                s, c = np.asarray(res["network"][m]["by_n"])
            else:
                s, c = np.asarray(results["groups"]["nodes"][m]["by_n"])
            ok = c > 0
            axB.plot(x[ok], s[ok] / c[ok], ls, color=COLORS[m], lw=1.8,
                     label=f"{'network' if grp == 'network' else 'single node'}  {NAMES[m]}")
    axB.axhline(chance, color=style.PALETTE["grey"], lw=1.1)
    axB.set_xlabel("real transmissions observed so far in the window")
    axB.set_ylabel("top-1 accuracy of the next-slotframe call")
    axB.set_xlim(0, x[-1])
    axB.set_ylim(0, 1.03)
    axB.set_title("How many real transmissions it takes", loc="left")
    axB.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)

    fig.tight_layout()
    return style.save(fig, path)


LIT_MARKS = (("ots", "OTS (no training)", "o", "blue"),
             ("cnn_attention", "CNN + attention + hop prior (trained)", "v", "purple"),
             ("tcn", "TCN (trained)", "D", "vermillion"),
             ("tcn_gru", "TCN-GRU (trained)", "d", "sky"),
             ("cnn_lstm", "CNN-LSTM (transfer)", "X", "yellow"),
             ("transformer", "Transformer, phase space (trained)", "*", "grey"),
             ("ble_recovery", "BLE parameter recovery", "^", "green"),
             ("ppm", "PPM-C", "s", "orange"),
             ("markov1", "Markov-1", "P", "black"))


def plot_literature(results: dict, path: str | Path) -> Path:
    """OTS against the literature's predictors on every observer's second half (exp44 style)."""
    import matplotlib.pyplot as plt

    lit, recs = results["literature"]["results"], results.get("streams", {})
    names = ["network"] + sorted((n for n in lit if n != "network"),
                                 key=lambda n: -recs.get(n, {}).get("p_d", 0.0))
    chance = 1.0 / M
    fig, ax = plt.subplots(figsize=(9.5, 7.4))
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        ax.plot([chance] * 2, [yi - 0.3, yi + 0.3], color=style.PALETTE["grey"], lw=1)
        for key, lab, mk, col in LIT_MARKS:
            v = lit[n][key]["top1"]
            if v is not None:
                ax.plot(v, yi, mk, color=style.PALETTE[col], ms=7, mec="white", mew=0.8,
                        label=lab if yi == y[0] else None, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([_label(n, recs[n]) if n in recs else n for n in names], fontsize=8.5)
    ax.axhline(y[0] - 0.5, color="#444", lw=0.9)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(y[-1] - 0.6, y[0] + 0.6)
    L = results["literature"]["meta"]["length"]
    ax.set_xlabel(f"next-channel top-1, second half of each segment ({L['network']} network / "
                  f"{L['node']} node slotframes)")
    ax.grid(axis="y", alpha=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.55, 0.985), fontsize=8.5, handlelength=1)
    fig.suptitle("Real 6TiSCH: trained on the first half of each segment, scored on the second "
                 "(grey tick: chance 1/4)", x=0.55, y=0.89, fontsize=10)
    fig.subplots_adjust(top=0.83, left=0.27)
    return style.save(fig, path)


def report_literature(results: dict) -> None:
    lit = results["literature"]
    head = " ".join(f"{m[:9]:>9s}" for m in LIT_METHODS)
    print(f"\n  literature panel (top-1, second half)\n  {'observer':16s} {'det/seg':>7s} | {head}")
    for n in ["network"] + sorted(k for k in lit["results"] if k != "network"):
        a = lit["results"][n]
        vals = " ".join(f"{a[m]['top1']:9.3f}" for m in LIT_METHODS)
        print(f"  {n:16s} {a['detections_per_segment']:7.1f} | {vals}")
    for g, v in lit["groups"].items():
        print(f"  {g:16s} {'':7s} | " + " ".join(f"{v[m]:9.3f}" for m in LIT_METHODS))


# --------------------------------------------------------------------- main
def report(results: dict) -> None:
    meta = results["meta"]
    law = meta["law"]
    print(f"\n  TSCH rule: channel = {law['sequence_all_slots']}[ASN mod 4] on "
          f"{law['agree_all_slots']:.5f} of logged slots, {law['agree_tx']:.6f} of TX slots")
    head = " ".join(f"{NAMES[m][:8]:>8s}" for m in METHODS)
    print(f"  {'observer':16s} {'P_d':>6s} {'win':>5s} {'det/w':>6s} | {head}  (steady)  | proposed: "
          f"observed-only, locked, transmissions before lock, carried by | bank")
    for n in ["network"] + sorted(k for k in results["results"] if k != "network"):
        a, rec = results["results"][n], results["streams"][n]
        vals = " ".join(f"{a[m]['top1_steady']:8.3f}" for m in METHODS)
        p = a["proposed"]
        print(f"  {n:16s} {rec['p_d']:6.3f} {rec['window']:5d} {a['detections_per_window']:6.1f} | {vals} | "
              f"{p['top1_observed']:.3f} {p['locked_frac']:.2f} {p['det_before_lock_median']} {p['dominant']} | "
              f"{a['bank']['decisions']}")
    for g, v in results["groups"].items():
        vals = "  ".join(f"{m} {v[m]['top1_steady']:.3f}/{v[m]['top1']:.3f}" for m in METHODS)
        print(f"  {g:8s} (steady/all) {vals}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", help="6tisch_dataset.zip (Zenodo 7468518) or its unpacked folder")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--cache", default=str(C.RESULTS_DIR / "cache" / "tsch_logatec_slots.npz"),
                   help="parsed-log cache (.npz); reused when present")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--literature", action="store_true",
                   help="also run the literature panel (trained TCN / CNN+attention, BLE recovery)")
    p.add_argument("--literature-only", action="store_true",
                   help="run only the literature panel and merge it into the existing results")
    p.add_argument("--lit-segments", type=int, default=LIT_SEGMENTS)
    p.add_argument("--lit-steps", type=int, default=LIT_STEPS)
    p.add_argument("--lit-seeds", type=int, default=len(LIT_SEEDS))
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        if not args.data:
            p.error("--data is required unless --plot-only")
        kw = dict(workers=args.workers, cache=args.cache,
                  literature=args.literature or args.literature_only,
                  lit_segments=args.lit_segments, lit_steps=args.lit_steps,
                  lit_seeds=tuple(range(args.lit_seeds)), skip_main=args.literature_only)
        results = compute(args.data, **kw)
        if args.literature_only:
            results = {**(load_json(jpath) if jpath.exists() else {}), **results}
        save_json(results, jpath)
    if "results" in results:
        fig = plot(results, C.FIG_DIR / f"{NAME}.png")
        print(f"[{NAME}] wrote {jpath} and {fig}")
        report(results)
    if "literature" in results:
        fig = plot_literature(results, C.FIG_DIR / f"{NAME}_literature.png")
        print(f"[{NAME}] wrote {fig}")
        report_literature(results)


if __name__ == "__main__":
    main()

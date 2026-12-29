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


# --------------------------------------------------------------- experiment
def compute(data: str | Path, *, workers: int | None = None, cache: str | Path | None = None,
            n_windows: dict | None = None) -> dict:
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
    return summarise(records, results, law, epoch, span)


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
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        if not args.data:
            p.error("--data is required unless --plot-only")
        results = compute(args.data, workers=args.workers, cache=args.cache)
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    report(results)


if __name__ == "__main__":
    main()

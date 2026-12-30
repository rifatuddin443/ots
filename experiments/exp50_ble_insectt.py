"""Experiment 50: next-channel prediction on real BLE hopping (InSecTT dataset).

Every other experiment draws its hop sequences from the simulator. This one
runs the same predictor on hop sequences that real radios produced: three BLE
connections per measurement set between Nordic nRF52840 boards, captured by a
HackRF One and an Ubertooth One parked on BLE data channel 22 (the InSecTT BLE
Channel Sniff Dataset, Karoliny et al., CC-BY 4.0).

Because the sniffer saw one channel only, each connection's full hop sequence is
first rebuilt from its channel-22 sightings with the Bluetooth channel-selection
algorithms (:mod:`experiments.ble_insectt`). The reconstruction is checked, not
assumed: it has to put the sightings on channel 22, and it measures the sniffer's
real detection probability and phantom-detection rate on the way.

BLE is a **new algorithm** for the bank: no expert was built for either channel-
selection algorithm, so the run tests the paper's zero-shot claim on real data.

* **CSA#1** (BLE 4.x) is an additive recurrence mod 37 with a channel remap: a
  *structured* generator, period 37, that the rule-search / universal experts
  should learn within about one period.
* **CSA#2** (BLE 5) is a keyed 16-bit permutation of the event counter. To an
  observer without a CSA#2 expert it is as unpredictable as a keyed CSPRNG, so
  the correct behaviour is chance-level prediction and *no* false identification.

Methods, all on the same windows and the same sensor-aware likelihoods (exp14's
protocol and expert ranges): ``proposed`` (Fixed-Share + universal predictor),
``id_only`` (Fixed-Share over the identification experts), the paper's external
baselines from exp23 (online Markov-1 and PPM-C on the clean stream), and
``chance`` = 1 / (channels in the connection's map). The
identification bank (MSPRT, delta 0.05, with H_0) also reports what it names.

Sensors: ``ideal`` (every hop seen, P_d = 1, P_fa = 0) and ``measured`` (each
connection's own measured channel-22 P_d and phantom rate, applied on every
channel). The hop sequences are real; under ``measured`` the misses and phantoms
are simulated at the rates the real sniffer showed.

The bank's two LFSR experts are left out: they read channel bits and need a
power-of-two channel count, and BLE has 37 data channels (the predictor already
drops ``bm_wide`` for the same reason). Every other expert is unchanged.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments import ble_insectt as B
from experiments import common as C
from experiments import exp23_prediction_baselines as E23
from experiments import style
from fhew.channels import ChannelSet
from fhew.config import build_bank, identification_bank_specs, prediction_expert_specs
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.sensor import SensorModel
from fhew.sim import Episode, run_bank

NAME = "exp50_ble_insectt"

M = B.N_DATA_CHANNELS
WINDOW = 200            # hops per episode (scores WINDOW - 1 next-hop calls)
N_WINDOWS = 8           # episodes per connection, spread evenly over the capture
STEADY = 40             # top-1 over the last STEADY calls (exp14's steady state)
LOCK_MARGIN = 20        # "locked" = right on every call over at least this many final hops
LCG_SEED_MAX = 256      # exp14's enumeration ranges
WEAK_KEYSPACE = 256
NEEDS_POW2 = {"lfsr", "filtered_lfsr"}
METHODS = ("proposed", "id_only", "markov1", "ppm")


def pred_specs():
    return [s for s in prediction_expert_specs(M, lcg_seed_max=LCG_SEED_MAX,
                                               weak_keyspace=WEAK_KEYSPACE)
            if s.family not in NEEDS_POW2]


def id_only_specs():
    return [s for s in identification_bank_specs(M, lcg_seed_max=LCG_SEED_MAX,
                                                 weak_keyspace=WEAK_KEYSPACE)
            if s.family not in NEEDS_POW2]


def bank_specs():
    """exp12/exp13's identification bank (one expert per family), minus LFSRs."""
    return [s for s in identification_bank_specs(M) if s.family not in NEEDS_POW2]


# ------------------------------------------------------------------- worker
_MODELS: dict = {}


def _models(p_d: float, p_fa: float):
    key = (p_d, p_fa)
    if key not in _MODELS:
        if len(_MODELS) >= 3:
            _MODELS.clear()
        ch = ChannelSet.of_size(M)
        sensor = SensorModel(p_d=p_d, p_fa=p_fa)
        _MODELS[key] = (
            ch, sensor,
            ChannelPredictor(ch, sensor, specs=pred_specs()),
            ChannelPredictor(ch, sensor, specs=id_only_specs()),
            build_bank(ch, WINDOW, sensor, bank_specs(),
                       stopping={"kind": "msprt", "delta": 0.05}),
        )
    return _MODELS[key]


def _predictor_hits(pred: ChannelPredictor, true: np.ndarray, obs) -> dict:
    """Same scoring as :func:`fhew.predict.predict_over_episode`, kept per slot."""
    pred.reset()
    h1, h3, ll = [], [], []
    for t, o in enumerate(obs):
        pred.observe(o)
        if t >= len(obs) - 1:
            continue
        p = pred.predict_next()
        nxt = int(true[t + 1])
        order = np.argsort(p)[::-1]
        h1.append(int(nxt == order[0]))
        h3.append(int(nxt in order[:3]))
        ll.append(-float(np.log(max(float(p[nxt]), 1e-12))))
    h1 = np.asarray(h1)
    miss = np.nonzero(h1 == 0)[0]
    lock = 0 if miss.size == 0 else int(miss[-1]) + 1
    return {"hits": h1.tolist(), "top1": float(h1.mean()), "top1_steady": float(h1[-STEADY:].mean()),
            "top3": float(np.mean(h3)), "logloss": float(np.mean(ll)),
            "lock": lock if lock <= len(h1) - LOCK_MARGIN else None,
            "dominant": pred.dominant_expert()}


def _baseline_hits(model, true: np.ndarray, obs) -> dict:
    """exp23's external baselines (observe slot t, then call slot t+1), per slot."""
    model.reset()
    hits = []
    for t, o in enumerate(obs[:-1]):
        model.observe(o)
        hits.append(int(int(np.argmax(model.predict())) == int(true[t + 1])))
    hits = np.asarray(hits)
    return {"hits": hits.tolist(), "top1": float(hits.mean()),
            "top1_steady": float(hits[-STEADY:].mean())}


def run_task(task: dict) -> dict:
    ch, sensor, proposed, id_only, bank = _models(task["p_d"], task["p_fa"])
    true = np.asarray(task["seq"], dtype=np.int64)
    obs = sensor.observe(true, ch, np.random.default_rng(task["seed"]))
    t0 = time.perf_counter()
    out = {k: task[k] for k in ("conn", "cand", "win", "sensor")}
    out["proposed"] = _predictor_hits(proposed, true, obs)
    out["id_only"] = _predictor_hits(id_only, true, obs)
    out["markov1"] = _baseline_hits(E23.Markov1(M), true, obs)
    out["ppm"] = _baseline_hits(E23.PPM(M), true, obs)
    ep = Episode(true_label=f"CSA{task['csa']}", true_channels=true, observations=obs,
                 window=len(true), channels=ch, p_d=sensor.p_d, p_fa=sensor.p_fa,
                 seed=int(task["seed"][0]), target_label="unknown")
    r = run_bank(bank, ep)
    out["bank"] = {"decision": r.decision_label, "declared": bool(r.declared),
                   "tau": int(r.tau_stop)}
    out["seconds"] = time.perf_counter() - t0
    return out


# --------------------------------------------------------------- experiment
def _connection_record(i: int, c: B.Connection) -> dict:
    return {
        "id": i, "name": c.trace.name, "sniffer": c.trace.sniffer, "set": c.trace.set_id,
        "access_address": c.trace.access_address, "readme_nr": c.readme_nr,
        "csa": c.csa, "interval_ms": c.interval_ms, "chmap": hex(c.chmap),
        "n_used": int(len(c.used)), "n_events": c.n_events, "sightings": c.sightings,
        "match": c.fit.match, "p_d": c.fit.p_d, "strays": c.fit.strays,
        "phantom_rate": c.fit.strays / c.n_events,
        "clock_ratio": c.timing.clock_ratio, "gap_frac_p99": c.timing.frac_p99,
        "doubtful_gaps": c.timing.doubtful_gaps,
        "params": (c.fit.params if c.csa == 2
                   else sorted({p["hop"] for p in c.fit.params})),
        "hop_identified": c.csa == 2 or len({p["hop"] for p in c.fit.params}) == 1,
        "all_fits": c.all_fits,
    }


def compute(data: str | Path, *, workers: int | None = None, n_windows: int = N_WINDOWS,
            window: int = WINDOW) -> dict:
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    traces = B.load_traces(data)
    with ProcessPoolExecutor(workers) as pool:
        conns = list(pool.map(B.reconstruct, traces))
    records = [_connection_record(i, c) for i, c in enumerate(conns)]
    print(f"[{NAME}] reconstructed {len(conns)} connections")

    tasks = []
    for i, c in enumerate(conns):
        sensors = {"ideal": (1.0, 0.0),
                   "measured": (round(min(c.fit.p_d, 1.0), 3),
                                round(c.fit.strays / c.n_events, 5))}
        starts = np.linspace(0, c.n_events - window, n_windows).astype(int)
        for k, (params, seq) in enumerate(c.sequences()):
            for w, s0 in enumerate(starts):
                for j, (sname, (p_d, p_fa)) in enumerate(sensors.items()):
                    tasks.append({"conn": i, "cand": k, "params": params, "win": w,
                                  "sensor": sname, "p_d": p_d, "p_fa": p_fa, "csa": c.csa,
                                  "seq": seq[s0:s0 + window], "seed": [28, i, k, w, j]})
        records[i]["sensors"] = {k: {"p_d": v[0], "p_fa": v[1]} for k, v in sensors.items()}
        records[i]["window_starts"] = starts.tolist()
    print(f"[{NAME}] {len(tasks)} episodes on {workers} workers")
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(run_task, tasks, chunksize=2))
    print(f"[{NAME}] episodes done in {time.time() - t0:.0f}s")
    return summarise(records, tasks, results, window)


def summarise(records, tasks, results, window) -> dict:
    by = {}
    for task, r in zip(tasks, results):
        by.setdefault((r["conn"], r["sensor"]), []).append((task, r))
    methods = METHODS
    per_conn = {}
    for (ci, sname), rows in sorted(by.items()):
        rec = records[ci]
        cands = sorted({r["cand"] for _, r in rows})
        cand_means = {}
        for k in cands:
            sub = [r for _, r in rows if r["cand"] == k]
            cand_means[k] = {
                m: {key: float(np.mean([r[m][key] for r in sub]))
                    for key in ("top1", "top1_steady", "top3", "logloss") if key in sub[0][m]}
                for m in methods}
        agg = {}
        for m in methods:
            agg[m] = {}
            for key in cand_means[cands[0]][m]:
                vals = [cand_means[k][m][key] for k in cands]
                agg[m][key] = float(np.mean(vals))
                if len(vals) > 1:
                    agg[m][key + "_range"] = [float(min(vals)), float(max(vals))]
        locks = [r["proposed"]["lock"] for _, r in rows]
        agg["proposed"]["locked_frac"] = float(np.mean([x is not None for x in locks]))
        agg["proposed"]["lock_median"] = (float(np.median([x for x in locks if x is not None]))
                                         if any(x is not None for x in locks) else None)
        agg["proposed"]["dominant"] = dict(Counter(r["proposed"]["dominant"] for _, r in rows))
        agg["bank"] = {
            "decisions": dict(Counter(r["bank"]["decision"] for _, r in rows)),
            "declared_frac": float(np.mean([r["bank"]["declared"] for _, r in rows])),
            "tau_median": float(np.median([r["bank"]["tau"] for _, r in rows])),
        }
        if len(cands) > 1:
            agg["per_hop_top1_steady"] = {
                str(next(t["params"]["hop"] for t, r in rows if r["cand"] == k)):
                    cand_means[k]["proposed"]["top1_steady"] for k in cands}
        agg["chance"] = 1.0 / rec["n_used"]
        agg["episodes"] = len(rows)
        agg["curve"] = {m: np.mean([r[m]["hits"] for _, r in rows], axis=0).tolist()
                        for m in methods}
        per_conn.setdefault(str(ci), {})[sname] = agg

    groups = {}
    for sname in ("ideal", "measured"):
        for csa in (1, 2):
            ids = [str(r["id"]) for r in records if r["csa"] == csa]
            g = {m: {key: float(np.mean([per_conn[i][sname][m][key] for i in ids]))
                     for key in ("top1", "top1_steady")} for m in methods}
            g["chance"] = float(np.mean([per_conn[i][sname]["chance"] for i in ids]))
            g["n_connections"] = len(ids)
            g["curve"] = {m: np.mean([per_conn[i][sname]["curve"][m] for i in ids], axis=0).tolist()
                          for m in methods}
            dec = Counter()
            for i in ids:
                dec.update(per_conn[i][sname]["bank"]["decisions"])
            g["bank_decisions"] = dict(dec)
            groups[f"{sname}/CSA{csa}"] = g

    return {
        "meta": {
            "dataset": "InSecTT BLE Channel Sniff Dataset v1.1.1 (Karoliny et al., CC-BY 4.0)",
            "M": M, "window": window, "n_windows": int(max(r["win"] for r in results) + 1),
            "steady": STEADY, "lock_margin": LOCK_MARGIN,
            "pred_experts": [s.label for s in pred_specs()],
            "id_only_experts": [s.label for s in id_only_specs()],
            "bank_experts": [s.label for s in bank_specs()],
            "dropped_experts": sorted(NEEDS_POW2),
            "metric": "next-channel top-1 accuracy",
            "runtime_s_per_episode": float(np.mean([r["seconds"] for r in results])),
        },
        "connections": records,
        "results": per_conn,
        "groups": groups,
    }


# --------------------------------------------------------------------- plot
COLORS = {"proposed": style.PALETTE["blue"], "id_only": style.PALETTE["orange"],
          "markov1": style.PALETTE["green"], "ppm": style.PALETTE["purple"]}
MARKERS = {"proposed": "o", "id_only": "s", "markov1": "^", "ppm": "D"}
NAMES = {"proposed": "proposed (+ universal)", "id_only": "bank only",
         "markov1": "Markov-1", "ppm": "PPM-C"}


def plot(results: dict, path: str | Path, sensor: str = "measured") -> Path:
    import matplotlib.pyplot as plt

    recs = sorted(results["connections"], key=lambda r: (r["csa"], r["sniffer"], r["set"]))
    res = results["results"]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 7.2),
                                   gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: steady-state top-1 per real connection (dot plot, one row each).
    y = np.arange(len(recs))[::-1].astype(float)
    offs = dict(zip(METHODS, (0.27, 0.09, -0.09, -0.27)))
    for yi, r in zip(y, recs):
        a = res[str(r["id"])][sensor]
        axA.plot([a["chance"]] * 2, [yi - 0.4, yi + 0.4], color=style.PALETTE["grey"], lw=2.2)
        for m in METHODS:
            if "top1_steady_range" in a[m]:          # CSA#1 hop increment not identifiable
                lo, hi = a[m]["top1_steady_range"]
                axA.plot([lo, hi], [yi + offs[m]] * 2, color=COLORS[m], lw=1.4)
            axA.plot(a[m]["top1_steady"], yi + offs[m], MARKERS[m], color=COLORS[m], ms=6.5,
                     mec="white", mew=1.0)
    labels = [f"{'HackRF' if r['sniffer'] == 'hackrf' else 'Ubertooth'} s{r['set']} "
              f"{r['access_address']}  {r['interval_ms']:g} ms, {r['n_used']} ch" for r in recs]
    axA.set_yticks(y)
    axA.set_yticklabels(labels, fontsize=8.5)
    split = y[[r["csa"] for r in recs].index(2)] + 0.5
    axA.axhline(split, color="#444", lw=0.9)
    axA.text(0.5, split + 0.12, "CSA#1 (BLE 4.x): structured, period 37", ha="center",
             va="bottom", fontsize=9.5, color="#222")
    axA.text(0.5, split - 0.16, "CSA#2 (BLE 5): keyed permutation", ha="center", va="top",
             fontsize=9.5, color="#222")
    axA.set_xlim(-0.02, 1.03)
    axA.set_ylim(y[-1] - 0.7, y[0] + 0.7)
    axA.set_xlabel("next-channel top-1 accuracy (last 40 of 200 hops)")
    axA.set_title(f"18 real BLE connections, {sensor} sensor", loc="left")
    handles = [plt.Line2D([], [], ls="", marker=MARKERS[m], color=COLORS[m], ms=7,
                          label=NAMES[m]) for m in METHODS]
    handles.append(plt.Line2D([], [], color=style.PALETTE["grey"], lw=2.2,
                              label="chance (1 / channels in map)"))
    axA.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3,
               fontsize=8.5)
    axA.grid(axis="y", visible=False)

    # Panel B: top-1 at each hop, averaged over connections and windows.
    x = None
    for csa, ls, methods in ((1, "-", METHODS[:3] + ("ppm",)), (2, "--", ("proposed",))):
        g = results["groups"][f"{sensor}/CSA{csa}"]
        for m in dict.fromkeys(methods):
            curve = np.asarray(g["curve"][m])
            x = np.arange(1, curve.size + 1)
            axB.plot(x, curve, ls, color=COLORS[m], lw=1.7,
                     label=f"CSA#{csa}  {NAMES[m]}")
        axB.axhline(g["chance"], color=style.PALETTE["grey"], ls=ls, lw=1.1)
    axB.axvline(37, color="#666", lw=0.8, ls=":")
    axB.text(39, 0.47, "one CSA#1 period\n(37 hops)", fontsize=8.5, color="#444", va="center")
    axB.set_xlabel("hops observed")
    axB.set_ylabel("top-1 accuracy at that hop")
    axB.set_xlim(0, x[-1] + 1)
    axB.set_ylim(0, 1.03)
    axB.set_title("Learning the real hop pattern from scratch", loc="left")
    axB.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)

    fig.tight_layout()
    return style.save(fig, path)


# --------------------------------------------------------------------- main
def report(results: dict) -> None:
    head = " ".join(f"{NAMES[m][:8]:>8s}" for m in METHODS)
    print(f"\n  {'connection':27s} {'CSA':>3s} {'ms':>6s} {'ch':>3s} {'match':>6s} {'P_d':>6s} "
          f"{'strays':>6s} | {head} {'chance':>7s}  bank decisions (measured sensor)")
    for r in sorted(results["connections"], key=lambda r: (r["csa"], r["name"])):
        a = results["results"][str(r["id"])]["measured"]
        rng = a["proposed"].get("top1_steady_range")
        extra = f"  proposed {rng[0]:.2f}-{rng[1]:.2f} over the 12 hop increments" if rng else ""
        vals = " ".join(f"{a[m]['top1_steady']:8.3f}" for m in METHODS)
        print(f"  {r['name']:27s} {r['csa']:3d} {r['interval_ms']:6.2f} {r['n_used']:3d} "
              f"{r['match']:6.3f} {r['p_d']:6.3f} {r['strays']:6d} | {vals} {a['chance']:7.3f}  "
              f"{a['bank']['decisions']}{extra}")
    print()
    for key, g in results["groups"].items():
        vals = "  ".join(f"{m} {g[m]['top1_steady']:.3f}/{g[m]['top1']:.3f}" for m in METHODS)
        print(f"  {key:15s} (steady/all) {vals}  chance {g['chance']:.3f}  bank {g['bank_decisions']}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", help="InSecTT release zip or unpacked folder")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--n-windows", type=int, default=N_WINDOWS)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        if not args.data:
            p.error("--data is required unless --plot-only")
        results = compute(args.data, workers=args.workers, n_windows=args.n_windows)
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    report(results)


if __name__ == "__main__":
    main()

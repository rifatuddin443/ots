"""Experiment 30: the Fixed-Share share rate, between switch recovery and silence.

exp29's literature panel found that on sparse 6TiSCH devices the predictor loses a
correct lock during long silences: the mixture applies its share step
``w <- (1 - alpha) w + alpha / N`` on every slot, also on slots with nothing
detected, so over a few thousand empty slotframes a locked expert's weight bleeds
back to uniform. The share step exists for the opposite case, a transmitter that
switches algorithm, where it lets a dead expert come back. This experiment measures
both sides for a range of share rates and for one structural change, the share
step applied only on slots that carry a detection (``share_on_silence=False``).

Configurations (``CONFIGS``): alpha in {0.02 (the default), 0.005, 0.002, 0.0005, 0}
with the share on every slot, and alpha = 0.02 with the share on detections only.

Part A (synthetic switches, M = 16): two library generators back to back, the
switch at hop 150 of 300, on a strong, a typical and a sparse sensor, with and
without the regime monitor (CUSUM on surprise, flushing weights and context on an
alarm). Scored: steady top-1 before the switch (its last 40 hops), the recovery
time after it (:func:`fhew.regime.recovery_time`, 6-hop window, 60%), the share
that recovered within the 150 hops, and steady top-1 over the last 40 hops.

Part B (real 6TiSCH, exp29's data and protocol, ``proposed`` only): the 212
windows of exp29 (steady top-1 over the last 40 slotframes) and the 48
literature-panel segments (top-1 over each segment's second half, with the
second half also split by slotframes since the last detection).
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import exp29_tsch_logatec as E29
from experiments import style
from experiments import tsch_logatec as T
from fhew.channels import ChannelSet
from fhew.config import prediction_expert_specs
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.regime import recovery_time
from fhew.scenarios import make_switch_episode
from fhew.sensor import Detection, Observation, SensorModel

NAME = "exp30_share_rate"

#: (key, alpha, share on silent slots)
CONFIGS = (("a0.02", 0.02, True), ("a0.005", 0.005, True), ("a0.002", 0.002, True),
           ("a0.0005", 0.0005, True), ("a0", 0.0, True), ("a0.02_gated", 0.02, False))
LABELS = {"a0.02": "alpha 0.02 (default)", "a0.005": "alpha 0.005", "a0.002": "alpha 0.002",
          "a0.0005": "alpha 0.0005", "a0": "alpha 0", "a0.02_gated": "alpha 0.02, detections only"}

# ----------------------------------------------------------------- part A
M_SYN = C.DEFAULT_M
WINDOW, SWITCH = 300, 150
STEADY = 40
SENSORS = {"strong": (0.95, 0.01), "typical": (0.8, 0.02), "sparse": (0.3, 0.0)}
PAIRS = (("lfsr", "lcg"), ("lcg", "lfsr"), ("lfsr", "lagged_fib"), ("lagged_fib", "lcg"),
         ("markov", "lfsr"), ("lcg", "markov"))
N_SEEDS = 10
DETECTOR = {"kind": "cusum", "k": 0.5, "h": 5.5, "warmup": 18, "ewma": 0.03}


def _syn_specs():
    return prediction_expert_specs(M_SYN, lcg_seed_max=256, weak_keyspace=256)


def switch_task(task: dict) -> dict:
    """All configurations on one (sensor, pair, seed, monitor) switch episode."""
    ch = ChannelSet.of_size(M_SYN)
    sensor = SensorModel(*SENSORS[task["sensor"]])
    a, b = task["pair"]
    ep = make_switch_episode([(a, {}), (b, {})], ch, sensor, WINDOW,
                             np.random.default_rng(task["seed"]), switch_at=SWITCH)
    out = {k: task[k] for k in ("sensor", "seed", "monitor")}
    out["pair"] = f"{a}>{b}"
    specs = _syn_specs()
    for key, alpha, silent in CONFIGS:
        pred = ChannelPredictor(ch, sensor, specs=specs, horizon=WINDOW + 8, alpha=alpha,
                                share_on_silence=silent, monitor=task["monitor"],
                                detector_kwargs=DETECTOR)
        hits = []
        for t, o in enumerate(ep.observations[:-1]):
            pred.observe(o)
            hits.append(int(np.argmax(pred.predict_next()) == ep.true_channels[t + 1]))
        h = np.asarray(hits)
        # hits[t] scores slot t+1, so the first post-switch call is hits[SWITCH - 1]
        rec = recovery_time(h, SWITCH - 1, window=6, thresh=0.6)
        out[key] = {"pre": float(h[SWITCH - 1 - STEADY:SWITCH - 1].mean()),
                    "post": float(h[-STEADY:].mean()), "recovery": rec,
                    "alarms": len(pred.alarms)}
    return out


def switch_tasks(n_seeds: int = N_SEEDS) -> list[dict]:
    return [{"sensor": s, "pair": p, "seed": seed, "monitor": mon}
            for s in SENSORS for p in PAIRS for seed in C.seeds(n_seeds) for mon in (False, True)]


def summarise_switch(rows: list[dict]) -> dict:
    out = {}
    for mon in (False, True):
        for s in SENSORS:
            sel = [r for r in rows if r["monitor"] == mon and r["sensor"] == s]
            cell = {}
            for key, _, _ in CONFIGS:
                rec = np.array([r[key]["recovery"] for r in sel], dtype=float)
                fin = rec[np.isfinite(rec)]
                cell[key] = {"pre": float(np.mean([r[key]["pre"] for r in sel])),
                             "post": float(np.mean([r[key]["post"] for r in sel])),
                             "recovered": float(np.isfinite(rec).mean()),
                             "recovery_median": float(np.median(fin)) if fin.size else None,
                             "recovery_mean": float(fin.mean()) if fin.size else None,
                             "by_pair": {p: float(np.mean([r[key]["post"] for r in sel
                                                           if r["pair"] == p]))
                                         for p in sorted({r["pair"] for r in sel})}}
            out[f"{'monitor' if mon else 'plain'}/{s}"] = cell
    return out


# ----------------------------------------------------------------- part B
SINCE_BINS = (0, 50, 200, 1000, 10 ** 9)     # slotframes since the last detection


def _tsch_run(alpha: float, silent: bool, p_d: float, obs, true, *, horizon: int):
    pred = ChannelPredictor(ChannelSet.of_size(E29.M), SensorModel(p_d=p_d, p_fa=0.0),
                            specs=E29.pred_specs(), horizon=horizon, alpha=alpha,
                            share_on_silence=silent)
    hits = []
    for t, o in enumerate(obs[:-1]):
        pred.observe(o)
        hits.append(int(np.argmax(pred.predict_next()) == true[t + 1]))
    return np.asarray(hits)


def _obs(length: int, pairs) -> tuple[list, np.ndarray]:
    dets: dict[int, list[int]] = {}
    for off, c in pairs:
        dets.setdefault(int(off), []).append(int(c))
    obs = [Observation(t, tuple(Detection(t, c) for c in dets.get(t, ())), E29.M)
           for t in range(length)]
    return obs, np.array([t in dets for t in range(length)])


def window_task(task: dict) -> dict:
    """exp29 window: steady top-1 of ``proposed`` per configuration."""
    L = task["window"]
    true = np.array([E29.CH_INDEX[c] for c in T.slot_channel(task["k0"] + np.arange(L))])
    obs, _ = _obs(L, task["obs"])
    out = {"stream": task["stream"], "win": task["win"]}
    for key, alpha, silent in CONFIGS:
        h = _tsch_run(alpha, silent, task["p_d"], obs, true, horizon=256)
        out[key] = float(h[-E29.STEADY:].mean())
    return out


def segment_task(task: dict) -> dict:
    """exp29 literature segment: second-half top-1 per configuration, and by silence."""
    L = task["length"]
    true = np.array([E29.CH_INDEX[c] for c in T.slot_channel(task["k0"] + np.arange(L))])
    obs, present = _obs(L, task["obs"])
    start = L // 2
    p_d = max(float(present[:start].mean()), 1e-3)
    # slotframes since the last detection, as seen when calling slot t+1
    last = np.maximum.accumulate(np.where(present, np.arange(L), -10 ** 9))
    since = (np.arange(L) - last)[:-1]
    out = {"stream": task["stream"], "seg": task["seg"]}
    for key, alpha, silent in CONFIGS:
        h = _tsch_run(alpha, silent, p_d, obs, true, horizon=L + 8)[start - 1:]
        s = since[start - 1:]
        out[key] = {"top1": float(h.mean()),
                    "by_since": [[float(h[(s >= lo) & (s < hi)].sum()), int(((s >= lo) & (s < hi)).sum())]
                                 for lo, hi in zip(SINCE_BINS[:-1], SINCE_BINS[1:])]}
    return out


def tsch_tasks(data, cache, workers) -> tuple[list[dict], list[dict]]:
    slots = T.load_slots(data, workers=workers, cache=cache)
    mask, epoch = T.main_epoch(slots["t"], slots["asn"])
    st = T.streams(slots, mask)
    k_lo, k_hi = epoch["asn_min"] // T.SLOTFRAME, epoch["asn_max"] // T.SLOTFRAME
    span = k_hi - k_lo + 1
    windows = []
    for name, s in st.items():
        kind = E29.kind_of(name)
        window = E29.WINDOW[kind]
        p_d = round(int(np.unique(s["k"]).size) / span, 4)
        for w, k0 in enumerate(np.linspace(k_lo, k_hi - window, E29.N_WINDOWS[kind]).astype(np.int64)):
            a, b = np.searchsorted(s["k"], [k0, k0 + window])
            if b == a:
                continue
            windows.append({"stream": name, "win": w, "k0": int(k0), "window": window, "p_d": p_d,
                            "obs": [(int(k - k0), E29.CH_INDEX[int(c)])
                                    for k, c in zip(s["k"][a:b], s["ch"][a:b])]})
    segments = E29.literature_tasks(st, k_lo, k_hi)
    return windows, segments


def summarise_tsch(windows: list[dict], segments: list[dict]) -> dict:
    keys = [k for k, _, _ in CONFIGS]
    nodes_w = [r for r in windows if r["stream"] != "network"]
    net_w = [r for r in windows if r["stream"] == "network"]
    nodes_s = [r for r in segments if r["stream"] != "network"]
    net_s = [r for r in segments if r["stream"] == "network"]

    def by_since(rows, k):
        a = np.sum([r[k]["by_since"] for r in rows], axis=0)
        return [float(x / n) if n else None for x, n in a]

    return {
        "windows": {"network": {k: float(np.mean([r[k] for r in net_w])) for k in keys},
                    "nodes": {k: float(np.mean([r[k] for r in nodes_w])) for k in keys},
                    "n": {"network": len(net_w), "nodes": len(nodes_w)}},
        "segments": {"network": {k: float(np.mean([r[k]["top1"] for r in net_s])) for k in keys},
                     "nodes": {k: float(np.mean([r[k]["top1"] for r in nodes_s])) for k in keys},
                     "nodes_min": {k: float(np.min([r[k]["top1"] for r in nodes_s])) for k in keys},
                     "nodes_by_since": {k: by_since(nodes_s, k) for k in keys},
                     "since_bins": list(SINCE_BINS),
                     "n": {"network": len(net_s), "nodes": len(nodes_s)}},
        "segment_rows": [{"stream": r["stream"], "seg": r["seg"],
                          **{k: r[k]["top1"] for k in keys}} for r in segments],
    }


# --------------------------------------------------------------- experiment
def compute(data=None, *, cache=None, workers=None, n_seeds: int = N_SEEDS,
            skip_tsch: bool = False) -> dict:
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    out = {"meta": {"configs": [list(c) for c in CONFIGS], "M_synthetic": M_SYN,
                    "window": WINDOW, "switch_at": SWITCH, "steady": STEADY,
                    "sensors": SENSORS, "pairs": [list(p) for p in PAIRS], "n_seeds": n_seeds,
                    "detector": DETECTOR}}
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(switch_task, switch_tasks(n_seeds), chunksize=4))
    out["switch"] = summarise_switch(rows)
    print(f"[{NAME}] part A: {len(rows)} switch episodes in {time.time() - t0:.0f}s")
    if not skip_tsch and data:
        windows, segments = tsch_tasks(data, cache, workers)
        segments.sort(key=lambda t: -t["length"])
        t0 = time.time()
        with ProcessPoolExecutor(workers) as pool:
            seg_rows = list(pool.map(segment_task, segments))
            win_rows = list(pool.map(window_task, windows, chunksize=2))
        out["tsch"] = summarise_tsch(win_rows, seg_rows)
        print(f"[{NAME}] part B: {len(segments)} segments, {len(windows)} windows "
              f"in {time.time() - t0:.0f}s")
    return out


# --------------------------------------------------------------------- plot
COLORS = {"a0.02": style.PALETTE["blue"], "a0.005": style.PALETTE["sky"],
          "a0.002": style.PALETTE["green"], "a0.0005": style.PALETTE["yellow"],
          "a0": style.PALETTE["vermillion"], "a0.02_gated": style.PALETTE["purple"]}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    keys = [k for k, _, _ in CONFIGS]
    has_tsch = "tsch" in results
    fig, axes = plt.subplots(1, 3 if has_tsch else 2, figsize=(15 if has_tsch else 10, 5.2))
    x = np.arange(len(SENSORS))
    wd = 0.8 / len(keys)
    for ax, mode in zip(axes[:2], ("plain", "monitor")):
        for i, k in enumerate(keys):
            post = [results["switch"][f"{mode}/{s}"][k]["post"] for s in SENSORS]
            pre = [results["switch"][f"{mode}/{s}"][k]["pre"] for s in SENSORS]
            xs = x - 0.4 + wd * (i + 0.5)
            ax.bar(xs, post, wd, color=COLORS[k], label=LABELS[k])
            ax.plot(xs, pre, "_", color="black", ms=9, mew=1.6)
        ax.set_xticks(x, [f"{s}\nP_d {SENSORS[s][0]}" for s in SENSORS])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("top-1, last 40 hops after the switch")
        ax.set_title(("No regime monitor" if mode == "plain" else "With the regime monitor")
                     + " (tick: before the switch)", loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, loc="lower left")
    if has_tsch:
        ax = axes[2]
        ts = results["tsch"]
        groups = (("windows", "nodes", "exp29 windows\n(single devices)"),
                  ("segments", "nodes", "literature segments\n(single devices)"),
                  ("segments", "network", "literature segments\n(network)"))
        for i, k in enumerate(keys):
            vals = [ts[a][b][k] for a, b, _ in groups]
            ax.bar(np.arange(len(groups)) - 0.4 + wd * (i + 0.5), vals, wd, color=COLORS[k])
        ax.set_xticks(np.arange(len(groups)), [g[2] for g in groups], fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("next-channel top-1")
        ax.set_title("Real 6TiSCH (exp29)", loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return style.save(fig, path)


def report(results: dict) -> None:
    keys = [k for k, _, _ in CONFIGS]
    print("\n  part A: top-1 after switch (last 40) / before / recovered within 150 / median recovery")
    for cell, v in results["switch"].items():
        print(f"  {cell:18s} " + " | ".join(
            f"{k}: {v[k]['post']:.2f}/{v[k]['pre']:.2f}/{v[k]['recovered']:.2f}/{v[k]['recovery_median']}"
            for k in keys))
    if "tsch" in results:
        ts = results["tsch"]
        print("\n  part B (real 6TiSCH):")
        for a in ("windows", "segments"):
            for b in ("network", "nodes"):
                print(f"  {a:9s} {b:8s} " + "  ".join(f"{k} {ts[a][b][k]:.3f}" for k in keys))
        print("  segments nodes min " + "  ".join(f"{k} {ts['segments']['nodes_min'][k]:.3f}" for k in keys))
        print(f"  by slotframes since last detection {ts['segments']['since_bins']}:")
        for k in keys:
            print(f"    {k:12s} " + " ".join("  -  " if v is None else f"{v:.3f}"
                                         for v in ts["segments"]["nodes_by_since"][k]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", help="6tisch_dataset.zip for part B (omit to run part A only)")
    p.add_argument("--cache", default=str(C.RESULTS_DIR / "cache" / "tsch_logatec_slots.npz"))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--seeds", type=int, default=N_SEEDS)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        results = compute(args.data, cache=args.cache, workers=args.workers, n_seeds=args.seeds)
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    report(results)


if __name__ == "__main__":
    main()

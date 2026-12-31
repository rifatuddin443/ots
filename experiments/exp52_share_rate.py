"""Experiment 52: the Fixed-Share share rate on real 6TiSCH hopping.

exp51's literature panel found that on sparse 6TiSCH devices the predictor loses a
correct lock during long silences: the mixture applies its share step
``w <- (1 - alpha) w + alpha / N`` on every slot, also on slots with nothing
detected, so over a few thousand empty slotframes a locked expert's weight bleeds
back to uniform. This experiment re-runs ``proposed`` on exp51's real data for a
range of share rates and for one structural change, the share step applied only on
slots that carry a detection (``share_on_silence=False``).

Configurations (``CONFIGS``): alpha in {0.02 (the default), 0.005, 0.002, 0.0005, 0}
with the share on every slot, and alpha = 0.02 with the share on detections only.

Data and protocol are exp51's: its 212 windows (steady top-1 over the last 40
slotframes) and its 48 literature-panel segments (top-1 over each segment's second
half, also split by slotframes since the last detection).

What this cannot test: the share step exists so a dead expert can come back when a
transmitter switches algorithm, and no real stream at hand switches. The 6TiSCH
network ran one hopping rule for the whole five days (the only other "run" in the
logs is 13,566 stale rows), so a lower share rate's cost after a switch is not
measured here.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import exp51_tsch_logatec as E51
from experiments import style
from experiments import tsch_logatec as T
from fhew.channels import ChannelSet
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.sensor import Detection, Observation, SensorModel

NAME = "exp52_share_rate"

#: (key, alpha, share on silent slots)
CONFIGS = (("a0.02", 0.02, True), ("a0.005", 0.005, True), ("a0.002", 0.002, True),
           ("a0.0005", 0.0005, True), ("a0", 0.0, True), ("a0.02_gated", 0.02, False))
LABELS = {"a0.02": "alpha 0.02 (default)", "a0.005": "alpha 0.005", "a0.002": "alpha 0.002",
          "a0.0005": "alpha 0.0005", "a0": "alpha 0", "a0.02_gated": "alpha 0.02, detections only"}

SINCE_BINS = (0, 50, 200, 1000, 10 ** 9)     # slotframes since the last detection


def _tsch_run(alpha: float, silent: bool, p_d: float, obs, true, *, horizon: int):
    pred = ChannelPredictor(ChannelSet.of_size(E51.M), SensorModel(p_d=p_d, p_fa=0.0),
                            specs=E51.pred_specs(), horizon=horizon, alpha=alpha,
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
    obs = [Observation(t, tuple(Detection(t, c) for c in dets.get(t, ())), E51.M)
           for t in range(length)]
    return obs, np.array([t in dets for t in range(length)])


def window_task(task: dict) -> dict:
    """exp51 window: steady top-1 of ``proposed`` per configuration."""
    L = task["window"]
    true = np.array([E51.CH_INDEX[c] for c in T.slot_channel(task["k0"] + np.arange(L))])
    obs, _ = _obs(L, task["obs"])
    out = {"stream": task["stream"], "win": task["win"]}
    for key, alpha, silent in CONFIGS:
        h = _tsch_run(alpha, silent, task["p_d"], obs, true, horizon=256)
        out[key] = float(h[-E51.STEADY:].mean())
    return out


def segment_task(task: dict) -> dict:
    """exp51 literature segment: second-half top-1 per configuration, and by silence."""
    L = task["length"]
    true = np.array([E51.CH_INDEX[c] for c in T.slot_channel(task["k0"] + np.arange(L))])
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
        kind = E51.kind_of(name)
        window = E51.WINDOW[kind]
        p_d = round(int(np.unique(s["k"]).size) / span, 4)
        for w, k0 in enumerate(np.linspace(k_lo, k_hi - window, E51.N_WINDOWS[kind]).astype(np.int64)):
            a, b = np.searchsorted(s["k"], [k0, k0 + window])
            if b == a:
                continue
            windows.append({"stream": name, "win": w, "k0": int(k0), "window": window, "p_d": p_d,
                            "obs": [(int(k - k0), E51.CH_INDEX[int(c)])
                                    for k, c in zip(s["k"][a:b], s["ch"][a:b])]})
    segments = E51.literature_tasks(st, k_lo, k_hi)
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
def compute(data, *, cache=None, workers=None) -> dict:
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    out = {"meta": {"configs": [list(c) for c in CONFIGS], "data": "exp51 (Zenodo 7468518)"}}
    windows, segments = tsch_tasks(data, cache, workers)
    segments.sort(key=lambda t: -t["length"])
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        seg_rows = list(pool.map(segment_task, segments))
        win_rows = list(pool.map(window_task, windows, chunksize=2))
    out["tsch"] = summarise_tsch(win_rows, seg_rows)
    print(f"[{NAME}] {len(segments)} segments, {len(windows)} windows in {time.time() - t0:.0f}s")
    return out


# --------------------------------------------------------------------- plot
COLORS = {"a0.02": style.PALETTE["blue"], "a0.005": style.PALETTE["sky"],
          "a0.002": style.PALETTE["green"], "a0.0005": style.PALETTE["yellow"],
          "a0": style.PALETTE["vermillion"], "a0.02_gated": style.PALETTE["purple"]}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    keys = [k for k, _, _ in CONFIGS]
    ts = results["tsch"]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    groups = (("windows", "network", "exp51 windows\nnetwork"),
              ("windows", "nodes", "exp51 windows\nsingle devices"),
              ("segments", "network", "literature segments\nnetwork"),
              ("segments", "nodes", "literature segments\nsingle devices"))
    wd = 0.8 / len(keys)
    for i, k in enumerate(keys):
        axA.bar(np.arange(len(groups)) - 0.4 + wd * (i + 0.5), [ts[a][b][k] for a, b, _ in groups],
                wd, color=COLORS[k], label=LABELS[k])
    axA.set_xticks(np.arange(len(groups)), [g[2] for g in groups], fontsize=8.5)
    axA.set_ylim(0, 1.05)
    axA.set_ylabel("next-channel top-1")
    axA.set_title("Real 6TiSCH (exp51 data and protocol)", loc="left", fontsize=10)
    axA.grid(axis="x", visible=False)
    fig.legend(*axA.get_legend_handles_labels(), loc="lower center", ncol=len(keys), fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.2)
    bins = ts["segments"]["since_bins"]
    labels = [f"{lo}-{hi}" if hi < 10 ** 8 else f"{lo}+" for lo, hi in zip(bins[:-1], bins[1:])]
    for k in keys:
        v = [np.nan if x is None else x for x in ts["segments"]["nodes_by_since"][k]]
        axB.plot(range(len(v)), v, "-o", color=COLORS[k], label=LABELS[k])
    axB.set_xticks(range(len(labels)), labels)
    axB.set_xlabel("slotframes since the device's last transmission")
    axB.set_ylabel("top-1, single-device segments (second half)")
    axB.set_ylim(0, 1.05)
    axB.set_title("Where the lock is lost", loc="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return style.save(fig, path)


def report(results: dict) -> None:
    keys = [k for k, _, _ in CONFIGS]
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
    p.add_argument("--data", help="6tisch_dataset.zip (Zenodo 7468518) or its unpacked folder")
    p.add_argument("--cache", default=str(C.RESULTS_DIR / "cache" / "tsch_logatec_slots.npz"))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        if not args.data:
            p.error("--data is required unless --plot-only")
        results = compute(args.data, cache=args.cache, workers=args.workers)
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    report(results)


if __name__ == "__main__":
    main()

"""Experiment 48: does OTS find, and keep, the kinds of hop rule that real drones use?

The recordings of exp47 showed OTS failing in four ways: it lost a rule it had already found
under heavy sensor loss, it threw a repeat rule away before the repeat came round, it had no
model of a sweep that turns round at the band edges, and its bank declared a false family on
such a sweep. Those recordings cannot also be the test of the fixes, since the fixes were made
after looking at them. This experiment tests on simulated hoppers of the same *kinds*, with
every parameter drawn afresh for each episode: ``M`` from 20 to 59, step, phase, period, table
contents, channel map.

* ``step`` -- a constant step modulo ``M``;
* ``sweep`` -- a constant step reflected at both band edges;
* ``sweep_change`` -- the same, with another step from half way through;
* ``table`` -- random contents, repeating with a period of 20 to 64;
* ``ble`` -- Bluetooth LE channel selection #1: a step on ``M`` channels, with the 5 to 40 %
  of channels not in use remapped to others;
* ``random`` -- the control. Nothing can be learned, so anything above chance is an error.

Arms: the default predictor, the same without the ``sweep`` and ``cycle`` filters, and the two
baselines of exp47. Every arm sees the same episodes. The bank runs alongside. A constant step
is an LCG with multiplier 1, so ``lcg_full`` is a right answer on ``step``; on every other kind
a declared deterministic family is false.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from experiments.exp23_prediction_baselines import PPM
from experiments.exp47_tampere_recordings import (
    FILTERS,
    SameStep,
    predictor_specs,
    run_baseline,
    run_ots,
)
from fhew.channels import ChannelSet
from fhew.config import build_bank
from fhew.conformal import ConformalChannelPredictor
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.sensor import SensorModel
from fhew.stats import mean_ci
from fhew.tracker import tracker_bank_specs

NAME = "exp48_recorded_like_hoppers"

KINDS = ("step", "sweep", "sweep_change", "table", "ble", "random")
#: P_d and expected phantom detections per slot
SENSORS = {"clean": (0.995, 0.03), "light": (0.95, 0.16), "typical": (0.8, 0.32),
           "contested": (0.6, 0.8)}
ARMS = ("ots", "ots_no_filters", "same_step", "ppm")


def reflect(x, M: int) -> np.ndarray:
    """Fold a position on a loop of ``2 M`` onto ``M`` channels (up, then down again)."""
    x = np.asarray(x) % (2 * M)
    return np.where(x < M, x, 2 * M - 1 - x)


def draw_hops(kind: str, slots: int, rng: np.random.Generator,
              M: int | None = None) -> tuple[int, np.ndarray]:
    """``(M, hop sequence)`` of one emitter, all parameters random (or ``M`` as given)."""
    M = int(rng.integers(20, 60)) if M is None else M
    t = np.arange(slots)
    if kind == "step":
        return M, (rng.integers(M) + rng.integers(1, M) * t) % M
    if kind == "sweep":
        return M, reflect(rng.integers(2 * M) + rng.integers(1, 12) * t, M)
    if kind == "sweep_change":
        first, second = rng.choice(np.arange(1, 12), 2, replace=False)
        moves = np.where(t < slots // 2, first, second)
        return M, reflect(rng.integers(2 * M) + np.cumsum(moves), M)
    if kind == "table":
        period = int(rng.integers(20, 65))
        return M, np.resize(rng.integers(0, M, period), slots)
    if kind == "ble":
        used = np.sort(rng.choice(M, int(M * rng.uniform(0.6, 0.95)), replace=False))
        unmapped = (rng.integers(M) + rng.integers(5, 17) * t) % M
        return M, np.where(np.isin(unmapped, used), unmapped, used[unmapped % used.size])
    if kind == "random":
        return M, rng.integers(0, M, slots)
    raise ValueError(f"unknown kind '{kind}'")


def episode(job: tuple[str, str, int], *, slots: int, alpha: float, gamma: float) -> dict:
    kind, cond, seed = job
    rng = np.random.default_rng(seed)
    M, truth = draw_hops(kind, slots, rng)
    p_d, phantoms = SENSORS[cond]
    sensor, ch = SensorModel(p_d=p_d, p_fa=phantoms / M), ChannelSet.of_size(M)
    obs = sensor.observe(truth, ch, rng)
    out = {"kind": kind, "sensor": cond, "seed": seed, "M": M}
    for arm, without in (("ots", frozenset()), ("ots_no_filters", FILTERS)):
        pred = ChannelPredictor(ch, sensor, specs=predictor_specs(M, without), horizon=slots + 8)
        out[arm] = run_ots(ConformalChannelPredictor(pred, alpha=alpha, gamma=gamma), truth, obs)
    out["same_step"] = run_baseline(SameStep(M), truth, obs)
    out["ppm"] = run_baseline(PPM(M), truth, obs)
    for arm in ARMS:
        del out[arm]["slots"], out[arm]["hits"]

    specs = tracker_bank_specs(M)
    bank = build_bank(ch, slots + 8, sensor, specs, min_clean=3)
    for o in obs:
        bank.update(o)
    label = bank.declared_identity()
    right = {"unknown", "markov"} | ({"lcg_full"} if kind == "step" else set())
    out["bank"] = {"declared": label, "hops": bank.tau_stop, "refuted_at": bank.refuted_at,
                   "false_claim": label is not None and label not in right,
                   "false_claim_stands": bank.claim_stands and label not in right}
    return out


def compute(*, n_seeds: int = 30, slots: int = 240, alpha: float = 0.1, gamma: float = 0.03,
            kinds=KINDS, sensors=tuple(SENSORS), jobs: int = 4, **_) -> dict:
    todo = list(product(kinds, sensors, C.seeds(n_seeds)))
    run = partial(episode, slots=slots, alpha=alpha, gamma=gamma)
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            rows = list(pool.map(run, todo, chunksize=4))
    else:
        rows = [run(j) for j in todo]
    cells = {}
    for kind, cond in product(kinds, sensors):
        mine = [r for r in rows if (r["kind"], r["sensor"]) == (kind, cond)]
        cells[f"{kind}/{cond}"] = {
            **{arm: {k: mean_ci([r[arm][k] for r in mine]) for k in ("top1", "top1_late")}
               for arm in ARMS},
            "coverage": mean_ci([r["ots"]["coverage"] for r in mine]),
            "set_size": mean_ci([r["ots"]["set_size"] for r in mine]),
            "chance": float(np.mean([1.0 / r["M"] for r in mine])),
            "false_claims": int(sum(r["bank"]["false_claim"] for r in mine)),
            "false_claims_standing": int(sum(r["bank"]["false_claim_stands"] for r in mine)),
            "declared": sorted({str(r["bank"]["declared"]) for r in mine}),
        }
    return {"meta": {"n_seeds": n_seeds, "slots": slots, "alpha": alpha, "gamma": gamma,
                     "kinds": list(kinds), "sensors": {k: list(SENSORS[k]) for k in sensors},
                     "metric": "next-channel top-1 over the second half"}, "cells": cells}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    kinds, sensors = results["meta"]["kinds"], list(results["meta"]["sensors"])
    P = style.PALETTE
    series = (("ots", "OTS", P["blue"], "o"), ("ots_no_filters", "OTS without the two filters",
                                                P["vermillion"], "D"),
              ("same_step", "same step again", P["orange"], "s"), ("ppm", "PPM", P["green"], "^"))
    names = {"step": "Constant step", "sweep": "Reflected sweep", "table": "Repeating table",
             "sweep_change": "Sweep, step changes", "ble": "Bluetooth LE", "random": "Random"}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True, sharey=True)
    x = np.arange(len(sensors))
    for ax, kind in zip(axes.flat, kinds):
        for arm, label, color, marker in series:
            cell = [results["cells"][f"{kind}/{s}"][arm]["top1_late"] for s in sensors]
            mean = np.array([c["mean"] for c in cell])
            lo, hi = np.array([c["ci"] for c in cell]).T
            ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(x, mean, marker=marker, color=color, ms=7, mec="white", mew=1, label=label)
        ax.set_title(names.get(kind, kind), loc="left")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks(x, sensors)
    for ax in axes[:, 0]:
        ax.set_ylabel("top-1, second half")
    for ax in axes[-1]:
        ax.set_xlabel("sensor")
    fig.tight_layout()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=4)
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=30)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(n_seeds=args.n_seeds,
                                                              jobs=args.jobs)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    n = results["meta"]["n_seeds"]
    for key, c in results["cells"].items():
        print(f"  {key:24s} " + "  ".join(f"{a} {c[a]['top1_late']['mean']:.3f}" for a in ARMS)
              + f"  coverage {c['coverage']['mean']:.3f} set {c['set_size']['mean']:.1f}"
              f"  false claims {c['false_claims']}/{n}, still standing "
              f"{c['false_claims_standing']}")


if __name__ == "__main__":
    main()

"""Experiment 31: the exact allocation reference and the learned MLP allocator head.

Section 7.3 names two allocators the main method has to be measured against: an
**exact** solver ("shows the greedy is near-optimal") and a **small MLP head**
("only as a fast approximation of the knapsack, reported with its speedup and its
gap to the exact solution"). :func:`fhew.allocator.exact_dp` and
:class:`fhew.allocator.MLPAllocator` provide them; this experiment reports both.

Objective throughout: the expected denial ``J = sum_i p_i g_i(x_i)`` under the shared
effect model (logistic ``g`` around ``tau``), as a fraction of the exact DP optimum.

* **A -- random instances by regime.** Predictive sharpness (Dirichlet concentration),
  channel gains (geometry), budget and tone cap all drawn at random; split into
  sharp / diffuse predictives and tight / ample budgets. Mean and 5th-percentile
  optimality ratio per allocator.
* **B -- the predictives the system actually produces.** ``p`` vectors read off the
  Fixed-Share predictor while it tracks real hoppers (LFSR, Markov, logistic, CSPRNG)
  through a lossy sensor, allocated at the Control-room setting (budget 3, up to 3
  tones, scaled by confidence).
* **C -- speed vs optimality.** Mean wall-clock per call against mean optimality
  ratio: the frontier the MLP head has to sit on to be worth having.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.allocator import (
    EffectModel,
    MLPAllocator,
    equal_power,
    exact_dp,
    expected_effect,
    greedy_knapsack,
    predictability,
    tones_from_confidence,
    water_filling,
)
from fhew.channels import ChannelSet
from fhew.experts import HypothesisSpec
from fhew.generators import make_generator
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.sensor import SensorModel

NAME = "exp31_allocator_exact"
ALLOCATORS = ("greedy_knapsack", "mlp_head", "weighted_water_filling", "water_filling",
              "equal")
LABELS = {"greedy_knapsack": "greedy knapsack", "mlp_head": "MLP head",
          "weighted_water_filling": "weighted water-filling",
          "water_filling": "water-filling", "equal": "equal power", "exact_dp": "exact DP"}
REGIMES = ("sharp/tight", "sharp/ample", "diffuse/tight", "diffuse/ample")
REAL_SOURCES = (("lfsr", {"length": 7}), ("markov", {"alpha": 0.2}),
                ("logistic", {}), ("csprng", {}))


def _run_all(p, eff, budget, cap, head, grid):
    """Allocate one instance with every method; return (ratios, seconds) dicts."""
    t0 = time.perf_counter()
    x_dp = exact_dp(p, eff, budget, max_tones=cap, grid=grid)
    secs = {"exact_dp": time.perf_counter() - t0}
    j_dp = max(expected_effect(p, x_dp, eff), 1e-12)
    fns = {
        "greedy_knapsack": lambda: greedy_knapsack(p, eff, budget, max_tones=cap),
        "mlp_head": lambda: head(p, eff, budget, max_tones=cap),
        "weighted_water_filling": lambda: water_filling(p, eff, budget, weighted=True),
        "water_filling": lambda: water_filling(p, eff, budget),
        "equal": lambda: equal_power(eff, budget),
    }
    ratios = {}
    for name, fn in fns.items():
        t0 = time.perf_counter()
        x = fn()
        secs[name] = time.perf_counter() - t0
        ratios[name] = expected_effect(p, x, eff) / j_dp
    return ratios, secs


def _summ(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "p05": float(np.percentile(v, 5)),
            "median": float(np.median(v)), "n": int(v.size)}


def _real_predictives(M, n_per_source, seed):
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(p_d=0.9, p_fa=0.02)
    specs = [HypothesisSpec("lfsr", "lfsr", "deterministic", grid={"length": [5, 6, 7]}),
             HypothesisSpec("markov", "markov", "markov"),
             HypothesisSpec("context_mixing", "markov", "context_mixing"),
             HypothesisSpec("phase_space", "logistic", "phase_space"),
             HypothesisSpec("barrage", "none", "barrage")]
    pred = ChannelPredictor(ch, sensor, specs=specs)
    rng = np.random.default_rng(seed)
    out = []
    for gen, kw in REAL_SOURCES:
        got = 0
        while got < n_per_source:
            true = make_generator(gen, M, rng=rng, **kw).sequence(80)
            pred.reset()
            for t, o in enumerate(sensor.observe(true, ch, rng)):
                pred.observe(o)
                if t >= 10 and t % 7 == 0 and got < n_per_source:
                    out.append((gen, pred.predict_next().copy()))
                    got += 1
    return out


def compute(*, M=C.DEFAULT_M, n_random=400, n_real=60, grid=120, seed=0,
            quick=False, **_) -> dict:
    if quick:
        n_random, n_real = 120, 20
    ch = ChannelSet.of_size(M)
    t0 = time.perf_counter()
    head = MLPAllocator(seed=seed)
    fit_info = head.fit(seed=seed, **({"n_instances": 2000, "imitation_steps": 600,
                                       "effect_steps": 600} if quick else {}))
    fit_info["wall_seconds"] = time.perf_counter() - t0

    rng = np.random.default_rng(seed + 100)
    per_regime = {r: {a: [] for a in ALLOCATORS} for r in REGIMES}
    secs = {a: [] for a in ALLOCATORS + ("exact_dp",)}
    allr = {a: [] for a in ALLOCATORS}
    for _ in range(n_random):
        p, gain, budget, cap = MLPAllocator.random_instance(rng, M)
        eff = EffectModel(ch, gain=gain)
        sharp = predictability(p) > 0.35
        tight = budget < 2.0 * float(eff.costs().mean())
        reg = f"{'sharp' if sharp else 'diffuse'}/{'tight' if tight else 'ample'}"
        ratios, s = _run_all(p, eff, budget, cap, head, grid)
        for a in ALLOCATORS:
            per_regime[reg][a].append(ratios[a])
            allr[a].append(ratios[a])
        for a, v in s.items():
            secs[a].append(v)

    # Panel B: real predictives at the Control-room setting (budget 3, <= 3 tones).
    real = {g: {a: [] for a in ALLOCATORS} for g, _ in REAL_SOURCES}
    eff0 = EffectModel(ch)
    for gen, p in _real_predictives(M, n_real, seed + 7):
        cap = tones_from_confidence(predictability(p), 3)
        ratios, _ = _run_all(p, eff0, 3.0, cap, head, grid)
        for a in ALLOCATORS:
            real[gen][a].append(ratios[a])

    return {
        "meta": {"M": M, "n_random": n_random, "n_real_per_source": n_real, "grid": grid,
                 "mlp": fit_info},
        "overall": {a: _summ(v) for a, v in allr.items()},
        "regimes": {r: {a: _summ(v) for a, v in d.items() if v} for r, d in per_regime.items()
                    if any(d.values())},
        "real": {g: {a: _summ(v) for a, v in d.items()} for g, d in real.items()},
        "seconds_per_call": {a: float(np.mean(v)) for a, v in secs.items()},
    }


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    colors = {"greedy_knapsack": style.PALETTE["blue"], "mlp_head": style.PALETTE["vermillion"],
              "weighted_water_filling": style.PALETTE["orange"],
              "water_filling": style.PALETTE["green"], "equal": style.PALETTE["grey"],
              "exact_dp": style.PALETTE["black"]}
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(16.5, 4.6),
                                        gridspec_kw={"width_ratios": [1.3, 1.1, 0.9]})
    w = 0.8 / len(ALLOCATORS)
    for ax, groups, title in ((axA, results["regimes"], "A. Random instances, by regime"),
                              (axB, results["real"], "B. Predictives the system produces")):
        names = list(groups)
        x = np.arange(len(names))
        for i, a in enumerate(ALLOCATORS):
            m = [groups[g][a]["mean"] for g in names]
            lo = [max(0.0, groups[g][a]["mean"] - groups[g][a]["p05"]) for g in names]
            ax.bar(x + (i - (len(ALLOCATORS) - 1) / 2) * w, m, w, color=colors[a],
                   yerr=[lo, [0] * len(names)], error_kw={"lw": 0.8},
                   label=LABELS[a])
        ax.axhline(1.0, color="#333", ls=":", lw=1)
        ax.set_xticks(x, [n.replace("/", "\n") for n in names], fontsize=8.5)
        ax.set_ylim(0, 1.12)
        ax.set_title(title)
    axA.set_ylabel("expected denial / exact-DP optimum\n(bar = mean, whisker = 5th pct.)")
    axA.legend(fontsize=7.5, loc="lower left", ncol=2)
    sp = results["seconds_per_call"]
    for a in ALLOCATORS + ("exact_dp",):
        r = 1.0 if a == "exact_dp" else results["overall"][a]["mean"]
        axC.scatter(sp[a] * 1e3, r, s=60, color=colors[a], zorder=3)
        axC.annotate(LABELS[a], (sp[a] * 1e3, r), textcoords="offset points",
                     xytext=(6, -3), fontsize=8)
    axC.set_xscale("log")
    axC.set_xlabel("ms per allocation (log)")
    axC.set_ylabel("mean optimality ratio")
    axC.set_ylim(0, 1.08)
    axC.set_title("C. Speed vs optimality")
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(quick=args.quick)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    sp = results["seconds_per_call"]
    for a, d in results["overall"].items():
        print(f"  {a:24s} mean {d['mean']:.3f}  p05 {d['p05']:.3f}  "
              f"{sp[a] * 1e3:7.3f} ms/call")
    print(f"  {'exact_dp':24s} mean 1.000  p05 1.000  {sp['exact_dp'] * 1e3:7.3f} ms/call")
    for g, d in results["real"].items():
        print(f"  real {g:9s} " + "  ".join(f"{a}={d[a]['mean']:.3f}" for a in ALLOCATORS))


if __name__ == "__main__":
    main()

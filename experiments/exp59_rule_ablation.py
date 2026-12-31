"""Experiment 46: what the ``affine2`` and ``quad1`` rule families were buying.

Rule search used to enumerate ``c_t = a1 c_{t-1} + a2 c_{t-2} + b`` and
``c_t = a c_{t-1}^2 + b c_{t-1} + e``: exactly the rules of ``lagged_fib`` and
``quadratic_cg``, the two generators reported as new to the system. Both families are
gone from :func:`fhew.experts.default_rule_library`. This experiment puts them back (the
definitions live here only) and compares, on the same episodes:

    * ``with``: the old library;
    * ``without``: the current library;
    * ``no_nested`` (heavy library only): also without ``affine3`` and ``bilinear2``.
      Order-2 affine rules are the ``a3 = 0`` and ``a = 0`` members of those families,
      so removing ``affine2`` by name leaves ``lagged_fib`` a lookup in this library.

Two libraries: the heavy one (the default predictor) and the light one (the switch
tracker's segments), each inside the predictor that carries it.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew import experts as X
from fhew.channels import ChannelSet
from fhew.config import prediction_expert_specs
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor, predict_over_episode
from fhew.sensor import SensorModel
from fhew.stats import mean_ci
from fhew.tracker import tracker_bank_specs, universal_specs

NAME = "exp59_rule_ablation"
SENSORS = {"near-perfect": (0.95, 0.0), "typical": (0.8, 0.02)}
GENERATORS = ("lagged_fib", "quadratic_cg", "linear_rec", "nonlinear_rec", "hybrid_switch",
              "arithmetic", "lcg", "csprng")
ARMS = {"heavy": ("with", "without", "no_nested"), "light": ("with", "without")}
WINDOW = 120


def _affine2(get, p, M):
    c1, c2 = get(1), get(2)
    return np.where(X._known(c1, c2), (p["a1"] * c1 + p["a2"] * c2 + p["b"]) % M, -1)


def _quad1(get, p, M):
    c1 = get(1)
    return np.where(c1 >= 0, (p["a"] * c1 * c1 + p["b"] * c1 + p["e"]) % M, -1)


def removed_families(M: int) -> list[X.RuleFamily]:
    m = X._coef_set(M, 32)
    return [X.RuleFamily("affine2", 2, X._grid(a1=m, a2=m, b=np.arange(M)), _affine2),
            X.RuleFamily("quad1", 1, X._grid(a=m, b=m, e=np.arange(M)), _quad1)]


@lru_cache(maxsize=None)
def _predictor(library: str, arm: str, sensor: tuple) -> ChannelPredictor:
    M = C.DEFAULT_M
    ch, heavy = ChannelSet.of_size(M), library == "heavy"
    if heavy:
        specs = prediction_expert_specs(M, lcg_seed_max=256)
    else:
        specs = tracker_bank_specs(M) + universal_specs() + [X.HypothesisSpec("barrage", "none", "barrage")]
    pred = ChannelPredictor(ch, SensorModel(*sensor), specs=specs, horizon=WINDOW + 2)
    fams = X.default_rule_library(M, 64 if heavy else 32, heavy=heavy)
    if arm == "with":
        fams += removed_families(M)
    elif arm == "no_nested":
        fams = [f for f in fams if f.name not in ("affine3", "bilinear2")]
    k = pred.mixture.labels.index("rule_search")
    pred.mixture.experts[k] = X.RuleSearchHypothesis("rule_search", ch, families=fams)
    return pred


def _run(job):
    library, arm, sname, gen, seed = job
    ch = ChannelSet.of_size(C.DEFAULT_M)
    ep = C.episode_for(gen, ch, SensorModel(*SENSORS[sname]), WINDOW, seed, lcg_keyspace=256)
    r = predict_over_episode(_predictor(library, arm, SENSORS[sname]), ep.true_channels, ep.observations)
    return r.top1, r.top1_steady


def compute(*, n_seeds=20, workers: int | None = None, quick=False, **_) -> dict:
    n = 4 if quick else int(n_seeds)
    jobs = [(lib, arm, s, g, seed) for lib, arms in ARMS.items() for arm in arms
            for s in SENSORS for g in GENERATORS for seed in C.seeds(n)]
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        res = dict(zip(jobs, pool.map(_run, jobs, chunksize=n)))
    out = {}
    for lib, arms in ARMS.items():
        for s in SENSORS:
            for g in GENERATORS:
                for arm in arms:
                    v = [res[(lib, arm, s, g, seed)] for seed in C.seeds(n)]
                    out.setdefault(lib, {}).setdefault(s, {}).setdefault(g, {})[arm] = {
                        "top1": mean_ci([a for a, _ in v]), "steady": mean_ci([b for _, b in v])}
    return {"meta": {"M": C.DEFAULT_M, "window": WINDOW, "n_seeds": n, "sensors": SENSORS}, "libraries": out}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    L = results["libraries"]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4), sharey=True, gridspec_kw={"wspace": 0.08})
    x, cols = np.arange(len(GENERATORS)), {"with": "grey", "without": "blue", "no_nested": "orange"}
    names = {"with": "with affine2 + quad1 (old)", "without": "without (current)",
             "no_nested": "also without affine3, bilinear2"}
    for ax, (lib, s) in zip(axes, [(l, s) for l in L for s in SENSORS]):
        arms = ARMS[lib]
        for i, arm in enumerate(arms):
            ax.bar(x + (i - (len(arms) - 1) / 2) * 0.27, [L[lib][s][g][arm]["top1"]["mean"] for g in GENERATORS],
                   0.26, color=style.PALETTE[cols[arm]], label=names[arm])
        ax.axhline(1 / results["meta"]["M"], color="k", ls=":", lw=1)
        ax.set_xticks(x, GENERATORS, rotation=40, ha="right", fontsize=8)
        ax.set_title(f"{lib} library, {s} sensor", loc="left", fontsize=10)
    axes[0].set_ylabel(f"next-hop top-1 over {results['meta']['window']} hops")
    axes[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 1.22), ncol=3)
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--n-seeds", type=int, default=20)
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(n_seeds=args.n_seeds)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for lib, by_s in results["libraries"].items():
        for s, by_g in by_s.items():
            for g, arms in by_g.items():
                print(f"  {lib:5s} {s:12s} {g:14s} " + "  ".join(
                    f"{a} {v['top1']['mean']:.2f} (steady {v['steady']['mean']:.2f})" for a, v in arms.items()))


if __name__ == "__main__":
    main()

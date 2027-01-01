"""Experiment 61: prediction ablation — who actually predicts the new algorithms?

The headline prediction claim (exp14) reports top-1 ~1.0 on the "new algorithm"
generators and credits the training-free universal predictor. That credit is only
partly right: ``lagged_fib`` is an order-2 affine recurrence and ``quadratic_cg``
an order-1 quadratic map, both of which the *rule-search* expert represents
exactly (``affine2`` / ``quad1``). This experiment separates the contributions by
running three predictor configurations on the same lossy streams:

* ``full`` — the deployed predictor (``prediction_expert_specs``: identification
  experts + rule search + seed beam + Berlekamp-Massey + universal context model).
* ``no_rule`` — ``prediction_expert_specs(structured=False)``: identification
  experts + universal model, but no rule search / seed beam / BM.
* ``univ_only`` — ``universal_only_expert_specs``: the variable-order context
  model + phase-space + uniform floor ALONE (no per-family or algebraic expert).

It also adds four generators held out of *every* expert — ``pcg`` (PCG32, a
64-bit LCG with a nonlinear output permutation), ``xoshiro`` (xoshiro128**),
``mersenne`` (MT19937) and ``minstd`` (Park-Miller LCG, prime modulus) — whose
next channel is not a function of recent channels. A training-free bank cannot
crack these within an episode, so they should sit at the 1/M floor under all
three configs. That is the honest limit that separates this work from a *trained*
in-context transformer (Tao & Barkeshli 2025), which can learn such generators.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from fhew.channels import ChannelSet
from fhew.config import (
    prediction_expert_specs,
    universal_only_expert_specs,
)
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor, predict_over_episode
from fhew.sensor import SensorModel

NAME = "exp61_prediction_ablation"

LCG_SEED_MAX = 256
WEAK_KEYSPACE = 256

# low-order / chaotic "new algorithms" (exploitable structure) + the two
# held-out-of-everything hard cases + the CSPRNG floor control.
STRUCTURED_NEW = ("lagged_fib", "quadratic_cg", "sine_map")
HARD_HELD_OUT = ("pcg", "xoshiro", "mersenne", "minstd")
CONTROL = ("csprng",)
GENERATORS = STRUCTURED_NEW + HARD_HELD_OUT + CONTROL

SENSORS = {"strong": (0.95, 0.01), "typical": (0.8, 0.02), "contested": (0.6, 0.05)}


def _configs(M):
    return {
        "full": prediction_expert_specs(M, lcg_seed_max=LCG_SEED_MAX,
                                        weak_keyspace=WEAK_KEYSPACE),
        "no_rule": prediction_expert_specs(M, lcg_seed_max=LCG_SEED_MAX,
                                           weak_keyspace=WEAK_KEYSPACE, structured=False),
        "univ_only": universal_only_expert_specs(M),
    }


def compute(*, M=C.DEFAULT_M, window=140, n_seeds=12, warmup=10) -> dict:
    ch = ChannelSet.of_size(M)
    chance = 1.0 / M
    configs = _configs(M)
    out = {
        "meta": {"M": M, "window": window, "n_seeds": n_seeds, "warmup": warmup,
                 "chance": chance, "sensors": SENSORS, "configs": list(configs),
                 "generators": list(GENERATORS),
                 "note": "top-1 steady-state next-channel accuracy; honest "
                         "attribution of the new-algorithm prediction claim."},
        "sensors": {},
    }
    # one predictor per (sensor, config), reused across seeds (reset per episode)
    for sname, (p_d, p_fa) in SENSORS.items():
        sensor = SensorModel(p_d=p_d, p_fa=p_fa)
        preds = {cname: ChannelPredictor(ch, sensor, specs=sp)
                 for cname, sp in configs.items()}
        block = {}
        for gen in GENERATORS:
            per_cfg = {cname: [] for cname in configs}
            for s in range(n_seeds):
                rng = np.random.default_rng(2800 + 17 * s)
                from fhew.sim import make_episode
                ep = make_episode(gen, ch, sensor, window, rng, seed=2800 + 17 * s)
                for cname, pred in preds.items():
                    sc = predict_over_episode(pred, ep.true_channels, ep.observations,
                                              warmup=warmup)
                    per_cfg[cname].append(sc.top1_steady)
            block[gen] = {cname: float(np.mean(v)) for cname, v in per_cfg.items()}
            block[gen]["std"] = {cname: float(np.std(v)) for cname, v in per_cfg.items()}
        out["sensors"][sname] = block
    return out


def _print(results):
    chance = results["meta"]["chance"]
    cfgs = results["meta"]["configs"]
    print(f"[{NAME}] top-1 steady-state (chance={chance:.3f})")
    for sname, block in results["sensors"].items():
        print(f"  sensor={sname}")
        header = "    " + f"{'generator':13s}" + "".join(f"{c:>11s}" for c in cfgs)
        print(header)
        for gen, d in block.items():
            row = "    " + f"{gen:13s}" + "".join(f"{d[c]:11.3f}" for c in cfgs)
            print(row)


def plot(results, path: str | Path) -> Path:
    """Grouped bars: top-1 steady-state accuracy per generator, one bar per predictor
    configuration, one panel per sensor; the dashed line is the 1/M chance floor."""
    import matplotlib.pyplot as plt

    from experiments import style

    cfgs = results["meta"]["configs"]
    gens = results["meta"]["generators"]
    chance = results["meta"]["chance"]
    colors = {"full": style.PALETTE["blue"], "no_rule": style.PALETTE["orange"],
              "univ_only": style.PALETTE["green"]}
    sensors = list(results["sensors"])
    fig, axes = plt.subplots(1, len(sensors), figsize=(5.4 * len(sensors), 4.4),
                             sharey=True, squeeze=False)
    width = 0.8 / len(cfgs)
    x = np.arange(len(gens))
    for ax, sname in zip(axes[0], sensors):
        block = results["sensors"][sname]
        for i, cname in enumerate(cfgs):
            ys = np.array([block[g][cname] for g in gens])
            es = np.array([block[g]["std"][cname] for g in gens])
            ax.bar(x + (i - (len(cfgs) - 1) / 2) * width, ys, width, yerr=es, capsize=2,
                   color=colors.get(cname, style.PALETTE["grey"]), label=cname,
                   error_kw={"elinewidth": 0.8, "ecolor": style.PALETTE["grey"]})
        ax.axhline(chance, color=style.PALETTE["black"], ls="--", lw=1.0, label="chance (1/M)")
        p_d, p_fa = results["meta"]["sensors"][sname]
        ax.set_title(f"{sname}  ($P_d$={p_d}, $P_{{fa}}$={p_fa})")
        ax.set_xticks(x)
        ax.set_xticklabels(gens, rotation=35, ha="right")
        ax.set_ylim(0.0, 1.05)
    axes[0][0].set_ylabel("top-1 steady-state next-channel accuracy")
    axes[0][-1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Who predicts the new algorithms? Predictor ablation", y=1.02)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=12)
    p.add_argument("--print-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.print_only:
        results = load_json(jpath)
    else:
        results = compute(n_seeds=args.n_seeds)
        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        save_json(results, jpath)
        fig = plot(results, C.FIG_DIR / f"{NAME}.png")
        print(f"[{NAME}] wrote {jpath} and {fig}")
    _print(results)


if __name__ == "__main__":
    main()

"""Experiment 60: timing-jitter tolerance (alignment-marginalised likelihood).

The whole pipeline is slot-synchronous: it assumes hop ``k`` is seen in slot ``k``.
A real emitter has dwell-time jitter and an unknown start phase, so a long dwell is
seen twice (an insertion), a short one is never seen (a deletion, and every later
hop shifts), and the generator's output index drifts away from the slot index. This
experiment sweeps the jitter strength ``sigma`` (the standard deviation of the dwell
time, in slots; see :class:`fhew.sim.JitterModel`) and compares, on identical
episodes and the same lossy sensor:

* ``sync``            -- the current slot-synchronous bank;
* ``aligned``         -- the same bank with every enumeration expert replaced by its
  alignment-marginalised twin (banded pair-HMM forward pass, :mod:`fhew.align`), given
  the jitter strength as a reconnaissance parameter (like ``P_d`` / ``P_fa``);
* ``aligned_generic`` -- the aligned bank with one fixed, generic jitter prior
  (5% insertion, 5% deletion per slot) at every strength, i.e. *without* being told
  how strong the jitter is.

Only the experts whose trajectories are indexed by hop (LFSR, weak-seed, LCG) change;
H_0 and the Markov expert read no hop index and are identical in every arm. The MSPRT
stop rule and the bank are untouched: the aligned expert is a drop-in replacement for
the per-slot emission product.

The generating process (a renewal of Gamma dwells sampled at integer slot times) is
*not* the model the aligned bank assumes (a first-order Markov drift), so the aligned
arms are deliberately run mismatched.

Metrics: identification accuracy / false-ID rate (``run_bank``) and next-channel
top-1 -- the bank's posterior-weighted prediction for slot ``t+1`` against the channel
actually on air in that slot, averaged over the whole window (so it includes the slots
before the bank has identified anything).
"""

from __future__ import annotations

from pathlib import Path

from experiments import common as C
from experiments import style
from fhew.align import AlignmentModel
from fhew.channels import ChannelSet
from fhew.config import aligned_specs
from fhew.logging_utils import load_json, save_json
from fhew.metrics import nexthop_summary, summarize
from fhew.sensor import SensorModel
from fhew.sim import JitterModel, run_bank

NAME = "exp60_jitter"

ARMS = ("sync", "aligned", "aligned_generic")
ARM_STYLE = {   # (colour key, line style / marker)
    "sync": ("vermillion", "--s"),
    "aligned": ("blue", "-o"),
    "aligned_generic": ("green", ":^"),
}
GENERIC_RATE = 0.05          # insertion = deletion rate of the strength-agnostic prior
BAND = 6                     # drift band half-width of every aligned arm


def _banks(ch, window, sensor, specs, jitter: JitterModel) -> dict:
    nominal = jitter.nominal_alignment(band=BAND)
    generic = AlignmentModel.from_rates(GENERIC_RATE, GENERIC_RATE, band=BAND,
                                        phase_max=min(jitter.phase_max, BAND))
    return {
        "sync": C.make_bank(ch, window, sensor, specs),
        "aligned": C.make_bank(ch, window, sensor, aligned_specs(specs, nominal)),
        "aligned_generic": C.make_bank(ch, window, sensor, aligned_specs(specs, generic)),
    }


def _condition(ch, window, sensor, specs, tgt, generators, n_seeds, jitter) -> dict:
    banks = _banks(ch, window, sensor, specs, jitter)
    episodes = {g: [C.episode_for(g, ch, sensor, window, s, target_labels=tgt, jitter=jitter)
                    for s in C.seeds(n_seeds)] for g in generators}
    out = {"sigma": jitter.sigma, "phase_max": jitter.phase_max}
    for arm, bank in banks.items():
        per_gen, pooled = {}, []
        for g in generators:
            res = [run_bank(bank, ep) for ep in episodes[g]]
            per_gen[g] = {"accuracy": summarize(res).accuracy,
                          "top1": nexthop_summary(res)["top1"]}
            pooled += res
        out[arm] = {**summarize(pooled).as_dict(), "top1": nexthop_summary(pooled)["top1"],
                    "per_generator": per_gen}
    return out


def compute(*, M=C.DEFAULT_M, window=C.DEFAULT_WINDOW, n_seeds=30, p_d=0.9, p_fa=0.02,
            sigma_grid=(0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4),
            phase_conditions=((0.0, 3), (0.15, 3)),
            generators=("lfsr", "weak_seed", "lcg")) -> dict:
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(p_d=p_d, p_fa=p_fa)
    specs = C.default_specs(M)
    tgt = C.default_target_labels(specs)
    args = (ch, window, sensor, specs, tgt, generators, n_seeds)
    return {
        "meta": {"M": M, "window": window, "n_seeds": n_seeds, "p_d": p_d, "p_fa": p_fa,
                 "generators": list(generators), "band": BAND, "arms": list(ARMS),
                 "generic_rate": GENERIC_RATE, "sigma_grid": list(sigma_grid)},
        "sweep": [_condition(*args, JitterModel(sigma=s)) for s in sigma_grid],
        "phase": [_condition(*args, JitterModel(sigma=s, phase_max=p))
                  for s, p in phase_conditions],
    }


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    meta, rows = results["meta"], results["sweep"]
    sigma = [r["sigma"] for r in rows]
    fig, (axa, axt, axf) = plt.subplots(1, 3, figsize=(15, 4.2))
    for arm in meta["arms"]:
        colour, fmt = ARM_STYLE[arm]
        colour = style.PALETTE[colour]
        acc = [r[arm]["accuracy"] for r in rows]
        lo = [r[arm]["accuracy_ci"][0] for r in rows]
        hi = [r[arm]["accuracy_ci"][1] for r in rows]
        axa.plot(sigma, acc, fmt, color=colour, label=arm)
        axa.fill_between(sigma, lo, hi, color=colour, alpha=0.12, linewidth=0)
        axt.plot(sigma, [r[arm]["top1"] for r in rows], fmt, color=colour, label=arm)
        axf.plot(sigma, [r[arm]["false_id_rate"] for r in rows], fmt, color=colour, label=arm)
    axt.axhline(1.0 / meta["M"], color=style.PALETTE["grey"], lw=1, ls="-.")
    axt.annotate("chance $1/M$", (sigma[-1], 1.0 / meta["M"]), ha="right", va="bottom",
                 color=style.PALETTE["grey"], fontsize=9)
    axa.set_ylim(0, 1.03); axt.set_ylim(0, 1.0); axf.set_ylim(0, max(0.2, axf.get_ylim()[1]))
    axa.set_title("Identification accuracy")
    axt.set_title("Next-channel top-1")
    axf.set_title("False-identification rate")
    for ax in (axa, axt, axf):
        ax.set_xlabel(r"jitter strength $\sigma$ (dwell std, slots)")
    axa.set_ylabel("accuracy"); axt.set_ylabel("top-1"); axf.set_ylabel("rate")
    axa.legend()
    fig.suptitle(f"Dwell-jitter tolerance ($P_d={meta['p_d']}$, $P_{{fa}}={meta['p_fa']}$, "
                 f"{meta['n_seeds']} seeds x {len(meta['generators'])} generators, "
                 f"band $\\pm${meta['band']})", y=1.02)
    return style.save(fig, path)


def _fmt(row: dict) -> str:
    return " | ".join(f"{a}: acc={row[a]['accuracy']:.2f} false={row[a]['false_id_rate']:.2f} "
                      f"top1={row[a]['top1']:.2f}" for a in ARMS)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=30)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(n_seeds=args.n_seeds)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for r in results["sweep"]:
        print(f"  sigma={r['sigma']:.2f}: {_fmt(r)}")
    for r in results["phase"]:
        print(f"  sigma={r['sigma']:.2f} phase<= {r['phase_max']}: {_fmt(r)}")


if __name__ == "__main__":
    main()

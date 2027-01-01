"""Experiment 66: sweeping the generative H_0 prior floor.

The bank carries an explicit "unknown" hypothesis H_0 with a prior *floor* that
keeps a minimum mass on "no known generator" no matter how well an algebraic
family happens to fit a short, noisy window. The deployed value is 0.15. A
reviewer rightly asks what that knob buys and whether 0.15 is tuned: this
experiment sweeps it and reports the trade-off.

For each floor we run the bank on a pool of in-bank families and out-of-bank
emitters (keyed CSPRNG and the four held-out-of-everything PRNGs) and record:

* ``hard_false_id_rate`` -- fraction of all episodes declared as an *algebraic*
  family that is not the episode's true family (the dangerous error: naming a
  breakable generator for an unbreakable or wrong source);
* ``oob_abstain_rate``   -- fraction of out-of-bank episodes routed to H_0;
* ``in_bank_accuracy``   -- fraction of in-bank episodes identified correctly.

Expected shape: a too-low floor lets algebraic experts win spurious fits on
out-of-bank emitters (hard-false-ID up); a too-high floor routes genuine in-bank
sources to H_0 (in-bank accuracy down). The deployed 0.15 should sit on the knee
where hard-false-ID is already near zero while in-bank accuracy is still intact.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.channels import ChannelSet
from fhew.config import GENERATOR_TARGET_FAMILY, build_bank
from fhew.logging_utils import load_json, save_json
from fhew.sensor import SensorModel
from fhew.sim import make_episode, run_bank

NAME = "exp66_h0_floor_sweep"

SENSORS = {"typical": (0.8, 0.02), "contested": (0.6, 0.05)}
IN_BANK = ("lfsr", "filtered_lfsr", "lcg", "weak_seed", "logistic", "markov")
OUT_OF_BANK = ("csprng", "pcg", "xoshiro", "mersenne", "minstd")
GENERATORS = IN_BANK + OUT_OF_BANK
ALGEBRAIC = frozenset({"lfsr", "filtered_lfsr", "lcg", "lcg_full", "weak_seed"})  # breakable families
FLOORS = (0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60)
DEPLOYED_FLOOR = 0.15


def _oob(gen: str) -> bool:
    return gen in OUT_OF_BANK


def compute(*, M=C.DEFAULT_M, window=140, n_seeds=40, sensors=SENSORS,
            floors=FLOORS) -> dict:
    ch = ChannelSet.of_size(M)
    specs = C.id_specs(M)
    out = {"meta": {"M": M, "window": window, "n_seeds": n_seeds,
                    "in_bank": list(IN_BANK), "out_of_bank": list(OUT_OF_BANK),
                    "floors": list(floors), "deployed_floor": DEPLOYED_FLOOR,
                    "metric": "H_0 prior-floor trade-off (hard-false-ID vs in-bank acc)"},
           "sensors": {}}
    for sname, (p_d, p_fa) in sensors.items():
        sensor = SensorModel(p_d=p_d, p_fa=p_fa)
        # Draw one fixed set of episodes; score every floor on the SAME episodes.
        episodes = []
        for gen in GENERATORS:
            for s in C.seeds(n_seeds):
                rng = np.random.default_rng(3300 + 31 * s)
                ep = make_episode(gen, ch, sensor, window, rng,
                                  gen_params=C.draw_episode_params(gen, rng))
                ep.target_label = GENERATOR_TARGET_FAMILY.get(gen, "unknown")
                episodes.append((gen, ep))
        rows = []
        for floor in floors:
            bank = build_bank(ch, window, sensor, specs, h0_prior_floor=float(floor))
            decided = [(gen, run_bank(bank, ep, eval_nexthop=False).decision_label)
                       for gen, ep in episodes]
            n_oob = sum(_oob(g) for g, _ in decided)
            n_inb = len(decided) - n_oob
            hard = sum(int(lbl in ALGEBRAIC and lbl != GENERATOR_TARGET_FAMILY.get(g, "unknown"))
                       for g, lbl in decided)
            oob_abstain = sum(int(lbl == "unknown") for g, lbl in decided if _oob(g))
            inb_correct = sum(int(lbl == GENERATOR_TARGET_FAMILY[g])
                              for g, lbl in decided if not _oob(g))
            rows.append({
                "floor": float(floor),
                "hard_false_id_rate": hard / max(len(decided), 1),
                "oob_abstain_rate": oob_abstain / max(n_oob, 1),
                "in_bank_accuracy": inb_correct / max(n_inb, 1),
            })
        out["sensors"][sname] = {"p_d": p_d, "p_fa": p_fa, "rows": rows}
    return out


def plot(results: dict, path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style.configure()
    sensors = list(results["sensors"])
    fig, axes = plt.subplots(1, len(sensors), figsize=(5.2 * len(sensors), 3.8),
                             squeeze=False)
    for ax, sname in zip(axes[0], sensors):
        S = results["sensors"][sname]
        f = [r["floor"] for r in S["rows"]]
        ax.plot(f, [r["hard_false_id_rate"] for r in S["rows"]], "o-", label="hard false-ID")
        ax.plot(f, [r["in_bank_accuracy"] for r in S["rows"]], "s-", label="in-bank accuracy")
        ax.plot(f, [r["oob_abstain_rate"] for r in S["rows"]], "^--", label="OOB abstain")
        ax.axvline(results["meta"]["deployed_floor"], color="k", ls=":", lw=1,
                   label="deployed 0.15")
        ax.set_title(f"{sname} ($P_d$={S['p_d']:g}, $P_{{fa}}$={S['p_fa']:g})")
        ax.set_xlabel("H$_0$ prior floor")
        ax.set_ylim(-0.03, 1.03)
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("rate")
    fig.suptitle("H$_0$ prior-floor sweep: safety vs in-bank accuracy")
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None) -> None:
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-seeds", type=int, default=40)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        results = compute(n_seeds=args.n_seeds)
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for sname, S in results["sensors"].items():
        print(f"  {sname} (target floor {results['meta']['deployed_floor']}):")
        for r in S["rows"]:
            print(f"    floor={r['floor']:.2f}  hardFID={r['hard_false_id_rate']:.3f}"
                  f"  inbAcc={r['in_bank_accuracy']:.3f}  OOBabstain={r['oob_abstain_rate']:.3f}")


if __name__ == "__main__":
    main()

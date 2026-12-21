"""Experiment 36: scaling the channel set beyond 16 -- do the headline results hold?

Every headline number elsewhere is at ``M = 16`` (the RFUAV median hop-set size; see
docs/grounding.md). Real hop sets range wider, so this experiment reruns the four
headline claims at ``M = 16, 64, 128`` with 30 seeds and 95% CIs:

* **A -- identification.** Accuracy, mean hops-to-identify and the hard false-ID rate
  of the sensor-aware bank (MSPRT, delta = 0.05) on the in-bank families and on two
  out-of-bank emitters that must route to *unknown* -- plus the bank with a 3-clean-hop
  minimum-evidence gate (``min_clean=3``). At ``M = 128`` a deterministic family can
  match two hops of a Markov emitter by chance with a likelihood ratio of ~``M^2/K``
  against a Markov expert that has not learned its 16k transition probabilities, so the
  ungated bank (MSPRT and the e-process alike) can declare an algebraic family after two
  hops; the gate pushes the chance match to ~``K/M^3``.
* **B -- next-channel prediction.** Steady-state top-1 of the proposed Fixed-Share
  predictor on in-bank, held-out and control generators, against chance ``1/M``.
* **C -- conformal sets.** ACI coverage at alpha = 0.1 and the set size as a fraction of
  the channel set.
* **D -- denial.** Closed-loop fraction of hops denied by the OTS knapsack jammer (3-tone
  budget) on a predictable LFSR and on the keyed CSPRNG, next to Theorem 3's CSPRNG
  ceiling for the denied fraction (channels affordable at the denial threshold / M),
  which shrinks like ``1/M``.

Two sensors: the *load-matched* one keeps the expected number of phantom detections per
slot fixed (``P_fa = 0.16 / M``, i.e. 0.01 per channel at ``M = 16``), so a larger band is
not silently a noisier one; the *stress* one keeps ``P_fa = 0.01`` per channel, so phantoms
grow with ``M`` (panels A and C).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import exp14_next_channel_prediction as E14
from experiments import style
from fhew import theory as TH
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.conformal import ConformalChannelPredictor, conformal_over_episode
from fhew.duel import OTSJammer, run_duel
from fhew.evasion import NO_EVASION_CFG, AdaptiveEvasionGenerator
from fhew.logging_utils import load_json, save_json
from fhew.metrics import bootstrap_ci
from fhew.predict import ChannelPredictor, predict_over_episode
from fhew.rl.psro import fast_ots_specs
from fhew.sensor import SensorModel
from fhew.sim import run_bank

NAME = "exp36_scaling"
MS = (16, 64, 128)
ID_GENS = ("lfsr", "weak_seed", "lcg", "markov", "csprng", "filtered_lfsr")
PRED_GENS = ("lfsr", "weak_seed", "lcg", "logistic", "markov", "lagged_fib",
             "quadratic_cg", "sine_map", "csprng")
CONF_GENS = ("lfsr", "markov", "csprng")


def _sensor(kind: str, M: int) -> SensorModel:
    return SensorModel(p_d=0.9, p_fa=(0.16 / M) if kind == "load_matched" else 0.01)


def _ci(v):
    lo, hi = bootstrap_ci(v)
    return {"mean": float(np.mean(v)), "ci": [float(lo), float(hi)]}


def panel_a(M, kind, n_seeds, window, min_clean=0):
    ch = ChannelSet.of_size(M)
    sensor = _sensor(kind, M)
    specs = C.default_specs(M)
    tgt = C.default_target_labels(specs)
    bank = C.make_bank(ch, window, sensor, specs, min_clean=min_clean)
    out = {}
    for g in ID_GENS:
        res = [run_bank(bank, C.episode_for(g, ch, sensor, window, s, target_labels=tgt),
                        eval_nexthop=False) for s in C.seeds(n_seeds)]
        labels = [r.decision_label for r in res]
        out[g] = {"accuracy": _ci([float(r.correct) for r in res]),
                  "hops": _ci([float(r.tau_stop) for r in res]),
                  "hard_false_id": _ci([float(C.is_hard_false_id(r)) for r in res]),
                  "labels": {l: labels.count(l) for l in sorted(set(labels))}}
    return out


def panel_b(M, n_seeds, window):
    ch = ChannelSet.of_size(M)
    sensor = _sensor("load_matched", M)
    pred = ChannelPredictor(ch, sensor, specs=E14._pred_specs(M))
    tgt = C.default_target_labels(E14._id_specs(M))
    out = {}
    for g in PRED_GENS:
        v = [predict_over_episode(pred, ep.true_channels, ep.observations).top1_steady
             for ep in (E14._episode(g, ch, sensor, window, s, tgt) for s in C.seeds(n_seeds))]
        out[g] = {**_ci(v), "lift_x_chance": float(np.mean(v) * M)}
    return out


def panel_c(M, kind, n_seeds, window):
    ch = ChannelSet.of_size(M)
    sensor = _sensor(kind, M)
    cp = ConformalChannelPredictor(ChannelPredictor(ch, sensor, specs=fast_ots_specs()),
                                   alpha=0.1, gamma=0.05)
    out = {}
    for g in CONF_GENS:
        cov, size = [], []
        for s in C.seeds(n_seeds):
            ep = C.episode_for(g, ch, sensor, window, s)
            sc = conformal_over_episode(cp, ep.true_channels, ep.observations,
                                        feedback="observed")
            cov.append(sc.coverage)
            size.append(sc.mean_set_size / M)
        out[g] = {"coverage": _ci(cov), "set_frac": _ci(size)}
    return out


def panel_d(M, n_seeds, window):
    ch = ChannelSet.of_size(M)
    sensor = _sensor("load_matched", M)
    effect = EffectModel(ch)
    budget = 3.0 * float(effect.costs().max())
    jam = OTSJammer(ch, sensor, effect, budget=budget, plan="knapsack", max_tones=4,
                    specs=fast_ots_specs())
    out = {"ceiling_csprng": TH.uniform_denied_fraction_ceiling(effect, budget),
           "ceiling_effect": TH.uniform_denial_ceiling(effect, budget)}
    for g, kw in (("lfsr", {"length": 7}), ("csprng", {})):
        d = []
        for s in C.seeds(n_seeds):
            rng = np.random.default_rng(s)
            em = AdaptiveEvasionGenerator.from_family(g, ch, rng, base_params=kw,
                                                      config=NO_EVASION_CFG)
            d.append(run_duel(em, jam, sensor, ch, rng, window=window).aggregate()["denied_frac"])
        out[g] = _ci(d)
    return out


def compute(*, n_seeds=30, window=120, quick=False, Ms=MS, **_) -> dict:
    if quick:
        n_seeds = 6
    out = {"meta": {"Ms": list(Ms), "n_seeds": n_seeds, "window": window,
                    "sensors": {"load_matched": "P_d=0.9, P_fa=0.16/M",
                                "stress": "P_d=0.9, P_fa=0.01"}},
           "A": {}, "B": {}, "C": {}, "D": {}}
    for M in Ms:
        out["A"][str(M)] = {k: panel_a(M, k, n_seeds, window) for k in ("load_matched", "stress")}
        out["A"][str(M)]["gated_n3"] = panel_a(M, "load_matched", n_seeds, window, min_clean=3)
        out["B"][str(M)] = panel_b(M, n_seeds, window)
        out["C"][str(M)] = {k: panel_c(M, k, n_seeds, window) for k in ("load_matched", "stress")}
        out["D"][str(M)] = panel_d(M, n_seeds, window)
    return out


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    Ms = [str(m) for m in results["meta"]["Ms"]]
    cols = {m: c for m, c in zip(Ms, (style.PALETTE["blue"], style.PALETTE["orange"],
                                     style.PALETTE["vermillion"]))}
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6),
                             gridspec_kw={"width_ratios": [1.2, 1.5, 0.8, 0.8]})
    axA, axB, axC, axD = axes
    w = 0.8 / len(Ms)

    def bars(ax, groups, getter, err=True):
        x = np.arange(len(groups))
        for i, m in enumerate(Ms):
            vals, lo, hi = [], [], []
            for g in groups:
                d = getter(m, g)
                vals.append(d["mean"])
                lo.append(max(0.0, d["mean"] - d["ci"][0]))
                hi.append(max(0.0, d["ci"][1] - d["mean"]))
            ax.bar(x + (i - (len(Ms) - 1) / 2) * w, vals, w, color=cols[m],
                   yerr=[lo, hi] if err else None, error_kw={"lw": 0.7}, label=f"M = {m}")
        ax.set_xticks(x, [g.replace("_", "\n") for g in groups], fontsize=8)

    bars(axA, list(ID_GENS), lambda m, g: results["A"][m]["load_matched"][g]["accuracy"])
    axA.set_ylim(0, 1.08)
    axA.set_ylabel("identification accuracy")
    axA.set_title("A. Identification (load-matched sensor)")
    axA.legend(fontsize=8, loc="lower left")

    bars(axB, list(PRED_GENS), lambda m, g: results["B"][m][g])
    for i, m in enumerate(Ms):
        axB.axhline(1.0 / int(m), color=cols[m], ls=":", lw=1)
    axB.set_ylim(0, 1.08)
    axB.set_ylabel("steady-state top-1 (dotted: 1/M)")
    axB.set_title("B. Next-channel prediction")

    bars(axC, list(CONF_GENS), lambda m, g: results["C"][m]["load_matched"][g]["coverage"])
    axC.axhline(0.9, color="#333", ls=":", lw=1)
    axC.set_ylim(0.5, 1.02)
    axC.set_ylabel("ACI coverage (target 0.9)")
    axC.set_title("C. Conformal sets")

    x = np.arange(len(Ms))
    for g, mk in (("lfsr", "o"), ("csprng", "s")):
        v = [results["D"][m][g]["mean"] for m in Ms]
        axD.plot(x, v, marker=mk, lw=2, label=f"OTS vs {g}")
    axD.plot(x, [results["D"][m]["ceiling_csprng"] for m in Ms], "k--", lw=1,
             label="CSPRNG ceiling G*(M)")
    axD.set_xticks(x, [f"M={m}" for m in Ms])
    axD.set_ylim(0, 1.05)
    axD.set_ylabel("fraction of hops denied")
    axD.set_title("D. Denial (3-tone budget)")
    axD.legend(fontsize=8)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=30)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(n_seeds=args.n_seeds,
                                                              quick=args.quick)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for m in results["A"]:
        for k, d in results["A"][m].items():
            if not isinstance(d, dict) or "lfsr" not in d:
                continue
            print(f"  A M={m:>3} {k:12s} " + "  ".join(
                f"{g}:acc={v['accuracy']['mean']:.2f} tau={v['hops']['mean']:.1f} "
                f"hfid={v['hard_false_id']['mean']:.2f}" for g, v in d.items()))
    for m, d in results["B"].items():
        print(f"  B M={m:>3} " + "  ".join(f"{g}:{v['mean']:.2f}" for g, v in d.items()))
    for m in results["C"]:
        for k, d in results["C"][m].items():
            print(f"  C M={m:>3} {k:12s} " + "  ".join(
                f"{g}:cov={v['coverage']['mean']:.3f} size={v['set_frac']['mean']:.3f}"
                for g, v in d.items()))
    for m, d in results["D"].items():
        print(f"  D M={m:>3} lfsr={d['lfsr']['mean']:.3f} csprng={d['csprng']['mean']:.3f} "
              f"ceiling={d['ceiling_csprng']:.3f}")


if __name__ == "__main__":
    main()

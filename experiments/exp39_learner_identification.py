"""Experiment 39: identify the emitter's *learning rule* in the same bank (thesis headline).

The bank that names LFSR / LCG / Markov / chaos / CSPRNG is extended with hypotheses over
the emitter's **learning algorithm** (:mod:`fhew.learners`): EXP3, Exp3-IX, epsilon-greedy
Q-learning, Hedge and follower-avoid, each over a hyper-parameter grid, each replayed from
the jammer's own committed-power log and scored by the *same* detection-level likelihood.
A reactive follower jammer provides the excitation the learner reacts to; the e-process /
MSPRT then declares, e.g., "EXP3 with eta ~ 0.3", with ``H_0`` still active.

* **A -- rule confusion matrix.** True emitter (five learners at on-grid parameters, plus
  oblivious LFSR / Markov / CSPRNG controls) vs the declared family, at a strong sensor.
  The diagonal is the identification; the controls must *not* be called learners
  (none-of-the-above safety), and the CSPRNG must route to unknown.
* **B -- identifiability needs persistent excitation (Proposition 5).** For Hedge (a
  full-information learner, whose weights cannot move without a non-zero loss) the exact
  learning-rate recovery is shown with a reactive jammer (persistently exciting,
  excitation score ~0.9) and with no jammer (excitation 0): without excitation the rule
  and its rate are both unidentifiable. EXP3's importance weights self-excite even under
  constant feedback, so it is identifiable without jamming -- shown alongside as the
  contrast.
* **C -- robustness to the lossy sensor.** Rule-family and exact-parameter recovery vs
  ``P_d`` for a smooth learner (Hedge), a self-exciting one (EXP3) and a near-deterministic
  one (epsilon-greedy Q): the smooth learners are robust, the near-deterministic one
  degrades as the replay desyncs on missed hops -- the learner analogue of needing
  gap-robust recovery for exact generators.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.generators import make_generator
from fhew.learners import (JamLog, LearnerEmitter, ReactiveSpotJammer,
                           build_identification_bank, persistent_excitation,
                           run_learner_identification)
from fhew.logging_utils import load_json, save_json
from fhew.sensor import SensorModel
from fhew.stats import mean_ci

NAME = "exp39_learner_identification"
BUDGET = 9.0
NTONES = 3

LEARNER_TRUTH = [
    ("exp3", {"eta": 0.3}, "exp3"),
    ("exp3ix", {"eta": 0.15}, "exp3ix"),
    ("qlearn", {"alpha": 0.3, "eps": 0.2}, "qlearn"),
    ("hedge", {"eta": 0.15}, "hedge"),
    ("follower_avoid", {"k": 3}, "follower_avoid"),
]
CONTROLS = [("lfsr", {"length": 7}, "lfsr"), ("markov", {"alpha": 0.2}, "markov"),
            ("csprng", {}, "unknown")]
FAMILIES = ["exp3", "exp3ix", "qlearn", "hedge", "follower_avoid",
            "lfsr", "weak_seed", "lcg", "markov", "unknown"]


class NullJammer:
    """No jamming at all -- the unexcited control for the identifiability panel."""

    def __init__(self, M):
        self.M = M

    def reset(self):
        pass

    def observe(self, obs):
        pass

    def plan(self, obs, rng=None):
        return np.zeros(self.M)


def _family(label: str) -> str:
    if label in (None, "H0", "unknown"):
        return "unknown"
    return label.split("(")[0]


def _emitter(rule, params, ch, effect, seed):
    if rule in ("exp3", "exp3ix", "qlearn", "hedge", "follower_avoid"):
        return LearnerEmitter(ch.size, rule=rule, params=params, seed=seed, effect=effect)
    return make_generator(rule, ch.size, rng=np.random.default_rng(seed), **params)


def _run(rule, params, ch, sensor, effect, seed, window, jammer="reactive"):
    jl = JamLog()
    jam = (ReactiveSpotJammer(ch, effect, BUDGET, n_tones=NTONES) if jammer == "reactive"
           else NullJammer(ch.size))
    em = _emitter(rule, params, ch, effect, 100 + seed)
    bank, _, _ = build_identification_bank(ch, window, sensor, jl, effect)
    r = run_learner_identification(em, jam, bank, jl, sensor, ch, effect,
                                   np.random.default_rng(seed), window=window)
    pe = persistent_excitation(jl, ch, effect)
    return r, pe


def panel_a(ch, effect, n_seeds, window):
    sensor = SensorModel(0.95, 0.01)
    rows = {}
    for rule, params, true_fam in LEARNER_TRUTH + CONTROLS:
        counts = {f: 0 for f in FAMILIES}
        for s in C.seeds(n_seeds):
            r, _ = _run(rule, params, ch, sensor, effect, s, window)
            counts[_family(r.top_label)] = counts.get(_family(r.top_label), 0) + 1
        tag = (f"{rule}({','.join(f'{k}={v:g}' for k, v in params.items())})"
               if rule in ("exp3", "exp3ix", "qlearn", "hedge", "follower_avoid")
               else f"{rule} (oblivious)")
        rows[tag] = {"true_family": true_fam,
                     "row": {f: counts[f] / n_seeds for f in FAMILIES},
                     "diag": counts[true_fam] / n_seeds}
    return rows


def panel_b(ch, effect, n_seeds, window, etas=(0.08, 0.15, 0.3)):
    sensor = SensorModel(0.95, 0.01)
    out = {}
    for rule in ("hedge", "exp3"):
        out[rule] = {}
        for jam in ("reactive", "null"):
            cell = {}
            for eta in etas:
                tl = f"{rule}(eta={eta:g})"
                exact, fam, pes = [], [], []
                for s in C.seeds(n_seeds):
                    r, pe = _run(rule, {"eta": eta}, ch, sensor, effect, s, window, jammer=jam)
                    exact.append(float(r.top_label == tl))
                    fam.append(float(_family(r.top_label) == rule))
                    pes.append(pe)
                cell[f"{eta:g}"] = {"exact": mean_ci(exact), "family": mean_ci(fam),
                                    "excitation": float(np.mean(pes))}
            out[rule][jam] = cell
    return out


def panel_c(ch, effect, n_seeds, window, pds=(1.0, 0.9, 0.8, 0.7)):
    truth = {"hedge": {"eta": 0.15}, "exp3": {"eta": 0.3}, "qlearn": {"alpha": 0.3, "eps": 0.2}}
    out = {r: {} for r in truth}
    for rule, params in truth.items():
        tl = (f"{rule}(eta={params.get('eta'):g})" if "eta" in params
              else f"{rule}(a={params['alpha']:g},e={params['eps']:g})")
        for pd in pds:
            sensor = SensorModel(pd, 0.0 if pd == 1.0 else 0.02)
            exact, fam = [], []
            for s in C.seeds(n_seeds):
                r, _ = _run(rule, params, ch, sensor, effect, s, window)
                exact.append(float(r.top_label == tl))
                fam.append(float(_family(r.top_label) == rule))
            out[rule][f"{pd:g}"] = {"exact": mean_ci(exact), "family": mean_ci(fam)}
    return out


def compute(*, M=C.DEFAULT_M, n_seeds=20, window=200, quick=False, **_) -> dict:
    if quick:
        n_seeds, window = 8, 160
    ch = ChannelSet.of_size(M)
    effect = EffectModel(ch)
    return {"meta": {"M": M, "n_seeds": n_seeds, "window": window, "budget": BUDGET,
                     "jammer": f"reactive follower, {NTONES} tones", "families": FAMILIES},
            "A": panel_a(ch, effect, n_seeds, window),
            "B": panel_b(ch, effect, n_seeds, window),
            "C": panel_c(ch, effect, n_seeds, window)}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(18, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1.0, 1.0])
    axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))

    A = results["A"]
    tags = list(A)
    fams = results["meta"]["families"]
    Mx = np.array([[A[t]["row"][f] for f in fams] for t in tags])
    im = axA.imshow(Mx, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axA.set_xticks(range(len(fams)), fams, rotation=45, ha="right", fontsize=8)
    axA.set_yticks(range(len(tags)), tags, fontsize=8)
    for i in range(len(tags)):
        for j in range(len(fams)):
            if Mx[i, j] > 0.04:
                axA.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                         color="white" if Mx[i, j] > 0.5 else "black")
    axA.axhline(len(LEARNER_TRUTH) - 0.5, color=style.PALETTE["vermillion"], lw=1.5)
    axA.set_xlabel("declared family")
    axA.set_title("A. Learning-rule confusion (above line: learners; below: oblivious controls)")
    fig.colorbar(im, ax=axA, fraction=0.025)

    B = results["B"]
    etas = list(B["hedge"]["reactive"])
    x = np.arange(len(etas))
    w = 0.35
    for i, (jam, c) in enumerate((("reactive", style.PALETTE["blue"]),
                                  ("null", style.PALETTE["grey"]))):
        vals = [B["hedge"][jam][e]["exact"]["mean"] for e in etas]
        pe = np.mean([B["hedge"][jam][e]["excitation"] for e in etas])
        axB.bar(x + (i - 0.5) * w, vals, w, color=c,
                label=f"{jam} jammer (excitation {pe:.2f})")
    axB.set_xticks(x, etas)
    axB.set_xlabel("Hedge learning rate eta")
    axB.set_ylabel("exact-rate recovery")
    axB.set_ylim(0, 1.05)
    axB.set_title("B. Identifiability needs excitation (Hedge, Prop. 5)")
    axB.legend(fontsize=8)

    C_ = results["C"]
    cols = {"hedge": style.PALETTE["blue"], "exp3": style.PALETTE["green"],
            "qlearn": style.PALETTE["vermillion"]}
    for rule, d in C_.items():
        pds = [float(k) for k in d]
        axC.plot(pds, [d[k]["family"]["mean"] for k in d], "o-", color=cols[rule],
                 label=f"{rule} (family)")
        axC.plot(pds, [d[k]["exact"]["mean"] for k in d], "s--", color=cols[rule],
                 alpha=0.6, label=f"{rule} (exact)")
    axC.set_xlabel("sensor $P_d$")
    axC.set_ylabel("recovery rate")
    axC.set_ylim(0, 1.05)
    axC.invert_xaxis()
    axC.set_title("C. Robustness to the lossy sensor")
    axC.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=20)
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
    for t, d in results["A"].items():
        print(f"  A {t:26s} -> {d['true_family']:14s} diag={d['diag']:.2f}")
    for rule in results["B"]:
        for jam, cell in results["B"][rule].items():
            print(f"  B {rule:6s} {jam:8s} " + "  ".join(
                f"eta={e}:exact={v['exact']['mean']:.2f}(PE={v['excitation']:.2f})"
                for e, v in cell.items()))
    for rule, d in results["C"].items():
        print(f"  C {rule:7s} " + "  ".join(
            f"Pd={k}:fam={v['family']['mean']:.2f}/exact={v['exact']['mean']:.2f}"
            for k, v in d.items()))


if __name__ == "__main__":
    main()

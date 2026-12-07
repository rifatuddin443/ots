"""Experiment 42: does differential privacy protect an adaptive hopper? (A negative result.)

``exp39`` identifies an adaptive hopper's learning rule and rate once the jammer excites
it. The natural defence is to make the hopper differentially private in the feedback it
learns from (:mod:`fhew.private_learners`): it adds Laplace noise to every sensed loss
entry before its Hedge update, so its whole behaviour is ``eps``-DP in any single jam.
This experiment tests that defence against the strongest jammer we can build -- one that
knows the mechanism and tracks the hopper's unknown noise with a Gaussian filter
(:class:`~fhew.private_learners.PrivateHedgeGaussianHypothesis`) -- and finds that it
backfires.

* **A -- identification vs eps.** A private Hedge hopper (``eta = 0.15``) at
  ``eps in {inf, 10, 3, 1, 0.3}`` against the reactive follower of ``exp39``. The *naive*
  bank (non-private learners only) loses the rule as ``eps`` falls; the *privacy-aware*
  bank recovers the rule and ``eps`` itself (and the rate down to ``eps = 1``), and its
  forecast gets *better* as the hopper gets more private.
* **B -- throughput vs privacy.** Four channels carry static interference (the reason to
  learn at all). Success rate of uniform hopping, of plain Hedge at ``eta in {0.02, 0.05,
  0.15}`` (privacy from its own fresh sampling, composed over the window), and of private
  Hedge at each ``eps``, against the reactive follower and a jammer that funds the
  privacy-aware bank's forecast. Input perturbation strong enough to give a meaningful
  guarantee is no better than not learning (``eps = 1``) or much worse (``eps = 0.3``).
* **C -- the rate hides behind eps (Proposition 8 (b)).** With no excitation the
  likelihood is exactly flat along ``eta / eps = const``; excitation breaks the tie.
* **D -- why it backfires (Proposition 8 (c, d)).** A jam can raise the hopper's chance
  of leaving its channel by at most ``e^eps`` over its spontaneous switching rate. That
  cap holds but is loose: one jam barely moves Hedge at this rate, private or not. What
  privacy changes is the spontaneous rate itself. Input-perturbation noise accumulates
  into a random walk that drives that rate toward zero, so the private hopper becomes
  *sticky*, which is exactly what a follower exploits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.experts import H0Hypothesis, HypothesisBank
from fhew.learners import JamLog, LearnerEmitter, ReactiveSpotJammer
from fhew.likelihood import make_emission
from fhew.logging_utils import load_json, save_json
from fhew.private_learners import (BankPredictiveJammer, UniformHopper, evasion_check,
                                   hedge_sampling_epsilon, parse_label,
                                   build_private_identification_bank,
                                   private_learner_specs, run_private_engagement)
from fhew.sensor import SensorModel
from fhew.stats import mean_ci
from fhew.stopping import make_stopping_rule

NAME = "exp42_private_hopper"
BUDGET = 9.0
NTONES = 3
ETA = 0.15
EPS_GRID = (float("inf"), 10.0, 3.0, 1.0, 0.3)
SAMPLING_ETAS = (0.02, 0.05, 0.15)
INTERFERED = (2, 5, 9, 13)
SENSOR = (0.95, 0.01)


def _eps_key(eps: float) -> str:
    return "inf" if not np.isfinite(eps) else f"{eps:g}"


def _hopper(kind: str, M: int, effect: EffectModel, s: int, *, eps=None, eta=ETA):
    if kind == "uniform":
        return UniformHopper(M, seed=500 + s)
    if kind == "hedge" or eps is None or not np.isfinite(eps):
        return LearnerEmitter(M, rule="hedge", params={"eta": eta}, seed=100 + s, effect=effect)
    return LearnerEmitter(M, rule="dp_hedge",
                          params={"eta": eta, "eps": eps, "noise_seed": 900 + s},
                          seed=100 + s, effect=effect)


def _engage(hopper, ch, effect, s, window, *, dp_aware=True, jammer="reactive",
            interference=None):
    sensor = SensorModel(*SENSOR)
    jl = JamLog()
    bank, _, _ = build_private_identification_bank(ch, window, sensor, jl, effect,
                                                   dp_aware=dp_aware)
    jam = (ReactiveSpotJammer(ch, effect, BUDGET, n_tones=NTONES) if jammer == "reactive"
           else BankPredictiveJammer(bank, ch, effect, BUDGET, n_tones=NTONES))
    return run_private_engagement(hopper, jam, bank, jl, sensor, ch, effect,
                                  np.random.default_rng(s), window=window,
                                  interference=interference)


def panel_a(ch, effect, n_seeds, window):
    out = {}
    for eps in EPS_GRID:
        cell = {}
        for dp_aware in (False, True):
            fam, eta_ok, eps_ok, gain, top3, succ = [], [], [], [], [], []
            for s in C.seeds(n_seeds):
                r = _engage(_hopper("dp", ch.size, effect, s, eps=eps), ch, effect, s, window,
                            dp_aware=dp_aware)
                lab = parse_label(r.top_label)
                fam.append(float(lab["base"] == "hedge"))
                eta_ok.append(float(lab.get("eta") == ETA))
                eps_ok.append(float(lab.get("eps") == eps) if np.isfinite(eps)
                              else float(lab["family"] == "hedge" or lab.get("eps") == eps))
                gain.append(r.forecast_gain)
                top3.append(r.top3_hit)
                succ.append(r.success_rate)
            cell["dp_aware" if dp_aware else "naive"] = {
                "rule": mean_ci(fam), "eta": mean_ci(eta_ok), "eps": mean_ci(eps_ok),
                "forecast_gain": mean_ci(gain), "top3": mean_ci(top3),
                "success": mean_ci(succ)}
        out[_eps_key(eps)] = cell
    return out


def panel_b(ch, effect, n_seeds, window):
    interf = np.zeros(ch.size)
    idx = list(INTERFERED)
    interf[idx] = effect.costs()[idx]
    arms = [("uniform", {"kind": "uniform"}, 0.0)]
    arms += [(f"hedge(eta={e:g})", {"kind": "hedge", "eta": e},
              hedge_sampling_epsilon(e, window)) for e in SAMPLING_ETAS]
    arms += [(f"dp_hedge(eps={_eps_key(p)})", {"kind": "dp", "eps": p}, p)
             for p in EPS_GRID if np.isfinite(p)]
    out = {"arms": {}, "interfered": idx}
    for name, spec, eps_window in arms:
        row = {"eps_window": eps_window,
               "mechanism": ("none" if spec["kind"] == "uniform" else
                             "sampling" if spec["kind"] == "hedge" else "input_perturbation")}
        for jammer in ("reactive", "predictive"):
            succ, jd, ih, gain = [], [], [], []
            for s in C.seeds(n_seeds):
                hop = _hopper(spec["kind"], ch.size, effect, s, eps=spec.get("eps"),
                              eta=spec.get("eta", ETA))
                r = _engage(hop, ch, effect, s, window, jammer=jammer, interference=interf)
                succ.append(r.success_rate)
                jd.append(r.jammer_denial)
                ih.append(r.interference_hits)
                gain.append(r.forecast_gain)
            row[jammer] = {"success": mean_ci(succ), "jammer_denial": mean_ci(jd),
                           "interference_hits": mean_ci(ih), "forecast_gain": mean_ci(gain)}
        out["arms"][name] = row
    return out


def panel_c(ch, effect, n_seeds, window):
    """Posterior over a (eta, eps) grid built so three pairs share the truth's eta/eps."""
    etas, epss = (0.05, 0.15, 0.45), (1.0 / 3.0, 1.0, 3.0)
    truth = (0.15, 1.0)
    ratio = truth[0] / truth[1]
    sensor = SensorModel(*SENSOR)
    out = {}
    for jammer in ("null", "reactive"):
        on_true, on_ridge, off = [], [], []
        for s in C.seeds(n_seeds):
            jl = JamLog()
            hyps = private_learner_specs(ch, jl, effect, grid=[("hedge", e, p) for e in etas
                                                               for p in epss])
            bank = HypothesisBank(ch, H0Hypothesis(ch, mode="uniform"), [h for _, h in hyps],
                                  emission=make_emission(sensor=sensor, kind="sensor_aware"),
                                  stopping=make_stopping_rule(kind="msprt", delta=0.05),
                                  h0_floor=0.05)
            jam = (ReactiveSpotJammer(ch, effect, BUDGET, n_tones=NTONES) if jammer == "reactive"
                   else _NullJammer(ch.size))
            hop = _hopper("dp", ch.size, effect, s, eps=truth[1], eta=truth[0])
            run_private_engagement(hop, jam, bank, jl, sensor, ch, effect,
                                   np.random.default_rng(s), window=window)
            post = bank.posterior()
            t = r = o = 0.0
            for (lab, _), pk in zip(hyps, post[1:]):
                d = parse_label(lab)
                if np.isclose(d["eta"], truth[0]) and np.isclose(d["eps"], truth[1]):
                    t += pk
                elif np.isclose(d["eta"] / d["eps"], ratio):
                    r += pk
                else:
                    o += pk
            on_true.append(t)
            on_ridge.append(r)
            off.append(o)
        out[jammer] = {"true": mean_ci(on_true), "ridge_other": mean_ci(on_ridge),
                       "off_ridge": mean_ci(off)}
    out["grid"] = {"eta": list(etas), "eps": [float(p) for p in epss], "truth": list(truth)}
    return out


class _NullJammer:
    def __init__(self, M):
        self.M = M

    def reset(self):
        pass

    def plan(self, obs, rng=None):
        return np.zeros(self.M)


def panel_d(M, n_paths):
    out = {}
    for t0 in (20, 200):
        out[str(t0)] = {_eps_key(p): evasion_check(ETA, p, M=M, t0=t0, n_paths=n_paths, seed=7)
                        for p in EPS_GRID}
    return out


def compute(*, M=C.DEFAULT_M, n_seeds=20, window=200, quick=False, **_) -> dict:
    if quick:
        n_seeds, window = 8, 200
    ch = ChannelSet.of_size(M)
    effect = EffectModel(ch)
    return {"meta": {"M": M, "n_seeds": n_seeds, "window": window, "budget": BUDGET,
                     "eta": ETA, "sensor": list(SENSOR),
                     "jammers": "reactive follower / bank-forecast, 3 tones"},
            "A": panel_a(ch, effect, n_seeds, window),
            "B": panel_b(ch, effect, n_seeds, window),
            "C": panel_c(ch, effect, n_seeds, 2 * window),
            "D": panel_d(M, 8000 if quick else 20000)}


def _arm_tick(name: str, row: dict) -> str:
    if row["mechanism"] == "none":
        return "uniform"
    eps = row["eps_window"]
    if row["mechanism"] == "sampling":
        return f"Hedge\neta={name[name.index('=') + 1:-1]}\neps~{eps:.0f}"
    return f"DP\neps={eps:g}"


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    P = style.PALETTE
    bank_col = {"naive": P["vermillion"], "dp_aware": P["blue"]}
    bank_name = {"naive": "naive bank (exp39)", "dp_aware": "privacy-aware bank"}
    fig, axs = plt.subplots(2, 3, figsize=(17, 9.5))

    A = results["A"]
    keys = list(A)
    x = np.arange(len(keys))
    ax = axs[0, 0]
    for bank in ("naive", "dp_aware"):
        col = bank_col[bank]
        ax.plot(x, [A[k][bank]["rule"]["mean"] for k in keys], "o-", color=col, lw=2, ms=8,
                label=f"{bank_name[bank]}: rule")
        ax.plot(x, [A[k][bank]["eta"]["mean"] for k in keys], "s--", color=col, lw=2, ms=8,
                label=f"{bank_name[bank]}: exact eta")
    ax.plot(x, [A[k]["dp_aware"]["eps"]["mean"] for k in keys], "^:", color=P["blue"], lw=2,
            ms=8, label="privacy-aware bank: exact eps")
    ax.set_xticks(x, keys)
    ax.set_xlabel("hopper privacy budget eps (per loss entry)")
    ax.set_ylabel("fraction of engagements recovered")
    ax.set_ylim(-0.03, 1.42)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_title("A. Privacy does not hide the learner")
    ax.legend(fontsize=7.5, loc="upper center", ncol=2)

    ax = axs[0, 1]
    for bank in ("naive", "dp_aware"):
        g = [A[k][bank]["forecast_gain"] for k in keys]
        m = np.array([v["mean"] for v in g])
        lo = np.array([v["ci"][0] for v in g])
        hi = np.array([v["ci"][1] for v in g])
        ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="o-", color=bank_col[bank], lw=2, ms=8,
                    capsize=3, label=bank_name[bank])
    ax.axhline(0.0, color=P["grey"], lw=1, ls=":")
    ax.set_xticks(x, keys)
    ax.set_xlabel("hopper privacy budget eps (per loss entry)")
    ax.set_ylabel("forecast gain over uniform (nats / slot)")
    ax.set_title("A'. ...and makes it easier to forecast")
    ax.legend(fontsize=8, loc="upper left")

    B = results["B"]["arms"]
    names = list(B)
    mech_col = {"none": P["grey"], "sampling": P["green"], "input_perturbation": P["orange"]}
    ax = axs[0, 2]
    xb = np.arange(len(names))
    w = 0.38
    for j, (jammer, hatch) in enumerate((("reactive", None), ("predictive", "//"))):
        vals = [B[n][jammer]["success"]["mean"] for n in names]
        lo = [B[n][jammer]["success"]["ci"][0] for n in names]
        hi = [B[n][jammer]["success"]["ci"][1] for n in names]
        ax.bar(xb + (j - 0.5) * w, vals, w * 0.92, color=[mech_col[B[n]["mechanism"]] for n in names],
               hatch=hatch, edgecolor="white", linewidth=0.8,
               yerr=[np.subtract(vals, lo), np.subtract(hi, vals)], capsize=2,
               error_kw={"lw": 0.8, "ecolor": P["black"]})
    ax.axhline(B[names[0]]["reactive"]["success"]["mean"], color=P["grey"], ls="--", lw=1)
    ax.set_xticks(xb, [_arm_tick(n, B[n]) for n in names], fontsize=7.5)
    ax.set_ylabel("hopper success rate")
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.linspace(0, 0.8, 5))
    ax.set_title("B. Throughput vs privacy (4 of 16 channels interfered)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=mech_col["none"], label="no learning"),
                       Patch(color=mech_col["sampling"], label="plain Hedge (privacy from sampling)"),
                       Patch(color=mech_col["input_perturbation"], label="input-perturbation DP"),
                       Patch(facecolor="white", edgecolor=P["black"], label="vs follower jammer"),
                       Patch(facecolor="white", edgecolor=P["black"], hatch="//",
                             label="vs forecast jammer")],
              fontsize=7, loc="upper center", ncol=2)

    Cc = results["C"]
    ax = axs[1, 0]
    cats = ["true", "ridge_other", "off_ridge"]
    for i, (jam, col) in enumerate((("null", P["grey"]), ("reactive", P["blue"]))):
        ax.bar(np.arange(3) + (i - 0.5) * w, [Cc[jam][c]["mean"] for c in cats], w * 0.92,
               color=col, label=f"{jam} jammer")
    ax.axhline(1 / 3, color=P["grey"], ls=":", lw=1)
    ax.set_xticks(range(3), ["true (eta, eps)", "2 other pairs,\nsame eta/eps", "6 pairs off\nthe ridge"])
    ax.set_ylabel("posterior mass")
    ax.set_title("C. eta hides behind eps without excitation")
    ax.legend(fontsize=8)

    D = results["D"]
    ks = [k for k in D["200"] if k != "inf"]
    xs = np.array([float(k) for k in ks])
    t0_style = {"20": (P["grey"], "s"), "200": (P["black"], "o")}
    ax = axs[1, 1]
    for t0, (col, mk) in t0_style.items():
        ax.plot(xs, [np.log(D[t0][k]["ratio"]) for k in ks], marker=mk, color=col, lw=2, ms=8,
                label=f"measured, slot {t0}")
    ax.plot(xs, xs, "--", color=P["vermillion"], lw=1.5, label="DP cap: ln ratio = eps")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("eps")
    ax.set_ylabel("ln [P(leave | jam) / P(leave | no jam)]")
    ax.set_title("D. A jam can push the hopper off by at most e^eps")
    ax.legend(fontsize=8)

    ax = axs[1, 2]
    for t0, (col, mk) in t0_style.items():
        ax.plot(xs, [D[t0][k]["stickiness"] for k in ks], marker=mk, color=col, lw=2, ms=8,
                label=f"DP-Hedge, slot {t0}")
        ax.axhline(D[t0]["inf"]["stickiness"], color=col, ls=":", lw=1)
    ax.text(xs.min(), D["200"]["inf"]["stickiness"] + 0.03, "non-private Hedge (dotted)",
            ha="left", fontsize=7.5, color=P["black"])
    ax.set_xscale("log")
    ax.set_xlabel("eps")
    ax.set_ylabel("P(stay on channel | no jam)")
    ax.set_ylim(0, 1)
    ax.set_title("D'. ...and the noise random walk makes it sticky")
    ax.legend(fontsize=8)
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
    for k, cell in results["A"].items():
        print(f"  A eps={k:4s} " + "  ".join(
            f"{b}: rule={v['rule']['mean']:.2f} eta={v['eta']['mean']:.2f} "
            f"eps={v['eps']['mean']:.2f} gain={v['forecast_gain']['mean']:+.3f} "
            f"succ={v['success']['mean']:.2f}" for b, v in cell.items()))
    for name, row in results["B"]["arms"].items():
        print(f"  B {name:22s} eps_window={row['eps_window']:7.2f}  " + "  ".join(
            f"{j}: succ={row[j]['success']['mean']:.2f} jam={row[j]['jammer_denial']['mean']:.2f} "
            f"interf={row[j]['interference_hits']['mean']:.2f}" for j in ("reactive", "predictive")))
    for jam in ("null", "reactive"):
        d = results["C"][jam]
        print(f"  C {jam:8s} true={d['true']['mean']:.2f} ridge={d['ridge_other']['mean']:.2f} "
              f"off={d['off_ridge']['mean']:.2f}")
    for t0, d in results["D"].items():
        print(f"  D t0={t0:3s} " + "  ".join(
            f"eps={k}: ratio={v['ratio']:.3f} stay={v['stickiness']:.2f}" for k, v in d.items()))


if __name__ == "__main__":
    main()

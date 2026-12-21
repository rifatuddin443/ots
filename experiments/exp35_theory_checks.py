"""Experiment 35: numerical checks of the theory (``docs/theory.md``).

Each proposition is checked on simulated engagements, episode by episode, with the
exact quantities it is stated in (:mod:`fhew.theory`):

* **A -- Proposition 1 (conformal -> denial transfer).** A closed loop where the jam
  plan *is* the ACI set (every channel in it funded to its crossing cost), calibrated
  only on clean slots with the *observed* label (the single detection, which can be a
  false alarm). On every episode the clean-sub-stream denial rate must be at least
  ``1 - alpha - (alpha_1+gamma)/(gamma n) - (mislabelled)/n - (infeasible)/n``; we
  report the fraction of episodes where it holds (the statement is deterministic, so
  it must be 1.0), the slack, and the full-stream denial rate next to Corollary 1's
  expectation bound. Emitters include a reactive evader: the guarantee is adversarial.
* **B -- Theorem 2 (Fixed-Share regret on the erasure stream).** The light Fixed-Share
  predictor (``eta = 1``) run on lossy streams; per episode, the mixture's smoothed
  clean-slot loss against the theorem's right-hand side minimised over all comparator
  expert paths (data-dependent and worst-case ``Lambda`` versions). Alongside, the
  *naive* bound -- the standard tracking bound applied to the true full-sequence
  log-loss, which the erasure stream does not license -- and how often it fails.
* **C -- Theorem 3 (predictability-boundary converse).** Against the keyed SHA-256
  CSPRNG at ``M = 16`` and ``M = 64``: top-1 accuracy of every predictor against
  ``1/M`` (with 95% CIs), and the realised denial of the OTS jammers against the
  uniform ceiling ``max_x (1/M) sum g(x_i)`` that no plan can beat.
* **D -- Proposition 7 (CDT risk control with saturation).** The OTS knapsack jammer in
  closed-loop duels, its knob ``lambda`` calibrated online by CDT from the *observed*
  clean label only. Per episode: the observed-label mean loss against the bound
  ``alpha + (1-lambda_1)/(eta n) + saturation``, the true-label loss on the same slots
  against the bound plus the realised mislabel fraction, and the saturation fraction,
  which flags targets the budget cannot reach (e.g. against a CSPRNG, Theorem 3).

Panel A's tight-budget rows can make the bound vacuous (negative): the infeasible-plan
term dominates when the ACI set outgrows the budget. Those rows are reported with a
``vacuous`` flag rather than counted as evidence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew import theory as TH
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.conformal import ConformalChannelPredictor, jam_set_from_conformal
from fhew.duel import OTSJammer, run_duel
from fhew.evasion import NO_EVASION_CFG, AdaptiveEvasionGenerator, EvasionConfig, JammingFeedback
from fhew.experts import HypothesisSpec
from fhew.generators import make_generator
from fhew.logging_utils import load_json, save_json
from fhew.metrics import bootstrap_ci
from fhew.predict import ChannelPredictor
from fhew.rl.psro import fast_ots_specs
from fhew.sensor import SensorModel

NAME = "exp35_theory_checks"
SENSORS = {"strong": (0.95, 0.01), "typical": (0.8, 0.02), "contested": (0.6, 0.05)}


def _emitter(name: str, ch: ChannelSet, rng):
    if name == "evasion_lfsr":
        return AdaptiveEvasionGenerator.from_family("lfsr", ch, rng, base_params={"length": 7},
                                                    config=EvasionConfig())
    params = {"lfsr": {"length": 7}, "markov": {"alpha": 0.2}}.get(name, {})
    return AdaptiveEvasionGenerator.from_family(name, ch, rng, base_params=params,
                                                config=NO_EVASION_CFG)


# ---------------------------------------------------------------- panel A
def conformal_denial_episode(gen: str, ch, sensor, effect, budget, *, alpha, gamma, window,
                             seed) -> dict:
    """One closed-loop episode: ACI set = jam plan, erasure feedback with observed labels."""
    rng = np.random.default_rng(seed)
    em = _emitter(gen, ch, rng)
    em.reset()
    cp = ConformalChannelPredictor(ChannelPredictor(ch, sensor, specs=fast_ots_specs()),
                                   alpha=alpha, gamma=gamma)
    cp.reset()
    costs = effect.costs()
    c_cur = em.next_channel(None)
    power_cur = np.zeros(ch.size)
    S_prev, feas_prev = None, True
    clean_n = clean_miss = mislabel = infeas = 0
    den_all = []
    for t in range(window):
        eff = effect.effect_on(power_cur, c_cur)
        denied = eff >= 0.5
        o = sensor.observe([c_cur], ch, rng, start_slot=t)[0]
        if S_prev is not None:
            den_all.append(denied)
            clean = o.detections[0].channel if len(o.detections) == 1 else None
            if clean is not None:                    # erasure feedback: clean slots only
                clean_n += 1
                clean_miss += int(not denied)
                mislabel += int(clean != c_cur)
                infeas += int(not feas_prev)
                cp.calibrate(clean in S_prev)        # observed label, not the truth
        cp.observe(o)
        S = cp.prediction_set()
        power_next = jam_set_from_conformal(S, effect, budget, channels=ch)
        feas = float(costs[S].sum()) <= budget + 1e-9
        fb = JammingFeedback(slot=t, effect_on_self=float(eff), denied=bool(denied),
                             jammed_mask=power_cur > 1e-12)
        c_cur = em.next_channel(fb)
        power_cur, S_prev, feas_prev = power_next, S, feas
    n = max(clean_n, 1)
    bound = TH.denial_lower_bound(alpha, gamma, alpha, clean_n, mislabel_frac=mislabel / n,
                                  infeasible_frac=infeas / n)
    return {"clean_denial": 1.0 - clean_miss / n, "bound": bound, "holds": 1.0 - clean_miss / n >= bound - 1e-12,
            "full_denial": float(np.mean(den_all)), "n_clean": clean_n,
            "mislabel_frac": mislabel / n, "infeasible_frac": infeas / n}


def panel_a(ch, n_seeds, window, alphas=(0.1, 0.2), gamma=0.05):
    effect = EffectModel(ch)
    budgets = {"ample": float(effect.costs().sum()), "tight": 3.0 * float(effect.costs().max())}
    gens = ("lfsr", "markov", "logistic", "csprng", "evasion_lfsr")
    out = {}
    for sname in ("strong", "typical"):
        sensor = SensorModel(*SENSORS[sname])
        eps = TH.clean_label_noise(sensor.p_d, sensor.p_fa, ch.size)
        pi = TH.clean_probability(sensor.p_d, sensor.p_fa, ch.size)
        for bname, B in budgets.items():
            for a in alphas:
                rows = {}
                for g in gens:
                    eps_rows = [conformal_denial_episode(g, ch, sensor, effect, B, alpha=a,
                                                         gamma=gamma, window=window, seed=s)
                                for s in C.seeds(n_seeds)]
                    cd = [r["clean_denial"] for r in eps_rows]
                    fd = [r["full_denial"] for r in eps_rows]
                    rows[g] = {
                        "holds_frac": float(np.mean([r["holds"] for r in eps_rows])),
                        "clean_denial": float(np.mean(cd)),
                        "clean_denial_ci": [float(x) for x in bootstrap_ci(cd)],
                        "full_denial": float(np.mean(fd)),
                        "full_denial_ci": [float(x) for x in bootstrap_ci(fd)],
                        "bound_mean": float(np.mean([r["bound"] for r in eps_rows])),
                        "slack_min": float(min(r["clean_denial"] - r["bound"] for r in eps_rows)),
                        # a bound <= 0 holds trivially and is no evidence for Prop. 1
                        "vacuous_frac": float(np.mean([r["bound"] <= 0.0 for r in eps_rows])),
                        "mislabel_frac": float(np.mean([r["mislabel_frac"] for r in eps_rows])),
                        "infeasible_frac": float(np.mean([r["infeasible_frac"] for r in eps_rows])),
                        "n_clean_mean": float(np.mean([r["n_clean"] for r in eps_rows])),
                        "corollary_full_bound": 1.0 - TH.full_stream_miss_bound(
                            a, gamma, a, window - 1, pi),
                    }
                out[f"{sname}|{bname}|alpha={a:g}"] = {"epsilon": eps, "pi_clean": pi,
                                                      "budget": B, "rows": rows}
    return out


# ---------------------------------------------------------------- panel B
def regret_episode(gen: str, ch, sensor, window, seed, *, alpha=0.02):
    rng = np.random.default_rng(seed)
    pred = ChannelPredictor(ch, sensor, specs=fast_ots_specs(), eta=1.0, alpha=alpha)
    pred.reset()
    g = make_generator(gen, ch.size, rng=rng, **({"length": 7} if gen == "lfsr" else {}))
    true = g.sequence(window)
    obs = sensor.observe(true, ch, rng)
    N = pred.mixture.n
    delta, Lam = TH.erasure_constants(sensor.p_d, sensor.p_fa)
    L_exp = np.zeros((window, N))      # comparator costs (clean: smoothed; multi: obs-loss diff)
    L_exp_clean = np.zeros((window, N))
    lhs, n_multi = 0.0, 0
    true_mix, true_exp = 0.0, np.zeros((window, N))
    for t, o in enumerate(obs):
        P = pred.mixture._next_hops.copy()          # experts' predictives for slot t
        pm = pred.mixture.predict()                 # the mixture's predictive for slot t
        c_true = int(true[t])
        true_mix += -np.log(max(pm[c_true], 1e-300))
        true_exp[t] = -np.log(np.maximum(P[:, c_true], 1e-300))
        nd = len(o.detections)
        if nd == 1:
            c = o.detections[0].channel
            lhs += TH.smoothed_clean_loss(pm, c, delta)
            L_exp_clean[t] = -np.log(P[:, c] + delta)
            L_exp[t] = L_exp_clean[t]
        elif nd >= 2:
            n_multi += 1
            e = np.exp(sensor.emission_loglikelihood(o))
            l_mix = -np.log(float(pm @ e))
            L_exp[t] = -np.log(P @ e) - l_mix       # comparator minus mixture, this slot
        pred.observe(o)
    rhs_data, k_data = TH.best_comparator_rhs(L_exp, N=N, alpha=alpha, eta=1.0, T=window,
                                              multi_penalty=0.0)
    rhs_worst, _ = TH.best_comparator_rhs(L_exp_clean, N=N, alpha=alpha, eta=1.0, T=window,
                                          multi_penalty=(Lam * n_multi if n_multi else 0.0))
    naive_rhs, _ = TH.best_comparator_rhs(true_exp, N=N, alpha=alpha, eta=1.0, T=window,
                                          multi_penalty=0.0)
    return {"lhs": lhs, "rhs_data": rhs_data, "rhs_worst": rhs_worst, "k_star": k_data,
            "holds_data": lhs <= rhs_data + 1e-9, "holds_worst": lhs <= rhs_worst + 1e-9,
            "naive_lhs": true_mix, "naive_rhs": naive_rhs,
            "naive_holds": true_mix <= naive_rhs + 1e-9, "n_multi": n_multi}


def panel_b(ch, n_seeds, window):
    gens = ("lfsr", "markov", "logistic", "arithmetic", "lagged_fib", "csprng")
    out = {}
    for sname, (pd, pf) in SENSORS.items():
        sensor = SensorModel(p_d=pd, p_fa=pf)
        rows = {}
        for g in gens:
            r = [regret_episode(g, ch, sensor, window, s) for s in C.seeds(n_seeds)]
            rows[g] = {
                "holds_data_frac": float(np.mean([x["holds_data"] for x in r])),
                "holds_worst_frac": float(np.mean([x["holds_worst"] for x in r])),
                "naive_holds_frac": float(np.mean([x["naive_holds"] for x in r])),
                "slack_data_mean": float(np.mean([x["rhs_data"] - x["lhs"] for x in r])),
                "slack_data_min": float(min(x["rhs_data"] - x["lhs"] for x in r)),
                "naive_slack_min": float(min(x["naive_rhs"] - x["naive_lhs"] for x in r)),
                "lhs_mean": float(np.mean([x["lhs"] for x in r])),
                "n_multi_mean": float(np.mean([x["n_multi"] for x in r])),
            }
        out[sname] = {"delta": TH.erasure_constants(pd, pf)[0], "rows": rows}
    return out


# ---------------------------------------------------------------- panel D
def cdt_duel_episode(gen: str, jam: OTSJammer, ch, sensor, *, window: int, seed: int) -> dict:
    """One duel with the CDT-calibrated knapsack; Proposition 7 on the clean slots."""
    rng = np.random.default_rng(seed)
    res = run_duel(_emitter(gen, ch, rng), jam, sensor, ch, rng, window=window)
    cdt = jam.alloc.cdt
    tr = TH.cdt_trace(cdt.losses, alpha=cdt.alpha, eta=cdt.eta, lam1=cdt.lam0)
    upd = [r for r in res.slots if r.slot >= 1 and r.clean_label >= 0]
    assert len(upd) == len(cdt.losses)               # one update per clean slot
    true_loss = np.array([1.0 - r.effect_on_true for r in upd])
    mislabel = float(np.mean([r.clean_label != r.true_channel for r in upd])) if upd else 0.0
    return {**tr, "true_mean_loss": float(true_loss.mean()) if upd else float("nan"),
            "mislabel_frac": mislabel,
            "true_holds": bool(true_loss.mean() <= tr["bound"] + mislabel + 1e-12),
            "full_loss": float(1.0 - np.mean([r.effect_on_true for r in res.slots[1:]])),
            "mean_tones": res.aggregate(warmup=1)["mean_tones"],
            "lam_mean": float(np.mean(cdt.lams))}


def panel_d(ch, n_seeds, window, alphas=(0.1, 0.3), eta=0.05):
    effect = EffectModel(ch)
    budget = 3.0 * float(effect.costs().max())
    gens = ("lfsr", "markov", "logistic", "csprng", "evasion_lfsr")
    out = {}
    for sname in ("strong", "typical"):
        sensor = SensorModel(*SENSORS[sname])
        for a in alphas:
            jam = OTSJammer(ch, sensor, effect, budget=budget, plan="knapsack", max_tones=4,
                            specs=fast_ots_specs(), lam0=1.0, cdt_alpha=a, cdt_eta=eta)
            rows = {}
            for g in gens:
                eps = [cdt_duel_episode(g, jam, ch, sensor, window=window, seed=s)
                       for s in C.seeds(n_seeds)]
                rows[g] = {k: float(np.mean([e[k] for e in eps])) for k in (
                    "mean_loss", "bound", "classical_bound", "saturation_term",
                    "frac_saturated", "true_mean_loss", "mislabel_frac", "full_loss",
                    "mean_tones", "lam_mean")}
                rows[g]["holds_frac"] = float(np.mean([e["holds"] for e in eps]))
                rows[g]["true_holds_frac"] = float(np.mean([e["true_holds"] for e in eps]))
                rows[g]["target_met_frac"] = float(np.mean([e["mean_loss"] <= a + 1e-9
                                                            for e in eps]))
            out[f"{sname}|alpha={a}"] = {"alpha": a, "eta": eta, "budget": budget,
                                         "rows": rows}
    return out


# ---------------------------------------------------------------- panel C
def panel_c(n_seeds, window, Ms=(16, 64)):
    out = {}
    for M in Ms:
        ch = ChannelSet.of_size(M)
        sensor = SensorModel(p_d=0.95, p_fa=0.01)
        effect = EffectModel(ch)
        budget = 3.0 * float(effect.costs().max())
        preds = {"light mixture": ChannelPredictor(ch, sensor, specs=fast_ots_specs()),
                 "context mixing": ChannelPredictor(ch, sensor, specs=[
                     HypothesisSpec("context_mixing", "markov", "context_mixing",
                                    options={"max_order": 4})]),
                 "markov": ChannelPredictor(ch, sensor, specs=[
                     HypothesisSpec("markov", "markov", "markov")])}
        top1 = {}
        for name, pr in preds.items():
            hits = []
            for s in C.seeds(n_seeds):
                rng = np.random.default_rng(s)
                true = make_generator("csprng", M, rng=rng).sequence(window)
                pr.reset()
                h = []
                for t, o in enumerate(sensor.observe(true, ch, rng)):
                    pr.observe(o)
                    if t < window - 1:
                        h.append(int(pr.predict_top1() == int(true[t + 1])))
                hits.append(float(np.mean(h)))
            top1[name] = {"mean": float(np.mean(hits)),
                          "ci": [float(x) for x in bootstrap_ci(hits)]}
        ceiling = TH.uniform_denial_ceiling(effect, budget, max_tones=None)
        denial = {}
        for plan in ("knapsack", "conformal"):
            jam = OTSJammer(ch, sensor, effect, budget=budget, plan=plan, max_tones=4,
                            specs=fast_ots_specs())
            d = []
            for s in C.seeds(n_seeds):
                rng = np.random.default_rng(s)
                em = AdaptiveEvasionGenerator.from_family("csprng", ch, rng,
                                                          config=NO_EVASION_CFG)
                res = run_duel(em, jam, sensor, ch, rng, window=window)
                d.append(float(np.mean([r.effect_on_true for r in res.slots[5:]])))
            denial[f"ots_{plan}"] = {"mean": float(np.mean(d)),
                                     "ci": [float(x) for x in bootstrap_ci(d)]}
        out[str(M)] = {"chance": 1.0 / M, "top1": top1, "ceiling": ceiling,
                       "budget": budget, "denial": denial}
    return out


def compute(*, M=C.DEFAULT_M, n_seeds=30, window=200, quick=False, **_) -> dict:
    if quick:
        n_seeds, window = 8, 120
    ch = ChannelSet.of_size(M)
    return {"meta": {"M": M, "n_seeds": n_seeds, "window": window},
            "panelA": panel_a(ch, n_seeds, window),
            "panelB": panel_b(ch, n_seeds, min(window, 150)),
            "panelC": panel_c(n_seeds, min(window, 150)),
            "panelD": panel_d(ch, n_seeds, min(window, 160))}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    fig, (axA, axB, axC, axD) = plt.subplots(1, 4, figsize=(22, 4.8))
    A = results["panelA"]
    keys = [k for k in A if k.endswith("alpha=0.1")]
    gens = list(next(iter(A.values()))["rows"])
    x = np.arange(len(gens))
    w = 0.8 / len(keys)
    pal = [style.PALETTE[c] for c in ("blue", "sky", "orange", "yellow")]
    for i, k in enumerate(keys):
        rows = A[k]["rows"]
        v = [rows[g]["clean_denial"] for g in gens]
        b = [rows[g]["bound_mean"] for g in gens]
        axA.bar(x + (i - (len(keys) - 1) / 2) * w, v, w, color=pal[i % 4],
                label=k.replace("|alpha=0.1", "").replace("|", ", "))
        axA.scatter(x + (i - (len(keys) - 1) / 2) * w, b, marker="_", s=120, color="k",
                    zorder=3)
    axA.axhline(0.9, color="#333", ls=":", lw=1)
    axA.set_xticks(x, [g.replace("_", "\n") for g in gens], fontsize=8)
    axA.set_ylim(0, 1.05)
    axA.set_ylabel("clean-sub-stream denial rate (bars)\nProp. 1 lower bound (ticks)")
    axA.set_title(r"A. Conformal $\rightarrow$ denial ($\alpha$=0.1)")
    axA.legend(fontsize=7, loc="lower left")

    B = results["panelB"]
    sn = list(B)
    gens_b = list(B[sn[0]]["rows"])
    for j, s in enumerate(sn):
        rows = B[s]["rows"]
        axB.scatter(np.arange(len(gens_b)) + (j - 1) * 0.22,
                    [rows[g]["slack_data_mean"] for g in gens_b], s=40,
                    color=pal[j], label=f"{s}: corrected (slack)")
        axB.scatter(np.arange(len(gens_b)) + (j - 1) * 0.22,
                    [rows[g]["naive_slack_min"] for g in gens_b], s=40, marker="x",
                    color=pal[j], label=f"{s}: naive (min slack)")
    axB.axhline(0, color="k", lw=0.8)
    axB.set_xticks(np.arange(len(gens_b)), [g.replace("_", "\n") for g in gens_b], fontsize=8)
    axB.set_yscale("symlog", linthresh=10)
    axB.set_ylabel("RHS - LHS (nats); < 0 = bound violated")
    axB.set_title("B. Fixed-Share regret on the erasure stream")
    axB.legend(fontsize=6.5, ncol=2, loc="lower right")

    Cp = results["panelC"]
    labels, vals, los, his, refs = [], [], [], [], []
    for M, d in Cp.items():
        for name, v in d["top1"].items():
            labels.append(f"M={M}\n{name}")
            vals.append(v["mean"] * int(M))
            los.append((v["mean"] - v["ci"][0]) * int(M))
            his.append((v["ci"][1] - v["mean"]) * int(M))
    xx = np.arange(len(labels))
    axC.bar(xx, vals, yerr=[los, his], color=style.PALETTE["grey"])
    axC.axhline(1.0, color=style.PALETTE["vermillion"], lw=1.2, label="1/M (Theorem 3)")
    axC.set_xticks(xx, labels, fontsize=7)
    axC.set_ylabel("CSPRNG top-1 x M  (1 = chance)")
    axC.set_ylim(0, 2.0)
    axC.set_title("C. No predictor beats uniform on a keyed CSPRNG")
    txt = "\n".join(f"M={M}: denial " + ", ".join(
        f"{k.replace('ots_', '')} {v['mean']:.3f}" for k, v in d["denial"].items())
        + f"  <= ceiling {d['ceiling']:.3f}" for M, d in Cp.items())
    axC.text(0.02, 0.97, txt, transform=axC.transAxes, va="top", fontsize=7.5)
    axC.legend(fontsize=8, loc="upper right")

    D = results.get("panelD")
    if D:
        keys_d = list(D)
        gens_d = list(D[keys_d[0]]["rows"])
        xd = np.arange(len(gens_d))
        wd = 0.8 / len(keys_d)
        for i, k in enumerate(keys_d):
            rows = D[k]["rows"]
            off = (i - (len(keys_d) - 1) / 2) * wd
            axD.bar(xd + off, [rows[g]["true_mean_loss"] for g in gens_d], wd,
                    color=pal[i % 4], label=k.replace("|", ", "))
            axD.scatter(xd + off, [rows[g]["bound"] + rows[g]["mislabel_frac"]
                                   for g in gens_d], marker="_", s=120, color="k", zorder=3)
            axD.scatter(xd + off, [D[k]["alpha"]] * len(gens_d), marker=".", s=30,
                        color="#555", zorder=3)
        axD.set_xticks(xd, [g.replace("_", "\n") for g in gens_d], fontsize=8)
        axD.set_ylim(0, 1.05)
        axD.set_ylabel("effect forgone on clean slots (bars)\n"
                       "Prop. 7 bound + mislabel (ticks), alpha (dots)")
        axD.set_title("D. CDT risk control (saturation = infeasible target)")
        axD.legend(fontsize=7, loc="upper left")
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
    for k, d in results["panelA"].items():
        print(f"  A {k:28s} eps={d['epsilon']:.3f} " + "  ".join(
            f"{g}:{r['clean_denial']:.3f}>={r['bound_mean']:.3f}({r['holds_frac']:.2f}"
            f"{', VACUOUS' if r.get('vacuous_frac', 0) > 0.5 else ''}) "
            f"full={r['full_denial']:.3f}" for g, r in d["rows"].items()))
    for s, d in results["panelB"].items():
        print(f"  B {s:10s} " + "  ".join(
            f"{g}:ok={r['holds_data_frac']:.2f}/{r['holds_worst_frac']:.2f} "
            f"naive_ok={r['naive_holds_frac']:.2f}" for g, r in d["rows"].items()))
    for k, d in results.get("panelD", {}).items():
        print(f"  D {k:18s} " + "  ".join(
            f"{g}:L={r['mean_loss']:.3f}<={r['bound']:.3f}({r['holds_frac']:.2f}) "
            f"true={r['true_mean_loss']:.3f} sat={r['frac_saturated']:.2f} "
            f"tones={r['mean_tones']:.2f}" for g, r in d["rows"].items()))
    for M, d in results["panelC"].items():
        print(f"  C M={M}: " + "  ".join(f"{n}={v['mean']:.4f}[{v['ci'][0]:.4f},{v['ci'][1]:.4f}]"
                                        for n, v in d["top1"].items())
              + f"  chance={d['chance']:.4f}  ceiling={d['ceiling']:.3f}  "
              + "  ".join(f"{k}={v['mean']:.3f}" for k, v in d["denial"].items()))


if __name__ == "__main__":
    main()

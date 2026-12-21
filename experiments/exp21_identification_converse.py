"""Experiment 21: the identification converse (Proposition 4) and its achievability.

`exp11` showed E[tau] is linear in log(1/delta) and in 1/P_d. This experiment pins it
between a *proved* lower bound and the bank's measured cost.

**Converse (Proposition 4, docs/theory.md).** Let P be a first-order Markov hopper with
transition T and Q a uniform i.i.d. hopper (the "unknown" answer). Any identifier --
any stopping time and decision -- that errs with probability at most delta under both
satisfies

    E_P[tau] >= kl(1 - delta, delta) / D_max,  D_max = (P_d - P_fa) max_s KL(T_s || uniform),

by the change-of-measure (transportation) lemma, with the per-slot conditional KL of
the *observations* bounded through the sensor by strong data processing: the sensor
channel's Dobrushin coefficient is exactly P_d - P_fa. D_max is computed from each episode's true T
and the bound averaged over episodes. Alongside it, Lai's asymptotic bound
log(1/delta) / D_rate uses the KL *rate* of the two observation processes, estimated
from the true-model log-likelihood ratio (forward filter under the true T vs uniform).

**Achievability.** Two points. (1) The *oracle* SPRT -- Wald's test with the true models
(it knows T), i.e. the converse's own setting -- whose E[tau] should sit close to Lai's
bound. (2) The bank (MSPRT over the family experts, which must *learn* T online from the
lossy stream; undecided runs counted at the window), with 95% CIs, its error rate under
P and its false-ID rate under Q (the converse applies to delta-correct tests). The ratio
bank / oracle is the price of not knowing T -- with M = 16 a Markov hopper has 240 free
transition probabilities to learn, which dominates the gap to the converse.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.channels import ChannelSet
from fhew.logging_utils import load_json, save_json
from fhew.metrics import bootstrap_ci, summarize
from fhew.sensor import SensorModel
from fhew.theory import identification_lower_bound, markov_vs_uniform_kl_cap
from fhew.sim import run_bank

NAME = "exp21_identification_converse"


def _true_T(ch: ChannelSet, gen: str, seed: int) -> np.ndarray:
    """The episode's hidden transition matrix, reproduced from its seed (scoring only)."""
    from fhew.generators import make_generator
    rng = np.random.default_rng(seed)
    params = C.draw_episode_params(gen, rng)
    return make_generator(gen, ch.size, rng=rng, **params).T


def _kl_rate(ch, sensor, window, gen, seed) -> float:
    """Per-slot true-model log-likelihood-ratio rate (1/W) log P(o)/Q(o): the Markov
    source P (true T, forward filter) against a uniform i.i.d. hopper Q, through the
    sensor-aware emission. Its expectation is the KL rate in Lai's asymptotic bound."""
    ep = C.episode_for(gen, ch, sensor, window, seed)
    T = _true_T(ch, gen, seed)
    M = ch.size
    b = np.full(M, 1.0 / M)
    lam = 0.0
    for o in ep.observations:
        e = np.exp(sensor.emission_loglikelihood(o))
        pi = b @ T
        lp = float(pi @ e)
        lam += np.log(lp) - np.log(float(e.mean()))
        b = pi * e / lp
    return lam / len(ep.observations)


def _oracle_sprt(ch, sensor, window, gen, seed, delta) -> tuple[int, bool]:
    """Wald SPRT with the *true* models (Markov T vs uniform): the known-model test.

    Stops when the true log-likelihood ratio leaves (log(delta/(1-delta)),
    log((1-delta)/delta)); returns (tau, correct). Its E[tau] is the achievability
    point for the converse's own setting (the identifier knows T), so the gap between
    it and the bank is the price of learning T online.
    """
    ep = C.episode_for(gen, ch, sensor, window, seed)
    T = _true_T(ch, gen, seed)
    M = ch.size
    a, b = np.log(delta / (1 - delta)), np.log((1 - delta) / delta)
    bel = np.full(M, 1.0 / M)
    lam = 0.0
    for t, o in enumerate(ep.observations):
        e = np.exp(sensor.emission_loglikelihood(o))
        pi = bel @ T
        lp = float(pi @ e)
        lam += np.log(lp) - np.log(float(e.mean()))
        bel = pi * e / lp
        if lam >= b:
            return t + 1, True
        if lam <= a:
            return t + 1, False
    return len(ep.observations), False


def _bank_runs(ch, specs, tgt, sensor, window, gen, delta, n_seeds):
    bank = C.make_bank(ch, window, sensor, specs, stopping={"kind": "msprt", "delta": delta})
    return [run_bank(bank, C.episode_for(gen, ch, sensor, window, s, target_labels=tgt),
                     eval_nexthop=False) for s in C.seeds(n_seeds)]


def _row(ch, specs, tgt, sensor, window, gen, delta, n_seeds, kl_rate):
    res = _bank_runs(ch, specs, tgt, sensor, window, gen, delta, n_seeds)
    taus = np.array([r.tau_stop for r in res], dtype=float)       # undecided -> window
    err_p = float(np.mean([not (r.correct and r.declared) for r in res]))
    nonasym = [identification_lower_bound(delta, markov_vs_uniform_kl_cap(
        _true_T(ch, gen, s), sensor.p_d, sensor.p_fa)) for s in C.seeds(n_seeds)]
    b_na = float(np.mean(nonasym))
    b_lai = float(np.log(1.0 / delta) / kl_rate) if kl_rate > 0 else float("nan")
    q = _bank_runs(ch, specs, tgt, sensor, window, "csprng", delta, max(10, n_seeds // 2))
    err_q = float(np.mean([r.false_id for r in q]))
    tau_mean = float(taus.mean())
    lo, hi = bootstrap_ci(taus)
    orc = [_oracle_sprt(ch, sensor, window, gen, s, delta) for s in C.seeds(n_seeds)]
    tau_orc = float(np.mean([o[0] for o in orc]))
    return {"delta": delta, "p_d": sensor.p_d, "log_inv_odds": float(np.log((1 - delta) / delta)),
            "mean_tau": tau_mean, "tau_ci": [float(lo), float(hi)],
            "bound": b_na, "bound_lai": b_lai, "kl_rate": kl_rate,
            "efficiency": tau_mean / b_na, "efficiency_lai": tau_mean / b_lai,
            "oracle_tau": tau_orc, "oracle_error": float(np.mean([not o[1] for o in orc])),
            "oracle_efficiency_lai": tau_orc / b_lai, "price_of_learning": tau_mean / tau_orc,
            "error_under_P": err_p, "false_id_under_Q": err_q,
            "delta_correct": bool(err_p <= delta and err_q <= delta)}


def compute(*, M=C.DEFAULT_M, window=200, n_seeds=40, gen="markov",
            delta_grid=(0.2, 0.1, 0.05, 0.02, 0.01, 0.005),
            p_d_grid=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5), rate_seeds=24, **_) -> dict:
    ch = ChannelSet.of_size(M)
    specs = C.default_specs(M)
    tgt = C.default_target_labels(specs)

    # Panel A: vary delta at a fixed sensor (the KL rate does not depend on delta).
    sensorA = SensorModel(p_d=0.9, p_fa=0.0)
    rateA = float(np.mean([_kl_rate(ch, sensorA, window, gen, s) for s in C.seeds(rate_seeds)]))
    A = [_row(ch, specs, tgt, sensorA, window, gen, d, n_seeds, rateA) for d in delta_grid]

    # Panel B: vary P_d at fixed delta; both bounds scale with the detection thinning.
    delta_b = 0.05
    B = []
    for pd in p_d_grid:
        sensor = SensorModel(p_d=pd, p_fa=0.0)
        rate = float(np.mean([_kl_rate(ch, sensor, window, gen, s) for s in C.seeds(rate_seeds)]))
        r = _row(ch, specs, tgt, sensor, window, gen, delta_b, n_seeds, rate)
        r["inv_p_d"] = 1.0 / pd
        B.append(r)

    rows = A + B
    effs = [r["efficiency"] for r in rows if np.isfinite(r["efficiency"])]
    lai = [r["efficiency_lai"] for r in rows if np.isfinite(r["efficiency_lai"])]
    orc = [r["oracle_efficiency_lai"] for r in rows if np.isfinite(r["oracle_efficiency_lai"])]
    pol = [r["price_of_learning"] for r in rows if np.isfinite(r["price_of_learning"])]
    return {
        "meta": {"M": M, "window": window, "n_seeds": n_seeds, "generator": gen,
                 "delta_b": delta_b, "kl_rate_at_Pd0.9": rateA,
                 "bounds": "Proposition 4 (non-asymptotic, change of measure + erasure data "
                           "processing) and Lai's asymptotic KL-rate bound",
                 "metric": "E[tau] (undecided counted at the window) vs the converse"},
        "panelA_delta": {"rows": A, "kl_rate": rateA},
        "panelB_pd": {"rows": B},
        "efficiency": {"min": float(min(effs)), "max": float(max(effs)),
                       "mean": float(np.mean(effs)),
                       "all_at_or_above_bound": bool(all(e >= 0.999 for e in effs))},
        "efficiency_lai": {"min": float(min(lai)), "max": float(max(lai)),
                           "mean": float(np.mean(lai))},
        "oracle_efficiency_lai": {"min": float(min(orc)), "max": float(max(orc)),
                                  "mean": float(np.mean(orc))},
        "price_of_learning": {"min": float(min(pol)), "max": float(max(pol)),
                              "mean": float(np.mean(pol))},
    }


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    A = results["panelA_delta"]["rows"]
    x = np.array([r["log_inv_odds"] for r in A])
    y = np.array([r["mean_tau"] for r in A])
    lb = np.array([r["bound"] for r in A])
    order = np.argsort(x)
    axA.plot(x[order], y[order], "o-", color=style.PALETTE["blue"], label="measured E[$\\tau$]")
    axA.plot(x[order], lb[order], "--", color=style.PALETTE["grey"],
             label="Prop. 4 bound (non-asymptotic)")
    lai = np.array([r["bound_lai"] for r in A])
    axA.plot(x[order], lai[order], ":", color=style.PALETTE["black"],
             label="Lai asymptotic (KL rate)")
    orc = np.array([r["oracle_tau"] for r in A])
    axA.plot(x[order], orc[order], "s-", ms=4, color=style.PALETTE["green"],
             label="oracle SPRT (knows T)")
    axA.fill_between(x[order], lb[order], y[order], color=style.PALETTE["blue"], alpha=0.10)
    axA.set_xlabel(r"$\log\!\left(\frac{1-\delta}{\delta}\right)$")
    axA.set_ylabel("mean hops-to-identify")
    axA.set_title("E[$\\tau$] vs the evidence floor")
    axA.legend(fontsize=9)

    B = results["panelB_pd"]["rows"]
    xb = np.array([r["inv_p_d"] for r in B])
    yb = np.array([r["mean_tau"] for r in B])
    lbb = np.array([r["bound"] for r in B])
    order = np.argsort(xb)
    axB.plot(xb[order], yb[order], "o-", color=style.PALETTE["vermillion"], label="measured E[$\\tau$]")
    axB.plot(xb[order], lbb[order], "--", color=style.PALETTE["grey"],
             label="Prop. 4 bound (non-asymptotic)")
    laib = np.array([r["bound_lai"] for r in B])
    axB.plot(xb[order], laib[order], ":", color=style.PALETTE["black"],
             label="Lai asymptotic (KL rate)")
    orcb = np.array([r["oracle_tau"] for r in B])
    axB.plot(xb[order], orcb[order], "s-", ms=4, color=style.PALETTE["green"],
             label="oracle SPRT (knows T)")
    axB.fill_between(xb[order], lbb[order], yb[order], color=style.PALETTE["vermillion"], alpha=0.10)
    axB.set_xlabel(r"$1/P_d$")
    axB.set_ylabel("mean hops-to-identify")
    axB.set_title("Detection thinning vs the floor")
    axB.legend(fontsize=9)

    eff = results["efficiency"]
    lai = results.get("efficiency_lai", {})
    fig.suptitle(f"Hops-to-identify vs the converse (generator = {results['meta']['generator']}): "
                 f"E[$\\tau$] = {eff['min']:.1f}-{eff['max']:.1f}$\\times$ Prop. 4, "
                 f"{lai.get('min', float('nan')):.1f}-{lai.get('max', float('nan')):.1f}$\\times$ Lai",
                 y=1.03)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=40)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(n_seeds=args.n_seeds)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    eff = results["efficiency"]
    print(f"  E[tau]/Prop.4 bound: mean={eff['mean']:.2f} range={eff['min']:.2f}-{eff['max']:.2f} "
          f"(all >= 1: {eff['all_at_or_above_bound']});  E[tau]/Lai: "
          f"{results['efficiency_lai']['min']:.2f}-{results['efficiency_lai']['max']:.2f};  "
          f"oracle/Lai: {results['oracle_efficiency_lai']['min']:.2f}-"
          f"{results['oracle_efficiency_lai']['max']:.2f};  bank/oracle (price of learning T): "
          f"{results['price_of_learning']['min']:.1f}-{results['price_of_learning']['max']:.1f}")
    for r in results["panelA_delta"]["rows"] + results["panelB_pd"]["rows"]:
        print(f"  delta={r['delta']:<6g} P_d={r['p_d']:.2f}  E[tau]={r['mean_tau']:6.2f} "
              f"[{r['tau_ci'][0]:.1f},{r['tau_ci'][1]:.1f}]  Prop4={r['bound']:6.2f}  "
              f"Lai={r['bound_lai']:6.2f}  oracle={r['oracle_tau']:6.2f}  "
              f"errP={r['error_under_P']:.3f} "
              f"falseID_Q={r['false_id_under_Q']:.3f}")


if __name__ == "__main__":
    main()

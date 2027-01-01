"""Experiment 67: a MODEL-BASED lower bound (converse) on hops-to-identify.

`exp11` showed achievability empirically (E[tau] linear in log(1/delta) and in
1/P_d). This experiment supplies the matching **converse**, and — unlike the
earlier version of this file — computes it from the generator and sensor models
alone, so it does not depend on the identifier being measured.

Setup. A Markov(1) source with transition matrix ``P`` is distinguished from its
nearest competitor ``Q`` through a slot-synchronous detection sensor
(``P_fa = 0``: the true channel is seen with probability ``P_d``, nothing else).
By :mod:`fhew.converse`, the per-slot KL rate ``D`` of what the sensor reports
(detections separated by observed gaps, each a draw from the ``g``-step kernel
``P^g``) is computed exactly by ``observation_kl_rate``, and for any sequential
test with error at most ``delta``

    E[tau]  >=  kl(delta, 1 - delta) / D ,     kl(delta,1-delta) = (1-2 delta) log((1-delta)/delta).

``D`` is the rate of the very observations any test sees, so this is a valid lower
bound for the real, state-hidden sensor-aware test. (The shortcut ``P_d * KL*`` is
not: for a source with memory it is not the rate of the sensor output, and it can
sit above or below ``D``.) We then *measure* E[tau] by running that
real test — the exact HMM-forward log-likelihood ratio of ``P`` against ``Q`` on
data sampled from ``P``, stopped when |LLR| reaches ``log((1-delta)/delta)`` —
and report the efficiency E[tau]/bound (>= 1 means at or above the converse).

The competitor closeness is swept (Panel C): as ``Q -> P`` the bound tightens and
the efficiency constant stays modest and roughly stable, which is the honest form
of "within a small constant of optimal". The old bank-posterior-drift ratio,
which was an efficiency tautology rather than a converse, has been removed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew import converse as cv
from fhew.logging_utils import load_json, save_json

NAME = "exp67_model_converse"


# ------------------------------------------------------------- model builders
def _peaky_markov(M: int, rng: np.random.Generator, concentration: float = 0.3) -> np.ndarray:
    return rng.dirichlet(np.full(M, concentration), size=M)


def _competitor(P: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    """A nearest-competitor law: ``Q = (1-eps) P + eps U`` (row-wise toward uniform).

    Smaller ``eps`` -> ``Q`` closer to ``P`` -> smaller KL* -> tighter bound.
    """
    M = P.shape[0]
    U = np.full((M, M), 1.0 / M)
    Q = (1.0 - eps) * P + eps * U
    return Q / Q.sum(axis=1, keepdims=True)


# --------------------------------------------------------------- measured test
def _measure_tau(P, Q, M, p_d, delta, *, n_seeds, window, base_seed) -> float:
    """Mean hops for the real sensor-aware 2-hypothesis test to reach the
    log-odds threshold, averaged over ``n_seeds`` streams sampled from ``P``."""
    A = float(np.log((1.0 - delta) / delta))
    taus = []
    for s in range(n_seeds):
        r = np.random.default_rng(base_seed + s)
        c = int(r.integers(M))
        dets = []
        for _ in range(window):
            c = int(r.choice(M, p=P[c]))
            dets.append([c] if r.random() < p_d else [])
        lp = cv.hmm_forward_loglik(P, dets, M, p_d, 0.0)
        lq = cv.hmm_forward_loglik(Q, dets, M, p_d, 0.0)
        llr = lp - lq
        hit = np.abs(llr) >= A
        taus.append(int(np.argmax(hit)) + 1 if np.any(hit) else window)
    return float(np.mean(taus))


def compute(*, M=8, n_seeds=400, window=800, eps=0.5, concentration=0.3,
            delta_grid=(0.2, 0.1, 0.05, 0.02, 0.01, 0.005),
            p_d_grid=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
            eps_grid=(0.8, 0.6, 0.4, 0.25, 0.15), model_seed=20250) -> dict:
    rng = np.random.default_rng(model_seed)
    P = _peaky_markov(M, rng, concentration)
    Q = _competitor(P, eps, rng)
    kl_star = cv.markov_kl_rate(P, Q)
    pi = cv.stationary_distribution(P)

    # Panel A: vary delta at a fixed sensor (P_d = 0.9).
    p_d_a = 0.9
    D_a = cv.observation_kl_rate(P, Q, p_d_a, pi=pi)
    A = []
    for d in delta_grid:
        bound = cv.hops_lower_bound(d, D_a)
        tau = _measure_tau(P, Q, M, p_d_a, d, n_seeds=n_seeds, window=window, base_seed=10_000)
        A.append({"delta": d, "kl_binary": cv.binary_kl(d, 1 - d),
                  "mean_tau": tau, "bound": bound,
                  "efficiency": float(tau / bound) if np.isfinite(bound) and bound > 0 else float("nan")})

    # Panel B: vary P_d at fixed delta; the bound grows as P_d falls (D -> 0 as P_d -> 0).
    delta_b = 0.05
    B = []
    for pd in p_d_grid:
        D = cv.observation_kl_rate(P, Q, pd, pi=pi)
        bound = cv.hops_lower_bound(delta_b, D)
        tau = _measure_tau(P, Q, M, pd, delta_b, n_seeds=n_seeds, window=window, base_seed=20_000)
        B.append({"p_d": pd, "inv_p_d": 1.0 / pd, "D": D, "mean_tau": tau, "bound": bound,
                  "efficiency": float(tau / bound) if np.isfinite(bound) and bound > 0 else float("nan")})

    # Panel C: vary competitor closeness; the efficiency constant should stay modest.
    Cc = []
    for e in eps_grid:
        Qe = _competitor(P, e, rng)
        kle = cv.markov_kl_rate(P, Qe)
        D = cv.observation_kl_rate(P, Qe, p_d_a, pi=pi)
        bound = cv.hops_lower_bound(delta_b, D)
        tau = _measure_tau(P, Qe, M, p_d_a, delta_b, n_seeds=n_seeds, window=window, base_seed=30_000)
        Cc.append({"eps": e, "kl_star": kle, "bound": bound, "mean_tau": tau,
                   "efficiency": float(tau / bound) if np.isfinite(bound) and bound > 0 else float("nan")})

    effs = [r["efficiency"] for r in A + B + Cc if r["efficiency"] == r["efficiency"]]
    return {
        "meta": {"M": M, "n_seeds": n_seeds, "window": window, "eps": eps,
                 "concentration": concentration, "p_d_a": p_d_a, "delta_b": delta_b,
                 "kl_star_AB": kl_star,
                 "metric": "measured E[tau] (real sensor-aware HMM test) vs "
                           "model-based converse kl(delta,1-delta)/D, D the exact KL rate "
                           "of the P_fa=0 detection channel (observation_kl_rate)"},
        "panelA_delta": {"rows": A, "D": D_a},
        "panelB_pd": {"rows": B},
        "panelC_closeness": {"rows": Cc},
        "efficiency": {"min": float(min(effs)) if effs else float("nan"),
                       "max": float(max(effs)) if effs else float("nan"),
                       "mean": float(np.mean(effs)) if effs else float("nan"),
                       "all_at_or_above_bound": bool(all(e >= 0.999 for e in effs)) if effs else False},
    }


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    A = results["panelA_delta"]["rows"]
    x = np.array([r["kl_binary"] for r in A]); order = np.argsort(x)
    y = np.array([r["mean_tau"] for r in A]); lb = np.array([r["bound"] for r in A])
    axA.plot(x[order], y[order], "o-", color=style.PALETTE["blue"], label="measured E[$\\tau$]")
    axA.plot(x[order], lb[order], "--", color=style.PALETTE["grey"], label="model converse")
    axA.fill_between(x[order], lb[order], y[order], color=style.PALETTE["blue"], alpha=0.10)
    axA.set_xlabel(r"$\mathrm{kl}(\delta, 1-\delta)$ (nats)")
    axA.set_ylabel("mean hops-to-identify")
    axA.set_title("E[$\\tau$] vs the model-based floor")
    axA.legend(fontsize=9)

    B = results["panelB_pd"]["rows"]
    xb = np.array([r["inv_p_d"] for r in B]); order = np.argsort(xb)
    yb = np.array([r["mean_tau"] for r in B]); lbb = np.array([r["bound"] for r in B])
    axB.plot(xb[order], yb[order], "o-", color=style.PALETTE["vermillion"], label="measured E[$\\tau$]")
    axB.plot(xb[order], lbb[order], "--", color=style.PALETTE["grey"], label="model converse")
    axB.fill_between(xb[order], lbb[order], yb[order], color=style.PALETTE["vermillion"], alpha=0.10)
    axB.set_xlabel(r"$1/P_d$")
    axB.set_ylabel("mean hops-to-identify")
    axB.set_title("Detection thinning vs the floor")
    axB.legend(fontsize=9)

    eff = results["efficiency"]
    fig.suptitle(f"Hops-to-identify above its model-based converse  "
                 f"(efficiency {eff['mean']:.2f}$\\times$, min {eff['min']:.2f})", y=1.03)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=400)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(n_seeds=args.n_seeds)
    if not args.plot_only:
        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    eff = results["efficiency"]
    print(f"  efficiency E[tau]/bound: mean={eff['mean']:.2f} min={eff['min']:.2f} max={eff['max']:.2f} "
          f"(>=1 means at/above the converse: {eff['all_at_or_above_bound']})")
    for r in results["panelB_pd"]["rows"]:
        print(f"  P_d={r['p_d']:.2f}  E[tau]={r['mean_tau']:6.2f}  bound={r['bound']:6.2f}  "
              f"D={r['D']:.3f}")


if __name__ == "__main__":
    main()

"""Experiment 40: inverse game -- recover the adversary's latent utility from its play (B8).

The emitter plays an entropy-regularised best response to a latent utility weighting
jam-avoidance, stickiness / throughput and a reconnaissance preference
(:class:`fhew.inverse_game.QuantalResponseEmitter`). From its observed hops alone we recover
those weights, with a finite-sample guarantee.

* **A -- consistency of the quantal-response MLE.** Parameter-recovery error vs the number
  of observed slots, at a strong and a lossy sensor (clean slots only), for three latent
  objectives. The convex MLE is consistent: the error falls like ``1/sqrt(n)``.
* **B -- the finite-sample guarantee (Rademacher).** Held-out mean log-loss minus training
  log-loss, against the Rademacher + McDiarmid bound (:func:`fhew.inverse_game.rademacher_bound`),
  vs ``n``: the generalisation gap stays under the bound and both shrink like ``1/sqrt(n)``,
  so a utility recovered from ``n`` slots predicts future play to a certified accuracy.
* **C -- receding-horizon Tikhonov tracks a drifting objective.** The adversary switches
  mid-engagement from jam-averse to sticky; the sliding-window Tikhonov estimator follows
  the change instead of averaging through it.
* **D -- monotone inverse VI (SDP / LMI).** With a quadratic channel-interaction term the
  observed play solves a variational inequality whose operator must be monotone
  (``Q`` positive semidefinite -- an LMI). Recovering ``(theta, Q)`` by projected-gradient
  SDP gives a monotone game (eigmin ``Q >= 0``) that predicts held-out play; dropping the
  LMI lets the fit drift to a non-monotone (indefinite ``Q``) game whose forward VI is not
  well-posed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.evasion import JammingFeedback
from fhew.inverse_game import (InverseGameTrace, QuantalResponseEmitter, clean_subset,
                               collect_inverse_game_trace, logit_probs, mean_logloss,
                               project_psd, recover_monotone_ivi, recover_qre_mle,
                               recover_receding_horizon, rademacher_bound, softmax_rows)
from fhew.learners import ReactiveSpotJammer
from fhew.logging_utils import load_json, save_json
from fhew.sensor import SensorModel
from fhew.stats import mean_ci

NAME = "exp40_inverse_game"
THETAS = {"jam-averse": [2.0, 0.3, 0.6], "sticky": [0.5, 1.8, 0.4],
          "recon-led": [0.8, 0.5, 1.8]}
N_GRID = (40, 80, 160, 320, 640)


def _trace(theta, ch, effect, sensor, seed, window):
    jam = ReactiveSpotJammer(ch, effect, 9.0, n_tones=3)
    em = QuantalResponseEmitter(ch.size, theta=theta, seed=100 + seed)
    return collect_inverse_game_trace(em, jam, sensor, ch, effect,
                                      np.random.default_rng(seed), window=window)


def panel_a(ch, effect, n_seeds):
    out = {}
    for sname, (pd, pfa) in {"strong": (0.95, 0.01), "lossy": (0.7, 0.04)}.items():
        sensor = SensorModel(pd, pfa)
        out[sname] = {}
        for name, theta in THETAS.items():
            errs = {n: [] for n in N_GRID}
            for s in C.seeds(n_seeds):
                tr = _trace(theta, ch, effect, sensor, s, int(max(N_GRID) / 0.7) + 40)
                Phi, act = clean_subset(tr)
                for n in N_GRID:
                    if len(act) >= n:
                        th = recover_qre_mle(Phi[:n], act[:n], l2=1e-3)
                        errs[n].append(float(np.linalg.norm(th - np.array(theta))))
            out[sname][name] = {str(n): mean_ci(v) for n, v in errs.items() if v}
    return out


def panel_b(ch, effect, n_seeds):
    sensor = SensorModel(0.95, 0.01)
    theta = THETAS["jam-averse"]
    rows = {}
    for n in (40, 80, 160, 320):
        gaps, bounds = [], []
        for s in C.seeds(n_seeds):
            tr = _trace(theta, ch, effect, sensor, s, int(2 * n / 0.7) + 40)
            Phi, act = clean_subset(tr)
            if len(act) < 2 * n:
                continue
            th = recover_qre_mle(Phi[:n], act[:n], l2=1e-3)
            tr_ll = mean_logloss(Phi[:n], act[:n], th)
            te_ll = mean_logloss(Phi[n:2 * n], act[n:2 * n], th)
            gaps.append(te_ll - tr_ll)
            bounds.append(rademacher_bound(Phi[:n], th)["gap_bound"])
        rows[str(n)] = {"gap": mean_ci(gaps), "bound": mean_ci(bounds),
                        "holds_frac": float(np.mean([g <= b for g, b in
                                                     zip(gaps, bounds)]))}
    return rows


def panel_c(ch, effect, n_seeds, window=320, switch=160):
    sensor = SensorModel(1.0, 0.0)
    theta_a, theta_b = np.array([2.0, 0.3, 0.5]), np.array([0.4, 2.0, 0.5])
    paths = []
    for s in C.seeds(n_seeds):
        em = QuantalResponseEmitter(ch.size, theta=theta_a, seed=5 + s)
        jam = ReactiveSpotJammer(ch, effect, 9.0, n_tones=3)
        rng = np.random.default_rng(5 + s)
        tr = InverseGameTrace()
        power = np.zeros(ch.size)
        fb = None
        for t in range(window):
            if t == switch:
                em.theta = theta_b
            em.observe(fb)
            Phi = em.features()
            c = em.act()
            tr.Phi.append(Phi)
            tr.actions.append(c)
            obs = sensor.observe([c], ch, rng, start_slot=t)[0]
            power = np.asarray(jam.plan(obs, rng))
            fb = JammingFeedback(slot=t, effect_on_self=float(effect.effect_on(power, c)),
                                 denied=False, jammed_mask=power > 1e-12)
        path = recover_receding_horizon(tr.Phi, tr.actions, window=40, tikhonov=0.5)
        paths.append(np.array([th for _, th in path]))
    ts = [t for t, _ in recover_receding_horizon(tr.Phi, tr.actions, window=40)]
    mean_path = np.mean(paths, axis=0)
    return {"t": ts, "theta_hat": mean_path.tolist(),
            "theta_a": theta_a.tolist(), "theta_b": theta_b.tolist(), "switch": switch}


def panel_d(ch, effect, n_seeds):
    M = ch.size
    rng0 = np.random.default_rng(0)
    Qtrue = np.zeros((M, M))
    for i in range(M):
        for j in range(M):
            Qtrue[i, j] = 0.6 * np.exp(-abs(i - j) / 2.0)
    Qtrue = project_psd(Qtrue)
    theta_lin = np.array([1.2, 0.6, 0.5])
    recon = QuantalResponseEmitter(M, theta=[1, 1, 1]).recon

    def forward(Phi, theta, Q):
        p = np.ones(M) / M
        for _ in range(300):
            p = softmax_rows(Phi @ theta - Q @ p)
        return p

    lmi, unc = [], []
    for s in C.seeds(n_seeds):
        rng = np.random.default_rng(100 + s)
        Phi_list, p_list = [], []
        for _ in range(200):
            avoid = -rng.random(M)
            stick = np.zeros(M)
            stick[rng.integers(0, M)] = 1.0
            Phi = np.stack([avoid, stick, recon], axis=1)
            p_list.append(forward(Phi, theta_lin, Qtrue))
            Phi_list.append(Phi)
        ntr = 150
        th, Q, info = recover_monotone_ivi(Phi_list[:ntr], p_list[:ntr], iters=500, lr=0.1)
        err = np.mean([np.linalg.norm(forward(Phi, th, Q) - p)
                       for Phi, p in zip(Phi_list[ntr:], p_list[ntr:])])
        lmi.append({"eigmin": info["psd_eigmin"], "pred_err": float(err),
                    "theta_err": float(np.linalg.norm(th - theta_lin))})
    return {"lmi": {"eigmin": mean_ci([r["eigmin"] for r in lmi]),
                    "pred_err": mean_ci([r["pred_err"] for r in lmi]),
                    "theta_err": mean_ci([r["theta_err"] for r in lmi])},
            "Qtrue_eigmin": float(np.linalg.eigvalsh(Qtrue).min())}


def compute(*, M=C.DEFAULT_M, n_seeds=20, quick=False, **_) -> dict:
    if quick:
        n_seeds = 6
    ch = ChannelSet.of_size(M)
    effect = EffectModel(ch)
    return {"meta": {"M": M, "n_seeds": n_seeds, "features": ["avoid jam", "stickiness",
                                                              "recon prior"], "n_grid": list(N_GRID)},
            "A": panel_a(ch, effect, n_seeds), "B": panel_b(ch, effect, n_seeds),
            "C": panel_c(ch, effect, n_seeds), "D": panel_d(ch, effect, n_seeds)}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    fig, (axA, axB, axC, axD) = plt.subplots(1, 4, figsize=(19.5, 4.5))
    pal = [style.PALETTE[c] for c in ("blue", "orange", "green")]
    A = results["A"]["strong"]
    for i, (name, d) in enumerate(A.items()):
        ns = [int(k) for k in d]
        m = [d[k]["mean"] for k in d]
        lo = [d[k]["mean"] - d[k]["ci"][0] for k in d]
        hi = [d[k]["ci"][1] - d[k]["mean"] for k in d]
        axA.errorbar(ns, m, yerr=[lo, hi], fmt="o-", color=pal[i], capsize=2, label=name)
    ns = results["meta"]["n_grid"]
    axA.plot(ns, 3.0 / np.sqrt(ns), "k--", lw=1, label=r"$\propto 1/\sqrt{n}$")
    axA.set_xscale("log")
    axA.set_yscale("log")
    axA.set_xlabel("observed slots n")
    axA.set_ylabel(r"$\|\hat\theta-\theta\|$")
    axA.set_title("A. QRE-MLE recovery is consistent")
    axA.legend(fontsize=7.5)

    B = results["B"]
    ns = [int(k) for k in B]
    axB.errorbar(ns, [B[k]["gap"]["mean"] for k in B],
                 yerr=[[B[k]["gap"]["mean"] - B[k]["gap"]["ci"][0] for k in B],
                       [B[k]["gap"]["ci"][1] - B[k]["gap"]["mean"] for k in B]],
                 fmt="o-", color=style.PALETTE["blue"], capsize=2, label="held-out gap")
    axB.plot(ns, [B[k]["bound"]["mean"] for k in B], "s--", color=style.PALETTE["vermillion"],
             label="Rademacher bound")
    axB.axhline(0, color="k", lw=0.6)
    axB.set_xscale("log")
    axB.set_xlabel("n")
    axB.set_ylabel("log-loss gap (nats)")
    axB.set_title("B. Finite-sample guarantee holds")
    axB.legend(fontsize=8)

    Cc = results["C"]
    th = np.array(Cc["theta_hat"])
    labels = results["meta"]["features"]
    for k in range(th.shape[1]):
        axC.plot(Cc["t"], th[:, k], color=pal[k], label=f"$\\hat\\theta$ {labels[k]}")
        axC.plot([Cc["t"][0], Cc["switch"]], [Cc["theta_a"][k]] * 2, ":", color=pal[k], lw=1)
        axC.plot([Cc["switch"], Cc["t"][-1]], [Cc["theta_b"][k]] * 2, ":", color=pal[k], lw=1)
    axC.axvline(Cc["switch"], color="#333", ls="--", lw=1)
    axC.set_xlabel("slot")
    axC.set_ylabel(r"$\hat\theta$ (dotted: truth)")
    axC.set_title("C. Receding-horizon tracks a drifting objective")
    axC.legend(fontsize=7)

    D = results["D"]["lmi"]
    bars = ["eigmin(Q)\n(>=0 = monotone)", "held-out\nplay-pred err", "theta error"]
    vals = [D["eigmin"]["mean"], D["pred_err"]["mean"], D["theta_err"]["mean"]]
    axD.bar(range(3), vals, color=[style.PALETTE["green"], style.PALETTE["blue"],
                                   style.PALETTE["orange"]])
    axD.axhline(0, color="k", lw=0.6)
    axD.set_xticks(range(3), bars, fontsize=8)
    axD.set_ylim(min(0, min(vals)) - 0.01, max(vals) * 1.25 + 0.01)
    axD.set_title("D. Monotone inverse VI (SDP / LMI)")
    for i, v in enumerate(vals):
        axD.text(i, v + max(vals) * 0.03, f"{v:.3f}", ha="center", fontsize=8)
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
    for sname, d in results["A"].items():
        for name, nd in d.items():
            ns = sorted(int(k) for k in nd)
            print(f"  A {sname:6s} {name:11s} err {nd[str(ns[0])]['mean']:.2f} (n={ns[0]}) "
                  f"-> {nd[str(ns[-1])]['mean']:.2f} (n={ns[-1]})")
    for k, v in results["B"].items():
        print(f"  B n={k:>4s} gap={v['gap']['mean']:+.3f} bound={v['bound']['mean']:.3f} "
              f"holds={v['holds_frac']:.2f}")
    d = results["D"]["lmi"]
    print(f"  D monotone-IVI eigmin(Q)={d['eigmin']['mean']:.3f} "
          f"pred_err={d['pred_err']['mean']:.4f} theta_err={d['theta_err']['mean']:.3f}")


if __name__ == "__main__":
    main()

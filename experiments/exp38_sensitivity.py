"""Experiment 38: sensitivity to the three hand-set knobs -- alpha, gamma and the H_0 prior.

Headline results use alpha = 0.1, gamma = 0.03-0.05 (ACI), a Fixed-Share share of 0.02
and an H_0 prior floor of 0.15. This experiment sweeps each, 30 seeds per cell with 95%
CIs, to show which conclusions depend on them:

* **A -- ACI target and step (alpha x gamma).** Clean-sub-stream coverage (observed-label
  erasure feedback) and mean set size on an LFSR, a Markov hopper and the CSPRNG at the
  typical sensor; the fraction of episodes meeting Proposition 1's coverage bound.
* **B -- Fixed-Share share alpha_s.** Steady-state top-1 on stationary sources, and top-1
  over the 40 slots after a mid-engagement generator switch (LFSR -> quadratic-CG), for
  ``alpha_s`` from 0 (no share: no recovery) to 0.2.
* **C -- H_0 prior mass.** Identification accuracy and hops on in-bank emitters, and the
  hard false-ID and *unknown* rates on out-of-bank emitters, as the prior mass on H_0
  varies from 0.01 to 0.6 (the default 0.15 floor is inactive with five hypotheses,
  whose uniform prior already gives H_0 0.2 -- so we sweep the mass directly).
* **D -- label noise in the calibration label.** On a clean slot the single detection is
  a false alarm with probability epsilon (0.008 / 0.07 / 0.35 at the strong / typical /
  contested sensor). Plain observed-label ACI (the default) vs the sensor-aware debiased
  update (``label_noise="auto"``), both fed the same predictive: true-hop coverage and
  set size on the exp20 predictor and protocol.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew import theory as TH
from fhew.channels import ChannelSet
from fhew.conformal import ConformalChannelPredictor
from fhew.generators import make_generator
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.rl.psro import fast_ots_specs
from fhew.sensor import SensorModel
from fhew.sim import run_bank
from fhew.stats import mean_ci
from fhew.theory import clean_label_noise

NAME = "exp38_sensitivity"
ALPHAS = (0.05, 0.1, 0.2, 0.3)
GAMMAS = (0.005, 0.01, 0.03, 0.05, 0.1)
SHARES = (0.0, 0.005, 0.02, 0.05, 0.1, 0.2)
H0_MASS = (0.01, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6)


def _aci_episode(cp, gen, ch, sensor, window, seed):
    rng = np.random.default_rng(seed)
    true = make_generator(gen, ch.size, rng=rng, **({"length": 7} if gen == "lfsr" else {})
                          ).sequence(window)
    obs = sensor.observe(true, ch, rng)
    cp.reset()
    n = miss = 0
    sizes = []
    for t, o in enumerate(obs[:-1]):
        cp.observe(o)
        S = cp.prediction_set()
        sizes.append(len(S))
        nxt = obs[t + 1]
        if len(nxt.detections) == 1:
            n += 1
            miss += int(nxt.detections[0].channel not in S)
            cp.calibrate(nxt.detections[0].channel in S)
    return 1.0 - miss / max(n, 1), float(np.mean(sizes)), n, miss


def panel_a(ch, n_seeds, window):
    sensor = SensorModel(0.8, 0.02)
    out = {}
    for a in ALPHAS:
        for g_ in GAMMAS:
            cp = ConformalChannelPredictor(ChannelPredictor(ch, sensor, specs=fast_ots_specs()),
                                           alpha=a, gamma=g_)
            cell = {}
            for gen in ("lfsr", "markov", "csprng"):
                runs = [_aci_episode(cp, gen, ch, sensor, window, s) for s in C.seeds(n_seeds)]
                cov = [r[0] for r in runs]
                ok = [1.0 - r[3] / max(r[2], 1) >= 1.0 - TH.aci_miss_bound(a, g_, a, r[2])
                      for r in runs]
                cell[gen] = {"coverage": mean_ci(cov),
                             "set_size": mean_ci([r[1] for r in runs]),
                             "bound_holds": float(np.mean(ok))}
            out[f"{a:g}|{g_:g}"] = cell
    return out


def panel_b(ch, n_seeds, window=200, switch_at=100):
    sensor = SensorModel(0.95, 0.01)
    out = {}
    for share in SHARES:
        pred = ChannelPredictor(ch, sensor, specs=fast_ots_specs(), alpha=share)
        stat, post = [], []
        for s in C.seeds(n_seeds):
            rng = np.random.default_rng(s)
            a = make_generator("lfsr", ch.size, rng=rng, length=7).sequence(switch_at)
            b = make_generator("quadratic_cg", ch.size, rng=rng).sequence(window - switch_at)
            true = np.concatenate([a, b])
            obs = sensor.observe(true, ch, rng)
            pred.reset()
            hits = []
            for t, o in enumerate(obs[:-1]):
                pred.observe(o)
                hits.append(pred.predict_top1() == int(true[t + 1]))
            hits = np.asarray(hits, dtype=float)
            stat.append(float(hits[switch_at - 41:switch_at - 1].mean()))
            post.append(float(hits[switch_at:switch_at + 40].mean()))
        out[f"{share:g}"] = {"pre_switch_top1": mean_ci(stat), "post_switch_top1": mean_ci(post)}
    return out


def panel_c(ch, n_seeds, window):
    sensor = SensorModel(0.8, 0.02)
    specs = C.default_specs(ch.size)
    tgt = C.default_target_labels(specs)
    K = len(specs)
    out = {}
    for m0 in H0_MASS:
        prior = np.r_[m0, np.full(K, (1 - m0) / K)]
        bank = C.make_bank(ch, window, sensor, specs, h0_prior_floor=0.0)
        bank._log_prior0 = np.log(prior)
        acc, hops, hfid, unk = [], [], [], []
        for g in ("lfsr", "weak_seed", "lcg", "markov"):
            for s in C.seeds(n_seeds):
                r = run_bank(bank, C.episode_for(g, ch, sensor, window, s, target_labels=tgt),
                             eval_nexthop=False)
                acc.append(float(r.correct))
                hops.append(float(r.tau_stop))
        for g in ("csprng", "filtered_lfsr", "logistic"):
            for s in C.seeds(n_seeds):
                r = run_bank(bank, C.episode_for(g, ch, sensor, window, s, target_labels=tgt),
                             eval_nexthop=False)
                hfid.append(float(C.is_hard_false_id(r)))
                unk.append(float(r.decision_label == "unknown"))
        out[f"{m0:g}"] = {"in_bank_accuracy": mean_ci(acc), "in_bank_hops": mean_ci(hops),
                          "oob_hard_false_id": mean_ci(hfid), "oob_unknown": mean_ci(unk)}
    return out


D_SENSORS = {"strong": (0.95, 0.01), "typical": (0.8, 0.02), "contested": (0.6, 0.05)}
D_GENERATORS = ("lfsr", "lagged_fib", "markov", "csprng")


def panel_d(ch, n_seeds, window=140, alpha=0.1, gamma=0.03, warmup=5):
    """Plain vs label-noise-debiased ACI on one shared predictive (exp20 protocol)."""
    from experiments import exp20_conformal_sets as E20

    out = {}
    for name, (p_d, p_fa) in D_SENSORS.items():
        sensor = SensorModel(p_d, p_fa)
        pred = ChannelPredictor(ch, sensor, specs=E20._pred_specs(ch.size))
        cell = {"epsilon": clean_label_noise(p_d, p_fa, ch.size)}
        for gen in D_GENERATORS:
            per = {"plain": ([], []), "debiased": ([], [])}
            for s in C.seeds(n_seeds):
                ep = E20._episode(gen, ch, sensor, window, s)
                cals = {"plain": ConformalChannelPredictor(pred, alpha=alpha, gamma=gamma),
                        "debiased": ConformalChannelPredictor(pred, alpha=alpha, gamma=gamma,
                                                              label_noise="auto")}
                pred.reset()
                cov = {k: [] for k in cals}
                size = {k: [] for k in cals}
                obs, true = ep.observations, ep.true_channels
                for t, o in enumerate(obs[:-1]):
                    pred.observe(o)                       # one predictor pass, two calibrators
                    sets = {k: c.prediction_set() for k, c in cals.items()}
                    if t >= warmup:
                        for k, S in sets.items():
                            cov[k].append(int(true[t + 1]) in S)
                            size[k].append(len(S))
                    det = obs[t + 1].detections
                    if len(det) == 1:                     # erasure feedback, observed label
                        for k, c in cals.items():
                            c.calibrate(det[0].channel in sets[k], len(sets[k]))
                for k in cals:
                    per[k][0].append(float(np.mean(cov[k])))
                    per[k][1].append(float(np.mean(size[k])))
            cell[gen] = {k: {"coverage": mean_ci(v[0]), "set_size": mean_ci(v[1])}
                         for k, v in per.items()}
        out[name] = cell
    return out


def compute(*, M=C.DEFAULT_M, n_seeds=30, window=120, quick=False, **_) -> dict:
    if quick:
        n_seeds = 6
    ch = ChannelSet.of_size(M)
    return {"meta": {"M": M, "n_seeds": n_seeds, "window": window,
                     "defaults": {"aci_alpha": 0.1, "aci_gamma": "0.03-0.05",
                                  "fixed_share": 0.02, "h0_prior": 0.2}},
            "A": panel_a(ch, n_seeds, window), "B": panel_b(ch, n_seeds),
            "C": panel_c(ch, n_seeds, window), "D": panel_d(ch, min(n_seeds, 20))}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    fig, (axA, axA2, axB, axC, axD) = plt.subplots(1, 5, figsize=(25, 4.5))
    A = results["A"]
    pal = [style.PALETTE[c] for c in ("blue", "orange", "green", "vermillion", "purple")]
    for i, a in enumerate(ALPHAS):
        cov = [np.mean([A[f"{a:g}|{g:g}"][gen]["coverage"]["mean"] for gen in A[f"{a:g}|{g:g}"]])
               for g in GAMMAS]
        sz = [np.mean([A[f"{a:g}|{g:g}"][gen]["set_size"]["mean"] for gen in A[f"{a:g}|{g:g}"]])
              for g in GAMMAS]
        axA.plot(GAMMAS, cov, "o-", color=pal[i], label=f"alpha={a:g}")
        axA.axhline(1 - a, color=pal[i], ls=":", lw=0.8)
        axA2.plot(GAMMAS, sz, "o-", color=pal[i], label=f"alpha={a:g}")
    for ax in (axA, axA2):
        ax.set_xscale("log")
        ax.set_xlabel("ACI step gamma")
    axA.set_ylabel("clean-stream coverage (dotted: 1-alpha)")
    axA.set_title("A. ACI coverage vs (alpha, gamma)")
    axA.legend(fontsize=8)
    axA2.set_ylabel("mean set size (tones)")
    axA2.set_title("A'. Set size vs (alpha, gamma)")

    B = results["B"]
    xs = [float(k) for k in B]
    xpos = np.arange(len(xs))
    for key, lab, c in (("pre_switch_top1", "stationary (pre-switch)", pal[0]),
                        ("post_switch_top1", "40 slots after a switch", pal[3])):
        m = [B[k][key]["mean"] for k in B]
        lo = [B[k][key]["mean"] - B[k][key]["ci"][0] for k in B]
        hi = [B[k][key]["ci"][1] - B[k][key]["mean"] for k in B]
        axB.errorbar(xpos, m, yerr=[lo, hi], fmt="o-", color=c, capsize=3, label=lab)
    axB.set_xticks(xpos, [f"{x:g}" for x in xs])
    axB.set_xlabel("Fixed-Share share alpha_s")
    axB.set_ylabel("top-1")
    axB.set_ylim(0, 1.05)
    axB.set_title("B. Fixed-Share share")
    axB.legend(fontsize=8)

    Cc = results["C"]
    xs = [float(k) for k in Cc]
    for key, lab, c in (("in_bank_accuracy", "in-bank accuracy", pal[0]),
                        ("oob_hard_false_id", "out-of-bank hard false-ID", pal[3]),
                        ("oob_unknown", "out-of-bank -> unknown", pal[2])):
        m = [Cc[k][key]["mean"] for k in Cc]
        axC.plot(xs, m, "o-", color=c, label=lab)
    axC.axvline(0.2, color="#333", ls=":", lw=1)
    axC.set_xscale("log")
    axC.set_xlabel("prior mass on H_0 (dotted: default)")
    axC.set_ylim(-0.03, 1.05)
    axC.set_title("C. H_0 prior")
    axC.legend(fontsize=8)

    D = results.get("D")
    if D:
        labels, plain, deb, cov_p, cov_d = [], [], [], [], []
        for sname, cell in D.items():
            for gen in D_GENERATORS:
                if gen not in cell:
                    continue
                labels.append(f"{sname[:4]}\n{gen}")
                plain.append(cell[gen]["plain"]["set_size"]["mean"])
                deb.append(cell[gen]["debiased"]["set_size"]["mean"])
                cov_p.append(cell[gen]["plain"]["coverage"]["mean"])
                cov_d.append(cell[gen]["debiased"]["coverage"]["mean"])
        x = np.arange(len(labels))
        w = 0.38
        axD.bar(x - w / 2, plain, w, color=pal[1], label="plain (observed label)")
        axD.bar(x + w / 2, deb, w, color=pal[0], label="debiased (sensor-aware)")
        axD.set_xticks(x, labels, fontsize=7)
        axD.set_ylabel("mean set size (tones)")
        axD.set_title("D. Label noise: plain vs debiased ACI")
        axD2 = axD.twinx()
        axD2.plot(x - w / 2, cov_p, "v", color="#333", ms=5, label="true coverage (plain)")
        axD2.plot(x + w / 2, cov_d, "^", color="#333", ms=5, label="true coverage (debiased)")
        axD2.axhline(0.9, color="#333", ls=":", lw=0.8)
        axD2.set_ylim(0.5, 1.02)
        axD2.set_ylabel("true-hop coverage (dotted: target)")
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
    for k, cell in results["A"].items():
        print(f"  A alpha|gamma={k:9s} " + "  ".join(
            f"{g}:cov={v['coverage']['mean']:.3f} size={v['set_size']['mean']:.1f} "
            f"ok={v['bound_holds']:.2f}" for g, v in cell.items()))
    for k, v in results["B"].items():
        print(f"  B share={k:6s} pre={v['pre_switch_top1']['mean']:.3f} "
              f"post={v['post_switch_top1']['mean']:.3f}")
    for k, v in results["C"].items():
        print(f"  C h0={k:5s} acc={v['in_bank_accuracy']['mean']:.3f} "
              f"hops={v['in_bank_hops']['mean']:.1f} hfid={v['oob_hard_false_id']['mean']:.3f} "
              f"unknown={v['oob_unknown']['mean']:.3f}")
    for sname, cell in results.get("D", {}).items():
        print(f"  D {sname:9s} eps={cell['epsilon']:.3f} " + "  ".join(
            f"{g}:plain cov={cell[g]['plain']['coverage']['mean']:.3f} "
            f"size={cell[g]['plain']['set_size']['mean']:.2f} | debiased "
            f"cov={cell[g]['debiased']['coverage']['mean']:.3f} "
            f"size={cell[g]['debiased']['set_size']['mean']:.2f}"
            for g in D_GENERATORS if g in cell))


if __name__ == "__main__":
    main()

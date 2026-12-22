"""Experiment 31: robustness to a mis-specified and a bursty sensor.

Every guarantee in the system (the e-process false-ID bound, conformal coverage)
assumes the *assumed* sensor ``(P_d, P_fa)`` equals the *true* one. Real passive
nodes never know the true detection statistics, and real misses come in bursts
(fading, scan dwell), not i.i.d. This experiment stresses both assumptions with
the inference frozen at a fixed assumed sensor.

* Panel A — mis-specification. Observations are generated at a range of *true*
  ``P_d`` while the predictor and the conformal layer assume ``(0.8, 0.02)``.
  We report next-hop top-1, conformal coverage and mean set size vs the true
  ``P_d``: coverage should stay near target when the true sensor is no worse than
  assumed and degrade gracefully when it is worse (the honest failure mode).
* Panel B — bursty misses. A Gilbert-Elliott good/bad chain produces correlated
  misses at the *same average* ``P_d`` as an i.i.d. sensor; we compare top-1 and
  coverage between i.i.d. and bursty at matched mean detection. Quantifies the
  cost of the i.i.d. assumption.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.channels import ChannelSet
from fhew.conformal import ConformalChannelPredictor, conformal_over_episode
from fhew.config import prediction_expert_specs
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor, predict_over_episode
from fhew.sensor import Detection, Observation, SensorModel

NAME = "exp31_robustness"

POOL = ("lfsr", "markov", "lagged_fib", "csprng")
ASSUMED = (0.8, 0.02)           # what the inference believes the sensor is


def _bursty_observe(true_channels, M, rng, *, p_d_good, p_d_bad, p_fa,
                    p_g2b=0.15, p_b2g=0.4):
    """Gilbert-Elliott correlated-miss sensor. Good state detects at p_d_good,
    bad state at p_d_bad; false alarms stay i.i.d. at p_fa. Returns schema-v1
    Observations. Stationary good fraction = p_b2g / (p_g2b + p_b2g)."""
    obs = []
    bad = False
    for i, c in enumerate(true_channels):
        bad = (rng.random() < p_g2b) if not bad else (rng.random() >= p_b2g)
        p_d = p_d_bad if bad else p_d_good
        dets = []
        if rng.random() < p_d:
            dets.append(Detection(slot=i, channel=int(c), emitter_id=0))
        if p_fa > 0:
            fa = rng.random(M) < p_fa
            fa[int(c)] = False
            dets += [Detection(slot=i, channel=int(ch), emitter_id=0) for ch in np.nonzero(fa)[0]]
        obs.append(Observation(slot=i, detections=tuple(dets), n_channels=M))
    return obs


def _ge_mean_pd(p_d_good, p_d_bad, p_g2b=0.15, p_b2g=0.4):
    pg = p_b2g / (p_g2b + p_b2g)
    return pg * p_d_good + (1 - pg) * p_d_bad


def compute(*, M=C.DEFAULT_M, window=140, n_seeds=20, alpha=0.1, gamma=0.03,
            true_pd_grid=(0.95, 0.9, 0.8, 0.7, 0.6, 0.5)) -> dict:
    ch = ChannelSet.of_size(M)
    specs = prediction_expert_specs(M, lcg_seed_max=256, weak_keyspace=256)
    assumed_sensor = SensorModel(p_d=ASSUMED[0], p_fa=ASSUMED[1])
    # inference is ALWAYS built on the assumed sensor
    pred = ChannelPredictor(ch, assumed_sensor, specs=specs)

    from fhew.generators import make_generator

    # ---- Panel A: mis-specified true P_d, assumed sensor fixed ----
    A = []
    for true_pd in true_pd_grid:
        true_sensor = SensorModel(p_d=true_pd, p_fa=ASSUMED[1])
        top1, cov, size = [], [], []
        for gen in POOL:
            for s in C.seeds(n_seeds):
                rng = np.random.default_rng(3100 + s)
                true = list(make_generator(gen, M, rng).sequence(window))
                o = true_sensor.observe(true, ch, rng)
                sc = predict_over_episode(pred, true, o, warmup=10)
                top1.append(sc.top1_steady)
                cp = ConformalChannelPredictor(pred, alpha=alpha, gamma=gamma)
                csc = conformal_over_episode(cp, true, o)
                cov.append(csc.coverage); size.append(csc.mean_set_size)
        A.append({"true_p_d": true_pd, "assumed_p_d": ASSUMED[0],
                  "top1": float(np.nanmean(top1)),
                  "coverage": float(np.nanmean(cov)),
                  "mean_set_size": float(np.nanmean(size)),
                  "target_coverage": 1.0 - alpha})

    # ---- Panel B: bursty vs i.i.d. at matched mean P_d ----
    p_d_good, p_d_bad = 0.95, 0.3
    mean_pd = _ge_mean_pd(p_d_good, p_d_bad)
    iid_sensor = SensorModel(p_d=mean_pd, p_fa=ASSUMED[1])
    B = {"mean_p_d": mean_pd, "p_d_good": p_d_good, "p_d_bad": p_d_bad, "iid": {}, "bursty": {}}
    for mode in ("iid", "bursty"):
        top1, cov = [], []
        for gen in POOL:
            for s in C.seeds(n_seeds):
                rng = np.random.default_rng(3200 + s)
                true = list(make_generator(gen, M, rng).sequence(window))
                if mode == "iid":
                    o = iid_sensor.observe(true, ch, rng)
                else:
                    o = _bursty_observe(true, M, rng, p_d_good=p_d_good,
                                        p_d_bad=p_d_bad, p_fa=ASSUMED[1])
                top1.append(predict_over_episode(pred, true, o, warmup=10).top1_steady)
                cp = ConformalChannelPredictor(pred, alpha=alpha, gamma=gamma)
                cov.append(conformal_over_episode(cp, true, o).coverage)
        B[mode] = {"top1": float(np.nanmean(top1)), "coverage": float(np.nanmean(cov))}

    return {
        "meta": {"M": M, "window": window, "n_seeds": n_seeds, "alpha": alpha,
                 "gamma": gamma, "assumed_sensor": {"p_d": ASSUMED[0], "p_fa": ASSUMED[1]},
                 "pool": list(POOL), "target_coverage": 1.0 - alpha,
                 "metric": "robustness to mis-specified and bursty sensors"},
        "panelA_mismatch": A,
        "panelB_bursty": B,
    }


def plot(results, path: str | Path) -> Path:
    import matplotlib.pyplot as plt
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    A = results["panelA_mismatch"]
    x = [r["true_p_d"] for r in A]
    axA.plot(x, [r["coverage"] for r in A], "-o", color=style.PALETTE["blue"], label="conformal coverage")
    axA.plot(x, [r["top1"] for r in A], "-s", color=style.PALETTE["green"], label="next-hop top-1")
    axA.axhline(results["meta"]["target_coverage"], color=style.PALETTE["black"], ls="--", lw=1,
                label=f"target {results['meta']['target_coverage']:.2f}")
    axA.axvline(results["meta"]["assumed_sensor"]["p_d"], color=style.PALETTE["vermillion"], ls=":",
                label=f"assumed $P_d$={results['meta']['assumed_sensor']['p_d']}")
    axA.set_xlabel("true $P_d$ (inference assumes 0.8)")
    axA.set_ylabel("rate")
    axA.set_title("Mis-specified sensor")
    axA.set_ylim(0, 1.03); axA.legend(fontsize=8)

    B = results["panelB_bursty"]
    labels = ["i.i.d.", "bursty (GE)"]
    cov = [B["iid"]["coverage"], B["bursty"]["coverage"]]
    t1 = [B["iid"]["top1"], B["bursty"]["top1"]]
    xx = np.arange(2); w = 0.35
    axB.bar(xx - w / 2, cov, w, color=style.PALETTE["blue"], label="coverage")
    axB.bar(xx + w / 2, t1, w, color=style.PALETTE["green"], label="top-1")
    axB.axhline(results["meta"]["target_coverage"], color=style.PALETTE["black"], ls="--", lw=1)
    axB.set_xticks(xx); axB.set_xticklabels(labels)
    axB.set_title(f"Bursty vs i.i.d. at mean $P_d$={B['mean_p_d']:.2f}")
    axB.set_ylim(0, 1.03); axB.legend(fontsize=8)
    fig.suptitle("Robustness to sensor model error", y=1.03)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=20)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        results = compute(n_seeds=args.n_seeds)
        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    print("  mis-specification (assumed P_d=0.8):")
    for r in results["panelA_mismatch"]:
        print(f"    true P_d={r['true_p_d']:.2f}  top1={r['top1']:.2f}  "
              f"coverage={r['coverage']:.2f}  tones={r['mean_set_size']:.2f}")
    B = results["panelB_bursty"]
    print(f"  bursty vs iid (mean P_d={B['mean_p_d']:.2f}): "
          f"iid cov={B['iid']['coverage']:.2f} top1={B['iid']['top1']:.2f} | "
          f"bursty cov={B['bursty']['coverage']:.2f} top1={B['bursty']['top1']:.2f}")


if __name__ == "__main__":
    main()

"""Experiment 30: calibration of the predicted next-hop distribution.

exp10 calibrates the *identification* posterior (is the declared family right?).
This experiment calibrates the *prediction* head: when the next-channel predictor
puts probability ``p`` on the channel it names, is that channel the true next hop
about a fraction ``p`` of the time? We collect ``(top-1 predicted probability,
was-the-top-1-channel-correct)`` pairs over a mixed pool and sensors, then report
the reliability curve and the expected calibration error (ECE). A reviewer asks
for this whenever a predictive distribution drives a downstream decision (here the
conformal set and the tone budget), because an over-confident predictor yields
sets that under-cover.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.channels import ChannelSet
from fhew.config import prediction_expert_specs
from fhew.logging_utils import load_json, save_json
from fhew.metrics import ece, reliability_curve
from fhew.predict import ChannelPredictor
from fhew.sensor import SensorModel

NAME = "exp30_prediction_calibration"

POOL = ("lfsr", "weak_seed", "lcg", "markov", "lagged_fib", "quadratic_cg",
        "sine_map", "csprng", "pcg")
SENSORS = {"strong": (0.95, 0.01), "typical": (0.8, 0.02), "contested": (0.6, 0.05)}


def compute(*, M=C.DEFAULT_M, window=140, n_seeds=20, warmup=10, n_bins=10,
            sensors=SENSORS) -> dict:
    ch = ChannelSet.of_size(M)
    out = {"meta": {"M": M, "window": window, "n_seeds": n_seeds, "warmup": warmup,
                    "n_bins": n_bins, "pool": list(POOL), "sensors": sensors,
                    "metric": "reliability of the top-1 next-hop probability"},
           "sensors": {}}
    for sname, (p_d, p_fa) in sensors.items():
        sensor = SensorModel(p_d=p_d, p_fa=p_fa)
        pred = ChannelPredictor(ch, sensor, specs=prediction_expert_specs(
            M, lcg_seed_max=256, weak_keyspace=256))
        conf, correct = [], []
        for gen in POOL:
            for s in C.seeds(n_seeds):
                ep = C.episode_for(gen, ch, sensor, window, s)
                pred.reset()
                true = np.asarray(ep.true_channels, dtype=np.int64)
                obs = ep.observations
                for t, o in enumerate(obs):
                    pred.observe(o)
                    if t >= len(obs) - 1 or t < warmup:
                        continue
                    p = pred.predict_next()
                    top = int(np.argmax(p))
                    conf.append(float(p[top]))
                    correct.append(int(top == int(true[t + 1])))
        centers, acc, avg_conf, count = reliability_curve(conf, correct, n_bins=n_bins)
        out["sensors"][sname] = {
            "p_d": p_d, "p_fa": p_fa,
            "ece": float(ece(conf, correct, n_bins=n_bins)),
            "overall_confidence": float(np.mean(conf)),
            "overall_accuracy": float(np.mean(correct)),
            "bin_centers": centers.tolist(),
            "bin_accuracy": [None if a != a else float(a) for a in acc],
            "bin_confidence": [None if c != c else float(c) for c in avg_conf],
            "bin_count": count.tolist(),
        }
    return out


def plot(results, path: str | Path) -> Path:
    import matplotlib.pyplot as plt
    sensors = list(results["sensors"])
    fig, axes = plt.subplots(1, len(sensors), figsize=(4.6 * len(sensors), 4.3), squeeze=False)
    for ax, sname in zip(axes[0], sensors):
        blk = results["sensors"][sname]
        conf = np.array([c if c is not None else np.nan for c in blk["bin_confidence"]])
        acc = np.array([a if a is not None else np.nan for a in blk["bin_accuracy"]])
        ax.plot([0, 1], [0, 1], ls=":", color=style.PALETTE["grey"], label="ideal")
        ax.plot(conf, acc, "-o", color=style.PALETTE["blue"], label="predictor")
        ax.set_xlabel("predicted top-1 probability")
        ax.set_ylabel("empirical hit rate")
        ax.set_title(f"{sname}  (ECE={blk['ece']:.3f})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Next-hop prediction reliability (mixed pool)", y=1.03)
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
    for sname, blk in results["sensors"].items():
        print(f"  {sname}: ECE={blk['ece']:.3f}  mean-conf={blk['overall_confidence']:.3f}  "
              f"mean-acc={blk['overall_accuracy']:.3f}")


if __name__ == "__main__":
    main()

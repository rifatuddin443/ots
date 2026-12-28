"""Experiment 45: does coverage of the *true* hop survive noisy feedback?

On a clean slot the one detection is a false alarm with probability ``epsilon``, so the
calibrator is told "covered" or "missed" about the wrong channel. ``docs/theory.md``,
Remark 1, bounds the true miss rate of sensor-aware debiased ACI
(``ConformalChannelPredictor(label_noise="auto")``) with probability ``1 - delta``. This
experiment is the empirical check of that statement, on the true hops the system never
sees. No result here is a proof, and the write-up quotes the measurements.

A. **Nominal sensor.** Four emitters and a worst-case hopper that reads the current set
   and hops outside it whenever it can. Reported per sensor: true miss rate of plain and
   debiased ACI, set size, and the share of episodes above the bound.
B. **Wrong sensor.** The data come from the typical sensor but ``epsilon`` is computed
   from mis-stated ``P_d`` / ``P_fa``. This is where the statement's assumption fails.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import common as C
from experiments import style
from fhew.channels import ChannelSet
from fhew.conformal import ConformalChannelPredictor
from fhew.generators import make_generator
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.rl.psro import fast_ots_specs
from fhew.sensor import SensorModel
from fhew.stats import mean_ci
from fhew.theory import aci_debiased_miss_bound, clean_label_noise

NAME = "exp45_noisy_feedback"
SENSORS = {"strong": (0.95, 0.01), "typical": (0.8, 0.02), "contested": (0.6, 0.05)}
EMITTERS = ("lfsr", "markov", "lagged_fib", "csprng", "adversary")
ALPHA, GAMMA, DELTA = 0.1, 0.03, 0.05
#: sensor the calibrator is told, for a true sensor of (0.8, 0.02)
WRONG = {"exact": (0.8, 0.02), "P_fa / 2": (0.8, 0.01), "P_fa x 2": (0.8, 0.04),
         "P_fa x 4": (0.8, 0.08), "P_d - 0.2": (0.6, 0.02), "P_d + 0.15": (0.95, 0.02)}


class _Fixed:
    """A static forecast for the adversary runs: sharp on a few channels, never adapting."""

    def __init__(self, ch, sensor):
        self.channels, self.M, self.sensor = ch, ch.size, sensor
        self._p = 0.6 ** np.arange(ch.size)
        self._p /= self._p.sum()

    def predict_next(self):
        return self._p


def _episode(emitter, ch, sensor, eps, T, seed, pred):
    """Run plain and debiased ACI side by side; score the clean slots on the true hop."""
    out = {}
    if emitter != "adversary":
        rng = np.random.default_rng(seed)
        seq = make_generator(emitter, ch.size, rng=rng, **C.draw_episode_params(emitter, rng)).sequence(T)
        obs = sensor.observe(seq, ch, rng)
        pred.reset()
        ps = []
        for o in obs[:-1]:
            pred.observe(o)
            ps.append(pred.predict_next())
    for name, noise in (("plain", None), ("debiased", eps)):
        trace = SimpleNamespace(channels=ch, M=ch.size, sensor=sensor, predict_next=None)
        fixed = _Fixed(ch, sensor)
        cp = ConformalChannelPredictor(trace, alpha=ALPHA, gamma=GAMMA, label_noise=noise)
        rng = np.random.default_rng(seed + 1)
        miss, sizes = [], []
        for t in range(T - 1):
            p = fixed.predict_next() if emitter == "adversary" else ps[t]
            trace.predict_next = lambda p=p: p
            S = cp.prediction_set()
            if emitter == "adversary":               # hop outside the set when possible
                out_of = np.setdiff1d(np.arange(ch.size), S)
                hop = int(rng.choice(out_of)) if out_of.size else int(rng.integers(ch.size))
                det = sensor.observe([hop], ch, rng, start_slot=t)[0].detections
            else:
                hop, det = int(seq[t + 1]), obs[t + 1].detections
            sizes.append(len(S))
            if len(det) == 1:
                miss.append(hop not in S)
                cp.calibrate(det[0].channel in S, len(S))
        out[name] = (float(np.mean(miss)), len(miss), float(np.mean(sizes)))
    return out


def _cell(emitter, ch, sensor, eps, T, n_seeds, pred):
    runs = [_episode(emitter, ch, sensor, eps, T, s, pred) for s in C.seeds(n_seeds, base=4500)]
    cell = {k: {"true_miss": mean_ci([r[k][0] for r in runs]),
                "set_size": mean_ci([r[k][2] for r in runs])} for k in ("plain", "debiased")}
    bounds = [aci_debiased_miss_bound(ALPHA, GAMMA, ALPHA, r["debiased"][1], eps, ch.size, delta=DELTA)
              for r in runs]
    above = [r["debiased"][0] > b for r, b in zip(runs, bounds)]
    cell["debiased"] |= {"bound": float(np.mean(bounds)), "above_bound": float(np.mean(above))}
    return cell


def compute(*, M=C.DEFAULT_M, n_seeds=30, window=400, quick=False, **_) -> dict:
    if quick:
        n_seeds = 5
    ch = ChannelSet.of_size(M)
    A = {}
    for name, sen in SENSORS.items():
        sensor = SensorModel(*sen)
        pred = ChannelPredictor(ch, sensor, specs=fast_ots_specs(), horizon=window + 2)
        eps = clean_label_noise(*sen, M)
        A[name] = {"epsilon": eps, "emitters": {e: _cell(e, ch, sensor, eps, window, n_seeds, pred)
                                                for e in EMITTERS}}
    sensor = SensorModel(*SENSORS["typical"])
    pred = ChannelPredictor(ch, sensor, specs=fast_ots_specs(), horizon=window + 2)
    B = {}
    for name, told in WRONG.items():
        eps = clean_label_noise(*told, M)
        B[name] = {"told": told, "epsilon": eps,
                   "emitters": {e: _cell(e, ch, sensor, eps, window, n_seeds, pred) for e in EMITTERS}}
    return {"meta": {"M": M, "n_seeds": n_seeds, "window": window, "alpha": ALPHA, "gamma": GAMMA,
                     "delta": DELTA, "true_epsilon_B": clean_label_noise(*SENSORS["typical"], M)},
            "A": A, "B": B}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    A, B, m = results["A"], results["B"], results["meta"]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4), gridspec_kw={"wspace": 0.3})
    x = np.arange(len(EMITTERS))
    for ax, (name, s) in zip(axes, A.items()):
        for off, k, col in ((-0.2, "plain", "orange"), (0.2, "debiased", "blue")):
            cells = [s["emitters"][e][k] for e in EMITTERS]
            ax.bar(x + off, [c["true_miss"]["mean"] for c in cells], 0.38, color=style.PALETTE[col], label=k)
            for xi, c in zip(x, cells):
                ax.text(xi + off, c["true_miss"]["mean"] + 0.005, f"{c['set_size']['mean']:.1f}",
                        ha="center", fontsize=7.5)
        ax.plot(x, [s["emitters"][e]["debiased"]["bound"] for e in EMITTERS], "k_", ms=22, label="bound (95 %)")
        ax.axhline(m["alpha"], color=style.PALETTE["grey"], ls="--", lw=1)
        ax.set_xticks(x, EMITTERS, fontsize=8)
        ax.set_title(f"{name}: $\\epsilon$ = {s['epsilon']:.3f}", loc="left", fontsize=10)
        ax.set_ylabel("true miss rate, clean slots (label: tones)")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax = axes[-1]
    for e, col in zip(EMITTERS, ("blue", "green", "orange", "grey", "vermillion")):
        ax.plot(range(len(B)), [b["emitters"][e]["debiased"]["true_miss"]["mean"] for b in B.values()],
                "o-", color=style.PALETTE[col], label=e)
    ax.axhline(m["alpha"], color=style.PALETTE["grey"], ls="--", lw=1)
    ax.set_xticks(range(len(B)), list(B), fontsize=7.5)
    ax.set_title("typical sensor, mis-stated to the calibrator", loc="left", fontsize=10)
    ax.set_ylabel("true miss rate, debiased")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=5)
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--n-seeds", type=int, default=30)
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(n_seeds=args.n_seeds)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for panel in ("A", "B"):
        for name, s in results[panel].items():
            print(f" {panel} {name} (epsilon {s['epsilon']:.3f})")
            for e, c in s["emitters"].items():
                print(f"   {e:11s} plain miss {c['plain']['true_miss']['mean']:.3f} tones {c['plain']['set_size']['mean']:.1f}"
                      f" | debiased miss {c['debiased']['true_miss']['mean']:.3f} tones {c['debiased']['set_size']['mean']:.1f}"
                      f" bound {c['debiased']['bound']:.3f} above {c['debiased']['above_bound']:.2f}")


if __name__ == "__main__":
    main()

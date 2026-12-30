"""Experiment 46: what if the channel count is wrong, and does searching for it help?

OTS works modulo the channel count it is given. In Experiment 45 that count (37) was read off
a recording by eye. Here the default predictor is told other counts, with and without
``any_modulus``, the rule-search option that also looks for constant steps of unknown modulus.

* **Phantom 3.** Three DroneRFa recordings that were downloaded only after the option had been
  built and tried on the setup recording. 36 channels are in use and the modulus is 37; about
  40 raster channels fit the band. ``cold`` and ``carry`` as in Experiment 45.
* **Simulation.** Random hoppers of the same kind (step, modulus, offset and skipped value
  drawn at random inside 40 channels) through a perfect and the "typical" sensor.

The bar set beforehand was: told 40 channels, the search must match the hand-set 37 on these
recordings. It does on the next 25 ms and misses it by about 0.03 on the next hop, so the
option is off by default.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from experiments.exp45_real_phantom3 import OTS, _ratio_ci, hits, run, window_iou
from fhew.channels import ChannelSet
from fhew.config import prediction_expert_specs
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.realdata import PHANTOM3_HOLDOUT, load_stretches
from fhew.sensor import SensorModel

NAME = "exp46_channel_count"
COUNTS = (36, 37, 38, 40, 41, 44, 48)
ARMS = {"default": False, "search": True}
SIM_M, SIM_HOPS = 40, 60
SENSORS = {"perfect": (1.0, 0.0), "typical": (0.8, 0.02)}


def phantom_run(count: int, search: bool, carry: bool) -> dict:
    # told 36 channels, a receiver would number the 36 it sees from 0
    model = OTS(count, first=1 if count == 36 else 0, any_modulus=search)
    top, iou = [], []
    for stretches in load_stretches(PHANTOM3_HOLDOUT).values():
        probs, multi = run(model, stretches, carry=carry, ahead=True)
        top += hits(stretches, probs)
        iou += [np.array([window_iou(s, t, c) for t, c in m.items()], float)
                for s, m in zip(stretches, multi)]
    out = {}
    for key, per in (("top1", top), ("iou", iou)):
        out[key], out[f"{key}_ci"], _ = _ratio_ci(per)
    out["by_hops_seen"] = [float(np.nanmean([h[t] for h in top if len(h) > t]))
                           for t in range(1, 13)]
    return out


def random_stepper(rng, M: int = SIM_M, n: int = SIM_HOPS) -> np.ndarray:
    skip = int(rng.integers(2))
    m = int(rng.integers(M // 2, M + 1 + skip))
    o = int(rng.integers(-skip, M - m + 1))
    s, x = int(rng.integers(1, m)), int(rng.integers(skip, m))
    out = []
    for _ in range(n):
        out.append(o + x)
        x = (x + s) % m
        if skip and x == 0:
            x = s
    return np.array(out)


def sim_run(sensor: str, search: bool, seed: int) -> tuple[float, float]:
    """Next-hop accuracy over the first ten hops and over the rest."""
    seq = random_stepper(np.random.default_rng([46, seed]))
    ch, sm = ChannelSet.of_size(SIM_M), SensorModel(*SENSORS[sensor])
    obs = sm.observe(seq, ch, np.random.default_rng(seed))
    pred = ChannelPredictor(ch, sm, specs=prediction_expert_specs(SIM_M, any_modulus=search))
    h = []
    for t in range(len(seq) - 1):
        pred.observe(obs[t])
        h.append(pred.predict_top1() == seq[t + 1])
    return float(np.mean(h[:10])), float(np.mean(h[10:]))


def _job(j):
    return j, (phantom_run if j[0] == "phantom" else sim_run)(*j[1:])


def compute(*, n_seeds: int = 24, workers: int = 4, **_) -> dict:
    jobs = [("phantom", c, a, k) for k in (False, True) for c in COUNTS for a in ARMS.values()]
    jobs += [("sim", s, a, k) for s in SENSORS for a in ARMS.values() for k in range(n_seeds)]
    with ProcessPoolExecutor(workers) as pool:
        res = dict(pool.map(_job, jobs))
    phantom = {arm: {str(c): {"cold": res["phantom", c, a, False],
                              "carry": res["phantom", c, a, True]} for c in COUNTS}
               for arm, a in ARMS.items()}
    sim = {s: {arm: dict(zip(("first10", "later"),
                             np.mean([res["sim", s, a, k] for k in range(n_seeds)], 0).tolist()))
               for arm, a in ARMS.items()} for s in SENSORS}
    return {"meta": {"counts": list(COUNTS), "sim_channels": SIM_M, "n_seeds": n_seeds},
            "phantom": phantom, "sim": sim}


def plot(r: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    counts = r["meta"]["counts"]
    x = np.arange(len(counts))
    looks = {"search": (style.PALETTE["blue"], "o", "with the search"),
             "default": (style.PALETTE["grey"], "s", "default")}
    panels = (("cold", "top1", "Next hop, restarted every 0.1 s"),
              ("carry", "top1", "Next hop, state carried"),
              ("cold", "iou", "Next 25 ms (IoU), restarted every 0.1 s"))
    for ax, (mode, key, title) in zip(axes, panels):
        for arm, (c, mk, lab) in looks.items():
            d = [r["phantom"][arm][str(k)][mode] for k in counts]
            v = np.array([q[key] for q in d])
            e = np.array([[a - q[f"{key}_ci"][0], q[f"{key}_ci"][1] - a] for a, q in zip(v, d)]).T
            ax.errorbar(x, v, yerr=np.maximum(e, 0), color=c, marker=mk, ms=5, capsize=2, label=lab)
        ax.set_xticks(x, counts)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("channel count OTS is told (true modulus 37)")
        ax.set_title(title)
    axes[0].set_ylabel("score")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=24)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        r = load_json(jpath)
    else:
        r = compute(n_seeds=args.n_seeds, workers=args.workers)
        save_json(r, jpath)
    fig = plot(r, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    print("  told   " + "".join(f"{f'{m} {k} {a}':>22s}" for m in ("cold", "carry")
                                 for k in ("top1", "iou") for a in ARMS))
    for c in COUNTS:
        print(f"  {c:4d}   " + "".join(f"{r['phantom'][a][str(c)][m][k]:22.3f}"
                                        for m in ("cold", "carry") for k in ("top1", "iou")
                                        for a in ARMS))
    for s, d in r["sim"].items():
        print(f"  simulated, {s} sensor: " + "; ".join(
            f"{a} first ten {v['first10']:.2f}, later {v['later']:.2f}" for a, v in d.items()))


if __name__ == "__main__":
    main()

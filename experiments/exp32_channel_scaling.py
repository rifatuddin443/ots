"""Experiment 32: scaling beyond M = 16 channels.

The whole study runs at M = 16. A reviewer asks whether the identification and
prediction behaviour survives at the channel counts of real hoppers (Bluetooth's
79, and 64/128/256 for wideband sets). This experiment sweeps M over powers of
two and reports, on a few representative generators:

* identification — mean hops-to-identify and accuracy for a deterministic family
  (``lfsr``), an algebraic family (``lcg_full``) and a stochastic one (``markov``);
* prediction — next-hop top-1 for ``lfsr`` (should stay high; the rule is
  M-independent once locked), ``markov`` (falls toward chance as the table grows)
  and ``csprng`` (pinned at the 1/M floor, which itself shrinks with M).

Powers of two are used because the bit-reading experts (Berlekamp-Massey) need
them; everything is kept at modest seed counts because the enumeration experts
grow with M.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.channels import ChannelSet
from fhew.config import identification_bank_specs, prediction_expert_specs
from fhew.generators import make_generator
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor, predict_over_episode
from fhew.sensor import SensorModel
from fhew.sim import make_episode, run_bank

NAME = "exp32_channel_scaling"

M_GRID = (16, 32, 64, 128)
ID_GENERATORS = ("lfsr", "lcg_full", "markov")
PRED_GENERATORS = ("lfsr", "markov", "csprng")
SENSOR = (0.9, 0.01)


def compute(*, window=160, n_seeds=12, m_grid=M_GRID, delta=0.05) -> dict:
    p_d, p_fa = SENSOR
    sensor = SensorModel(p_d=p_d, p_fa=p_fa)
    out = {"meta": {"m_grid": list(m_grid), "window": window, "n_seeds": n_seeds,
                    "p_d": p_d, "p_fa": p_fa, "delta": delta,
                    "id_generators": list(ID_GENERATORS),
                    "pred_generators": list(PRED_GENERATORS),
                    "metric": "identification + prediction vs channel count M"},
           "by_M": {}}
    for M in m_grid:
        ch = ChannelSet.of_size(M)
        id_specs = identification_bank_specs(M, lcg_seed_max=min(1024, M * 8),
                                             weak_keyspace=min(256, M * 8))
        bank = C.make_bank(ch, window, sensor, id_specs,
                           stopping={"kind": "msprt", "delta": delta})
        ident = {}
        for gen in ID_GENERATORS:
            hops, correct = [], []
            for s in C.seeds(n_seeds):
                ep = C.episode_for(gen, ch, sensor, window, s)
                from fhew.config import GENERATOR_TARGET_FAMILY
                ep.target_label = GENERATOR_TARGET_FAMILY.get(gen, "unknown")
                r = run_bank(bank, ep, eval_nexthop=False)
                correct.append(int(r.correct))
                if r.correct and r.declared:
                    hops.append(r.tau_stop)
            ident[gen] = {"accuracy": float(np.mean(correct)),
                          "mean_hops": float(np.mean(hops)) if hops else float("nan")}

        pred = ChannelPredictor(ch, sensor, specs=prediction_expert_specs(
            M, lcg_seed_max=min(512, M * 4), weak_keyspace=min(256, M * 4)))
        pr = {}
        for gen in PRED_GENERATORS:
            t1 = []
            for s in C.seeds(n_seeds):
                rng = np.random.default_rng(3200 + s)
                true = list(make_generator(gen, M, rng).sequence(window))
                o = sensor.observe(true, ch, rng)
                t1.append(predict_over_episode(pred, true, o, warmup=10).top1_steady)
            pr[gen] = {"top1": float(np.mean(t1)), "chance": 1.0 / M}
        out["by_M"][str(M)] = {"identification": ident, "prediction": pr}
    return out


def plot(results, path: str | Path) -> Path:
    import matplotlib.pyplot as plt
    Ms = [int(m) for m in results["meta"]["m_grid"]]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for gen in results["meta"]["id_generators"]:
        hops = [results["by_M"][str(m)]["identification"][gen]["mean_hops"] for m in Ms]
        axA.plot(Ms, hops, "-o", label=gen)
    axA.set_xscale("log", base=2); axA.set_xlabel("channels M")
    axA.set_ylabel("mean hops-to-identify")
    axA.set_title("Identification cost vs M"); axA.legend(fontsize=8)
    for gen in results["meta"]["pred_generators"]:
        t1 = [results["by_M"][str(m)]["prediction"][gen]["top1"] for m in Ms]
        axB.plot(Ms, t1, "-s", label=gen)
    axB.plot(Ms, [1.0 / m for m in Ms], ":", color=style.PALETTE["grey"], label="chance 1/M")
    axB.set_xscale("log", base=2); axB.set_xlabel("channels M")
    axB.set_ylabel("next-hop top-1"); axB.set_ylim(0, 1.03)
    axB.set_title("Prediction vs M"); axB.legend(fontsize=8)
    fig.suptitle("Scaling beyond M = 16", y=1.03)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=12)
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
    for m, blk in results["by_M"].items():
        ids = " ".join(f"{g}:acc={d['accuracy']:.2f},hops={d['mean_hops']:.1f}"
                       for g, d in blk["identification"].items())
        prs = " ".join(f"{g}:top1={d['top1']:.2f}" for g, d in blk["prediction"].items())
        print(f"  M={m:>4}: [{ids}] | [{prs}]")


if __name__ == "__main__":
    main()

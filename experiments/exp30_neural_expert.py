"""Experiment 30: the neural next-hop expert -- "why not just train a network?"

The mixture's universal expert is training-free (context mixing). This experiment
builds the trained alternative properly (:mod:`fhew.neural`) and answers the question
as an ablation rather than with a straw man:

* **A -- encoder ablation** (Section 3.3: "Mamba-2 against CNN-GRU against a
  Transformer, on next-hop log-loss and per-slot latency"). The three networks are
  pretrained with the same budget across the adversary library (sensor ``P_d`` /
  ``P_fa`` randomised), then scored on fresh sequences of the training families and of
  the three held-out "new algorithm" families none of them saw. Families that contain
  a held-out one as a parameter instance (the order-2 recurrences, which include the
  lag-2 Fibonacci rule) are excluded from pretraining, and the held-out quadratic
  generator is the truncated, hidden-state one (the full-state one is a period-16
  lookup table, a pretraining family).
* **B -- in the mixture.** Steady-state top-1 next-channel accuracy, through one lossy
  sensor, for: the training-free universal expert alone (``context_mixing``), the best
  network alone (``neural``), the light mixture the closed-loop duel and PSRO use
  (``light``: context mixing, online Markov, adaptive BM, barrage) with and without the
  network, and the full proposed Fixed-Share predictor (``proposed``, with rule search
  and seed beam) with and without it (mixture code untouched in every case).
* **C -- does it earn its place?** Per-episode log-loss of ``proposed+neural`` minus
  ``proposed`` (negative = the network helped), and the mixture weight the network
  carries. Fixed-Share bounds the downside by ``log N`` nats over the episode, so a
  useless expert costs almost nothing; the question is where it is *worth* adding.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import exp14_next_channel_prediction as E14
from experiments import style
from fhew import neural as N
from fhew.channels import ChannelSet
from fhew.experts import HypothesisSpec
from fhew.logging_utils import load_json, save_json
from fhew.metrics import bootstrap_ci
from fhew.predict import ChannelPredictor, predict_over_episode
from fhew.rl.psro import fast_ots_specs
from fhew.sensor import SensorModel

NAME = "exp30_neural_expert"
TEST_GENERATORS = ("lfsr", "logistic", "markov", "arithmetic",
                   "lagged_fib", "quadratic_cg_trunc", "sine_map", "csprng")
HELD_OUT = set(N.HELD_OUT_FAMILIES)
METHODS = ("context_mixing", "neural", "light", "light+neural", "proposed",
           "proposed+neural")
ARCH_LABELS = {"gru": "GRU (fallback)", "transformer": "Transformer", "mamba2": "Mamba-2"}


def _ablation(M, steps, val_per_family, seed):
    out = {}
    lib_val, _ = N.library_sequences(N.PRETRAIN_FAMILIES, M, val_per_family, 64, seed + 99)
    held_val, _ = N.library_sequences(N.HELD_OUT_FAMILIES, M, val_per_family, 64, seed + 98)
    for arch in N.ARCHS:
        cfg = N.PretrainConfig(arch=arch, n_channels=M, steps=steps)
        net, info = N.pretrained_with_info(cfg)
        row = {"n_params": info["n_params"], "train_seconds": info["train_seconds"],
               "final_loss": info["final_loss"],
               "latency_ms": 1e3 * N.per_slot_latency(net, 150)}
        for name, (p_d, p_fa) in {"strong": (0.95, 0.01), "contested": (0.7, 0.04)}.items():
            row[f"lib_{name}"] = N.evaluate_logloss(net, lib_val, M, p_d=p_d, p_fa=p_fa)
            row[f"held_{name}"] = N.evaluate_logloss(net, held_val, M, p_d=p_d, p_fa=p_fa)
        row["per_family_strong"] = {
            f: N.evaluate_logloss(net, N.library_sequences((f,), M, val_per_family, 64,
                                                          seed + 97)[0], M,
                                  p_d=0.95, p_fa=0.01)
            for f in TEST_GENERATORS}
        out[arch] = row
    return out


def compute(*, M=C.DEFAULT_M, window=120, n_seeds=30, p_d=0.9, p_fa=0.02, steps=1200,
            val_per_family=24, seed=0, quick=False, **_) -> dict:
    if quick:
        n_seeds, val_per_family = 4, 8
    ch = ChannelSet.of_size(M)
    abl = _ablation(M, steps, val_per_family, seed)
    best = min(abl, key=lambda a: abl[a]["lib_strong"] + abl[a]["held_strong"])
    net = N.pretrained_with_info(N.PretrainConfig(arch=best, n_channels=M, steps=steps))[0]

    sensor = SensorModel(p_d=p_d, p_fa=p_fa)
    neural_spec = HypothesisSpec("neural", "any", "neural", options={"net": net})
    base = E14._pred_specs(M)
    with_nn = base[:-1] + [neural_spec] + base[-1:]          # before the barrage floor
    light = fast_ots_specs()
    preds = {
        "light": ChannelPredictor(ch, sensor, specs=light),
        "light+neural": ChannelPredictor(ch, sensor, specs=light[:-1] + [neural_spec]
                                         + light[-1:]),
        "context_mixing": ChannelPredictor(ch, sensor, specs=[
            HypothesisSpec("context_mixing", "markov", "context_mixing",
                           options={"max_order": 4})]),
        "neural": ChannelPredictor(ch, sensor, specs=[neural_spec]),
        "proposed": ChannelPredictor(ch, sensor, specs=base),
        "proposed+neural": ChannelPredictor(ch, sensor, specs=with_nn),
    }
    tgt = C.default_target_labels(E14._id_specs(M))
    per_gen = {}
    for gen in TEST_GENERATORS:
        acc = {m: [] for m in METHODS}
        ll = {m: [] for m in METHODS}
        w_nn = []
        for s in C.seeds(n_seeds):
            ep = E14._episode(gen, ch, sensor, window, s, tgt)
            for m, pr in preds.items():
                sc = predict_over_episode(pr, ep.true_channels, ep.observations, warmup=5)
                acc[m].append(sc.top1_steady)
                ll[m].append(sc.logloss)
                if m == "proposed+neural":
                    w_nn.append(pr.expert_weights()["neural"])
        per_gen[gen] = {
            "held_out": gen in HELD_OUT,
            "top1": {m: {"mean": float(np.mean(v)), "ci": [float(x) for x in bootstrap_ci(v)]}
                     for m, v in acc.items()},
            "logloss": {m: float(np.mean(v)) for m, v in ll.items()},
            "delta_logloss": [float(a - b) for a, b in zip(ll["proposed+neural"],
                                                           ll["proposed"])],
            "delta_logloss_light": [float(a - b) for a, b in zip(ll["light+neural"],
                                                                 ll["light"])],
            "neural_weight_final": float(np.mean(w_nn)),
        }
    return {"meta": {"M": M, "window": window, "n_seeds": n_seeds, "p_d": p_d, "p_fa": p_fa,
                     "steps": steps, "best_arch": best, "chance": 1.0 / M,
                     "pretrain_families": list(N.PRETRAIN_FAMILIES),
                     "held_out_families": list(N.HELD_OUT_FAMILIES),
                     "n_experts_proposed": len(base)},
            "ablation": abl, "generators": per_gen}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(17, 4.8),
                                        gridspec_kw={"width_ratios": [0.9, 1.5, 1.0]})
    abl = results["ablation"]
    archs = list(abl)
    cols = {"gru": style.PALETTE["grey"], "transformer": style.PALETTE["orange"],
            "mamba2": style.PALETTE["vermillion"]}
    keys = [("lib_strong", "library\nstrong"), ("held_strong", "held-out\nstrong"),
            ("lib_contested", "library\ncontested"), ("held_contested", "held-out\ncontested")]
    x = np.arange(len(keys))
    w = 0.8 / len(archs)
    for i, a in enumerate(archs):
        axA.bar(x + (i - (len(archs) - 1) / 2) * w, [abl[a][k] for k, _ in keys], w,
                color=cols[a], label=f"{ARCH_LABELS[a]}  ({abl[a]['latency_ms']:.2f} ms/slot)")
    axA.axhline(np.log(results["meta"]["M"]), color="#333", ls=":", lw=1, label="uniform")
    axA.set_xticks(x, [l for _, l in keys], fontsize=8)
    axA.set_ylabel("next-hop log-loss (nats)")
    axA.set_ylim(1.4, 3.25)
    axA.set_title("A. Encoder ablation")
    axA.legend(fontsize=7, loc="upper left", ncol=2)

    gens = list(results["generators"])
    G = results["generators"]
    mcol = {"context_mixing": style.PALETTE["green"], "neural": cols[results["meta"]["best_arch"]],
            "light": style.PALETTE["sky"], "light+neural": style.PALETTE["yellow"],
            "proposed": style.PALETTE["blue"], "proposed+neural": style.PALETTE["purple"]}
    x = np.arange(len(gens))
    w = 0.8 / len(METHODS)
    for i, m in enumerate(METHODS):
        v = [G[g]["top1"][m]["mean"] for g in gens]
        lo = [max(0.0, a - G[g]["top1"][m]["ci"][0]) for a, g in zip(v, gens)]
        hi = [max(0.0, G[g]["top1"][m]["ci"][1] - a) for a, g in zip(v, gens)]
        lab = m if m != "neural" else f"neural ({ARCH_LABELS[results['meta']['best_arch']]})"
        axB.bar(x + (i - (len(METHODS) - 1) / 2) * w, v, w, yerr=[lo, hi], color=mcol[m],
                label=lab, error_kw={"lw": 0.7})
    axB.axhline(results["meta"]["chance"], color="#333", ls=":", lw=1)
    axB.set_xticks(x, [g + ("\n(held out)" if G[g]["held_out"] else "") for g in gens],
                   fontsize=8)
    axB.set_ylim(0, 1.1)
    axB.set_ylabel("steady-state top-1")
    axB.set_title(f"B. Next-channel prediction ($P_d$={results['meta']['p_d']}, "
                  f"$P_{{fa}}$={results['meta']['p_fa']})")
    axB.legend(fontsize=7.5, ncol=2, loc="upper right")

    pos = np.arange(1, len(gens) + 1)
    b1 = axC.boxplot([G[g]["delta_logloss_light"] for g in gens], positions=pos - 0.18,
                     widths=0.3, showfliers=False, patch_artist=True)
    b2 = axC.boxplot([G[g]["delta_logloss"] for g in gens], positions=pos + 0.18,
                     widths=0.3, showfliers=False, patch_artist=True)
    for box in b1["boxes"]:
        box.set_facecolor(style.PALETTE["yellow"])
    for box in b2["boxes"]:
        box.set_facecolor(style.PALETTE["purple"])
    axC.legend([b1["boxes"][0], b2["boxes"][0]], ["light mixture", "proposed mixture"],
               fontsize=7.5, loc="lower left")
    axC.axhline(0, color="#333", lw=0.8)
    axC.set_xticks(pos, gens, rotation=35, fontsize=8)
    axC.set_ylabel("log-loss change from adding the network (nats)")
    ax2 = axC.twinx()
    ax2.plot(np.arange(1, len(gens) + 1), [G[g]["neural_weight_final"] for g in gens], "o",
             color=style.PALETTE["purple"], ms=6)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("final mixture weight on the network (dots)", color=style.PALETTE["purple"])
    axC.set_title("C. Does the network earn its place?")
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
    print(f"[{NAME}] wrote {jpath} and {fig}   best arch: {results['meta']['best_arch']}")
    for a, r in results["ablation"].items():
        print(f"  {a:12s} params={r['n_params']:6d} lib={r['lib_strong']:.3f} "
              f"held={r['held_strong']:.3f} libC={r['lib_contested']:.3f} "
              f"heldC={r['held_contested']:.3f} {r['latency_ms']:.2f} ms/slot")
    print("  " + " " * 13 + "  ".join(f"{m:>15s}" for m in METHODS)
          + "  dLL(light) dLL(prop)  w_nn")
    for g, d in results["generators"].items():
        print(f"  {g:13s}" + "  ".join(f"{d['top1'][m]['mean']:15.2f}" for m in METHODS)
              + f"   {np.mean(d['delta_logloss_light']):+.3f}    "
              f"{np.mean(d['delta_logloss']):+.3f}   {d['neural_weight_final']:.2f}")


if __name__ == "__main__":
    main()

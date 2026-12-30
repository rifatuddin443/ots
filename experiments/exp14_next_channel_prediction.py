"""Experiment 14: next-channel prediction — the headline achievement metric.

This is the experiment that scores the system on *predicting the next channel*,
not on identifying the generator. Its primary number is **top-1 next-channel
accuracy**: the fraction of slots where the single most probable channel is the
one the emitter actually hops to.

What it shows, with the attribution arms that keep the claim honest:

1. **New to the identification bank is not new to the predictor.** On the additive
   `lagged_fib` the Fixed-Share predictor (`proposed`) reaches 1.00 top-1 vs 0.35 for
   the identification-only bank. The arms say *why*: the training-free universal
   experts alone (`universal`: context mixing + phase space + barrage) reach 0.84
   under the near-perfect sensor but only 0.34 under a typical one (P_d 0.8,
   P_fa 0.02), where `proposed` still gets 0.90 -- the gain there comes from the
   prediction bank's generic **rule-search** expert, whose affine-recurrence family
   contains the lag-2 Fibonacci rule as one instance. `quadratic_cg` (coefficients
   drawn per instance) is likewise inside rule search's quadratic family, and is a
   fixed permutation cycle the identification bank's Markov expert also learns
   (0.998). `sine_map` sits near 0.44 for every method: no method-specific gain.
2. **A genuinely hidden-state new generator is not predicted.**
   `quadratic_cg_trunc` (a quadratic recurrence on a hidden register, top bits out)
   stays at chance for every method (0.06-0.08), like the keyed CSPRNG. "Predicts a
   new algorithm" means "a new rule inside a searched family, or one simple enough
   for in-context statistics"; it does not extend to hidden-state generators.
3. On known generators `proposed` loses nothing (LFSR / weak-seed / LCG at 1.00).

Methods compared, all on the same lossy stream and the same sensor-aware
likelihoods: `proposed` (Fixed-Share over the prediction bank incl. rule search,
seed beams and the universal experts), `universal` (the universal experts only),
`id_only` (Fixed-Share over the identification bank, no universal fallback),
online first-order `markov`, and the `uniform` floor (`1/M`).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.channels import ChannelSet
from fhew.config import (
    NEW_ALGORITHM_GENERATORS,
    identification_bank_specs,
    prediction_expert_specs,
)
from fhew.experts import HypothesisSpec
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor, predict_over_episode
from fhew.sensor import SensorModel

NAME = "exp14_next_channel_prediction"

# Enumeration ranges kept modest so the two full predictors run quickly; the
# episode secrets are drawn inside the same ranges (information parity).
LCG_SEED_MAX = 256
WEAK_KEYSPACE = 256

IN_BANK = ("lfsr", "weak_seed", "lcg", "logistic", "markov")
CONTROL = ("csprng",)
#: the new algorithms of the config, plus the truncated (hidden-state) quadratic
#: generator: its next channel is not a function of the last one, so neither a lookup
#: table nor an order-1 model captures it -- the hardest "no dedicated expert" case.
NEW_ALGOS = tuple(NEW_ALGORITHM_GENERATORS) + ("quadratic_cg_trunc",)
GENERATORS = IN_BANK + NEW_ALGOS + CONTROL
TYPICAL_SENSOR = (0.8, 0.02)


def _pred_specs(M):
    return prediction_expert_specs(M, lcg_seed_max=LCG_SEED_MAX, weak_keyspace=WEAK_KEYSPACE)


def _id_specs(M):
    return identification_bank_specs(M, lcg_seed_max=LCG_SEED_MAX, weak_keyspace=WEAK_KEYSPACE)


def _universal_specs(M):
    """The training-free universal experts alone: no identification bank and none of
    the structured experts (rule search, seed beam, wide BM) -- the attribution arm."""
    return [HypothesisSpec("context_mixing", "markov", "context_mixing",
                           options={"max_order": 4}),
            HypothesisSpec("phase_space", "logistic", "phase_space"),
            HypothesisSpec("barrage", "none", "barrage")]


def _markov_top1(true, observations, M):
    """Online first-order Markov next-channel top-1 (fit on the clean stream).

    Like every other method here it ingests slot ``t`` before it calls slot
    ``t + 1``; the last clean channel carries over a missed or ambiguous slot.
    """
    counts = np.ones((M, M))
    last = None
    hits = []
    for t, o in enumerate(observations):
        if t >= len(true) - 1:
            break
        if len(o.detections) == 1:
            c = o.detections[0].channel
            if last is not None:
                counts[last, c] += 1.0
            last = c
        p = counts[last] / counts[last].sum() if last is not None else np.full(M, 1.0 / M)
        hits.append(int(int(np.argmax(p)) == int(true[t + 1])))
    return float(np.mean(hits)) if hits else float("nan")


def _episode(gen, ch, sensor, window, seed, tgt):
    inb = gen in IN_BANK
    params = {"keyspace": WEAK_KEYSPACE} if gen == "weak_seed" else None
    return C.episode_for(gen, ch, sensor, window, seed, gen_params=params,
                         target_labels=tgt if inb else None, lcg_keyspace=LCG_SEED_MAX)


def compute(*, M=C.DEFAULT_M, window=120, n_seeds=30, p_d=0.95, p_fa=0.0,
            pd_sweep=(1.0, 0.95, 0.9, 0.8, 0.7), sweep_seeds=10) -> dict:
    ch = ChannelSet.of_size(M)
    chance = 1.0 / M

    # --- operating-point comparison (the main per-generator table) ---
    sensor = SensorModel(p_d=p_d, p_fa=p_fa)
    proposed = ChannelPredictor(ch, sensor, specs=_pred_specs(M))
    id_only = ChannelPredictor(ch, sensor, specs=_id_specs(M))
    universal = ChannelPredictor(ch, sensor, specs=_universal_specs(M))
    tgt = C.default_target_labels(_id_specs(M))

    per_gen = {}
    for gen in GENERATORS:
        acc = {k: [] for k in ("proposed_top1", "proposed_steady", "proposed_top3",
                               "proposed_logloss", "id_only_steady", "universal_steady",
                               "markov_top1")}
        for s in C.seeds(n_seeds):
            ep = _episode(gen, ch, sensor, window, s, tgt)
            pr = predict_over_episode(proposed, ep.true_channels, ep.observations)
            idr = predict_over_episode(id_only, ep.true_channels, ep.observations)
            ur = predict_over_episode(universal, ep.true_channels, ep.observations)
            acc["proposed_top1"].append(pr.top1)
            acc["proposed_steady"].append(pr.top1_steady)
            acc["proposed_top3"].append(pr.top3)
            acc["proposed_logloss"].append(pr.logloss)
            acc["id_only_steady"].append(idr.top1_steady)
            acc["universal_steady"].append(ur.top1_steady)
            acc["markov_top1"].append(_markov_top1(ep.true_channels, ep.observations, M))
        per_gen[gen] = {k: float(np.nanmean(v)) for k, v in acc.items()}
        per_gen[gen]["uniform_top1"] = chance
        per_gen[gen]["group"] = ("in_bank" if gen in IN_BANK
                                 else "new_algorithm" if gen in NEW_ALGOS
                                 else "control")

    # --- the same comparison through a typical (lossier) sensor ---
    tsens = SensorModel(p_d=TYPICAL_SENSOR[0], p_fa=TYPICAL_SENSOR[1])
    t_pred = {"proposed": ChannelPredictor(ch, tsens, specs=_pred_specs(M)),
              "universal": ChannelPredictor(ch, tsens, specs=_universal_specs(M)),
              "id_only": ChannelPredictor(ch, tsens, specs=_id_specs(M))}
    typical = {}
    for gen in NEW_ALGOS + ("lfsr", "markov", "csprng"):
        vals = {k: [] for k in t_pred}
        for s in C.seeds(sweep_seeds):
            ep = _episode(gen, ch, tsens, window, s, tgt)
            for k, pr in t_pred.items():
                vals[k].append(predict_over_episode(pr, ep.true_channels,
                                                    ep.observations).top1_steady)
        typical[gen] = {f"{k}_steady": float(np.mean(v)) for k, v in vals.items()}

    # --- detection-probability robustness sweep for the new-algorithm group ---
    sweep = {"p_d": list(pd_sweep), "proposed": {}, "id_only": {}}
    for gen in NEW_ALGOS:
        prop_curve, id_curve = [], []
        for pd in pd_sweep:
            sens = SensorModel(p_d=pd, p_fa=p_fa)
            pp = ChannelPredictor(ch, sens, specs=_pred_specs(M))
            ii = ChannelPredictor(ch, sens, specs=_id_specs(M))
            pr, idr = [], []
            for s in C.seeds(sweep_seeds):
                ep = _episode(gen, ch, sens, window, s, tgt)
                pr.append(predict_over_episode(pp, ep.true_channels, ep.observations).top1_steady)
                idr.append(predict_over_episode(ii, ep.true_channels, ep.observations).top1_steady)
            prop_curve.append(float(np.mean(pr)))
            id_curve.append(float(np.mean(idr)))
        sweep["proposed"][gen] = prop_curve
        sweep["id_only"][gen] = id_curve

    return {
        "meta": {"M": M, "window": window, "n_seeds": n_seeds, "p_d": p_d, "p_fa": p_fa,
                 "chance": chance, "metric": "next-channel top-1 accuracy",
                 "typical_sensor": list(TYPICAL_SENSOR), "typical_seeds": sweep_seeds},
        "operating_point": per_gen,
        "typical_sensor": typical,
        "pd_sweep": sweep,
    }


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    per = results["operating_point"]
    gens = [g for g in GENERATORS if g in per]
    x = np.arange(len(gens))
    chance = results["meta"]["chance"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 4.8),
                                   gridspec_kw={"width_ratios": [1.6, 1.0]})

    # Panel A: steady-state top-1 by generator, five methods.
    w = 0.17
    proposed = [per[g]["proposed_steady"] for g in gens]
    univ = [per[g].get("universal_steady", np.nan) for g in gens]
    idonly = [per[g]["id_only_steady"] for g in gens]
    markov = [per[g]["markov_top1"] for g in gens]
    axA.bar(x - 2 * w, proposed, w, label="proposed (full mixture)",
            color=style.PALETTE["blue"])
    axA.bar(x - w, univ, w, label="universal experts only", color=style.PALETTE["sky"])
    axA.bar(x, idonly, w, label="bank only", color=style.PALETTE["orange"])
    axA.bar(x + w, markov, w, label="online Markov", color=style.PALETTE["green"])
    axA.bar(x + 2 * w, [chance] * len(gens), w, label=f"uniform ({chance:.3f})",
            color=style.PALETTE["grey"])
    axA.axhline(chance, color=style.PALETTE["grey"], ls=":", lw=1)
    # shade the new-algorithm block
    new_idx = [i for i, g in enumerate(gens) if g in NEW_ALGOS]
    if new_idx:
        axA.axvspan(min(new_idx) - 0.5, max(new_idx) + 0.5, color=style.PALETTE["yellow"],
                    alpha=0.12, zorder=0)
        axA.text(np.mean(new_idx), 1.02, "new algorithms\n(no dedicated expert)",
                 ha="center", va="bottom", fontsize=9, color="#555")
    axA.set_xticks(x)
    axA.set_xticklabels(gens, rotation=30, ha="right")
    axA.set_ylabel("next-channel top-1 accuracy (steady state)")
    axA.set_ylim(0, 1.18)
    axA.set_title(f"Next-channel prediction  ($P_d={results['meta']['p_d']}$, "
                  f"$P_{{fa}}={results['meta']['p_fa']}$)")
    axA.legend(loc="upper right", fontsize=8, ncol=1, frameon=True,
               facecolor="white", framealpha=0.9)

    # Panel B: detection-probability robustness for new algorithms.
    sw = results["pd_sweep"]
    pds = sw["p_d"]
    for i, gen in enumerate([g for g in NEW_ALGOS if g in sw["proposed"]]):
        col = style.SERIES_COLORS[i % len(style.SERIES_COLORS)]
        axB.plot(pds, sw["proposed"][gen], "-o", color=col, label=f"{gen} (proposed)")
        axB.plot(pds, sw["id_only"][gen], "--x", color=col, alpha=0.7,
                 label=f"{gen} (bank only)")
    axB.axhline(chance, color=style.PALETTE["grey"], ls=":", lw=1, label=f"chance {chance:.3f}")
    axB.set_xlabel("detection probability $P_d$")
    axB.set_ylabel("steady-state top-1")
    axB.set_title("New-algorithm prediction vs sensor loss")
    axB.set_ylim(0, 1.0)
    axB.legend(fontsize=7.5)

    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=30)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(n_seeds=args.n_seeds)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    per = results["operating_point"]
    print(f"  {'generator':18s} {'proposed':>9s} {'universal':>9s} {'id_only':>8s} "
          f"{'markov':>7s}  (chance={results['meta']['chance']:.3f})")
    for g, d in per.items():
        tag = "  <- NEW" if d["group"] == "new_algorithm" else ""
        print(f"  {g:18s} {d['proposed_steady']:9.3f} {d.get('universal_steady', float('nan')):9.3f} "
              f"{d['id_only_steady']:8.3f} {d['markov_top1']:7.3f}{tag}")
    if "typical_sensor" in results:
        print(f"  typical sensor {results['meta']['typical_sensor']}: proposed / universal / id_only")
        for g, d in results["typical_sensor"].items():
            print(f"    {g:18s} {d['proposed_steady']:.3f} / {d['universal_steady']:.3f} / "
                  f"{d['id_only_steady']:.3f}")


if __name__ == "__main__":
    main()

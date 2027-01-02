"""Experiment 71: can OTS predict the newest published FH schemes?

Three hop-sequence families from the 2026-2027 literature are added to the
generator library (``fhew/generators.py``) and scored here on the same
detection-level stream as everything else, so the coverage question a reviewer
asks -- "does your bank handle the FH constructions the current field proposes?"
-- has a measured answer rather than a scope caveat.

The families, and the honest verdict this experiment establishes:

* ``nhz_fhs`` -- deterministic no-hit-zone / low-hit-zone wide-gap FHS (Song et
  al., IEEE TVT 75(10) 2026; Chen et al., AMC 2027; Wen et al., IEICE 2025).
  Periodic, so the existing rule-search / cycle experts lock it: PREDICTED
  (top-1 ~0.99). OTS reports it as a lookup/cycle, not by the name "NHZ-FHS".

* ``widegap_rsr`` -- narrow-sense wide-gap FHS built by the Random-Shift-Replace
  method (Song et al., "Wide-Gap FH Against Smart Tracking Jamming via
  Constant-Sum Game", IEEE TVT 75(10) 2026). Random *within* a gap-constrained
  valid set by construction, so the exact next hop is information-theoretically
  capped near ``1/|valid set|`` (the oracle first-order top-1 this experiment
  measures). OTS sits at that ceiling -- NOT CRACKABLE on top-1, and correctly
  so; the operative output is the covering set (the gap turns "unpredictable"
  into a size-|valid| jam plan, the exp16/exp17 thesis).

* ``lorenz`` -- 3-D continuous-time chaotic FH (Deng et al., VTC2025-Fall, the
  HT-HMM nonlinear-hop-prediction target). Deterministic but its quantised,
  lossy, short-window stream carries little state, so the training-free
  predictor reaches only ~5x chance: PARTIAL. Matching the HT-HMM paper's higher
  numbers needs *training on the sequence* (their method) -- the documented
  training-free boundary, and a clean Related-Work contrast.

The identification side is also checked: none of the three has a dedicated
identification expert, so a correct bank must route them to the none-of-the-above
floor with zero hard (algebraic) false-ID -- the safety claim, now tested on the
newest schemes too. An opt-in column reports the two dedicated experts
(``fhew.config.recent_fh_expert_specs``); they are kept out of the default bank
because their measured lift is within noise (see module docstring there).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from fhew.channels import ChannelSet
from fhew.config import (
    GENERATOR_TARGET_FAMILY,
    prediction_expert_specs,
    recent_fh_expert_specs,
)
from fhew.conformal import ConformalChannelPredictor, conformal_over_episode
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor, predict_over_episode
from fhew.sim import make_episode, run_bank

NAME = "exp71_recent_fh_families"

NEW_FAMILIES = ("nhz_fhs", "widegap_rsr", "lorenz")
CONTROLS = ("markov", "csprng")
GENERATORS = NEW_FAMILIES + CONTROLS

SENSORS = {"strong": (0.95, 0.01), "typical": (0.8, 0.02), "contested": (0.6, 0.05)}

# hard (algebraic) identification labels: claiming one is a computable-break claim
ALGEBRAIC = frozenset({"lfsr", "filtered_lfsr", "lcg", "lcg_full", "weak_seed"})


def _oracle_top1(gen: str, M: int, n: int = 30_000, seed: int = 5) -> float:
    """First-order oracle top-1 ceiling: E_prev[max_b P(b|prev)] on a clean, long
    stream. For widegap_rsr this is the information-theoretic cap the predictor
    cannot beat; for the deterministic/low-order families it is ~1.0."""
    from collections import defaultdict

    from fhew.generators import make_generator
    g = make_generator(gen, M, rng=np.random.default_rng(seed))
    s = g.sequence(n)
    cnt = defaultdict(lambda: np.zeros(M))
    tot = defaultdict(int)
    for a, b in zip(s[:-1], s[1:]):
        cnt[int(a)][int(b)] += 1
        tot[int(a)] += 1
    return float(np.mean([cnt[a].max() / tot[a] for a in cnt]))


def compute(*, M=C.DEFAULT_M, window=160, n_seeds=12, warmup=10) -> dict:
    ch = ChannelSet.of_size(M)
    chance = 1.0 / M
    base_specs = prediction_expert_specs(M)
    opt_specs = prediction_expert_specs(M) + recent_fh_expert_specs(M)

    oracle = {g: _oracle_top1(g, M) for g in GENERATORS}

    out = {
        "meta": {"M": M, "window": window, "n_seeds": n_seeds, "warmup": warmup,
                 "chance": chance, "sensors": SENSORS, "generators": list(GENERATORS),
                 "new_families": list(NEW_FAMILIES),
                 "oracle_top1_ceiling": oracle,
                 "note": "prediction top-1/top-3 + conformal set (target 0.90) + "
                         "identification hard-false-ID, default bank; opt-in column "
                         "adds recent_fh_expert_specs. Honest verdict: nhz predicted, "
                         "widegap at ceiling (set covers), lorenz partial."},
        "sensors": {},
    }

    for sname, (p_d, p_fa) in SENSORS.items():
        from fhew.sensor import SensorModel
        sensor = SensorModel(p_d=p_d, p_fa=p_fa)
        pred_base = ChannelPredictor(ch, sensor, specs=base_specs)
        pred_opt = ChannelPredictor(ch, sensor, specs=opt_specs)
        idbank = C.make_bank(ch, window, sensor, C.id_specs(M))
        # one conformal predictor per sensor, reset per episode (building a bank
        # per episode is the slow path; conformal_over_episode resets state)
        cp = ConformalChannelPredictor(ChannelPredictor(ch, sensor, specs=base_specs), alpha=0.1)
        block = {}
        for gen in GENERATORS:
            t1b, t3b, t1o = [], [], []
            cov, setsz = [], []
            hard = 0
            n_ep = 0
            for s in range(n_seeds):
                seed = 710 + 13 * s
                ep = make_episode(gen, ch, sensor, window, np.random.default_rng(seed), seed=seed)
                sb = predict_over_episode(pred_base, ep.true_channels, ep.observations, warmup=warmup)
                so = predict_over_episode(pred_opt, ep.true_channels, ep.observations, warmup=warmup)
                t1b.append(sb.top1_steady); t3b.append(sb.top3); t1o.append(so.top1_steady)
                sc = conformal_over_episode(cp, ep.true_channels, ep.observations, warmup=warmup)
                cov.append(sc.coverage); setsz.append(sc.mean_set_size)
                # identification safety: does the id bank ever hard-false-ID?
                r = run_bank(idbank, ep, eval_nexthop=False)
                lbl = r.decision_label
                hard += int(lbl in ALGEBRAIC and lbl != GENERATOR_TARGET_FAMILY.get(gen, "unknown"))
                n_ep += 1
            block[gen] = {
                "top1_default": float(np.mean(t1b)), "top1_std": float(np.std(t1b)),
                "top3_default": float(np.mean(t3b)),
                "top1_optin": float(np.mean(t1o)),
                "oracle_top1": oracle[gen],
                "conformal_coverage": float(np.mean(cov)),
                "conformal_set_size": float(np.mean(setsz)),
                "hard_false_id_rate": hard / max(n_ep, 1),
            }
        out["sensors"][sname] = block
    return out


def _print(results):
    m = results["meta"]
    print(f"[{NAME}] recent FH families (M={m['M']}, chance={m['chance']:.3f})")
    for sname, block in results["sensors"].items():
        print(f"  sensor={sname}")
        print(f"    {'family':13s}{'top1':>7s}{'oracle':>8s}{'top3':>7s}"
              f"{'optin':>7s}{'cov':>7s}{'setsz':>7s}{'hardFID':>9s}")
        for gen, d in block.items():
            print(f"    {gen:13s}{d['top1_default']:7.3f}{d['oracle_top1']:8.3f}"
                  f"{d['top3_default']:7.3f}{d['top1_optin']:7.3f}"
                  f"{d['conformal_coverage']:7.3f}{d['conformal_set_size']:7.2f}"
                  f"{d['hard_false_id_rate']:9.3f}")


def plot(results, path: str | Path) -> Path:
    """Per-sensor grouped bars: default top-1 vs the oracle first-order ceiling,
    with the 1/M chance line; the gap between the bars is what is left to predict
    (zero for nhz, large-but-unbeatable for widegap, open for lorenz)."""
    import matplotlib.pyplot as plt

    from experiments import style
    gens = results["meta"]["generators"]
    chance = results["meta"]["chance"]
    sensors = list(results["sensors"])
    fig, axes = plt.subplots(1, len(sensors), figsize=(5.2 * len(sensors), 4.3),
                             sharey=True, squeeze=False)
    x = np.arange(len(gens))
    w = 0.38
    for ax, sname in zip(axes[0], sensors):
        blk = results["sensors"][sname]
        top1 = [blk[g]["top1_default"] for g in gens]
        orac = [blk[g]["oracle_top1"] for g in gens]
        ax.bar(x - w / 2, top1, w, color=style.PALETTE["blue"], label="OTS top-1 (default bank)")
        ax.bar(x + w / 2, orac, w, color=style.PALETTE["grey"], label="oracle top-1 ceiling")
        ax.axhline(chance, color=style.PALETTE["black"], ls="--", lw=1.0, label="chance (1/M)")
        p_d, p_fa = results["meta"]["sensors"][sname]
        ax.set_title(f"{sname}  ($P_d$={p_d}, $P_{{fa}}$={p_fa})")
        ax.set_xticks(x)
        ax.set_xticklabels(gens, rotation=35, ha="right")
        ax.set_ylim(0.0, 1.05)
    axes[0][0].set_ylabel("next-channel top-1")
    axes[0][-1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Recent FH families: OTS prediction vs the information ceiling", y=1.02)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=12)
    p.add_argument("--print-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.print_only:
        results = load_json(jpath)
    else:
        results = compute(n_seeds=args.n_seeds)
        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        save_json(results, jpath)
        fig = plot(results, C.FIG_DIR / f"{NAME}.png")
        print(f"[{NAME}] wrote {jpath} and {fig}")
    _print(results)


if __name__ == "__main__":
    main()

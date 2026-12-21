"""Experiment 37: full statistics on every headline comparison.

Every headline claim is recomputed here with **both arms on identical episodes** (same
seed, same hidden sequence, same sensor draws), at least 30 seeds, the per-episode paired
difference, its 95% bootstrap CI, the paired bootstrap and Wilcoxon signed-rank
p-values, and **Holm-Bonferroni** adjusted p-values across the whole family -- so a
claim is reported as significant only after accounting for how many claims are made.

Headline comparisons (paper abstract / results):

1. hard false-ID on out-of-bank emitters: bank with H_0 vs pairwise SPRT without H_0;
2. identification accuracy on in-bank emitters: bank vs pairwise SPRT;
3. sensor-aware vs naive likelihood: identification accuracy at the contested sensor;
4. held-out next-channel top-1: proposed predictor vs identification-only bank;
5. held-out next-channel top-1: proposed predictor vs online PPM-C;
6. conformal (ACI) coverage vs a fixed top-3 shortlist;
7. decoy attack: hard false-ID of the real emitter, classical MHT sorting vs no sorting;
8. learned adversary: denial of the reactive-refit DQN vs the frozen DQN by the OTS jammer;
9. allocation: expected denial / exact optimum, MLP head vs greedy knapsack;

plus the same comparisons **in the exact settings the paper reports them** (rows marked
``[paper setting]``: exp22's identification bank / out-of-bank set and exp7's P_d = 0.5
sensor), because the size of an effect depends on the setting -- e.g. a closed-set test
over the larger identification bank has more ways to name a wrong algebraic family than
over the four-family conference bank.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import exp14_next_channel_prediction as E14
from experiments import style
from experiments.exp23_prediction_baselines import PPM
from fhew.baselines import PairwiseSPRT
from fhew.channels import ChannelSet
from fhew.conformal import ConformalChannelPredictor, conformal_over_episode
from fhew.experts import build_hypothesis
from fhew.likelihood import SensorAwareEmission
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor, predict_over_episode
from fhew.sensor import SensorModel
from fhew.sim import run_bank, run_sprt
from fhew.stats import holm, paired_test

NAME = "exp37_headline_statistics"
OUT_OF_BANK = ("csprng", "filtered_lfsr", "logistic")
IN_BANK = ("lfsr", "weak_seed", "lcg", "markov")
HELD_OUT = ("lagged_fib", "quadratic_cg", "sine_map")
TYPICAL = (0.8, 0.02)
CONTESTED = (0.6, 0.05)


def _id_pairs(ch, gens, sensor, window, n_seeds):
    specs = C.default_specs(ch.size)
    tgt = C.default_target_labels(specs)
    bank = C.make_bank(ch, window, sensor, specs)
    sprt = PairwiseSPRT([build_hypothesis(s, ch, window) for s in specs],
                        SensorAwareEmission(sensor), ch.size)
    a, b, ca, cb = [], [], [], []
    for g in gens:
        for s in C.seeds(n_seeds):
            ep = C.episode_for(g, ch, sensor, window, s, target_labels=tgt)
            rb, rs = run_bank(bank, ep, eval_nexthop=False), run_sprt(sprt, ep)
            a.append(float(C.is_hard_false_id(rb)))
            b.append(float(C.is_hard_false_id(rs)))
            ca.append(float(rb.correct))
            cb.append(float(rs.correct))
    return a, b, ca, cb


def _steady(pred, ep):
    return predict_over_episode(pred, ep.true_channels, ep.observations).top1_steady


def _online_steady(model, ep, steady=40):
    model.reset()
    hits = []
    true = np.asarray(ep.true_channels)
    for t, o in enumerate(ep.observations):
        model.observe(o)
        if t < len(true) - 1:
            hits.append(int(np.argmax(model.predict())) == int(true[t + 1]))
    return float(np.mean(hits[-steady:]))


def paper_setting_rows(ch, n_seeds) -> list:
    """The comparisons exactly as the paper reports them (exp22 / exp7 settings).

    exp22: the full identification bank, window 140, typical sensor, out-of-bank =
    CSPRNG + the three held-out families, hard false-ID = naming an algebraic family
    that is not the truth. exp7: conference bank, window 100, P_d = 0.5, P_fa = 0.05.
    """
    from fhew.config import GENERATOR_TARGET_FAMILY
    algebraic = frozenset({"lfsr", "filtered_lfsr", "lcg", "lcg_full", "weak_seed"})
    M = ch.size
    window = 140
    sensor = SensorModel(*TYPICAL)
    specs = C.id_specs(M)
    bank = C.make_bank(ch, window, sensor, specs)
    sprt = PairwiseSPRT([build_hypothesis(s, ch, window) for s in specs],
                        SensorAwareEmission(sensor), M)

    def hard(r, tgt):
        return float(r.decision_label in algebraic and r.decision_label != tgt)

    oob_b, oob_s, cs_b, cs_s, in_b, in_s = [], [], [], [], [], []
    for s in C.seeds(n_seeds):
        for gen in ("lfsr", "filtered_lfsr", "lcg", "weak_seed", "logistic", "markov",
                    "csprng", "lagged_fib", "quadratic_cg", "sine_map"):
            ep = C.episode_for(gen, ch, sensor, window, s)
            tgt = GENERATOR_TARGET_FAMILY.get(gen, "unknown")
            ep.target_label = tgt
            rb, rs = run_bank(bank, ep, eval_nexthop=False), run_sprt(sprt, ep)
            if gen in ("csprng", "lagged_fib", "quadratic_cg", "sine_map"):
                oob_b.append(hard(rb, tgt))
                oob_s.append(hard(rs, tgt))
                if gen == "csprng":
                    cs_b.append(hard(rb, tgt))
                    cs_s.append(hard(rs, tgt))
            else:
                in_b.append(float(rb.decision_label == tgt))
                in_s.append(float(rs.decision_label == tgt))
    rows = [("[paper setting] hard false-ID, out-of-bank: bank vs pairwise SPRT", "lower",
             paired_test(oob_b, oob_s)),
            ("[paper setting] hard false-ID on CSPRNG: bank vs pairwise SPRT", "lower",
             paired_test(cs_b, cs_s)),
            ("[paper setting] identification accuracy, in-bank: bank vs pairwise SPRT",
             "higher", paired_test(in_b, in_s))]
    s7 = SensorModel(p_d=0.5, p_fa=0.05)
    spec7 = C.default_specs(M)
    tgt7 = C.default_target_labels(spec7)
    aware = C.make_bank(ch, 100, s7, spec7)
    naive = C.make_bank(ch, 100, s7, spec7, emission_kind="naive")
    xa, xn = [], []
    for g in ("lfsr", "weak_seed", "lcg"):
        for s in C.seeds(n_seeds):
            ep = C.episode_for(g, ch, s7, 100, s, target_labels=tgt7)
            xa.append(float(run_bank(aware, ep, eval_nexthop=False).correct))
            xn.append(float(run_bank(naive, ep, eval_nexthop=False).correct))
    rows.append(("[paper setting] accuracy at P_d=0.5, P_fa=0.05: sensor-aware vs naive",
                 "higher", paired_test(xa, xn)))
    return rows


def _finalise(rows) -> list:
    p_adj = holm([r[2]["p_wilcoxon"] if np.isfinite(r[2]["p_wilcoxon"]) else r[2]["p_bootstrap"]
                  for r in rows])
    table = []
    for (name, better, res), pa in zip(rows, p_adj):
        direction_ok = (res["diff"] < 0) if better == "lower" else (res["diff"] > 0)
        table.append({"comparison": name, "better": better, **res, "p_holm": float(pa),
                      "significant": bool(pa < 0.05 and direction_ok)})
    return table


def compute(*, M=C.DEFAULT_M, window=120, n_seeds=30, quick=False, **_) -> dict:
    if quick:
        n_seeds = 8
    ch = ChannelSet.of_size(M)
    rows = []

    # 1-2: bank (H_0) vs pairwise SPRT (no H_0), typical sensor
    sensor_t = SensorModel(*TYPICAL)
    a, b, _, _ = _id_pairs(ch, OUT_OF_BANK, sensor_t, window, n_seeds)
    rows.append(("hard false-ID, out-of-bank: bank (H0) vs pairwise SPRT", "lower",
                 paired_test(a, b)))
    _, _, ca, cb = _id_pairs(ch, IN_BANK, sensor_t, window, n_seeds)
    rows.append(("identification accuracy, in-bank: bank vs pairwise SPRT", "higher",
                 paired_test(ca, cb)))

    # 3: sensor-aware vs naive emission at the contested sensor
    sensor_c = SensorModel(*CONTESTED)
    specs = C.default_specs(M)
    tgt = C.default_target_labels(specs)
    aware = C.make_bank(ch, window, sensor_c, specs)
    naive = C.make_bank(ch, window, sensor_c, specs, emission_kind="naive")
    xa, xn = [], []
    for g in IN_BANK:
        for s in C.seeds(n_seeds):
            ep = C.episode_for(g, ch, sensor_c, window, s, target_labels=tgt)
            xa.append(float(run_bank(aware, ep, eval_nexthop=False).correct))
            xn.append(float(run_bank(naive, ep, eval_nexthop=False).correct))
    rows.append(("identification accuracy, contested: sensor-aware vs naive", "higher",
                 paired_test(xa, xn)))

    # 4-5: held-out prediction, strong sensor (as exp14)
    sensor_s = SensorModel(p_d=0.95, p_fa=0.0)
    prop = ChannelPredictor(ch, sensor_s, specs=E14._pred_specs(M))
    idonly = ChannelPredictor(ch, sensor_s, specs=E14._id_specs(M))
    ppm = PPM(M)
    tgt14 = C.default_target_labels(E14._id_specs(M))
    pp, pi, pq = [], [], []
    for g in HELD_OUT:
        for s in C.seeds(n_seeds):
            ep = E14._episode(g, ch, sensor_s, window, s, tgt14)
            pp.append(_steady(prop, ep))
            pi.append(_steady(idonly, ep))
            pq.append(_online_steady(ppm, ep))
    rows.append(("held-out top-1: proposed vs identification-only", "higher", paired_test(pp, pi)))
    rows.append(("held-out top-1: proposed vs PPM-C", "higher", paired_test(pp, pq)))

    # 6: conformal coverage vs fixed top-3, strong sensor with false alarms (as exp20)
    sensor_f = SensorModel(p_d=0.95, p_fa=0.01)
    pred = ChannelPredictor(ch, sensor_f, specs=E14._pred_specs(M))
    cp = ConformalChannelPredictor(pred, alpha=0.1, gamma=0.03)
    cov_c, cov_3 = [], []
    for g in ("lfsr", "markov", "logistic", "lagged_fib", "csprng"):
        for s in C.seeds(n_seeds):
            ep = E14._episode(g, ch, sensor_f, window, s, tgt14)
            cov_c.append(conformal_over_episode(cp, ep.true_channels, ep.observations).coverage)
            pred.reset()
            hits = []
            true = np.asarray(ep.true_channels)
            for t, o in enumerate(ep.observations):
                pred.observe(o)
                if 5 <= t < len(true) - 1:
                    hits.append(int(true[t + 1]) in pred.predict_topk(3))
            cov_3.append(float(np.mean(hits)))
    rows.append(("next-hop coverage: ACI set (target 0.9) vs fixed top-3", "higher",
                 paired_test(cov_c, cov_3)))

    # 7: decoy attack, MHT sorting vs none (as exp34, persistence 0.9)
    from experiments.exp34_emitter_sorting import _identify, _scene
    from fhew.sorter import MHTSorter, NoSorter, SceneConfig, track_of
    cfg = SceneConfig()
    mht, none = MHTSorter(cfg), NoSorter()
    fa, fb = [], []
    for s in range(n_seeds):
        sc = _scene("towed_decoy", ch, cfg, window, 900 + s, p_present=0.9)
        for srt, lst in ((mht, fa), (none, fb)):
            res = srt.sort(sc.observations)
            tid = track_of(sc, res, 0)
            r = _identify(res.streams()[tid], sc, ch, cfg, window, s,
                          sorted_stream=srt is mht) if tid is not None else None
            lst.append(float(C.is_hard_false_id(r)) if r is not None else 0.0)
    rows.append(("decoy attack, real-emitter hard false-ID: MHT sorting vs none", "lower",
                 paired_test(fa, fb)))

    # 8: reactive-refit DQN vs frozen DQN against the OTS pipeline (as exp33)
    from experiments.exp33_rl_adversaries import _hopper
    from fhew.allocator import EffectModel
    from fhew.duel import OTSJammer
    from fhew.rl.env import EngagementEnv, OTSJammerPolicy, run_engagement
    from fhew.rl.psro import fast_ots_specs
    sensor_r = SensorModel(0.95, 0.01)
    effect = EffectModel(ch)
    env = EngagementEnv(ch, sensor_r, effect, window=150)
    ots = OTSJammerPolicy(OTSJammer(ch, sensor_r, effect, budget=3.0, max_tones=4,
                                    specs=fast_ots_specs()))
    dr, df = [], []
    for s in C.seeds(n_seeds):
        dr.append(run_engagement(_hopper("dqn_reactive", ch, s), ots, env,
                                 np.random.default_rng(1000 + s)).denied_frac())
        df.append(run_engagement(_hopper("dqn", ch, s), ots, env,
                                 np.random.default_rng(1000 + s)).denied_frac())
    rows.append(("denial by OTS: reactive-refit DQN vs frozen DQN", "lower", paired_test(dr, df)))

    # 9: MLP head vs greedy knapsack, optimality ratio on random instances (as exp31)
    from fhew.allocator import (MLPAllocator, exact_dp, expected_effect, greedy_knapsack,
                                pretrained_mlp_allocator)
    head = pretrained_mlp_allocator() if not quick else MLPAllocator().__class__()
    if quick:
        head.fit(n_instances=800, imitation_steps=300, effect_steps=300)
    rng = np.random.default_rng(77)
    rm, rg = [], []
    for _ in range(max(300, 10 * n_seeds)):
        p, gain, budget, cap = MLPAllocator.random_instance(rng, M)
        eff = EffectModel(ch, gain=gain)
        jd = expected_effect(p, exact_dp(p, eff, budget, max_tones=cap), eff)
        rm.append(expected_effect(p, head(p, eff, budget, max_tones=cap), eff) / jd)
        rg.append(expected_effect(p, greedy_knapsack(p, eff, budget, max_tones=cap), eff) / jd)
    rows.append(("allocation optimality ratio: MLP head vs greedy knapsack", "higher",
                 paired_test(rm, rg)))

    rows += paper_setting_rows(ch, n_seeds)
    table = _finalise(rows)
    return {"meta": {"M": M, "window": window, "n_seeds": n_seeds,
                     "test": "paired per-episode difference; bootstrap CI (10k) and "
                             "Wilcoxon signed-rank; Holm-Bonferroni over the family"},
            "table": table}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    T = results["table"]
    fig, ax = plt.subplots(figsize=(10.5, 0.55 * len(T) + 1.4))
    y = np.arange(len(T))[::-1]
    for yi, r in zip(y, T):
        col = style.PALETTE["blue"] if r["significant"] else style.PALETTE["grey"]
        ax.errorbar(r["diff"], yi, xerr=[[r["diff"] - r["ci"][0]], [r["ci"][1] - r["diff"]]],
                    fmt="o", color=col, capsize=3)
        ax.text(1.02, yi, f"p_Holm={r['p_holm']:.1e}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, [r["comparison"] for r in T], fontsize=8)
    ax.set_xlabel("paired mean difference (first arm - second arm), 95% bootstrap CI")
    ax.set_title(f"Headline comparisons, paired on identical episodes "
                 f"(n >= {results['meta']['n_seeds']} seeds per cell; blue = Holm-significant)")
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=30)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--add-paper-rows", action="store_true",
                   help="append the paper-setting rows to an existing result and re-Holm")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.add_paper_rows:
        results = load_json(jpath)
        old = [(r["comparison"], r["better"],
                {k: r[k] for k in ("mean_a", "mean_b", "diff", "ci", "p_bootstrap",
                                   "p_wilcoxon", "n")})
               for r in results["table"] if not r["comparison"].startswith("[paper setting]")]
        new = paper_setting_rows(ChannelSet.of_size(results["meta"]["M"]),
                                 results["meta"]["n_seeds"])
        results["table"] = _finalise(old + new)
        save_json(results, jpath)
    elif args.plot_only:
        results = load_json(jpath)
    else:
        results = compute(n_seeds=args.n_seeds, quick=args.quick)
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for r in results["table"]:
        print(f"  {r['comparison']:62s} {r['mean_a']:.3f} vs {r['mean_b']:.3f}  "
              f"diff {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}]  n={r['n']}  "
              f"p_W={r['p_wilcoxon']:.1e}  p_Holm={r['p_holm']:.1e}  "
              f"{'SIGNIFICANT' if r['significant'] else 'n.s.'}")


if __name__ == "__main__":
    main()

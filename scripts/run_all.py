"""Run every conference experiment end to end and write a summary.

Usage:
    python -m scripts.run_all                 # all experiments, default seeds
    python -m scripts.run_all --quick         # fewer seeds, for a fast smoke run
    python -m scripts.run_all --only exp1 exp3

Figures land in ``results/figures/``, per-experiment JSON in ``results/``, and a
consolidated ``results/summary.json`` with the headline numbers. Every figure
regenerates from its JSON via ``--plot-only`` on the individual script, so a
re-render never re-simulates.
"""

from __future__ import annotations

import argparse
import time

from experiments import (
    exp1_hops_vs_pd,
    exp2_accuracy_vs_pfa,
    exp3_method_comparison,
    exp4_none_of_the_above,
    exp5_stale_bank,
    exp6_bm_vs_filtered,
    exp7_sensor_ablation,
    exp8_nexthop,
    exp9_eprocess_bound,
    exp10_calibration,
    exp11_stopping_law,
    exp12_full_bank_confusion,
    exp13_coverage,
    exp14_next_channel_prediction,
    exp15_regime_switch,
    exp16_allocation,
    exp17_feasibility,
    exp18_switch_tracking,
    exp19_sequence_coverage,
    exp20_conformal_sets,
    exp21_identification_converse,
    exp22_id_baselines,
    exp23_prediction_baselines,
    exp24_denial,
    exp25_runtime,
    exp26_evasion,
    exp27_deception,
    exp28_psro_exploitability,
    exp29_rl_jammer,
    exp30_neural_expert,
    exp31_allocator_exact,
    exp32_active_probing,
    exp33_rl_adversaries,
    exp34_emitter_sorting,
    exp35_theory_checks,
    exp36_scaling,
    exp37_headline_statistics,
    exp38_sensitivity,
    exp39_learner_identification,
    exp40_inverse_game,
    exp41_online_conformal,
    exp42_private_hopper,
    exp43_propose_verify_mix,
    exp44_rfuav,
    exp47_tampere_recordings,
    exp48_recorded_like_hoppers,
    exp49_tampere_literature,
    exp45_real_mavic3pro,
    exp46_real_phantom3,
    exp56_channel_count,
    exp57_switch_baselines,
    exp58_noisy_feedback,
    exp59_rule_ablation,
    exp60_jitter,
    exp61_prediction_ablation,
    exp62_reject_option,
    exp63_prediction_calibration,
    exp64_robustness,
    exp65_channel_scaling,
    exp66_h0_floor_sweep,
    exp67_model_converse,
    exp68_cam,
    exp69_tone_spend,
    exp70_robust_risk,
    exp71_recent_fh_families,
    exp72_rl_paper_protocol,
    exp73_rl_literature,
    exp74_cam_real,
)
from experiments import common as C
from fhew.channels import ChannelSet
from fhew.datagen import grounding_report, train_classifier
from fhew.logging_utils import load_json, save_json

EXPERIMENTS = {
    "exp1": exp1_hops_vs_pd,
    "exp2": exp2_accuracy_vs_pfa,
    "exp3": exp3_method_comparison,
    "exp4": exp4_none_of_the_above,
    "exp5": exp5_stale_bank,
    "exp6": exp6_bm_vs_filtered,
    "exp7": exp7_sensor_ablation,
    "exp8": exp8_nexthop,
    "exp9": exp9_eprocess_bound,
    "exp10": exp10_calibration,
    "exp11": exp11_stopping_law,
    "exp12": exp12_full_bank_confusion,
    "exp13": exp13_coverage,
    "exp14": exp14_next_channel_prediction,
    "exp15": exp15_regime_switch,
    "exp16": exp16_allocation,
    "exp17": exp17_feasibility,
    "exp18": exp18_switch_tracking,
    "exp19": exp19_sequence_coverage,
    "exp20": exp20_conformal_sets,
    "exp21": exp21_identification_converse,
    "exp22": exp22_id_baselines,
    "exp23": exp23_prediction_baselines,
    "exp24": exp24_denial,
    "exp25": exp25_runtime,
    "exp26": exp26_evasion,
    "exp27": exp27_deception,
    "exp28": exp28_psro_exploitability,
    "exp29": exp29_rl_jammer,
    "exp30": exp30_neural_expert,
    "exp31": exp31_allocator_exact,
    "exp32": exp32_active_probing,
    "exp33": exp33_rl_adversaries,
    "exp34": exp34_emitter_sorting,
    "exp35": exp35_theory_checks,
    "exp36": exp36_scaling,
    "exp37": exp37_headline_statistics,
    "exp38": exp38_sensitivity,
    "exp39": exp39_learner_identification,
    "exp40": exp40_inverse_game,
    "exp41": exp41_online_conformal,
    "exp42": exp42_private_hopper,
    "exp43": exp43_propose_verify_mix,
    "exp44": exp44_rfuav,
    "exp47": exp47_tampere_recordings,
    "exp48": exp48_recorded_like_hoppers,
    "exp49": exp49_tampere_literature,
    "exp45": exp45_real_mavic3pro,
    "exp46": exp46_real_phantom3,
    "exp56": exp56_channel_count,
    "exp57": exp57_switch_baselines,
    "exp58": exp58_noisy_feedback,
    "exp59": exp59_rule_ablation,
    "exp60": exp60_jitter,
    "exp61": exp61_prediction_ablation,
    "exp62": exp62_reject_option,
    "exp63": exp63_prediction_calibration,
    "exp64": exp64_robustness,
    "exp65": exp65_channel_scaling,
    "exp66": exp66_h0_floor_sweep,
    "exp67": exp67_model_converse,
    "exp68": exp68_cam,
    "exp69": exp69_tone_spend,
    "exp70": exp70_robust_risk,
    "exp71": exp71_recent_fh_families,
    "exp72": exp72_rl_paper_protocol,
    "exp73": exp73_rl_literature,
    "exp74": exp74_cam_real,
}

# RL / DL experiments are opt-in: they train policies or networks / run PSRO and are
# slow, so the default sweep skips them. Run with ``--only exp28 ... exp34`` (or
# standalone). Pretrained next-hop networks are cached in results/models/. exp23's
# LSTM arm needs ``torch`` and exp25 is a wall-clock benchmark, so both are opt-in too.
#: opt-in (--only): the RL / deep-learning runs, and the real-data tests exp44-exp49,
#: which read recorded datasets and take minutes to hours. exp50-exp55 (InSecTT BLE,
#: LOG-a-TEC 6TiSCH, LoED LoRaWAN, Rusins wearable Bluetooth, and the leave-one-protocol
#: -out test) need the dataset and run standalone with --data.
_RL_EXPERIMENTS = {"exp23", "exp25", "exp28", "exp29", "exp30", "exp31", "exp32", "exp33",
                   "exp34", "exp36", "exp39", "exp40", "exp42", "exp43",
                   *(f"exp{i}" for i in range(44, 50)), "exp56", "exp57", "exp60",
                   "exp68", "exp69", "exp70", "exp71", "exp72", "exp73",
                   "exp74"}

# The comprehensive full-bank experiments get their own (larger) seed floors so
# the "huge, varied, all-types" dataset stays big even on a default run.
_SEED_FLOOR = {"exp12": 40, "exp13": 50}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Run all FH-ID conference experiments.")
    p.add_argument("--quick", action="store_true", help="fewer seeds for a fast run")
    p.add_argument("--only", nargs="*", default=None, help="subset, e.g. exp1 exp3")
    p.add_argument("--n-seeds", type=int, default=None, help="override seed count")
    args = p.parse_args(argv)

    n_seeds = args.n_seeds if args.n_seeds is not None else (8 if args.quick else 30)
    # Default sweep excludes the (slow) RL experiments; request them explicitly.
    chosen = args.only or [e for e in EXPERIMENTS if e not in _RL_EXPERIMENTS]

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Train / refresh the learned classifier the method comparison needs.
    if "exp3" in chosen:
        ch = ChannelSet.of_size(C.DEFAULT_M)
        clf, info = train_classifier(ch, n_per_class=80 if args.quick else 250)
        save_json(clf.to_dict(), "data/learned_classifier.json")
        save_json(info, "data/learned_classifier_info.json")
        print(f"[classifier] train_acc={info['train_accuracy']:.3f} "
              f"test_acc={info.get('test_accuracy', float('nan')):.3f}")

    save_json(grounding_report(), C.RESULTS_DIR / "grounding.json")

    summary = {}
    for name in chosen:
        mod = EXPERIMENTS[name]
        t0 = time.time()
        seeds = n_seeds if args.quick else max(n_seeds, _SEED_FLOOR.get(name, 0))
        results = mod.compute(n_seeds=seeds)
        save_json(results, C.RESULTS_DIR / f"{mod.NAME}.json")
        if hasattr(mod, "plot"):              # exp61 reports numbers only
            mod.plot(results, C.FIG_DIR / f"{mod.NAME}.png")
        summary[mod.NAME] = _headline(name, results)
        print(f"[{mod.NAME}] done in {time.time() - t0:.1f}s")

    save_json(summary, C.RESULTS_DIR / "summary.json")
    print(f"\nWrote results/ and {len(chosen)} figures. Summary: results/summary.json")


def _headline(name: str, r: dict) -> dict:
    """Pull one or two headline numbers per experiment for the summary file."""
    try:
        if name == "exp1":
            return {gen: {"hops@Pd1.0": rows[0]["mean_hops_to_identify"],
                          "acc@Pd0.5": rows[-1]["accuracy"]}
                    for gen, rows in r["series"].items()}
        if name == "exp3":
            return {m: {"accuracy": s["accuracy"], "false_id": s["false_id_rate"]}
                    for m, s in r["summaries"].items()}
        if name == "exp4":
            return {g: {"bank_hard_false_id": d["bank"]["hard_false_id_rate"],
                        "sprt_false_id": d["pairwise_sprt"]["false_id_rate"]}
                    for g, d in r["generators"].items()}
        if name == "exp6":
            return {"bm@Pd0.9": r["bm"][1]["recovery_rate"],
                    "state_filtered@Pd0.9": r["state_filtered"][1]["recovery_rate"]}
        if name == "exp9":
            return {f"beta={row['beta']}": row["empirical_false_id"] for row in r["rows"]}
        if name == "exp10":
            return {"ece": r["ece"]}
        if name == "exp11":
            return {"r2_log_inv_delta": r["panelA_delta"]["r2"],
                    "r2_inv_pd": r["panelB_pd"]["r2"]}
        if name == "exp12":
            return r["per_generator_family_accuracy"]
        if name == "exp13":
            return {"n_episodes": r["n_episodes"],
                    **{g: {"acc": a["accuracy"], "hard_false_id": a["hard_false_id_rate"]}
                       for g, a in r["aggregate_by_type"].items()}}
        if name == "exp14":
            per = r["operating_point"]
            return {g: {"proposed_top1": d["proposed_steady"],
                        "id_only_top1": d["id_only_steady"]}
                    for g, d in per.items() if d["group"] == "new_algorithm"}
        if name == "exp15":
            return {m: {f"recovery@a{row['alpha']}": row["mean_recovery"] for row in rows}
                    for m, rows in r["series"].items()} | {"detection": r["detection"]}
        if name == "exp16":
            kn = r["panelA"]["allocators"]["greedy_knapsack"]
            cs = r["panelB"]["series"]["csprng"]["knapsack_reactive"]
            return {"knapsack_reward_by_predictability":
                        {k: round(v["mean"], 3) for k, v in
                         zip(r["panelA"]["predictability"], kn)},
                    "csprng_reactive_reward_by_dwell":
                        {row["dwell"]: round(row["mean"], 3) for row in cs}}
        if name == "exp17":
            gA = r["panelA"]["grid"]
            regions = r["meta"]["regions"]
            flat = [v for row in gA for v in row]
            return {"panelA_region_fraction":
                        {regions[i]: round(flat.count(i) / len(flat), 3)
                         for i in sorted(set(flat))}}
        if name == "exp18":
            return {k: {f: v[f] for f in ("detect_rate", "delay_median", "false_alarms_per_100_hops",
                                          "final_exact", "final_soft", "dangerous_locks_per_regime")}
                    for k, v in r["sensors"].items()}
        if name == "exp19":
            return {k: {g: {"before": round(d["before_top1"], 3), "after": round(d["after_top1"], 3),
                            "lock_after": d["after_lock"]} for g, d in per.items()}
                    for k, per in r["sensors"].items()}
        if name == "exp20":
            per = r["operating_point"]
            return {"target_coverage": r["meta"]["target_coverage"],
                    "calibration_top3": r["calibration"]["top3"],
                    **{g: {"coverage": d["coverage"], "tones": round(d["mean_set_size"], 2),
                           "jam_hit": d["jam_hit_rate"]} for g, d in per.items()}}
        if name == "exp21":
            return {"efficiency_mean": r["efficiency"]["mean"],
                    "at_or_above_bound": r["efficiency"]["all_at_or_above_bound"],
                    "r2_note": "see exp11 for the linear fits"}
        if name == "exp28":
            return {"exploitability_start": r["exploitability"][0],
                    "exploitability_end": r["exploitability"][-1],
                    "meta_denial_end": r["meta_value"][-1],
                    "csprng_floor": r["csprng_floor_vs_meta_jammer"]}
        if name == "exp29":
            return {g: {k: d[k]["denied_mean"] for k in ("ots_pipeline", "rl_jammer")}
                    for g, d in r["panelA"].items()}
        if name == "exp30":
            return {"best_arch": r["meta"]["best_arch"],
                    "ablation": {a: {k: round(v[k], 3) for k in ("lib_strong", "held_strong")}
                                 for a, v in r["ablation"].items()},
                    "top1": {g: {m: round(d["top1"][m]["mean"], 3) for m in d["top1"]}
                             for g, d in r["generators"].items()}}
        if name == "exp31":
            return {a: {"mean_ratio": d["mean"], "p05": d["p05"],
                        "ms": r["seconds_per_call"][a] * 1e3}
                    for a, d in r["overall"].items()}
        if name == "exp32":
            return {p: {f"{b}/{t}": d[b][t]["accuracy"] for b in d for t in d[b]}
                    for p, d in r["rows"].items()}
        if name == "exp33":
            return {h: row["ots_pipeline"]["denied_mean"] for h, row in r["table"].items()}
        if name == "exp35":
            A, B = r["panelA"], r["panelB"]
            return {"prop1_holds_all": all(v["holds_frac"] == 1.0 for d in A.values()
                                           for v in d["rows"].values()),
                    "thm2_holds_all": all(v["holds_data_frac"] == 1.0 for d in B.values()
                                          for v in d["rows"].values()),
                    "thm2_naive_violation_max": max(1 - v["naive_holds_frac"] for d in B.values()
                                                    for v in d["rows"].values()),
                    "thm3": {M: {"ceiling": d["ceiling"], **{k: v["mean"] for k, v in d["denial"].items()}}
                             for M, d in r["panelC"].items()}}
        if name == "exp36":
            return {M: {g: round(v["mean"], 3) for g, v in d.items()} for M, d in r["B"].items()}
        if name == "exp37":
            return {row["comparison"]: {"diff": row["diff"], "ci": row["ci"],
                                        "p_holm": row["p_holm"],
                                        "significant": row["significant"]}
                    for row in r["table"]}
        if name == "exp40":
            return {"mle_consistency": {k: {g: v[str(max(int(x) for x in v))]["mean"]
                                            for g, v in d.items()}
                                        for k, d in r["A"].items()},
                    "rademacher_holds": {k: v["holds_frac"] for k, v in r["B"].items()},
                    "monotone_ivi_eigmin": r["D"]["lmi"]["eigmin"]["mean"],
                    "monotone_ivi_pred_err": r["D"]["lmi"]["pred_err"]["mean"]}
        if name == "exp39":
            return {"diag": {t: d["diag"] for t, d in r["A"].items()},
                    "hedge_excited_vs_null": {
                        e: {"reactive": r["B"]["hedge"]["reactive"][e]["exact"]["mean"],
                            "null": r["B"]["hedge"]["null"][e]["exact"]["mean"]}
                        for e in r["B"]["hedge"]["reactive"]}}
        if name == "exp42":
            return {"rule_recovered": {e: {b: v["rule"]["mean"] for b, v in d.items()}
                                       for e, d in r["A"].items()},
                    "success_vs_follower": {a: v["reactive"]["success"]["mean"]
                                            for a, v in r["B"]["arms"].items()},
                    "stickiness_t200": {e: v["stickiness"] for e, v in r["D"]["200"].items()}}
        if name == "exp38":
            return {"h0_prior": {k: v["oob_unknown"]["mean"] for k, v in r["C"].items()},
                    "fixed_share_post_switch": {k: v["post_switch_top1"]["mean"]
                                                for k, v in r["B"].items()}}
        if name == "exp43":
            if "error" in r.get("meta", {}):
                return {"note": r["meta"]["error"]}
            A = r["A"]
            return {"why_rl": {"exact_match": A["rl"]["exact_match"],
                               "behavioural_accept": A["rl"]["behavioural"]},
                    "rl_reward": {"start": A["curve"][0]["reward"],
                                  "end": A["curve"][-1]["reward"]},
                    "csprng_false_accept": r["B"]["csprng"]["neural"]["mean"],
                    "mix_lift": {k: {"base": v["base_top1"]["mean"],
                                     "oracle": v["oracle_top1"]["mean"]}
                                 for k, v in r["C"].items()}}
        if name == "exp56":
            return {k: {m: round(d["carry"]["top1"], 3) for m, d in v.items()}
                    for k, v in r["phantom"].items()}
        if name == "exp44":
            return {m: {s: round(v["ots"]["top1"], 3) for s, v in d["sensors"].items()}
                    for m, d in r["models"].items() if "sensors" in d}
        if name == "exp47":
            return {rec["name"]: {"M": rec["M"], "top1": rec["measured"]["ots"]["top1"],
                                  "contested_top1": rec["lossy"]["contested"]["ots"]["top1"]["mean"],
                                  "bank": rec["identification"]["declared"]}
                    for rec in r["recordings"]} or {"note": r["meta"].get("error", "none usable")}
        if name == "exp48":
            return {k: {a: round(c[a]["top1_late"]["mean"], 3)
                        for a in ("ots", "ots_no_filters", "same_step", "ppm")}
                    | {"false_claims": c["false_claims"]} for k, c in r["cells"].items()}
        if name == "exp49":
            return {c: {m: round(v["mean"], 3) for m, v in row.items()}
                    for c, row in r["summary"].items()}
        if name in ("exp45", "exp46"):
            return {"next_hop_top1": {m: round(d["top1"], 3) for m, d in r["next_hop"].items()},
                    "iou_25ms": {m: round(d["iou"], 3) for m, d in r["ahead"].items()}}
        if name == "exp68":
            A = r["panelA"]["results"]["typical"]
            return {g: {a: {"denied": round(v["denied_frac"], 3),
                            "tones": round(v["set_size"], 2)} for a, v in rows.items()}
                    for g, rows in A.items()}
        if name == "exp74":
            S = r["summary"]["pooled_recorded_links"]
            return {a: {"coverage_inband": round(v["coverage_inband"]["mean"], 3),
                        "coverage": round(v["coverage"]["mean"], 3),
                        "band_share": round(v["band_share"]["mean"], 3)} for a, v in S.items()}
        if name == "exp69":
            return {k: {m: {"size": round(v["set_size"], 2), "floor": round(v["floor"], 2)}
                        for m, v in d.items()} for k, d in r["conditions"].items()}
        if name == "exp70":
            return {t: {a: round(v["coverage"], 3) for a, v in G["csprng"].items()}
                    for t, G in r["results"].items()}
        if name == "exp73":
            return {"predict_steady_top1": {h: {p: round(row["strong"][p]["steady"]["mean"], 3)
                                                for p in ("ots", "ppm", "rl_dqn")}
                                            | {"oracle": round(row["oracle"]["steady"]["mean"], 3)}
                                            for h, row in r.get("A", {}).items()},
                    "closed_loop_denied": {h: {j: round(row[j]["denied"]["mean"], 3)
                                               for j in ("random_barrage", "dqn_jammer_pre", "ots")}
                                           for h, row in r.get("C", {}).items()}}
        if name == "exp72":
            return {p: {"reproduced": {k: round(v["mean"], 3) for k, v in r[p]["R"].items()},
                        "top1": {q: round(r[p]["P"]["strong"][q]["top1"]["mean"], 3)
                                 for q in ("ots", "ppm", "ddpg")}
                        | {"oracle": round(r[p]["P"]["oracle"]["top1"]["mean"], 3)},
                        "denied": {j: round(r[p]["C"][j]["mean"], 3)
                                   for j in ("random_barrage", "surrogate_dqn", "ots")}}
                    for p in r["meta"]["papers"] if p in r}
        if name == "exp41":
            A, B, Cc = r["panelA"]["streams"], r["panelB"]["streams"], r["panelC"]["gens"]
            return {"worst_window_coverage": {k: {m: round(v["worst_window_coverage"], 3)
                                                  for m, v in d.items()} for k, d in A.items()},
                    "crc_vs_cdt_loss": {k: {"crc": round(d["crc_loss"], 3),
                                            "cdt": round(d["cdt_loss"], 3)}
                                        for k, d in B.items()},
                    "look_through_tones": {g: {a: round(v["mean_tones"], 2)
                                               for a, v in d.items()} for g, d in Cc.items()}}
        if name == "exp57":
            return {k: {m: {"top1": round(v["top1"], 3), "detect": round(v["detect_rate"], 3),
                            "false_alarms_per_100": round(v["false_alarms_per_100_hops"], 3)}
                        for m, v in s["B"].items()} for k, s in r["sensors"].items()}
        if name == "exp58":
            return {k: {e: {"plain_miss": round(c["plain"]["true_miss"]["mean"], 3),
                            "debiased_miss": round(c["debiased"]["true_miss"]["mean"], 3),
                            "above_bound": c["debiased"]["above_bound"]}
                        for e, c in s["emitters"].items()} for k, s in r["A"].items()}
        if name == "exp59":
            return {lib: {g: {a: round(v["top1"]["mean"], 3) for a, v in arms.items()}
                          for g, arms in by_s["typical"].items()} for lib, by_s in r["libraries"].items()}
        if name == "exp34":
            return {"false_id": {m: [x["hard_false_id"] for x in rows]
                                 for m, rows in r["panelC"].items()},
                    "gat_close_fp": r["panelA"]["close_fp_decoy"]["GAT sorter"]}
    except Exception as exc:  # pragma: no cover
        return {"note": f"headline extraction failed: {exc}"}
    return {}


if __name__ == "__main__":
    main()

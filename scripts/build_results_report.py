"""Build one document with every experiment's latest results and graphs.

    python -m scripts.build_results_report

Writes docs/reports/OTS_all_results.docx (and .pdf when LibreOffice is installed).
Text and tables come from the write-ups already in the repository; exp61-exp67 are
tabulated from the result JSON in docs/reports/data/latest/. Needs pandoc,
python-docx and matplotlib. Nothing is simulated here.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "docs/figures"
OUT = ROOT / "docs/reports/OTS_all_results.docx"
LATEST = ROOT / "docs/reports/data/latest"
PAPER = ROOT / "docs/paper/ieee"

README = "README.md"
METH = "docs/methodology_and_results.md"
LOG = "docs/CHANGELOG.md"

RECORDED = "Recorded by the session that ran it; not re-run for this document."
RERUN = "Re-run on the merged code for this document (full settings)."


# ------------------------------------------------------------------ helpers
def section(path: str, start: str) -> str:
    """Body of the first heading containing ``start``, without the heading."""
    lines = (ROOT / path).read_text().split("\n")
    level, out, fenced = 0, [], False
    for line in lines:
        if line.startswith("```"):
            fenced = not fenced
        head = None if fenced else re.match(r"(#+) ", line)
        if not level:
            if head and start in line:
                level = len(head[1])
            continue
        if head and len(head[1]) <= level:
            break
        out.append(line)
    if not level:
        raise KeyError(f"{path}: no heading containing {start!r}")
    return "\n".join(out)


def clean(md: str, depth: int = 3) -> str:
    """Drop code blocks, images, rules and repo links; push headings below H2."""
    md = re.sub(r"(?ms)^```.*?^```[^\n]*\n?", "", md)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)
    md = re.sub(r"\[([^\]]+)\]\((?!http)<?[^)]*?>?\)", r"\1", md)
    md = re.sub(r"(?m)^---\s*$", "", md)
    return re.sub(r"(?m)^#+ ", "#" * depth + " ", md).strip()


def figure(name: str, path: Path | None = None) -> str:
    path = path or FIGS / f"{name}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    return f"![Figure: {path.stem}]({path}){{width=6.4in}}"


def block(title: str, source: str, body: str, figs=()) -> str:
    parts = [f"## {title}", f"*{source}*", body] + [figure(f) for f in figs]
    return "\n\n".join(p for p in parts if p)


def table(header, rows) -> str:
    out = ["| " + " | ".join(map(str, header)) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out)


def num(x, d=3):
    if x is None or x != x:
        return "never identified"
    return f"{x:.{d}f}" if isinstance(x, float) else str(x)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


# ------------------------------------------------------ paper data (exp22-25)
def exp22() -> str:
    d = load(PAPER / "data/exp22_id_baselines.json")
    names = {"bank": "OTS bank", "pairwise_sprt": "Pairwise SPRT",
             "fixed_length": "Fixed-length LRT", "learned": "Learned classifier"}
    rows = []
    for sensor, s in d["sensors"].items():
        for key, m in s["methods"].items():
            rows.append([sensor, names[key], num(m["in_bank_accuracy"]["mean"]),
                         num(m["csprng_unknown"]["mean"]), num(m["hard_false_id"]["mean"])])
    return table(["Sensor", "Method", "In-bank accuracy", "CSPRNG called unknown",
                  "Hard false-ID"], rows)


def exp23() -> str:
    d = load(PAPER / "data/exp23_prediction_baselines.json")
    methods = d["meta"]["methods"]
    rows = [[sensor, g] + [num(m[k]["mean"]) for k in methods]
            for sensor, s in d["sensors"].items() for g, m in s["generators"].items()]
    return ("Steady-state next-hop top-1. The CTW and Transformer arms added later are "
            "not in this data.\n\n" + table(["Sensor", "Generator"] + methods, rows))


def exp24() -> str:
    d = load(PAPER / "data/exp24_denial.json")
    rows = [[sensor, g, num(v["denied_unlimited"]), num(v["mean_tones"], 2),
             num(v["denied_vs_budget"][0]), num(v["denied_vs_budget"][2])]
            for sensor, s in d["sensors"].items() for g, v in s["generators"].items()]
    return table(["Sensor", "Generator", "Hops denied (no budget)", "Mean tones",
                  "Denied, 1 tone", "Denied, 3 tones"], rows)


def exp25() -> str:
    d = load(PAPER / "data/exp25_runtime.json")
    rows = [[M, part, num(v[part]["median_ms"], 2), num(v[part]["p95_ms"], 2)]
            for M, v in d["by_M"].items()
            for part in ("bank", "predictor", "conformal_set", "tracker")]
    return f"CPU: {d['meta']['cpu']}\n\n" + table(["M", "Part", "Median ms", "95th pct ms"], rows)


# ----------------------------------------------------- latest runs (exp61-67)
def exp61(tmp: Path) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = load(LATEST / "exp61_prediction_ablation.json")
    configs = ["full", "no_rule", "univ_only"]
    labels = ["full bank", "no rule search", "universal only"]
    rows = [[sensor, g] + [num(v[c]) for c in configs]
            for sensor, s in d["sensors"].items() for g, v in s.items()]
    sensors = list(d["sensors"])
    fig, axes = plt.subplots(len(sensors), 1, figsize=(9, 2.6 * len(sensors)), sharex=True)
    for ax, sensor in zip(axes, sensors):
        gens = list(d["sensors"][sensor])
        for i, (c, lab) in enumerate(zip(configs, labels)):
            ax.bar([x + (i - 1) * 0.27 for x in range(len(gens))],
                   [d["sensors"][sensor][g][c] for g in gens], 0.27, label=lab)
        ax.set_title(f"{sensor} sensor")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("top-1")
        ax.set_xticks(range(len(gens)), gens, rotation=30, ha="right")
    axes[0].legend(ncol=3, fontsize=8)
    fig.tight_layout()
    path = tmp / "exp61_prediction_ablation.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return (table(["Sensor", "Generator"] + labels, rows) + "\n\n"
            + figure("", path))


def exp62() -> str:
    d = load(LATEST / "exp62_reject_option.json")
    rows = []
    for sensor, s in d["sensors"].items():
        for key, lab in (("bank", "OTS bank"), ("chow_at_matched_abstention",
                                                "Classifier with reject option")):
            v = s[key]
            rows.append([sensor, lab, num(v["oob_abstain_rate"]),
                         num(v["hard_false_id_rate"]), num(v["in_bank_accuracy"])])
    return table(["Sensor", "Method", "Out-of-bank abstention", "Hard false-ID",
                  "In-bank accuracy"], rows)


def exp63() -> str:
    d = load(LATEST / "exp63_prediction_calibration.json")
    return table(["Sensor", "Calibration error (ECE)", "Mean confidence", "Accuracy"],
                 [[k, num(v["ece"]), num(v["overall_confidence"]), num(v["overall_accuracy"])]
                  for k, v in d["sensors"].items()])


def exp64() -> str:
    d = load(LATEST / "exp64_robustness.json")
    a = table(["True P_d", "Assumed P_d", "Top-1", "Coverage", "Mean set size"],
              [[num(r["true_p_d"], 2), num(r["assumed_p_d"], 2), num(r["top1"]),
                num(r["coverage"]), num(r["mean_set_size"], 2)]
               for r in d["panelA_mismatch"]])
    b = d["panelB_bursty"]
    return a + "\n\nBursty (Gilbert-Elliott) sensor against independent losses:\n\n" + table(
        ["Loss model", "Top-1", "Coverage"],
        [[k, num(b[k]["top1"]), num(b[k]["coverage"])] for k in ("iid", "bursty")])


def exp65() -> str:
    d = load(LATEST / "exp65_channel_scaling.json")
    out = []
    for kind in ("identification", "prediction"):
        cells = {M: v[kind] for M, v in d["by_M"].items()}
        first = next(iter(cells.values()))
        rows = []
        for gen, val in first.items():
            keys = [k for k, x in val.items() if isinstance(x, (int, float))] \
                if isinstance(val, dict) else [None]
            for k in keys:
                rows.append([gen if k is None else f"{gen}: {k}"]
                            + [num(c[gen] if k is None else c[gen][k]) for c in cells.values()])
        out.append(f"{kind.capitalize()}:\n\n"
                   + table(["Generator"] + [f"M = {M}" for M in cells], rows))
    return "\n\n".join(out)


def exp66() -> str:
    d = load(LATEST / "exp66_h0_floor_sweep.json")
    rows = [[sensor, num(r["floor"], 3), num(r["hard_false_id_rate"]),
             num(r["oob_abstain_rate"]), num(r["in_bank_accuracy"])]
            for sensor, s in d["sensors"].items() for r in s["rows"]]
    return (f"Deployed floor: {d['meta']['deployed_floor']}.\n\n" + table(
        ["Sensor", "H0 floor", "Hard false-ID", "Out-of-bank abstention",
         "In-bank accuracy"], rows))


def exp67() -> str:
    d = load(LATEST / "exp67_model_converse.json")
    e = d["efficiency"]
    rows = [[num(r["delta"], 3), num(r["mean_tau"], 2), num(r["bound"], 2),
             num(r["efficiency"], 2)] for r in d["panelA_delta"]["rows"]]
    return (f"Measured hops are {e['min']:.2f} to {e['max']:.2f} times the bound "
            f"(mean {e['mean']:.2f}).\n\n"
            + table(["delta", "Measured mean hops", "Lower bound", "Ratio"], rows))


# --------------------------------------------------------------- real data
def real_data_chapter(tmp: Path) -> str:
    md = subprocess.run(
        ["pandoc", str(ROOT / "docs/reports/OTS_real_data_results.docx"), "-t",
         "markdown", f"--extract-media={tmp / 'real'}"],
        check=True, capture_output=True, text=True).stdout
    body = md[md.index("\n# 1. Summary"):md.index("\n# Appendix A")]
    return re.sub(r"(?m)^(#+) ", lambda m: "#" + m[1] + " ", body)


# ---------------------------------------------------------------- assembly
def meth(n: str, start: str, figs: list[str]) -> str:
    return block(n, RECORDED, clean(section(METH, start)), figs)


def build(tmp: Path) -> str:
    ch = []
    add = ch.append

    add("# 1. Headline results")
    add(clean(section("WORK_SUMMARY.md", "3. Headline results"), 2))
    add(figure("real_data_headline"))
    add("**How to read this document.** Each section says where its numbers come from. "
        "Most were recorded by the session that ran the experiment, at different dates and "
        "on that branch's code. exp60-exp67 were re-run for this document. The chapter on "
        "recorded radio links is the consolidated real-data report, which re-ran exp44-exp52 "
        "on one code base.")

    add("# 2. Identifying the hop generator")
    for title, key, fig in [
        ("exp1: hops to identify against detection probability", "5.1 Hops", "exp1_hops_vs_pd"),
        ("exp2: accuracy and false identification against false alarms", "5.2 Accuracy", "exp2_accuracy_vs_pfa"),
        ("exp3: method comparison", "5.3 Method", "exp3_method_comparison"),
        ("exp4: none of the above", "5.4 The none", "exp4_none_of_the_above"),
        ("exp5: stale bank", "5.5 The stale", "exp5_stale_bank"),
        ("exp6: gap-robust recovery", "5.6 Gap", "exp6_bm_vs_filtered"),
        ("exp7: sensor-awareness ablation", "5.7 Sensor", "exp7_sensor_ablation"),
        ("exp9: the anytime false-identification bound", "5.9 The anytime", "exp9_eprocess_bound"),
        ("exp10: posterior calibration", "5.10 Posterior", "exp10_calibration"),
        ("exp11: stopping-time law", "5.11 The stopping", "exp11_stopping_law"),
        ("exp12: full bank coverage", "5.12 Full", "exp12_full_bank_confusion"),
        ("exp13: large-scale coverage", "5.13 Large", "exp13_coverage"),
        ("exp21: lower bound on hops to identify", "5.20 A lower", "exp21_identification_converse"),
    ]:
        add(meth(title, key, [fig]))
    add(block("exp22: identification baselines", "Data of the conference paper.", exp22()))

    add("# 3. Predicting the next channel")
    add(meth("exp8: next-hop prediction", "5.8 Next-hop", ["exp8_nexthop"]))
    add(block("exp14: next channel, including new algorithms",
              "Re-run on the merged code after the branches were combined.",
              clean(section(METH, "5.14 Next-channel")), ["exp14_next_channel_prediction"]))
    add(meth("exp19: sequence types and hops to lock", "5.18 Sequence", ["exp19_sequence_coverage"]))
    add(block("exp23: external prediction baselines", "Data of the conference paper.", exp23()))

    add("# 4. Confidence, jamming and cost")
    add(meth("exp15: regime-switch recovery", "5.15 Regime", ["exp15_regime_switch"]))
    add(meth("exp16: multi-tone power allocation", "5.16 Multi-tone", ["exp16_allocation"]))
    add(meth("exp17: feasibility map", "5.17 The feasibility", ["exp17_feasibility"]))
    add(meth("exp20: conformal next-channel sets", "5.19 Conformal", ["exp20_conformal_sets"]))
    add(block("exp24: hops denied against tone budget", "Data of the conference paper.", exp24())
        + "\n\n" + figure("", PAPER / "figures/fig_denial.png"))
    add(block("exp25: compute time", "Data of the conference paper.", exp25()))
    add(meth("exp41: online calibrators", "5.21 Online", ["exp41_online_conformal"]))

    add("# 5. Switching transmitters")
    add(block("exp18: following a transmitter that switches",
              "Re-run on the merged code after the branches were combined.",
              clean(section(README, "Findings (`exp18`")), ["exp18_switch_tracking"]))
    add(block("exp57: is the tracker worth its cost?", RECORDED,
              clean(section(README, "Is the tracker worth its cost?")), ["exp57_switch_baselines"]))
    add(block("exp58 and exp59: noisy feedback and rule ablation", RECORDED,
              clean(section(LOG, "Switch baselines at matched ARL")),
              ["exp58_noisy_feedback", "exp59_rule_ablation"]))

    add("# 6. Adaptive and hostile adversaries")
    add(block("exp26 and exp27: evasion and deception", RECORDED,
              clean(section(METH, "7. Closed-loop adversary")), ["exp26_evasion", "exp27_deception"]))
    add(block("exp28 and exp29: exploitability and the learned jammer", RECORDED,
              clean(section(README, "Learned adversaries, a learned jammer")),
              ["exp28_psro_exploitability", "exp29_rl_jammer"]))
    add(block("exp30 to exp34: neural expert, allocator, probing, learned hoppers, sorting",
              RECORDED, clean(section(README, "Deep-learning components")),
              ["exp30_neural_expert", "exp31_allocator_exact", "exp32_active_probing",
               "exp33_rl_adversaries", "exp34_emitter_sorting"]))
    add(block("exp39: identifying the learning rule", RECORDED,
              clean(section(README, "Learning-rule identification")), ["exp39_learner_identification"]))
    add(block("exp40: inverse game", RECORDED,
              clean(section(README, "Inverse game")), ["exp40_inverse_game"]))
    add(meth("exp42: differential privacy (negative result)", "5.22 A differentially", ["exp42_private_hopper"]))
    add(meth("exp43: propose, verify, mix", "5.23 Propose", ["exp43_propose_verify_mix"]))

    add("# 7. Theory checks, scaling and statistics")
    add(block("exp35 to exp38", RECORDED,
              clean(section(README, "Theory, grounding, classical deinterleaving")),
              ["exp35_theory_checks", "exp36_scaling", "exp37_headline_statistics",
               "exp38_sensitivity"]))

    add("# 8. Censored feedback (exp68 to exp70)")
    add(block("Censoring-as-measurement, observability floor and tone spend", RECORDED,
              clean(section(README, "Censoring-as-measurement")),
              ["exp68_cam", "exp69_tone_spend", "exp70_robust_risk"]))

    add("# 9. Recorded radio links")
    add("*The sections below are the consolidated real-data report "
        "(docs/reports/OTS_real_data_results.docx). Its section numbers are its own.*")
    add(real_data_chapter(tmp))
    add(block("exp45 and exp46: the two DJI links in detail", RECORDED,
              clean(section(METH, "5.24 A real drone")) + "\n\n"
              + clean(section(METH, "5.25 A second")),
              ["exp45_real_mavic3pro", "exp46_real_phantom3"]))
    add(block("exp53 and exp54: LoRaWAN and classic Bluetooth", RECORDED,
              clean(section(README, "Real LoRaWAN and classic Bluetooth")),
              ["exp53_lorawan_loed", "exp54_bluetooth_rusins"]))
    add(block("exp55: leaving the protocol expert out", RECORDED,
              clean(section(README, "Improving the results, honestly"))))
    add(block("exp56: unknown channel count", RECORDED,
              clean(section(METH, "5.26 Searching")), ["exp56_channel_count"]))

    add("# 10. Runs made for this document (exp60 to exp67)")
    add(block("exp60: timing jitter",
              "The table is the recorded one; the figure is from the re-run.",
              clean(section(LOG, "Timing-jitter tolerance")))
        + "\n\n" + figure("", LATEST / "exp60_jitter.png"))
    add(block("exp61: who predicts the new algorithms", RERUN, exp61(tmp)))
    for n, title, fn, stem in [
        ("62", "reject-option baseline", exp62, "reject_option"),
        ("63", "calibration of the next-hop forecast", exp63, "prediction_calibration"),
        ("64", "wrong and bursty sensor", exp64, "robustness"),
        ("65", "scaling the channel set", exp65, "channel_scaling"),
        ("66", "sweeping the H0 floor", exp66, "h0_floor_sweep"),
        ("67", "model-based converse", exp67, "model_converse"),
    ]:
        add(block(f"exp{n}: {title}", RERUN, fn())
            + "\n\n" + figure("", LATEST / f"exp{n}_{stem}.png"))

    add("# 11. Limits")
    add(clean(section("WORK_SUMMARY.md", "10. Limits and open items"), 2)
        .replace("The merged experiments were checked with short runs, not their full runs.",
                 "Apart from exp14, exp18 and exp60-exp67, the results here were not re-run "
                 "at full settings after the branches were merged."))
    index = []
    for part in ch:
        for line in part.split("\n"):
            if line.startswith("# "):
                index.append(f"\n**{line[2:]}**\n")
            elif re.match(r"## exp\d", line):
                index.append(f"- {line[3:]}")
    return "# Contents\n" + "\n".join(index) + "\n\n" + "\n\n".join(ch) + "\n"


# ------------------------------------------------------------------ styling
def style_docx(path: Path) -> None:
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt

    doc = Document(str(path))
    for s in doc.sections:
        s.page_width, s.page_height = Inches(8.27), Inches(11.69)
        s.left_margin = s.right_margin = Inches(0.75)
        s.top_margin = s.bottom_margin = Inches(0.75)
    for t in doc.tables:
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), "4")
            e.set(qn("w:color"), "999999")
            borders.append(e)
        t._tbl.tblPr.append(borders)
        size = Pt(7) if len(t.columns) > 6 else Pt(8.5)
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.size = size
    for shape in doc.inline_shapes:
        if shape.width > Inches(6.6):
            ratio = Inches(6.6) / shape.width
            shape.width, shape.height = Inches(6.6), int(shape.height * ratio)
    doc.save(str(path))


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        src = tmp / "report.md"
        src.write_text(build(tmp))
        subprocess.run(
            ["pandoc", str(src), "-o", str(OUT),
             "-M", "title=OTS: all experimental results",
             "-M", "subtitle=exp1 to exp70, with tables and graphs"],
            check=True)
    style_docx(OUT)
    print(f"wrote {OUT}")
    if shutil.which("soffice"):
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir",
                        str(OUT.parent), str(OUT)], check=True, capture_output=True)
        print(f"wrote {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()

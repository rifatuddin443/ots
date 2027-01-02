"""LaTeX tables for Paper A, generated from the result JSONs (no hand-copied numbers).

Writes docs/paper/paperA/tables/tab_arms.tex (exp68 panel A), tab_cs.tex (confidence
sequences), tab_robust.tex (exp70) and tab_tones.tex (exp69) when the inputs exist.

    python -m experiments.paperA_tables
"""

from __future__ import annotations

import json
from pathlib import Path

RES = Path("results")
OUT = Path("docs/paper/paperA/tables")
ARMS = ["ideal (no blanking)", "naive", "look-through 1/5", "IPW (est. propensity)",
        "DR (est. propensity)", "IPW (sensor propensity)", "CaM"]
ARM_TEX = {"ideal (no blanking)": "Ideal (no blanking)", "naive": "Naive (clean labels)",
           "look-through 1/5": "Look-through 1/5", "IPW (est. propensity)": "IPW, est.\\ prop.",
           "DR (est. propensity)": "DR, est.\\ prop.",
           "IPW (sensor propensity)": "IPW, sensor prop.", "CaM": "\\textbf{CaM}"}
GEN_TEX = {"lfsr": "LFSR", "markov": "Markov", "csprng": "CSPRNG",
           "reactive lfsr": "React.\\ LFSR"}


def _load(n):
    p = RES / f"{n}.json"
    return json.loads(p.read_text()) if p.exists() else None


def tab_arms(J) -> str:
    A = J["panelA"]["results"]
    gens = list(A["typical"])
    n = J["meta"]["n_seeds"]
    hw = {k: max((r[k + "_ci"][1] - r[k + "_ci"][0]) / 2 for s in ("typical", "contested")
                 for g in gens for r in A[s][g].values()) for k in ("denied_frac", "set_size")}
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Full-stream results under binary self-blanking (exp68, panel A; "
             rf"$M=16$, $\alpha=0.1$, {J['meta']['window']} slots, {n} seeds per cell). "
             r"Each entry is denial / mean tones; for every arm except look-through, "
             r"denial equals coverage. The largest 95\% bootstrap half-width in the "
             rf"table is {hw['denied_frac']:.3f} for denial and {hw['set_size']:.1f} "
             r"tones (all intervals in the supplementary material).}",
             r"\label{tab:arms}", r"\setlength{\tabcolsep}{3.2pt}", r"\footnotesize",
             r"\begin{tabular}{l" + "c" * (2 * len(gens)) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{{len(gens)}}}{{c}}{{{s} sensor "
                                rf"$(\Pd,\Pfa)=({J['panelA']['sensors'][s][0]},"
                                rf"{J['panelA']['sensors'][s][1]})$}}"
                                for s in ("typical", "contested")) + r" \\",
             r"\cmidrule(lr){2-" + str(1 + len(gens)) + r"}\cmidrule(lr){"
             + str(2 + len(gens)) + "-" + str(1 + 2 * len(gens)) + "}",
             "Arm & " + " & ".join(GEN_TEX[g] for g in gens) * 1 + " & "
             + " & ".join(GEN_TEX[g] for g in gens) + r" \\", r"\midrule"]
    for arm in ARMS:
        cells = []
        for s in ("typical", "contested"):
            for g in gens:
                r = A[s][g][arm]
                cells.append(f"{r['denied_frac']:.3f} / {r['set_size']:.1f}")
        lines.append(ARM_TEX[arm] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def tab_cs(J) -> str:
    A = J["panelA"]["results"]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Anytime upper confidence bounds ($\delta=0.05$) on the running "
             r"full-stream miss rate after the last slot, CaM arm (exp68, panel A; mean "
             r"over seeds). Neither sequence was violated at any slot in any run.}",
             r"\label{tab:cs}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{llccc}", r"\toprule",
             r"Sensor & Hopper & True miss & Thm.~\ref{thm:coverage}(ii) & (ii') \\",
             r"\midrule"]
    for s in A:
        for g in A[s]:
            r = A[s][g]["CaM"]
            assert r["cam_cs_violated"] == 0 and r["cam_cs_real_violated"] == 0
            lines.append(f"{s} & {GEN_TEX[g]} & {r['cam_true_miss']:.3f} & "
                         f"{r['cam_bound_final']:.3f} & {r['cam_bound_real_final']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def tab_robust(J) -> str:
    R = J["results"]
    truths = list(R)
    arms = list(R[truths[0]]["markov"])
    short = {"CaM nominal": "Nominal", "CaM robust (additive)": "Additive",
             "CaM robust (corner)": "\\textbf{Corner}", "look-through 1/5": "Look-thr."}
    gens = list(R[truths[0]])
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Robust risk control (exp70): coverage / mean tones when the true "
             r"sensor differs from the nominal $(0.80,0.020)$; the box is "
             rf"$\Pd\in[{J['meta']['box'][0][0]},{J['meta']['box'][0][1]}]$, "
             rf"$\Pfa\in[{J['meta']['box'][1][0]},{J['meta']['box'][1][1]}]$; "
             rf"{J['meta']['n_seeds']} seeds. Look-through denial is $0.8\times$ its "
             r"coverage. $\dagger$: confidence sequence violated in more than 5\% of runs.}",
             r"\label{tab:robust}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{l" + "cccc" * len(gens) + "}", r"\toprule",
             "True $(\\Pd,\\Pfa)$ & " + " & ".join(
                 rf"\multicolumn{{4}}{{c}}{{{GEN_TEX.get(g, g)}}}" for g in gens) + r" \\",
             " & " + " & ".join(" & ".join(short[a] for a in arms) for _ in gens) + r" \\",
             r"\midrule"]
    for t in truths:
        cells = []
        for g in gens:
            for a in arms:
                r = R[t][g][a]
                dag = r"$^\dagger$" if r.get("cam_cs_violated", 0) > 0.05 else ""
                cells.append(f"{r['coverage']:.2f}/{r['set_size']:.1f}{dag}")
        label = t.split(" (")[0] + " (" + t.split(" (")[1]
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def tab_tones(J) -> str:
    R = J["conditions"]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Tone spend against the Theorem~\ref{thm:tones} floor (exp69; "
             rf"$M={J['meta']['M']}$, $T={J['meta']['T']}$, {J['meta']['n_seeds']} seeds): "
             r"mean set size and its ratio to the floor at the realised miss rate.}",
             r"\label{tab:tones}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lccccc}", r"\toprule",
             r"Hopper & Floor & Oracle & ratio & OTS & ratio \\", r"\midrule"]
    for k, m in R.items():
        o, p = m["oracle law + ACI"], m["OTS predictor + ACI"]
        lines.append(f"{k.replace('<->', '$\\leftrightarrow$')} & {o['floor']:.2f} & "
                     f"{o['set_size']:.2f} & {o['ratio_to_floor']:.2f} & "
                     f"{p['set_size']:.2f} & {p['ratio_to_floor']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    J68, J69, J70 = _load("exp68_cam"), _load("exp69_tone_spend"), _load("exp70_robust_risk")
    for name, fn, J in (("tab_arms", tab_arms, J68), ("tab_cs", tab_cs, J68),
                        ("tab_robust", tab_robust, J70), ("tab_tones", tab_tones, J69)):
        if J is None:
            print(f"skip {name}")
            continue
        (OUT / f"{name}.tex").write_text(fn(J))
        print(f"wrote {OUT / name}.tex")


if __name__ == "__main__":
    main()

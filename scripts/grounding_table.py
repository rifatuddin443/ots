"""Write the parameter-provenance table (LaTeX for the paper, Markdown for the docs).

Every simulator parameter is listed with its range, its source tag
(``calibrated:<dataset>`` / ``derived:<dataset>`` / ``assumed``) and how it was
obtained, regenerated from :data:`fhew.datagen.GROUNDING` -- which in turn is
recomputed from the vendored RFUAV table -- so the paper can never drift from the data.

    python -m scripts.grounding_table
"""

from __future__ import annotations

from pathlib import Path

from fhew.datagen import GROUNDING
from fhew.grounding import CITATION, calibrated_ranges, pd_range

ROWS = [
    ("n_channels", "Hop-set size $M$", "non-overlapping channels = ISM band / FHSBW"),
    ("hop_rate_hz", "Hop rate (Hz)", "1000 / hop period (FHSDC, or FHSDT+FHSDC)"),
    ("dwell_ms", "Dwell (ms)", "FHSDT"),
    ("pattern_period_hops", "Pattern period (hops)", "FHSPP / hop period"),
    ("snr_db", "Capture SNR (dB)", "reference SNR"),
    ("p_d", "$P_d$", "energy-detector ROC, RFUAV TBP, $-20..20$ dB"),
    ("p_fa", "$P_{fa}$ (per channel)", "CFAR design point"),
    ("window_slots", "Window (slots)", "scenario"),
    ("lfsr_length", "LFSR length", "recce prior"),
    ("weak_keyspace", "Weak-seed keyspace", "recce prior"),
]


def _rng(e: dict) -> str:
    if "range" in e:
        a, b = e["range"]
        fmt = (lambda x: f"{x:g}")
        s = f"{fmt(a)}--{fmt(b)}"
        if "median" in e:
            s += f" (med.\\ {fmt(e['median'])})"
        return s
    return f"{e.get('value')}"


def latex() -> str:
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Parameter provenance. \emph{calibrated}: range measured in "
             r"RFUAV~\cite{rfuav} (Table~4, 37 models); \emph{derived}: computed from RFUAV "
             r"parameters through the stated model; \emph{assumed}: no public data.}",
             r"\label{tab:grounding}", r"\setlength{\tabcolsep}{3pt}", r"\footnotesize",
             r"\begin{tabular}{@{}llll@{}}", r"\toprule",
             r"Parameter & Range & Source & Obtained from \\", r"\midrule"]
    for key, label, how in ROWS:
        e = GROUNDING[key]
        src = e["source"].replace("calibrated:", "calib.\\ ").replace("derived:", "derived ")
        lines.append(f"{label} & {_rng(e)} & {src} & {how} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def markdown() -> str:
    c = calibrated_ranges()
    pdr = pd_range()["tbp_p10"]["by_pfa"]
    out = ["# Parameter provenance (grounding)", "",
           f"Source: {CITATION} (vendored as `data/rfuav_table4.csv`, provenance in "
           "`data/rfuav_table4.source.json`). Regenerate with "
           "`python -m scripts.grounding_table`.", "",
           "| Parameter | Range | Source | Obtained from | Note |",
           "|---|---|---|---|---|"]
    for key, label, how in ROWS:
        e = GROUNDING[key]
        out.append(f"| {label.replace('$', '')} | {_rng(e).replace(chr(92), '')} | "
                   f"`{e['source']}` | {how.replace('$', '')} | {e.get('note', '')} |")
    out += ["", "## What the dataset says", "",
            f"- Dwell (FHSDT) spans {c['dwell_ms']['min']:g}-{c['dwell_ms']['max']:g} ms over "
            f"{c['n_models']} models (median {c['dwell_ms']['median']:g} ms).",
            f"- Hop rate spans {c['hop_rate_hz']['min']:.0f}-{c['hop_rate_hz']['max']:.0f} Hz "
            f"(median {c['hop_rate_hz']['median']:.0f} Hz) across both readings of FHSDC; "
            f"{c['n_models_dc_less_than_dt']} model has FHSDC < FHSDT, so FHSDC cannot always "
            "be the hop period.",
            f"- Non-overlapping hop channels: {c['n_channels_nonoverlap']['min']:.0f}-"
            f"{c['n_channels_nonoverlap']['max']:.0f} (median "
            f"{c['n_channels_nonoverlap']['median']:.0f}); M = 16 sits at the median.",
            f"- Hop patterns repeat within {c['pattern_period_hops']['min']:.1f}-"
            f"{c['pattern_period_hops']['max']:.1f} hops (median "
            f"{c['pattern_period_hops']['median']:.1f}); "
            f"{c['n_models_no_clear_pattern']} models show no clear period -- short periodic "
            "patterns are inside the rule-search expert's 64-lag coverage.",
            f"- Energy detector at the 10th-percentile time-bandwidth product, P_fa = 0.01: "
            f"P_d = 0.5 at {pdr['0.01']['snr_db_for_pd_0.5']:.1f} dB and 0.9 at "
            f"{pdr['0.01']['snr_db_for_pd_0.9']:.1f} dB, so the simulated P_d in [0.5, 1] "
            "corresponds to operating SNRs above about -12.5 dB.",
            "", "Not grounded (no public data): engagement window, LFSR length, weak-seed "
            "keyspace."]
    return "\n".join(out) + "\n"


def main() -> None:
    tex = Path("docs/paper/ieee/table_grounding.tex")
    tex.write_text(latex())
    md = Path("docs/grounding.md")
    md.write_text(markdown())
    print(f"wrote {tex} and {md}")


if __name__ == "__main__":
    main()

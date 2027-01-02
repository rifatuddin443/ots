"""Paper A statistics: CIs and paired, Holm-corrected comparisons against CaM.

Reads ``results/exp68_cam.json`` and ``results/exp70_robust_risk.json`` (per-seed
values are stored as ``<metric>_raw`` by :func:`experiments.cam_jobs.mean_rows`; all
arms of one cell run on the same seeds, so comparisons are paired) and writes
``reports/paperA/stats_exp68.md``, ``stats_exp70.md`` and ``paperA_stats.json``.

Per cell (sensor x hopper, or true sensor x hopper) and per baseline arm, two paired
tests against CaM: mean tones (``set_size``) and the coverage shortfall
``max(0, 1 - alpha - coverage)``. One Holm family per experiment and metric.

    python -m experiments.paperA_stats
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fhew.stats import holm, paired_test

RES = Path("results")
OUT = Path("reports/paperA")
ALPHA = 0.1


def _raw(row: dict, key: str) -> np.ndarray:
    return np.asarray(row[key + "_raw"], dtype=float)


def _shortfall(row):
    return np.maximum(0.0, (1 - ALPHA) - _raw(row, "coverage"))


def compare(cells: dict, ref: str) -> list[dict]:
    """``cells[(a, b)][arm] -> row``; returns one record per (cell, arm, metric)."""
    recs = []
    for key, arms in cells.items():
        if ref not in arms:
            continue
        R = arms[ref]
        for arm, row in arms.items():
            if arm == ref or "set_size_raw" not in row:
                continue
            for metric, fn in (("tones", lambda r: _raw(r, "set_size")),
                               ("shortfall", _shortfall)):
                a, b = fn(row), fn(R)
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() < 3:
                    continue
                t = paired_test(a[ok], b[ok])
                recs.append({"cell": " / ".join(key), "arm": arm, "metric": metric, **t})
    for metric in ("tones", "shortfall"):
        idx = [i for i, r in enumerate(recs) if r["metric"] == metric]
        adj = holm([recs[i]["p_bootstrap"] for i in idx])
        for i, p in zip(idx, adj):
            recs[i]["p_holm"] = p
    return recs


def _fmt_ci(row, k):
    ci = row.get(k + "_ci", [float("nan")] * 2)
    return f"{row[k]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def table(cells: dict, arms: list[str], extra=()) -> str:
    lines = ["| cell | arm | coverage [95% CI] | worst-50 cov. | tones [95% CI] | denial |"
             + "".join(f" {e} |" for e in extra),
             "|---|---|---|---|---|---|" + "---|" * len(extra)]
    for key, A in cells.items():
        for arm in arms:
            if arm not in A:
                continue
            r = A[arm]
            ex = "".join(f" {r.get(e, float('nan')):.3f} |" for e in extra)
            lines.append(f"| {' / '.join(key)} | {arm} | {_fmt_ci(r, 'coverage')} | "
                         f"{r['worst_window_coverage']:.3f} | {_fmt_ci(r, 'set_size')} | "
                         f"{r['denied_frac']:.3f} |" + ex)
    return "\n".join(lines)


def tests_md(recs: list[dict]) -> str:
    lines = ["| cell | arm vs CaM | metric | diff (arm - CaM) [95% CI] | p (Holm) |",
             "|---|---|---|---|---|"]
    for r in recs:
        lines.append(f"| {r['cell']} | {r['arm']} | {r['metric']} | {r['diff']:+.3f} "
                     f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['p_holm']:.4f} |")
    return "\n".join(lines)


def exp68() -> tuple[str, dict]:
    J = json.loads((RES / "exp68_cam.json").read_text())
    A = J["panelA"]["results"]
    cells = {(s, g): A[s][g] for s in A for g in A[s]}
    arms = list(next(iter(cells.values())))
    recs = compare(cells, "CaM")
    cs_rows = []
    for (s, g), arms_ in cells.items():
        r = arms_["CaM"]
        cs_rows.append(f"| {s} / {g} | {r['cam_true_miss']:.3f} | {r['cam_bound_final']:.3f}"
                       f" | {r.get('cam_bound_real_final', float('nan')):.3f} | "
                       f"{r['cam_cs_violated']:.2f} | "
                       f"{r.get('cam_cs_real_violated', float('nan')):.2f} |")
    md = [f"# exp68 panel A: {J['meta']['n_seeds']} seeds, window {J['meta']['window']}",
          "", table(cells, arms), "",
          "## Confidence sequences (CaM arm): final bound on the running miss rate",
          "", "| cell | true miss | worst-case (Thm 11 ii) | realised (Thm 11 ii') | "
          "viol. ii | viol. ii' |", "|---|---|---|---|---|---|", *cs_rows, "",
          "## Paired tests against CaM (Holm within metric)", "", tests_md(recs)]
    return "\n".join(md), {"panelA_tests": recs}


def exp70() -> tuple[str, dict]:
    J = json.loads((RES / "exp70_robust_risk.json").read_text())
    R = J["results"]
    cells = {(t, g): R[t][g] for t in R for g in R[t]}
    arms = list(next(iter(cells.values())))
    recs = compare(cells, "CaM robust (corner)")
    md = [f"# exp70: {J['meta']['n_seeds']} seeds, window {J['meta']['window']}, "
          f"box {J['meta']['box']}", "",
          table(cells, arms, extra=("cam_cs_violated",)), "",
          "## Paired tests against CaM robust (corner) (Holm within metric)", "",
          tests_md(recs).replace("vs CaM", "vs corner")]
    return "\n".join(md), {"tests": recs}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    allj = {}
    for name, fn in (("exp68", exp68), ("exp70", exp70)):
        try:
            md, js = fn()
        except FileNotFoundError as e:
            print(f"skip {name}: {e}")
            continue
        (OUT / f"stats_{name}.md").write_text(md + "\n")
        allj[name] = js
        print(f"wrote {OUT / f'stats_{name}.md'}")
    (OUT / "paperA_stats.json").write_text(json.dumps(allj, indent=1))


if __name__ == "__main__":
    main()

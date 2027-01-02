"""Paper B, task B2: one table of every real-data result (exp44 to exp55).

Reads whichever of ``results/exp44_*.json`` ... ``results/exp55_*.json`` exist (and, for the
experiments that need Zenodo data, the copies in ``docs/reports/data/`` from an earlier run,
flagged as such) and writes one table:

* rows: dataset x condition x protocol (``cold start``: every method runs online from
  nothing; ``train-then-predict``: networks are trained on labelled hops and every method is
  scored on the same later hops);
* columns: number of links, OTS mean top-1 with a bootstrap 95% CI over links
  (:func:`fhew.stats.mean_ci`), the best training-free baseline and the best trained network
  (each the single method with the highest mean over the row's links, so chosen after the
  fact, which favours the baseline), paired tests of OTS against each over links
  (:func:`fhew.stats.paired_test`), Holm-corrected over the whole table
  (:func:`fhew.stats.holm`), and chance.

The two single-radio datasets (exp45 Mavic 3 Pro, exp46 Phantom 3) have one link, so a CI over
links does not exist; their rows use the experiment's own resampling unit (12-slot cycles,
0.1 s stretches) and its own paired tests, and say so in ``unit``.

Outputs: ``results/paperB_unified_table.json``, ``results/paperB_unified_table.csv`` and
``docs/paperB/tables/unified.tex`` (booktabs). Re-runnable: a missing JSON becomes a row
marked ``missing`` and the rest is built as usual.

Usage::

    python -m experiments.paperB_tables
"""

from __future__ import annotations

import csv
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from fhew.stats import holm, mean_ci, paired_test

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
EARLIER = ROOT / "docs" / "reports" / "data"
TIMING = RESULTS / "paperB_logs" / "timing.txt"
CODE_VERSION = RESULTS / "paperB_logs" / "code_version.txt"
OUT_JSON = RESULTS / "paperB_unified_table.json"
OUT_CSV = RESULTS / "paperB_unified_table.csv"
OUT_TEX = ROOT / "docs" / "paperB" / "tables" / "unified.tex"

NETS = ("tcn", "tcn_gru", "cnn_lstm", "cnn_attention", "transformer")
#: experiments that the B1 driver (scripts/paperB_rerun.sh) re-runs
RERUN = ("exp44", "exp45", "exp46", "exp47", "exp48", "exp49")
#: experiments without a baseline comparison (not table rows; listed in the notes)
NOT_ROWS = {"exp52": "share-rate ablation of OTS only (no baseline)",
            "exp55": "OTS with/without the published-protocol expert (oracle ablation, "
                     "no baseline)"}
STEMS = {"exp44": "exp44_rfuav", "exp45": "exp45_real_mavic3pro",
         "exp46": "exp46_real_phantom3", "exp47": "exp47_tampere_recordings",
         "exp48": "exp48_recorded_like_hoppers", "exp49": "exp49_tampere_literature",
         "exp50": "exp50_ble_insectt", "exp51": "exp51_tsch_logatec",
         "exp52": "exp52_share_rate", "exp53": "exp53_lorawan_loed",
         "exp54": "exp54_bluetooth_rusins", "exp55": "exp55_leave_one_protocol_out"}


# ----------------------------------------------------------------------------- loading
def _rerun_windows(path: Path = TIMING) -> dict:
    """exp -> (start, end) datetimes of a successful B1 re-run, from timing.txt."""
    out: dict = {}
    if not path.exists():
        return out
    starts = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\[(\S+)\] (start|end) (exp\d+)_\S*(?: rc=(\d+))?", line)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        if m.group(2) == "start":
            starts[m.group(3)] = t
        elif m.group(4) == "0" and m.group(3) in starts:
            out[m.group(3)] = (starts[m.group(3)], t)
    return out


def locate(exp: str, results: Path = RESULTS, earlier: Path = EARLIER) -> dict:
    """Where an experiment's JSON is and which code version produced it."""
    stem = STEMS[exp]
    win = _rerun_windows(results / "paperB_logs" / "timing.txt")
    commit = (results / "paperB_logs" / "code_version.txt")
    commit = commit.read_text().split()[0] if commit.exists() else None
    p = results / f"{stem}.json"
    if p.exists():
        mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
        if exp in win and win[exp][0] <= mtime:
            version = f"B1 re-run ({commit[:7] if commit else 'commit unknown'})"
        elif exp in RERUN:
            version = "results/ JSON not (yet) from the B1 re-run"
        else:
            version = "results/ JSON, not part of the B1 re-run"
        return {"path": p, "version": version, "mtime": mtime.isoformat(timespec="seconds")}
    q = earlier / f"{stem}.json"
    if q.exists():
        return {"path": q, "version": "earlier code version (docs/reports/data)",
                "mtime": None}
    return {"path": None, "version": "missing", "mtime": None}


def _top1(v) -> float:
    """A method's top-1 from any of the schemas used by exp44-exp54 (nan if absent)."""
    if v is None:
        return float("nan")
    if isinstance(v, (int, float)):
        return float(v)
    if "top1" in v:
        return _top1(v["top1"])
    if "mean" in v:
        return float(v["mean"])
    return float("nan")


# -------------------------------------------------------------------- per-experiment rows
def _row(dataset, exp, condition, protocol, per_link, free, trained, *, chance, unit="links",
         notes="", simulated=False, own=None):
    """A row spec: ``per_link`` is {link: {method: top1}} with OTS under ``"ots"``."""
    return {"dataset": dataset, "experiment": exp, "condition": condition, "protocol": protocol,
            "unit": unit, "per_link": per_link, "free": list(free), "trained": list(trained),
            "chance": chance, "notes": notes, "simulated": simulated, "own": own}


def rows_exp44(d: dict) -> list[dict]:
    models = {k: v for k, v in d["models"].items() if "sensors" in v}
    out = []
    for s in d["sensors"]:
        per = {n: {m: _top1(v["sensors"][s][m]) for m in
                   ("ots", "repeat", "ppm", "markov1", "stay", "occupancy")}
               for n, v in models.items()}
        chance = float(np.mean([v["sensors"][s]["chance"] for v in models.values()]))
        out.append(_row("RFUAV controllers", "exp44", s, "cold start", per,
                        ("repeat", "ppm", "markov1", "stay", "occupancy"), (), chance=chance,
                        notes="disjoint 120-slot engagements; OTS told rates estimated from "
                              "detection counts"))
        per = {n: {m: _top1(v["literature"]["sensors"][s].get(m)) for m in
                   ("ots", "ble_recovery", "repeat", "ppm", *NETS)}
               for n, v in models.items() if "literature" in v}
        out.append(_row("RFUAV controllers", "exp44", s, "train-then-predict", per,
                        ("ble_recovery", "repeat", "ppm"), NETS, chance=chance,
                        notes="nets trained on the first half (labels), all scored on the "
                              "second half"))
    return out


def rows_exp45(d: dict) -> list[dict]:
    nh, tests = d["next_hop"], d["tests"]
    free = [m for m in ("ppm", "ppm+oob", "markov1", "markov1+oob", "modal", "repeat12")
            if m in nh]
    trained = [m for m in ("tcn",) if m in nh]
    caps = list(nh["ots"]["per_capture"])
    per = {c: {m: nh[m]["per_capture"][c] for m in ["ots", *free, *trained]} for c in caps}
    own = {"ots": {"mean": nh["ots"]["top1"], "ci": nh["ots"]["ci"]}}
    for fam, ms in (("free", free), ("trained", trained)):
        if ms:
            b = max(ms, key=lambda m: nh[m]["top1"])
            t = tests.get(f"ots vs {b}")
            own[fam] = {"method": b, "mean": nh[b]["top1"], "ci": nh[b]["ci"], "test": t}
    return [_row("RFUAV DJI Mavic 3 Pro", "exp45", "as captured",
                 "cold start (TCN trained on the other capture)", per, free, trained,
                 chance=d["meta"]["chance"], unit="12-slot cycles (1 radio, 2 captures)",
                 notes="'repeat12' is told the 12-slot period", own=own)]


def rows_exp46(d: dict) -> list[dict]:
    nh, tests = d["next_hop"], d["tests"]
    out = []
    for lab in ("cold", "carry"):
        free = [m for m in ("ppm", "markov1", "modal", "same step") if f"{m} | {lab}" in nh]
        trained = [m for m in ("tcn",) if f"{m} | {lab}" in nh]
        own = {"ots": {"mean": nh[f"ots | {lab}"]["top1"], "ci": nh[f"ots | {lab}"]["ci"]}}
        for fam, ms in (("free", free), ("trained", trained)):
            if ms:
                b = max(ms, key=lambda m: nh[f"{m} | {lab}"]["top1"])
                own[fam] = {"method": b, "mean": nh[f"{b} | {lab}"]["top1"],
                            "ci": nh[f"{b} | {lab}"]["ci"],
                            "test": tests.get(f"ots vs {b} | {lab}")}
        per = {"DJI Phantom 3": {m: nh[f"{m} | {lab}"]["top1"] for m in ["ots", *free, *trained]}}
        proto = ("cold start (each 0.1 s stretch)" if lab == "cold" else
                 "state carried across stretches (TCN trained on other distances)")
        out.append(_row("DroneRFa DJI Phantom 3", "exp46", "as recorded", proto, per, free,
                        trained, chance=d["meta"]["chance"],
                        unit="0.1 s stretches (1 radio, 12 recordings)", own=own,
                        notes="'same step' knows the rule type (constant step mod 37)"))
    return out


def rows_exp47(d: dict) -> list[dict]:
    recs = d.get("recordings", [])
    if not recs:
        return []
    out = []
    per = {r["name"]: {m: _top1(r["measured"][m]) for m in
                       ("ots", "same_step", "ppm", "markov1", "unigram")} for r in recs}
    chance = float(np.mean([1.0 / r["M"] for r in recs]))
    out.append(_row("Tampere drone links", "exp47", "measured", "cold start", per,
                    ("same_step", "ppm", "markov1", "unigram"), (), chance=chance,
                    notes="sweep/cycle experts were added after a first look at these data"))
    for cond in d["meta"]["lossy"]:
        per = {r["name"]: {m: _top1(r["lossy"][cond][m]) for m in ("ots", "same_step", "ppm")}
               for r in recs}
        out.append(_row("Tampere drone links", "exp47", f"{cond} (simulated sensor)",
                        "cold start", per, ("same_step", "ppm"), (), chance=chance,
                        notes="recorded sequence through a simulated lossy sensor; mean "
                              "over sensor seeds"))
    return out


def rows_exp48(d: dict) -> list[dict]:
    out = []
    kinds, sensors = d["meta"]["kinds"], list(d["meta"]["sensors"])
    for s in sensors:
        cells = {k: d["cells"][f"{k}/{s}"] for k in kinds}
        per = {k: {m: _top1(c[m]["top1_late"]) for m in ("ots", "same_step", "ppm")}
               for k, c in cells.items()}
        out.append(_row("Simulated recorded-like hoppers", "exp48", s,
                        "cold start (scored on the 2nd half)", per, ("same_step", "ppm"), (),
                        chance=float(np.mean([c["chance"] for c in cells.values()])),
                        unit="hopper kinds (mean over episodes each)", simulated=True,
                        notes="simulated; one value per kind incl. the random control"))
    return out


def rows_exp49(d: dict) -> list[dict]:
    links = d.get("links", [])
    if not links:
        return []
    nets = d["meta"]["nets"]
    trained = [f"{n}/{p}" for n in nets for p in ("half", "sim", "tuned")]
    free = ("same_step", "ppm", "ble_recovery")
    out = []
    for cond in d["meta"]["conditions"]:
        per = {l["name"]: {m: _top1(l["conditions"][cond].get(m)) for m in
                           ("ots", *free, *trained)} for l in links}
        out.append(_row("Tampere drone links", "exp49", cond, "train-then-predict", per, free,
                        trained, chance=float(np.mean([1.0 / l["M"] for l in links])),
                        notes="nets: half = first half of the link, sim = simulated hoppers, "
                              "tuned = sim then half; all scored on the second half"))
    return out


def _generic_rows(d, exp, dataset, *, chance_meta=None, skip=("network",), sub=None):
    """exp50/51/53/54: ``results[link]`` with proposed/markov1/ppm, plus ``literature``."""
    out = []
    res = d.get("results", {})
    subs = [None] if sub is None else sub
    for s in subs:
        per, ch = {}, []
        for n, r in res.items():
            if n in skip:
                continue
            r = r if s is None else r.get(s)
            if r is None:
                continue
            per[n] = {"ots": _top1(r.get("proposed")), "markov1": _top1(r.get("markov1")),
                      "ppm": _top1(r.get("ppm"))}
            ch.append(r.get("chance", chance_meta))
        if per:
            ch = [c for c in ch if c is not None]
            out.append(_row(dataset, exp, s or "as recorded", "cold start", per,
                            ("markov1", "ppm"), (),
                            chance=float(np.mean(ch)) if ch else float("nan"),
                            notes="the fitted published protocol rule (an oracle) is left out"))
    lit = d.get("literature", {}).get("results", {})
    if lit:
        free = [m for m in ("ble_recovery", "ppm", "markov1")
                if any(isinstance(v, dict) and v.get(m) for v in lit.values())]
        per = {n: {m: _top1(v.get(m)) for m in ("ots", *free, *NETS)}
               for n, v in lit.items() if n not in skip and isinstance(v, dict)}
        chance = chance_meta
        if chance is None:
            cs = [res[n].get("chance") for n in per if n in res and isinstance(res[n], dict)]
            cs = [c for c in cs if c is not None]
            chance = float(np.mean(cs)) if cs else float("nan")
        out.append(_row(dataset, exp, "as recorded", "train-then-predict", per, free, NETS,
                        chance=chance, notes="segments: nets trained on the first half, all "
                                             "scored on the second half"))
    return out


def rows_exp50(d):
    return _generic_rows(d, "exp50", "InSecTT BLE", sub=("ideal", "measured"))


def rows_exp51(d):
    return _generic_rows(d, "exp51", "LOG-a-TEC 6TiSCH nodes",
                         chance_meta=d.get("meta", {}).get("chance"))


def rows_exp53(d):
    return _generic_rows(d, "exp53", "LoED LoRaWAN devices")


def rows_exp54(d):
    return _generic_rows(d, "exp54", "Rusins classic Bluetooth piconets",
                         chance_meta=d.get("meta", {}).get("chance"))


BUILDERS = {"exp44": rows_exp44, "exp45": rows_exp45, "exp46": rows_exp46,
            "exp47": rows_exp47, "exp48": rows_exp48, "exp49": rows_exp49,
            "exp50": rows_exp50, "exp51": rows_exp51, "exp53": rows_exp53,
            "exp54": rows_exp54}
DATASET = {"exp44": "RFUAV controllers", "exp45": "RFUAV DJI Mavic 3 Pro",
           "exp46": "DroneRFa DJI Phantom 3", "exp47": "Tampere drone links",
           "exp48": "Simulated recorded-like hoppers", "exp49": "Tampere drone links",
           "exp50": "InSecTT BLE", "exp51": "LOG-a-TEC 6TiSCH nodes",
           "exp53": "LoED LoRaWAN devices", "exp54": "Rusins classic Bluetooth piconets"}


def collect(results: Path = RESULTS, earlier: Path = EARLIER) -> tuple[list[dict], dict]:
    """Row specs of every experiment whose JSON exists, and where each came from."""
    specs, sources = [], {}
    for exp, build in BUILDERS.items():
        loc = locate(exp, results, earlier)
        sources[exp] = {"path": str(loc["path"]) if loc["path"] else None,
                        "version": loc["version"], "mtime": loc["mtime"]}
        if loc["path"] is None:
            specs.append({"dataset": DATASET[exp], "experiment": exp, "missing": True,
                          "version": "missing"})
            continue
        try:
            rows = build(json.loads(Path(loc["path"]).read_text()))
        except (KeyError, TypeError, ValueError) as e:     # a schema this code does not know
            sources[exp]["error"] = f"{type(e).__name__}: {e}"
            specs.append({"dataset": DATASET[exp], "experiment": exp, "missing": True,
                          "version": f"unreadable ({type(e).__name__})"})
            continue
        for r in rows:
            r["version"] = loc["version"]
        specs += rows
    for exp, why in NOT_ROWS.items():
        sources[exp] = {**{k: (str(v) if isinstance(v, Path) else v)
                           for k, v in locate(exp, results, earlier).items()},
                        "not_a_row": why}
    return specs, sources


# ------------------------------------------------------------------------ the table itself
def _best(per_link: dict, methods) -> str | None:
    """The method with the highest mean top-1 over the links that have it everywhere."""
    ok = [m for m in methods
          if all(np.isfinite(per_link[n].get(m, np.nan)) for n in per_link)]
    if not ok:
        return None
    return max(ok, key=lambda m: np.mean([per_link[n][m] for n in per_link]))


def _cell(per_link, m) -> dict:
    return mean_ci([per_link[n][m] for n in per_link])


def build_row(spec: dict) -> dict:
    """One table row from a row spec (OTS, best of each family, paired tests)."""
    if spec.get("missing"):
        return {k: spec[k] for k in ("dataset", "experiment", "version")} | {"missing": True}
    per = {n: v for n, v in spec["per_link"].items() if np.isfinite(v.get("ots", np.nan))}
    row = {k: spec[k] for k in ("dataset", "experiment", "condition", "protocol", "unit",
                                "chance", "notes", "simulated", "version")}
    row["n_links"] = len(per)
    own = spec.get("own")
    if own:                                   # single radio: the experiment's own statistics
        row["ots"] = {"mean": own["ots"]["mean"], "ci": own["ots"]["ci"], "n": None}
        for fam in ("free", "trained"):
            o = own.get(fam)
            if o is None:
                row[fam] = None
                continue
            t = o.get("test") or {}
            row[fam] = {"method": o["method"], "mean": o["mean"], "ci": o["ci"],
                        "diff": t.get("diff"), "diff_ci": t.get("ci"),
                        "p": t.get("p_bootstrap"), "p_wilcoxon": t.get("p_wilcoxon"),
                        "n_pairs": t.get("n")}
        return row
    row["ots"] = _cell(per, "ots") if per else None
    for fam in ("free", "trained"):
        b = _best(per, spec[fam]) if per else None
        if b is None:
            row[fam] = None
            continue
        a = [per[n]["ots"] for n in per]
        c = [per[n][b] for n in per]
        cell = _cell(per, b)
        row[fam] = {"method": b, "mean": cell["mean"], "ci": cell["ci"],
                    # per-link best of the family (an oracle choice; reported, not tested)
                    "per_link_best_mean": float(np.mean(
                        [max(per[n][m] for m in spec[fam] if np.isfinite(per[n].get(m, np.nan)))
                         for n in per]))}
        if len(per) >= 2:
            t = paired_test(a, c)
            row[fam].update({"diff": t["diff"], "diff_ci": t["ci"], "p": t["p_bootstrap"],
                             "p_wilcoxon": t["p_wilcoxon"], "n_pairs": t["n"]})
        else:
            row[fam].update({"diff": float(np.mean(a) - np.mean(c)), "diff_ci": None,
                             "p": None, "p_wilcoxon": None, "n_pairs": len(per)})
    return row


def build_table(specs: list[dict]) -> list[dict]:
    """All rows, with Holm-adjusted p-values over every test in the table."""
    rows = [build_row(s) for s in specs]
    refs = [(i, f) for i, r in enumerate(rows) if not r.get("missing")
            for f in ("free", "trained") if r.get(f) and r[f].get("p") is not None
            and np.isfinite(r[f]["p"])]
    adj = holm([rows[i][f]["p"] for i, f in refs]) if refs else []
    for (i, f), p in zip(refs, adj):
        rows[i][f]["p_holm"] = p
    for r in rows:
        for f in ("free", "trained"):
            if r.get(f) is not None and "p_holm" not in r[f]:
                r[f]["p_holm"] = None
    return rows


# ------------------------------------------------------------------------------ outputs
def _fmt_ci(c: dict | None) -> str:
    if not c:
        return ""
    ci = c.get("ci")
    if ci is None or any(v is None or not np.isfinite(v) for v in ci):
        return f"{c['mean']:.3f}"
    return f"{c['mean']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def _fmt_p(p) -> str:
    if p is None or (isinstance(p, float) and not np.isfinite(p)):
        return ""
    return f"{p:.2g}" if p >= 1e-3 else "<0.001"


CSV_COLS = ("dataset", "experiment", "condition", "protocol", "unit", "n_links", "chance",
            "ots", "free_method", "free", "ots_minus_free", "p_free_holm", "trained_method",
            "trained", "ots_minus_trained", "p_trained_holm", "version", "notes")


def to_flat(r: dict) -> dict:
    if r.get("missing"):
        return {"dataset": r["dataset"], "experiment": r["experiment"], "version": r["version"]}
    out = {k: r.get(k) for k in ("dataset", "experiment", "condition", "protocol", "unit",
                                 "n_links", "version", "notes")}
    out["chance"] = f"{r['chance']:.3f}" if r.get("chance") is not None and \
        np.isfinite(r["chance"]) else ""
    out["ots"] = _fmt_ci(r.get("ots"))
    for f in ("free", "trained"):
        c = r.get(f)
        out[f"{f}_method"] = c["method"] if c else ""
        out[f] = _fmt_ci(c)
        out[f"ots_minus_{f}"] = "" if not c or c.get("diff") is None else f"{c['diff']:+.3f}"
        out[f"p_{f}_holm"] = "" if not c else _fmt_p(c.get("p_holm"))
    return out


def write_csv(rows, path: Path = OUT_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, CSV_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: to_flat(r).get(k, "") for k in CSV_COLS})
    return path


def _tex(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def _tex_cell(c: dict | None, *, p=None, diff=None) -> str:
    if not c:
        return "--"
    txt = _fmt_ci(c).replace("[", "{\\footnotesize[").replace("]", "]}")
    return txt


def to_latex(rows, path: Path = OUT_TEX) -> Path:
    """Booktabs table: one line per row; missing datasets as a spanning line."""
    def star(c):
        if not c or c.get("p_holm") is None:
            return ""
        return "$^{*}$" if c["p_holm"] < 0.05 else ""

    lines = [r"% generated by experiments/paperB_tables.py -- do not edit by hand",
             r"\begin{table*}[t]", r"\centering", r"\scriptsize",
             r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}llllrrlllll@{}}", r"\toprule",
             r"Dataset & Exp. & Condition & Protocol & $n$ & Chance & OTS top-1 [95\% CI] & "
             r"Best training-free & $\Delta$ & Best trained net & $\Delta$ \\", r"\midrule"]
    prev = None
    for r in rows:
        if prev is not None and r["dataset"] != prev:
            lines.append(r"\addlinespace")
        prev = r["dataset"]
        if r.get("missing"):
            lines.append(f"{_tex(r['dataset'])} & {r['experiment']} & "
                         r"\multicolumn{9}{l}{\emph{" + _tex(r["version"]) + r"}} \\")
            continue
        flag = ""
        if "earlier" in r["version"]:
            flag = r"$^{\dagger}$"
        elif "B1" not in r["version"]:
            flag = r"$^{\ddagger}$"
        n = r["n_links"] if not r.get("ots", {}).get("n", 1) is None else "1"
        cells = []
        for f in ("free", "trained"):
            c = r.get(f)
            if not c:
                cells += ["--", "--"]
                continue
            d = "" if c.get("diff") is None else f"{c['diff']:+.3f}{star(c)}"
            cells += [f"{_tex(c['method'])} {_tex_cell(c)}", d]
        chance = f"{r['chance']:.3f}" if r.get("chance") is not None and \
            np.isfinite(r["chance"]) else "--"
        lines.append(" & ".join([_tex(r["dataset"]) + flag, r["experiment"],
                                 _tex(r["condition"]), _tex(r["protocol"]), str(n), chance,
                                 _tex_cell(r.get("ots")), *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Next-hop top-1 of OTS against the best training-free baseline and "
              r"the best trained network (each the single method with the highest mean over "
              r"the row's links). Intervals: bootstrap 95\% CI over links, or over the "
              r"experiment's own unit for the single-radio rows ($n=1$). $\Delta$: mean "
              r"paired difference OTS minus baseline; $^{*}$: Holm-adjusted $p<0.05$ over "
              r"every test in the table (paired bootstrap). $^{\dagger}$: earlier code "
              r"version; $^{\ddagger}$: not from the single-version re-run.}",
              r"\label{tab:unified}", r"\end{table*}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main(argv=None) -> dict:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--earlier", type=Path, default=EARLIER)
    args = ap.parse_args(argv)
    specs, sources = collect(args.results, args.earlier)
    rows = build_table(specs)
    out = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "sources": sources, "rows": rows,
           "n_tests_holm": sum(1 for r in rows for f in ("free", "trained")
                               if r.get(f) and r[f].get("p_holm") is not None),
           "definitions": {
               "best": "single method with the highest mean top-1 over the row's links "
                       "(post hoc, favours the baseline); per_link_best_mean is the oracle "
                       "per-link maximum, reported only",
               "p": "paired bootstrap over links (fhew.stats.paired_test), Holm over the "
                    "whole table; single-radio rows use the experiment's own paired test",
               "excluded_methods": "OTS variants (ots_design, id_only, monitor, tracker, "
                                   "OTS with another M) and protocol oracles (rule, "
                                   "ble_follower) are not baselines"}}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(_clean(out), indent=1))
    write_csv(rows)
    to_latex(rows)
    for exp, s in sources.items():
        print(f"  {exp}: {s['version']}" + (f"  [{s['not_a_row']}]" if "not_a_row" in s else "")
              + (f"  ERROR {s['error']}" if "error" in s else ""))
    for r in rows:
        f = to_flat(r)
        if r.get("missing"):
            print(f"{f['dataset'][:28]:28s} {f['experiment']}  -- {f['version']}")
            continue
        print(f"{f['dataset'][:28]:28s} {f['experiment']} {str(f['condition'])[:22]:22s} "
              f"{str(f['protocol'])[:20]:20s} n={f['n_links']:<3} OTS {f['ots']:24s} "
              f"free {f['free_method']}:{f['ots_minus_free']} p={f['p_free_holm']}  "
              f"net {f['trained_method']}:{f['ots_minus_trained']} p={f['p_trained_holm']}")
    print(f"wrote {OUT_JSON}, {OUT_CSV}, {OUT_TEX}")
    return out


if __name__ == "__main__":
    main()

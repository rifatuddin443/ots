"""Paper B, task B3: how hard are the real hoppers, and does OTS's margin grow with difficulty?

The objection this answers: "these hoppers are trivial; anything works". Every descriptor
is computed from the *reference* hop sequence alone (no predictor, no detections), for every
real link with a reference stream in the repository:

* RFUAV controllers (``data/rfuav_hops/*.json.gz``, loader of exp44);
* the RFUAV DJI Mavic 3 Pro captures (``data/rfuav_mavic3pro_hops.csv``, :mod:`fhew.realdata`);
* the DroneRFa DJI Phantom 3 (``data/dronerfa_phantom3_hops.csv``), pooled over the twelve
  scored recordings, since exp46 reports one pooled score for the radio;
* the Tampere drone links (``data/tampere/hops/*.hops.json``, loader of exp47).

Descriptors (``describe``):

* ``h0``, ``h1``, ``h2`` -- empirical conditional entropy (bits) of the next hop given the
  previous k = 0, 1, 2 hops, over windows of k+1 consecutive non-empty slots that do not cross
  a gap between recordings, with the Miller-Madow correction
  ``H_MM(X|C) = H_ML(X|C) + (K_joint - K_context) / (2 N ln 2)``, where K counts the observed
  (non-zero) cells. ``*_norm`` divides by log2 M. Miller-Madow removes the first-order
  bias only; with N hops and M^k contexts, ``h2`` of a short, high-entropy link is still
  biased low (``n_per_context`` says how thin the counts are). ``h1_shuffled_norm`` and
  ``h2_shuffled_norm`` are the same estimator on the link's slots in random order (mean of
  20 permutations): when h_k is close to it, the link is too short for order-k entropy to
  show structure at all (the Tampere links: 50-200 hops on 32-45 channels);
* ``step_entropy`` -- Miller-Madow entropy of the step (x_{t+1} - x_t) mod M;
* ``rule_*`` -- a sliding-window exact-rule oracle on the clean reference: at each hop, fit
  on the previous ``RULE_WINDOW`` slots the exact rules a designer would try first (affine
  x -> a x + c mod M, which includes the constant step; repeat with period P <= 64) and
  predict with the first that fits every pair in the window. ``rule_break_rate`` is the
  share of hops on which a rule that fitted the whole window fails (the table/rule change
  rate); ``rule_hit`` the share of all hops it gets right; ``rule_coverage`` the share with
  any fitting rule;
* ``pattern_breaks_per_100`` -- exp44's :func:`pattern_breaks` (where the reference stops
  repeating its own best-lag table), per 100 hops; ``period``/``period_match`` its best lag;
* ``min_period`` -- the smallest lag P at which at least 90% of the valid pairs (x_t, x_{t+P})
  agree (None if no lag up to 256 does);
* ``hops`` (non-empty slots), ``slots``, ``empty_fraction``, ``M``, ``channels_used``.

The join (``join``) reads the re-run JSONs that exist (exp44-exp47, exp49), per link and
condition, and takes OTS top-1 minus the per-link best training-free baseline (cold start)
and minus the per-link best trained network (train-then-predict). ``correlate`` gives the
Spearman correlation of each margin with each descriptor and a bootstrap 95% CI over links.
exp71 (simulated 2026-27 FH families) is a separate stress panel: its sequences are redrawn
with the experiment's own seeds to compute the same descriptors, against OTS top-1 and the
first-order oracle ceiling stored in its JSON (exp71 has no baselines).

The primary descriptor (fixed before the join was run) is ``rule_miss`` = 1 - ``rule_hit``:
it needs no more data than a window of 16 slots, unlike the order-k entropies. The others are
secondary, Holm-corrected within each panel.

Outputs ``results/paperB_difficulty.json`` and ``results/figures/paperB_difficulty.png``.
Re-runnable: a missing JSON is skipped and listed under ``skipped``.

Usage::

    python -m experiments.paperB_difficulty
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_JSON = RESULTS / "paperB_difficulty.json"
OUT_FIG = RESULTS / "figures" / "paperB_difficulty.png"
RULE_WINDOW, RULE_MIN_PAIRS, MAX_PERIOD = 16, 6, 64
#: conditions of the different experiments, grouped by how clean the sensor is
COND_GROUP = {"captured": "as recorded", "measured": "as recorded", "native": "as recorded",
              "cold": "as recorded", "carry": "as recorded",
              "noisy": "noisy", "light": "noisy",
              "very_noisy": "very noisy", "contested": "very noisy"}
PRIMARY = "rule_miss"
#: difficulty bands on PRIMARY (set after exp47's links had been seen: see the notes)
BANDS = (("easy (<0.2)", -np.inf, 0.2), ("medium (0.2-0.8)", 0.2, 0.8),
         ("hard (>=0.8)", 0.8, np.inf))
DESCRIPTORS = ("rule_miss", "rule_break_rate", "step_entropy_norm", "h0_norm", "h1_norm",
               "h2_norm", "pattern_breaks_per_100", "empty_fraction", "log_hops")
XLABEL = {"rule_miss": "difficulty: 1 - exact-rule oracle hit rate (clean reference)",
          "h1_norm": "difficulty: $H(X_t\\,|\\,X_{t-1})/\\log_2 M$ (Miller-Madow)"}


# ============================================================== pure descriptor functions
def _segments(x) -> list[np.ndarray]:
    """A sequence or a list of sequences -> list of int arrays (-1 = empty slot)."""
    if isinstance(x, np.ndarray) and x.ndim == 1:
        return [x.astype(int)]
    if len(x) and np.isscalar(x[0]):
        return [np.asarray(x, dtype=int)]
    return [np.asarray(s, dtype=int) for s in x]


def _h(counts) -> float:
    c = np.asarray(list(counts), dtype=float)
    c = c[c > 0]
    if c.size == 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def cond_entropy(seqs, k: int, *, correction: str = "miller_madow",
                 M: int | None = None) -> dict:
    """H(X_t | X_{t-k}..X_{t-1}) in bits from the empirical counts.

    Only windows of k+1 consecutive non-empty slots within one segment count. With
    ``correction="miller_madow"`` the bias term (K_joint - K_context) / (2 N ln 2) is added
    (K = number of observed cells). The result is clipped to [0, log2 M] when M is given.
    """
    joint, ctx = Counter(), Counter()
    for s in _segments(seqs):
        for t in range(k, len(s)):
            w = s[t - k:t + 1]
            if (w >= 0).all():
                key = tuple(int(v) for v in w)
                joint[key] += 1
                ctx[key[:-1]] += 1
    n = sum(joint.values())
    if n == 0:
        return {"h": float("nan"), "h_ml": float("nan"), "n": 0, "k_joint": 0, "k_context": 0}
    h_ml = _h(joint.values()) - _h(ctx.values())
    h = h_ml
    if correction == "miller_madow":
        h += (len(joint) - len(ctx)) / (2 * n * math.log(2))
    elif correction not in (None, "none"):
        raise ValueError(correction)
    hi = math.log2(M) if M else float("inf")
    return {"h": float(min(max(h, 0.0), hi)), "h_ml": float(max(h_ml, 0.0)), "n": int(n),
            "k_joint": len(joint), "k_context": len(ctx)}


def step_entropy(seqs, M: int) -> dict:
    """Miller-Madow entropy (bits) of (x_{t+1} - x_t) mod M over consecutive valid pairs."""
    steps = []
    for s in _segments(seqs):
        ok = (s[1:] >= 0) & (s[:-1] >= 0)
        steps += ((s[1:] - s[:-1]) % M)[ok].tolist()
    return cond_entropy([np.asarray(steps)], 0, M=M) | {"distinct": len(set(steps))}


def min_period(seqs, *, thresh: float = 0.9, max_lag: int = 256, min_pairs: int = 10):
    """Smallest lag P with >= ``thresh`` agreement of valid (x_t, x_{t+P}) within segments."""
    segs = _segments(seqs)
    for P in range(1, max_lag + 1):
        agree = n = 0
        for s in segs:
            if len(s) <= P:
                continue
            ok = (s[P:] >= 0) & (s[:-P] >= 0)
            n += int(ok.sum())
            agree += int((s[P:] == s[:-P])[ok].sum())
        if n >= max(min_pairs, P) and agree / n >= thresh:
            return P
    return None


def _fit_rule(s: np.ndarray, t: int, M: int, window: int, min_pairs: int,
              max_period: int):
    """Prediction of s[t] by the first exact rule that fits every pair of the window."""
    lo = max(0, t - window)
    a0, b0 = s[lo:t - 1], s[lo + 1:t]
    ok = (a0 >= 0) & (b0 >= 0)
    a0, b0 = a0[ok], b0[ok]
    prev = s[t - 1]
    if len(a0) >= min_pairs and prev >= 0:
        A = np.arange(1, M)
        c = (b0[0] - A * a0[0]) % M
        fits = ((A[:, None] * a0[None, :] + c[:, None]) % M == b0[None, :]).all(axis=1)
        if fits.any():
            i = int(np.argmax(fits))
            return int((A[i] * prev + c[i]) % M), "affine"
    for P in range(1, min(max_period, t) + 1):
        if s[t - P] < 0:
            continue
        idx = np.arange(max(lo, P), t)
        x, y = s[idx], s[idx - P]
        ok = (x >= 0) & (y >= 0)
        if ok.sum() >= min_pairs and (x[ok] == y[ok]).all():
            return int(s[t - P]), "period"
    return None, None


def rule_stats(seqs, M: int, *, window: int = RULE_WINDOW, min_pairs: int = RULE_MIN_PAIRS,
               max_period: int = MAX_PERIOD) -> dict:
    """Sliding-window exact-rule oracle on the clean reference (see the module docstring)."""
    scored = covered = right = 0
    kinds = Counter()
    for s in _segments(seqs):
        for t in range(1, len(s)):
            if s[t] < 0:
                continue
            scored += 1
            pred, kind = _fit_rule(s, t, M, window, min_pairs, max_period)
            if pred is None:
                continue
            covered += 1
            kinds[kind] += 1
            right += int(pred == s[t])
    if scored == 0:
        return {"rule_hit": float("nan"), "rule_coverage": float("nan"),
                "rule_break_rate": float("nan"), "rule_kinds": {}}
    return {"rule_hit": right / scored, "rule_coverage": covered / scored,
            "rule_break_rate": (covered - right) / covered if covered else float("nan"),
            "rule_kinds": dict(kinds)}


def describe(seqs, M: int, *, breaks: bool = True, n_shuffles: int = 20) -> dict:
    """Every difficulty descriptor of one link's reference sequence(s)."""
    segs = _segments(seqs)
    allx = np.concatenate(segs) if segs else np.array([], int)
    hops = int((allx >= 0).sum())
    out = {"M": int(M), "slots": int(allx.size), "hops": hops,
           "empty_fraction": float((allx < 0).mean()) if allx.size else float("nan"),
           "channels_used": int(len(set(allx[allx >= 0].tolist()))), "segments": len(segs),
           "log_hops": float(np.log10(max(hops, 1)))}
    for k in (0, 1, 2):
        e = cond_entropy(segs, k, M=M)
        out[f"h{k}"], out[f"h{k}_ml"] = e["h"], e["h_ml"]
        out[f"h{k}_norm"] = e["h"] / math.log2(M)
        out[f"h{k}_n_per_context"] = e["n"] / max(e["k_context"], 1)
        if k and n_shuffles:
            # the same estimator on the same slots in random order: what the sample size
            # alone gives. h_k close to its shuffle value means no order-k structure was
            # measurable, not that the link is random.
            rng = np.random.default_rng(k)
            sh = [cond_entropy([rng.permutation(s) for s in segs], k, M=M)["h"]
                  for _ in range(n_shuffles)]
            out[f"h{k}_shuffled_norm"] = float(np.mean(sh)) / math.log2(M)
    st = step_entropy(segs, M)
    out["step_entropy"], out["step_entropy_norm"] = st["h"], st["h"] / math.log2(M)
    out["distinct_steps"] = st["distinct"]
    out.update(rule_stats(segs, M))
    out["rule_miss"] = 1.0 - out["rule_hit"] if np.isfinite(out["rule_hit"]) else float("nan")
    out["min_period"] = min_period(segs)
    out["period"] = out["period_match"] = None
    out["pattern_breaks_per_100"] = float("nan")
    if breaks and len(segs) == 1:
        from experiments.exp44_rfuav import pattern_breaks
        pb = pattern_breaks(segs[0])
        out["period"], out["period_match"] = pb["period"], pb["match"]
        if pb["period"] is not None:
            out["pattern_breaks_per_100"] = 100.0 * len(pb["breaks"]) / max(hops, 1)
    return out


def spearman_ci(x, y, *, n_boot: int = 4000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Spearman rho, its asymptotic p-value and a percentile bootstrap CI over the pairs."""
    from scipy import stats

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = int(x.size)
    if n < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"rho": float("nan"), "p": float("nan"), "ci": [float("nan")] * 2, "n": n}
    r = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if np.ptp(x[i]) == 0 or np.ptp(y[i]) == 0:
            continue
        boots.append(stats.spearmanr(x[i], y[i]).statistic)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2]) if boots else (np.nan, np.nan)
    return {"rho": float(r.statistic), "p": float(r.pvalue), "ci": [float(lo), float(hi)],
            "n": n}


# ==================================================================== reference streams
def reference_links() -> list[dict]:
    """Every real link with a reference hop stream: dataset, link, M, segments."""
    links = []
    from experiments.exp44_rfuav import load_records
    for r in load_records():
        if "excluded" in r or "true" not in r:
            links.append({"dataset": "rfuav", "link": r["model"], "excluded": r.get("excluded")})
            continue
        links.append({"dataset": "rfuav", "link": r["model"], "M": int(r["M"]),
                      "segments": [np.asarray(r["true"], int)]})
    from fhew.realdata import N_CHANNELS, PHANTOM3, load_captures, load_stretches
    for name, cap in load_captures().items():
        links.append({"dataset": "mavic3pro", "link": name, "M": N_CHANNELS,
                      "segments": [np.asarray(cap.truth, int)]})
    from experiments.exp46_real_phantom3 import SETUP
    st = load_stretches()
    segs = [np.asarray(s.truth, int) for n, ss in st.items() if n != SETUP for s in ss]
    links.append({"dataset": "phantom3", "link": "DJI Phantom 3", "M": PHANTOM3.n_channels,
                  "segments": segs, "recordings": [n for n in st if n != SETUP]})
    from experiments.exp47_tampere_recordings import load_hops
    for rec in load_hops(ROOT / "data" / "tampere" / "hops"):
        links.append({"dataset": "tampere", "link": rec.name, "M": int(rec.M),
                      "segments": [np.asarray(rec.reference(), int)],
                      "problems": rec.problems()})
    return links


# ============================================================================ the join
def _load(stem: str):
    p = RESULTS / f"{stem}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _v(x):
    from experiments.paperB_tables import _top1
    return _top1(x)


def _best(d: dict, methods) -> tuple[str | None, float]:
    vals = {m: _v(d.get(m)) for m in methods}
    vals = {m: v for m, v in vals.items() if np.isfinite(v)}
    if not vals:
        return None, float("nan")
    m = max(vals, key=vals.get)
    return m, vals[m]


def _entry(out, dataset, link, exp, cond, protocol, ots, fam, best):
    m, v = best
    if m is None or not np.isfinite(ots):
        return
    out.append({"dataset": dataset, "link": link, "experiment": exp, "condition": cond,
                "group": COND_GROUP.get(cond.split()[0], cond), "protocol": protocol,
                "family": fam, "ots": float(ots), "best_method": m, "best": float(v),
                "margin": float(ots - v)})


def join() -> tuple[list[dict], dict]:
    """Per link x condition x protocol: OTS, per-link best baseline of a family, margin."""
    from experiments.paperB_tables import NETS
    rows, skipped = [], {}
    try:
        d = _load("exp44_rfuav")
        if d is None:
            skipped["exp44"] = "results/exp44_rfuav.json not there yet"
        else:
            for n, v in d["models"].items():
                for s, c in v.get("sensors", {}).items():
                    _entry(rows, "rfuav", n, "exp44", s, "cold start", _v(c["ots"]), "free",
                           _best(c, ("repeat", "ppm", "markov1", "stay", "occupancy")))
                for s, c in v.get("literature", {}).get("sensors", {}).items():
                    _entry(rows, "rfuav", n, "exp44", s, "train-then-predict", _v(c["ots"]),
                           "trained", _best(c, NETS))
                    _entry(rows, "rfuav", n, "exp44", s, "train-then-predict", _v(c["ots"]),
                           "free", _best(c, ("ble_recovery", "repeat", "ppm")))
    except (KeyError, TypeError, ValueError, IndexError) as e:   # unknown schema
        rows[:] = [r for r in rows if r["experiment"] != "exp44"]
        skipped["exp44"] = f"schema not understood ({type(e).__name__}: {e})"
    try:
        d = _load("exp45_real_mavic3pro")
        if d is None:
            skipped["exp45"] = "results/exp45_real_mavic3pro.json not there yet"
        else:
            nh = d["next_hop"]
            for cap in nh["ots"]["per_capture"]:
                pc = {m: nh[m]["per_capture"][cap] for m in nh}
                _entry(rows, "mavic3pro", cap, "exp45", "native", "cold start", pc["ots"], "free",
                       _best(pc, ("ppm", "markov1", "modal", "repeat12")))
                _entry(rows, "mavic3pro", cap, "exp45", "native", "cold start (cross-capture "
                       "net)", pc["ots"], "trained", _best(pc, ("tcn",)))
    except (KeyError, TypeError, ValueError, IndexError) as e:   # unknown schema
        rows[:] = [r for r in rows if r["experiment"] != "exp45"]
        skipped["exp45"] = f"schema not understood ({type(e).__name__}: {e})"
    try:
        d = _load("exp46_real_phantom3")
        if d is None:
            skipped["exp46"] = "results/exp46_real_phantom3.json not there yet"
        else:
            nh = d["next_hop"]
            for lab in ("cold", "carry"):
                pc = {m.split(" | ")[0]: v["top1"] for m, v in nh.items() if m.endswith(f"| {lab}")}
                _entry(rows, "phantom3", "DJI Phantom 3", "exp46", lab, "cold start"
                       if lab == "cold" else "carry", pc.get("ots", np.nan), "free",
                       _best(pc, ("ppm", "markov1", "modal", "same step")))
                if lab == "carry":
                    _entry(rows, "phantom3", "DJI Phantom 3", "exp46", lab, "carry (net trained "
                           "on other distances)", pc.get("ots", np.nan), "trained",
                           _best(pc, ("tcn",)))
    except (KeyError, TypeError, ValueError, IndexError) as e:   # unknown schema
        rows[:] = [r for r in rows if r["experiment"] != "exp46"]
        skipped["exp46"] = f"schema not understood ({type(e).__name__}: {e})"
    try:
        d = _load("exp47_tampere_recordings")
        if d is None:
            skipped["exp47"] = "results/exp47_tampere_recordings.json not there yet"
        else:
            for r in d.get("recordings", []):
                _entry(rows, "tampere", r["name"], "exp47", "measured", "cold start",
                       _v(r["measured"]["ots"]), "free",
                       _best(r["measured"], ("same_step", "ppm", "markov1", "unigram")))
                for cond, c in r.get("lossy", {}).items():
                    _entry(rows, "tampere", r["name"], "exp47", cond, "cold start", _v(c["ots"]),
                           "free", _best(c, ("same_step", "ppm")))
    except (KeyError, TypeError, ValueError, IndexError) as e:   # unknown schema
        rows[:] = [r for r in rows if r["experiment"] != "exp47"]
        skipped["exp47"] = f"schema not understood ({type(e).__name__}: {e})"
    try:
        d = _load("exp49_tampere_literature")
        if d is None:
            skipped["exp49"] = "results/exp49_tampere_literature.json not there yet"
        else:
            nets = [f"{n}/{p}" for n in d["meta"]["nets"] for p in ("half", "sim", "tuned")]
            for link in d.get("links", []):
                for cond, c in link["conditions"].items():
                    _entry(rows, "tampere", link["name"], "exp49", cond, "train-then-predict",
                           _v(c["ots"]), "trained", _best(c, nets))
                    _entry(rows, "tampere", link["name"], "exp49", cond, "train-then-predict",
                           _v(c["ots"]), "free", _best(c, ("same_step", "ppm", "ble_recovery")))
    except (KeyError, TypeError, ValueError, IndexError) as e:   # unknown schema
        rows[:] = [r for r in rows if r["experiment"] != "exp49"]
        skipped["exp49"] = f"schema not understood ({type(e).__name__}: {e})"
    return rows, skipped


def pclass(r: dict) -> str:
    """Panel protocol: trained-net margins are pooled whatever the training protocol."""
    if r["family"] == "trained":
        return "trained nets"
    return "cold start" if r["protocol"].startswith("cold start") else r["protocol"]


def correlate(rows: list[dict], desc: dict) -> dict:
    """Spearman of margin (and of OTS, baseline) with each descriptor, per panel."""
    from fhew.stats import holm, mean_ci
    panels = {}
    keys = sorted({(r["group"], pclass(r), r["family"]) for r in rows})
    for g, proto, fam in keys:
        sel = [r for r in rows if (r["group"], pclass(r), r["family"]) == (g, proto, fam)
               and r["link"] in desc]
        if len(sel) < 4:
            continue
        name = f"{g} | {proto} | vs best {fam}"
        res = {"n_links": len(sel), "datasets": dict(Counter(r["dataset"] for r in sel)),
               "margin_mean": float(np.mean([r["margin"] for r in sel])), "by": {}}
        for dname in DESCRIPTORS:
            x = [desc[r["link"]].get(dname, np.nan) for r in sel]
            res["by"][dname] = {
                "margin": spearman_ci(x, [r["margin"] for r in sel]),
                "ots": spearman_ci(x, [r["ots"] for r in sel]),
                "baseline": spearman_ci(x, [r["best"] for r in sel])}
        # a monotone statistic misses an inverted U (ties at 1.0 on easy links, ties near
        # chance on random-looking ones), so the margin is also reported per difficulty band
        x = np.array([desc[r["link"]].get(PRIMARY, np.nan) for r in sel])
        m = np.array([r["margin"] for r in sel])
        res["bands"] = {}
        for lab, lo, hi in BANDS:
            k = (x >= lo) & (x < hi)
            res["bands"][lab] = {"n": int(k.sum()),
                                 "margin": mean_ci(m[k]) if k.any() else None,
                                 "ots": float(np.mean([r["ots"] for r, kk in zip(sel, k) if kk]))
                                 if k.any() else None,
                                 "baseline": float(np.mean([r["best"] for r, kk in zip(sel, k)
                                                            if kk])) if k.any() else None}
        ps = [res["by"][k]["margin"]["p"] for k in DESCRIPTORS]
        okp = [i for i, p in enumerate(ps) if np.isfinite(p)]
        adj = holm([ps[i] for i in okp]) if okp else []
        for i, a in zip(okp, adj):
            res["by"][DESCRIPTORS[i]]["margin"]["p_holm"] = a
        panels[name] = res
    return panels


# ============================================================================ stress: exp71
def stress_exp71(*, n_seeds: int | None = None) -> dict | None:
    d = _load("exp71_recent_fh_families")
    if d is None:
        return None
    from fhew.channels import ChannelSet
    from fhew.sensor import SensorModel
    from fhew.sim import make_episode
    meta = d["meta"]
    M, window = meta["M"], meta["window"]
    n_seeds = n_seeds or meta["n_seeds"]
    ch, sens = ChannelSet.of_size(M), SensorModel(p_d=0.95, p_fa=0.01)
    out = {"M": M, "window": window, "n_seeds": n_seeds, "families": {}}
    for gen in meta["generators"]:
        segs = []
        for s in range(n_seeds):
            seed = 710 + 13 * s                       # exp71's own episode seeds
            ep = make_episode(gen, ch, sens, window, np.random.default_rng(seed), seed=seed)
            segs.append(np.asarray(ep.true_channels, int))
        desc = describe(segs, M, breaks=False)
        out["families"][gen] = {
            "descriptors": desc, "oracle_top1": meta["oracle_top1_ceiling"].get(gen),
            "ots_top1": {s: d["sensors"][s][gen]["top1_default"] for s in d["sensors"]},
            "new_family": gen in meta.get("new_families", [])}
    return out


# ============================================================================== figure
DS_STYLE = {"rfuav": ("RFUAV controllers", "o"), "mavic3pro": ("Mavic 3 Pro captures", "D"),
            "phantom3": ("Phantom 3", "P"), "tampere": ("Tampere links", "s")}


def plot(rows, desc, stress, path: Path = OUT_FIG) -> Path:
    from experiments import style
    import matplotlib.pyplot as plt

    P = style.PALETTE
    gcol = {"as recorded": P["blue"], "noisy": P["orange"], "very noisy": P["vermillion"]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    titles = (("cold start", "free", "OTS minus best training-free baseline\n(cold start, "
                                     "per-link best)"),
              ("trained nets", "trained", "OTS minus best trained network\n"
                                          "(train-then-predict, per-link best)"))
    for ax, (proto, fam, title) in zip(axes[:2], titles):
        for r in rows:
            if r["family"] != fam or pclass(r) != proto or r["link"] not in desc:
                continue
            lab, mk = DS_STYLE[r["dataset"]]
            ax.scatter(desc[r["link"]][PRIMARY], r["margin"], marker=mk,
                       color=gcol.get(r["group"], P["grey"]), s=34, alpha=0.8,
                       edgecolor="white", linewidth=0.5)
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set_xlabel(XLABEL.get(PRIMARY, PRIMARY))
        ax.set_ylabel("top-1 margin")
        ax.set_title(title, loc="left", fontsize=10)
    hs = [plt.Line2D([], [], ls="", marker=mk, color="0.35", label=lab)
          for lab, mk in DS_STYLE.values()]
    hs += [plt.Line2D([], [], ls="", marker="o", color=c, label=g) for g, c in gcol.items()]
    axes[0].legend(handles=hs, fontsize=7.5, loc="best", ncol=2)
    if not rows:
        for ax in axes[:2]:
            ax.text(0.5, 0.5, "no re-run results yet", transform=ax.transAxes, ha="center")
    ax = axes[2]
    if stress:
        scol = {"strong": P["blue"], "typical": P["orange"], "contested": P["vermillion"]}
        for gen, f in stress["families"].items():
            x = f["descriptors"][PRIMARY]
            for s, v in f["ots_top1"].items():
                ax.scatter(x, v, color=scol.get(s, P["grey"]), s=36, zorder=3)
            if f["oracle_top1"] is not None:
                ax.scatter(x, f["oracle_top1"], marker="_", s=300, color="0.2", zorder=4)
            ax.annotate(gen, (x, max(f["ots_top1"].values())), xytext=(4, 4),
                        textcoords="offset points", fontsize=8)
        ax.axhline(1 / stress["M"], color=P["grey"], lw=0.8, ls=":")
        hs = [plt.Line2D([], [], ls="", marker="o", color=c, label=f"OTS, {s}")
              for s, c in scol.items()]
        hs.append(plt.Line2D([], [], ls="", marker="_", ms=14, color="0.2",
                             label="1st-order oracle ceiling"))
        ax.legend(handles=hs, fontsize=7.5, loc="upper right")
    ax.set_xlabel(XLABEL.get(PRIMARY, PRIMARY))
    ax.set_ylabel("OTS top-1 (exp71 has no baselines)")
    ax.set_title("Stress set: simulated 2026-27 FH families (exp71, M=16)", loc="left",
                 fontsize=10)
    fig.tight_layout()
    return style.save(fig, path)


def _clean(x):
    from experiments.paperB_tables import _clean as c
    return c(x)


def main(argv=None) -> dict:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    links = reference_links()
    desc, link_meta = {}, []
    for L in links:
        if "segments" not in L:
            link_meta.append({k: L[k] for k in ("dataset", "link", "excluded")})
            continue
        desc[L["link"]] = describe(L["segments"], L["M"], breaks=len(L["segments"]) == 1)
        link_meta.append({"dataset": L["dataset"], "link": L["link"],
                          "problems": L.get("problems", [])})
    rows, skipped = join()
    panels = correlate(rows, desc)
    stress = stress_exp71()
    if stress is None:
        skipped["exp71"] = "results/exp71_recent_fh_families.json not there"
    out = {"settings": {"rule_window": RULE_WINDOW, "rule_min_pairs": RULE_MIN_PAIRS,
                        "max_period": MAX_PERIOD, "primary_descriptor": PRIMARY,
                        "entropy_correction": "Miller-Madow (first-order bias only)",
                        "margin": "OTS top-1 minus the per-link best method of the family"},
           "links": link_meta, "descriptors": desc, "margins": rows, "correlations": panels,
           "stress_exp71": stress, "skipped": skipped}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(_clean(out), indent=1))
    fig = plot(rows, desc, stress)
    print(f"{'link':34s} {'M':>3s} {'hops':>5s} {'empty':>5s} {'H0n':>5s} {'H1n':>5s} "
          f"{'H2n':>5s} {'H1sh':>5s} {'Hstep':>5s} {'rbrk':>5s} {'rhit':>5s} {'Pmin':>5s}")
    for L in link_meta:
        if L["link"] not in desc:
            print(f"{L['link'][:34]:34s} excluded: {L.get('excluded')}")
            continue
        q = desc[L["link"]]
        print(f"{L['link'][:34]:34s} {q['M']:3d} {q['hops']:5d} {q['empty_fraction']:5.2f} "
              f"{q['h0_norm']:5.2f} {q['h1_norm']:5.2f} {q['h2_norm']:5.2f} "
              f"{q['h1_shuffled_norm']:5.2f} "
              f"{q['step_entropy_norm']:5.2f} {q['rule_break_rate']:5.2f} "
              f"{q['rule_hit']:5.2f} {str(q['min_period']):>5s}")
    for name, p in panels.items():
        b = p["by"][PRIMARY]["margin"]
        print(f"{name:55s} n={p['n_links']:2d} mean margin {p['margin_mean']:+.3f}  "
              f"rho({PRIMARY})={b['rho']:+.2f} [{b['ci'][0]:+.2f}, {b['ci'][1]:+.2f}]  "
              + "  ".join(f"{k.split()[0]} n={v['n']} {v['margin']['mean']:+.3f}"
                          for k, v in p["bands"].items() if v["n"]))
    if stress:
        for g, f in stress["families"].items():
            print(f"  exp71 {g:12s} H1n={f['descriptors']['h1_norm']:.2f} "
                  f"OTS={f['ots_top1']} oracle={f['oracle_top1']}")
    for k, v in skipped.items():
        print(f"  skipped {k}: {v}")
    print(f"wrote {OUT_JSON} and {fig}")
    return out


if __name__ == "__main__":
    main()

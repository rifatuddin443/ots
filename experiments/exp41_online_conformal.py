"""Experiment 41: which online calibrator, and what feedback it may trust.

The OTS ships two online calibrators -- ACI on the next-channel set (Proposition 1)
and CDT on the allocation knob ``lambda`` (Proposition 7) -- and the architecture
spec names the alternatives they should be compared against. This experiment runs
that comparison and one feedback pitfall the closed loop creates:

A. **Set calibrators under shift.** Five rules form a next-hop set from the *same*
   predictive trace and update on the *same* clean observed labels: the raw
   plug-in APS set (no calibration), split conformal (freeze the first 50 labels'
   score quantile), ACI (one step size), DtACI (Gibbs & Candès 2024: a grid of ACI
   experts mixed by exponential weights) and a strongly-adaptive SAOCP-style rule
   (Bhatnagar et al. 2023, simplified meta-learner -- see
   :mod:`fhew.online_conformal`). Streams: a stationary Markov hopper, a hard
   LFSR -> CSPRNG -> LFSR switch, and a rule-switching hopper (new rule every 40
   slots). Reported: long-run coverage, **worst 50-slot-window coverage** (what a
   regime switch damages) and mean set size (tones).
B. **Online CDT vs batch CRC on ``lambda``.** Batch conformal risk control
   (Angelopoulos et al.) picks ``lambda_hat`` on a calibration window of 100 clean
   labels and freezes it; CDT keeps stepping. Streams: stationary Markov,
   LFSR -> Markov and Markov -> LFSR (switch at slot 200). Reported: the true
   effect-forgone after the calibration window vs the target ``alpha``, and tones.
C. **Look-through (self-blanking).** A jammer cannot hear the channels it is
   jamming. With blanking, a clean label is *censored exactly when the jam was on
   target*, so calibrating on every clean slot (naive) reads hits as misses and
   over-spends; calibrating only on silent look-through slots (every 5th) is
   unbiased. Arms: no blanking (ideal), blanked + naive calibration, blanked +
   look-through calibration, and the same with a blanking-*unaware* predictor
   (it treats blanked channels as misses). Reported: deny rate, tones, the CDT's
   *believed* loss vs the plan's *true* loss.

Information parity throughout: every calibrator sees only clean observed labels;
the hidden truth is used for scoring only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.allocator import CDTController, EffectModel, greedy_knapsack
from fhew.channels import ChannelSet
from fhew.config import prediction_expert_specs
from fhew.duel import OTSJammer, run_duel
import fhew.duel as duel_mod
from fhew.evasion import NO_EVASION_CFG, AdaptiveEvasionGenerator
from fhew.generators import make_generator
from fhew.logging_utils import load_json, save_json
from fhew.online_conformal import (
    ACICalibrator,
    DtACICalibrator,
    PlugInCalibrator,
    SAOCPCalibrator,
    SplitConformalCalibrator,
    crc_lambda,
    predictive_trace,
    score_trace,
)
from fhew.predict import ChannelPredictor
from fhew.sensor import SensorModel

NAME = "exp41_online_conformal"
SENSOR = (0.95, 0.01)

SET_STREAMS = ("stationary", "lfsr>csprng>lfsr", "rule_switch")
SET_LABELS = {"stationary": "stationary\nMarkov", "lfsr>csprng>lfsr": "LFSR > CSPRNG\n> LFSR",
              "rule_switch": "rule switch\nevery 40"}
CRC_STREAMS = ("stationary", "lfsr>markov", "markov>lfsr")
METHODS = ("plug-in", "split CP", "ACI", "DtACI", "SAOCP-style")
LT_ARMS = ("no blanking", "naive", "look-through", "look-through, unaware")
LT_GENS = (("lfsr", {"length": 7}), ("markov", {"alpha": 0.2}))
PARAMS = {"lfsr": {"length": 7}, "markov": {"alpha": 0.2}, "csprng": {},
          "hybrid_switch": {"segment": 40}}


def _calibrators(alpha):
    return {"plug-in": PlugInCalibrator(alpha), "split CP": SplitConformalCalibrator(alpha),
            "ACI": ACICalibrator(alpha, gamma=0.02), "DtACI": DtACICalibrator(alpha),
            "SAOCP-style": SAOCPCalibrator(alpha)}


def _stream(kind: str, ch: ChannelSet, sensor: SensorModel, T: int, seed: int,
            switch: int | None = None):
    """A hop sequence (possibly piecewise across families) and its observations."""
    rng = np.random.default_rng(seed)
    M = ch.size

    def gen(name):
        return make_generator(name, M, rng=rng, **PARAMS[name])

    if kind == "stationary":
        seq = gen("markov").sequence(T)
    elif kind == "rule_switch":
        seq = gen("hybrid_switch").sequence(T)
    elif kind == "lfsr>csprng>lfsr":
        a, b = gen("lfsr"), gen("csprng")
        n = T // 3
        seq = np.concatenate([a.sequence(n), b.sequence(n), a.sequence(T - 2 * n)])
    else:                                  # "x>y": one switch at `switch`
        first, second = kind.split(">")
        k = switch or T // 3
        seq = np.concatenate([gen(first).sequence(k), gen(second).sequence(T - k)])
    seq = np.asarray(seq, dtype=np.int64)
    return seq, sensor.observe(seq, ch, rng)


# ------------------------------------------------------------------- panel A
def panel_a(ch, sensor, predictor, *, n_seeds, T, alpha=0.1, window=50) -> dict:
    out = {}
    for kind in SET_STREAMS:
        rows = {m: [] for m in METHODS}
        for s in C.seeds(n_seeds, base=4100):
            seq, obs = _stream(kind, ch, sensor, T, s)
            ps, clean, tru = predictive_trace(predictor, seq, obs)
            for m, cal in _calibrators(alpha).items():
                rows[m].append(score_trace(cal, ps, clean, tru, window=window).as_dict())
        out[kind] = {m: {k: float(np.mean([r[k] for r in rs]))
                         for k in ("coverage", "observed_coverage", "worst_window_coverage",
                                   "mean_set_size")}
                     | {"worst_window_min": float(np.min([r["worst_window_coverage"]
                                                          for r in rs]))}
                     for m, rs in rows.items()}
    return {"alpha": alpha, "window": window, "T": T, "streams": out}


# ------------------------------------------------------------------- panel B
def _knapsack_losses(ps, labels, effect, budget, lams, max_tones):
    """``loss[t, j]`` of the mass-target knapsack at ``lams[j]`` on ``labels[t]`` (nan if -1)."""
    L = np.full((len(ps), len(lams)), np.nan)
    tones = np.zeros((len(ps), len(lams)))
    for t, p in enumerate(ps):
        for j, lam in enumerate(lams):
            pw = greedy_knapsack(p, effect, budget, lam=float(lam), max_tones=max_tones)
            tones[t, j] = (pw > 1e-12).sum()
            if labels[t] >= 0:
                L[t, j] = 1.0 - effect.effect_on(pw, int(labels[t]))
    return L, tones


def _cdt_run(ps, clean, tru, effect, budget, *, alpha, eta, max_tones):
    cdt = CDTController(alpha=alpha, eta=eta, lam0=1.0)
    loss, tones, lams = [], [], []
    for t, p in enumerate(ps):
        pw = greedy_knapsack(p, effect, budget, lam=cdt.lam, max_tones=max_tones)
        lams.append(cdt.lam)
        loss.append(1.0 - effect.effect_on(pw, int(tru[t])))          # scoring
        tones.append(int((pw > 1e-12).sum()))
        if clean[t] >= 0:
            cdt.update(1.0 - effect.effect_on(pw, int(clean[t])))     # observed label only
    return np.asarray(loss), np.asarray(tones), np.asarray(lams)


def panel_b(ch, sensor, predictor, *, n_seeds, T, alpha=0.5, eta=0.1, n_cal=100,
            switch=200, max_tones=6, tol=0.05) -> dict:
    effect = EffectModel(ch)
    budget = 4.0 * float(effect.costs().max())
    lams = np.round(np.linspace(0.0, 1.0, 21), 3)
    out = {}
    for kind in CRC_STREAMS:
        rec = {"crc_loss": [], "crc_tones": [], "crc_lam": [], "crc_feasible": [],
               "cdt_loss": [], "cdt_tones": [], "cdt_lam": [], "cdt_pre": [],
               "crc_pre": []}
        for s in C.seeds(n_seeds, base=5200):
            seq, obs = _stream(kind, ch, sensor, T, s, switch=switch)
            ps, clean, tru = predictive_trace(predictor, seq, obs)
            Lobs, tones = _knapsack_losses(ps, clean, effect, budget, lams, max_tones)
            Ltrue, _ = _knapsack_losses(ps, tru, effect, budget, lams, max_tones)
            cal_rows = [t for t in range(5, len(ps)) if clean[t] >= 0][:n_cal]
            end_cal = cal_rows[-1] + 1
            lam_hat, feas = crc_lambda(Lobs[cal_rows], lams, alpha)
            j = int(np.flatnonzero(lams == lam_hat)[0])
            test = slice(max(end_cal, switch), len(ps))
            rec["crc_loss"].append(float(Ltrue[test, j].mean()))
            rec["crc_pre"].append(float(Ltrue[end_cal:switch, j].mean())
                                  if switch > end_cal else float("nan"))
            rec["crc_tones"].append(float(tones[test, j].mean()))
            rec["crc_lam"].append(lam_hat)
            rec["crc_feasible"].append(float(feas))
            cl, ct, cg = _cdt_run(ps, clean, tru, effect, budget, alpha=alpha, eta=eta,
                                  max_tones=max_tones)
            rec["cdt_loss"].append(float(cl[test].mean()))
            rec["cdt_pre"].append(float(cl[end_cal:switch].mean())
                                  if switch > end_cal else float("nan"))
            rec["cdt_tones"].append(float(ct[test].mean()))
            rec["cdt_lam"].append(float(cg[test].mean()))
        out[kind] = {k: float(np.nanmean(v)) for k, v in rec.items()}
        for key in ("crc", "cdt"):
            ls = np.asarray(rec[f"{key}_loss"])
            out[kind][f"{key}_excess"] = float(ls.mean() - alpha)
            # a *material* miss: more than `tol` above target on the test segment
            out[kind][f"{key}_violation_frac"] = float(np.mean(ls > alpha + tol))
    return {"alpha": alpha, "eta": eta, "n_cal": n_cal, "switch": switch, "T": T,
            "budget": budget, "max_tones": max_tones, "violation_tol": tol, "streams": out}


# ------------------------------------------------------------------- panel C
def panel_c(ch, sensor, specs, *, n_seeds, window, k=5, cdt_alpha=0.4) -> dict:
    effect = EffectModel(ch)
    budget = 4.0 * float(effect.costs().max())
    arms = {"no blanking": (None, "clean", True), "naive": (k, "clean", True),
            "look-through": (k, "look_through", True),
            "look-through, unaware": (k, "look_through", False)}
    orig = duel_mod.blank_jammed
    out = {}
    try:
        for gen, params in LT_GENS:
            jam = OTSJammer(ch, sensor, effect, budget=budget, plan="knapsack", max_tones=6,
                            specs=specs, lam0=1.0, cdt_alpha=cdt_alpha, cdt_eta=0.05)
            rows = {}
            for arm, (lt, co, aware) in arms.items():
                duel_mod.blank_jammed = (lambda o, p, _a=aware: orig(o, p, aware=_a))
                recs = []
                for s in C.seeds(n_seeds, base=6300):
                    rng = np.random.default_rng(s)
                    em = AdaptiveEvasionGenerator.from_family(gen, ch, rng, base_params=params,
                                                              config=NO_EVASION_CFG)
                    res = run_duel(em, jam, sensor, ch, rng, window=window, look_through=lt,
                                   calibrate_on=co)
                    agg = res.aggregate()
                    cdt = res.meta["calibration"]["cdt"]
                    sl = [r for r in res.slots if r.slot >= 5]
                    recs.append({
                        "denied_frac": agg["denied_frac"], "mean_tones": agg["mean_tones"],
                        "nexthop_top1": agg["nexthop_top1"], "lam_mean": agg["lam_mean"],
                        "believed_loss": cdt.get("mean_loss", float("nan")),
                        "true_plan_loss": float(1.0 - np.mean([r.plan_effect for r in sl])),
                        "funded_coverage": agg["funded_coverage"]})
                rows[arm] = {kk: float(np.mean([r[kk] for r in recs])) for kk in recs[0]}
            out[gen] = rows
    finally:
        duel_mod.blank_jammed = orig
    return {"look_through_every": k, "cdt_alpha": cdt_alpha, "budget": budget,
            "window": window, "gens": out}


def compute(*, M=C.DEFAULT_M, n_seeds=10, quick=False, **_) -> dict:
    if quick:
        n_seeds = 3
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(*SENSOR)
    specs = prediction_expert_specs(M, lcg_seed_max=256, weak_keyspace=256)
    predictor = ChannelPredictor(ch, sensor, specs=specs)
    return {"meta": {"M": M, "n_seeds": n_seeds, "sensor": list(SENSOR)},
            "panelA": panel_a(ch, sensor, predictor, n_seeds=n_seeds, T=600),
            "panelB": panel_b(ch, sensor, predictor, n_seeds=n_seeds, T=600),
            "panelC": panel_c(ch, sensor, specs, n_seeds=max(3, n_seeds // 2) if quick
                              else n_seeds, window=240)}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    col = {"plug-in": style.PALETTE["grey"], "split CP": style.PALETTE["orange"],
           "ACI": style.PALETTE["blue"], "DtACI": style.PALETTE["green"],
           "SAOCP-style": style.PALETTE["purple"]}
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(19, 4.9),
                                        gridspec_kw={"width_ratios": [1.4, 1.0, 1.2]})
    A = results["panelA"]
    streams = list(A["streams"])
    x = np.arange(len(streams))
    w = 0.8 / len(METHODS)
    for i, m in enumerate(METHODS):
        xs = x + (i - (len(METHODS) - 1) / 2) * w
        ww = [A["streams"][k][m]["worst_window_coverage"] for k in streams]
        cv = [A["streams"][k][m]["coverage"] for k in streams]
        bars = axA.bar(xs, ww, w, color=col[m], label=m)
        axA.scatter(xs, cv, marker="_", s=90, color="k", zorder=3)
        for b, k in zip(bars, streams):
            axA.text(b.get_x() + b.get_width() / 2, 0.02,
                     f"{A['streams'][k][m]['mean_set_size']:.1f}", ha="center", fontsize=6,
                     rotation=90, color="white")
    axA.axhline(1 - A["alpha"], color="k", ls=":", lw=1)
    axA.set_xticks(x, [SET_LABELS[k] for k in streams], fontsize=8.5)
    axA.set_ylim(0, 1.16)
    axA.set_ylabel(f"worst {A['window']}-slot coverage (bars), overall (ticks)\n"
                   "labels: mean set size")
    axA.set_title(f"A. Online set calibrators, target {1 - A['alpha']:.0%}")
    axA.legend(fontsize=7, loc="upper center", ncol=5)

    B = results["panelB"]
    sb = list(B["streams"])
    xb = np.arange(len(sb))
    for off, (key, lab, c) in zip((-0.2, 0.2), (("crc", "batch CRC (frozen)",
                                                 style.PALETTE["orange"]),
                                                ("cdt", "online CDT", style.PALETTE["green"]))):
        vals = [B["streams"][k][f"{key}_loss"] for k in sb]
        bars = axB.bar(xb + off, vals, 0.4, color=c, label=lab)
        for b, k in zip(bars, sb):
            axB.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                     f"{B['streams'][k][f'{key}_tones']:.1f}t", ha="center", fontsize=7)
    axB.axhline(B["alpha"], color="k", ls=":", lw=1, label=f"target alpha={B['alpha']}")
    axB.set_xticks(xb, [k.replace(">", " > ") for k in sb], fontsize=8.5)
    axB.set_ylim(0, 1.0)
    axB.set_ylabel("true effect forgone after calibration\nlabels: mean tones")
    axB.set_title(f"B. Allocation knob: CDT vs batch CRC (switch @ {B['switch']})")
    axB.legend(fontsize=7.5, loc="upper left")

    Cc = results["panelC"]
    gens = list(Cc["gens"])
    arms = list(next(iter(Cc["gens"].values())))
    xc = np.arange(len(gens))
    wc = 0.8 / len(arms)
    pal = [style.PALETTE["black"], style.PALETTE["vermillion"], style.PALETTE["blue"],
           style.PALETTE["sky"]]
    for i, a in enumerate(arms):
        xs = xc + (i - (len(arms) - 1) / 2) * wc
        tr = [Cc["gens"][g][a]["true_plan_loss"] for g in gens]
        be = [Cc["gens"][g][a]["believed_loss"] for g in gens]
        bars = axC.bar(xs, tr, wc, color=pal[i], label=a)
        axC.scatter(xs, be, marker="v", s=40, color=pal[i], edgecolor="k", zorder=3)
        for b, g in zip(bars, gens):
            axC.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                     f"{Cc['gens'][g][a]['mean_tones']:.1f}t", ha="center", fontsize=6.5)
    axC.axhline(Cc["cdt_alpha"], color="k", ls=":", lw=1)
    axC.set_xticks(xc, gens)
    axC.set_ylim(0, 1.0)
    axC.set_ylabel("plan's true loss (bars) vs CDT's believed loss (triangles)\n"
                   "labels: mean tones")
    axC.set_title(f"C. Self-blanking: calibrate on look-through slots (1 in "
                  f"{Cc['look_through_every']})")
    axC.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=10)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(n_seeds=args.n_seeds,
                                                              quick=args.quick)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for k, d in results["panelA"]["streams"].items():
        print(f"  A {k:18s} " + "  ".join(
            f"{m}: cov={r['coverage']:.3f} worst={r['worst_window_coverage']:.3f} "
            f"size={r['mean_set_size']:.2f}" for m, r in d.items()))
    for k, d in results["panelB"]["streams"].items():
        print(f"  B {k:14s} CRC lam={d['crc_lam']:.2f} loss={d['crc_loss']:.3f} "
              f"(viol {d['crc_violation_frac']:.2f}) tones={d['crc_tones']:.2f} | CDT "
              f"loss={d['cdt_loss']:.3f} (viol {d['cdt_violation_frac']:.2f}) "
              f"tones={d['cdt_tones']:.2f} lam={d['cdt_lam']:.2f}")
    for g, rows in results["panelC"]["gens"].items():
        print(f"  C {g:8s} " + "  ".join(
            f"{a}: deny={r['denied_frac']:.3f} true={r['true_plan_loss']:.3f} "
            f"believed={r['believed_loss']:.3f} tones={r['mean_tones']:.2f}"
            for a, r in rows.items()))


if __name__ == "__main__":
    main()

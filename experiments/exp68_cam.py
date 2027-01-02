"""Experiment 68: CaM -- calibrating a self-blinding jammer on the full stream.

A jammer cannot hear the channels it jams, so the clean-label feedback ACI needs is
censored *exactly when the jam is on target* (Proposition 1 holds only on the clean
sub-stream; exp41 panel C shows the naive fix over-spends and the look-through fix
pays in silent slots). CaM (:mod:`fhew.cam`) measures the miss bit on every slot
through the known sensor. Four panels:

A. **Full-stream calibration under binary self-blanking.** Conformal jam plan, every
   set channel funded (so every covered hop is blanked). Arms: *ideal* (no blanking;
   clean-label ACI), *naive* (blanked; ACI on surviving clean labels), *look-through*
   (silent every 5th slot; ACI on those only), *CaM* (blanked; ACI on the CaM
   measurement of every slot). Generators LFSR / Markov / CSPRNG and a *reactive*
   LFSR evader that hops away from where it was jammed -- the adaptive case MAR /
   inverse-propensity corrections cannot handle. Three sensors. Reported: full-stream
   coverage and denial, worst 50-slot coverage, tones, and the CaM anytime upper
   confidence bound (and whether it was ever violated).
B. **Observability (Theorem B).** The HCR floor on any unbiased estimator of the
   hidden coverage bit vs CaM's variance, against the separation
   ``Delta = P_d - P_fa`` and the set size; CaM's Fisher efficiency for the coverage
   rate; the average variance vs the denial rate (the band narrows as you succeed).
C. **Self-interference instead of binary blanking.** :class:`fhew.selfint.SelfInterferenceModel`
   with the own-channel isolation swept: CaM using the partial-desensitisation
   evidence vs a receiver that gates (discards) its transmit channels, and receiver
   *recovery* (memory) as a mis-specification stress test.
D. **Sensing vs transmission.** Look-through rate swept for CaM and for look-through-
   only calibration: full-stream denial vs coverage error.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from experiments.cam_jobs import mean_rows, run_jobs
from fhew.cam import (
    binary_blanking_bounds,
    fisher_coverage_rate,
    minimax_unbiased_variance,
    miss_target,
    unbiased_weights,
    variance_by_hop,
)
from fhew.logging_utils import load_json, save_json
from fhew.selfint import SelfInterferenceModel

NAME = "exp68_cam"
M = 16
ALPHA = 0.1
SENSORS = {"strong": (0.95, 0.01), "typical": (0.8, 0.02), "contested": (0.6, 0.05)}
GENS = {"lfsr": ("lfsr", {"length": 7}, False),
        "markov": ("markov", {"alpha": 0.2}, False),
        "csprng": ("csprng", {}, False),
        "reactive lfsr": ("lfsr", {"length": 7}, True)}
ARMS_A = {"ideal (no blanking)": {},
          "naive": {"si": {"kind": "binary"}, "calibrate_on": "clean"},
          "look-through 1/5": {"look_through": 5, "calibrate_on": "look_through"},
          # reweighting baselines (task A2, fhew.reweight): MAR corrections of the
          # clean labels, with an estimated or a sensor-derived propensity
          "IPW (est. propensity)": {"si": {"kind": "binary"}, "calibrate_on": "ipw"},
          "DR (est. propensity)": {"si": {"kind": "binary"}, "calibrate_on": "dr"},
          "IPW (sensor propensity)": {"si": {"kind": "binary"},
                                      "calibrate_on": "ipw_sensor"},
          "CaM": {"si": {"kind": "binary"}, "calibrate_on": "cam"}}


def _jobs(gen_key, sensor, kw, n_seeds, window, base):
    gen, params, evade = GENS[gen_key]
    return [dict(gen=gen, params=params, evade=evade, seed=s, true_sensor=sensor, M=M,
                 alpha=ALPHA, gamma=0.03, window=window, **kw)
            for s in C.seeds(n_seeds, base=base)]


# --------------------------------------------------------------------- panel A
def panel_a(n_seeds, window) -> dict:
    out = {}
    for sname, sensor in SENSORS.items():
        out[sname] = {}
        for gk in GENS:
            out[sname][gk] = {}
            for arm, kw in ARMS_A.items():
                rows = run_jobs(_jobs(gk, sensor, kw, n_seeds, window, 44_000))
                out[sname][gk][arm] = mean_rows(rows)
    return {"alpha": ALPHA, "window": window, "n_seeds": n_seeds, "sensors": SENSORS,
            "results": out}


# --------------------------------------------------------------------- panel B
def _mc_variance(phi, d, f, c, n, rng):
    res = unbiased_weights(phi, d, f)
    K, w = res
    q = f.copy()
    q[c] = d[c]
    D = rng.random((n, phi.size)) < q
    est = K + ((D - f) * w).sum(1)
    return float(est.mean()), float(est.var())


def panel_b(n_mc=40_000) -> dict:
    rng = np.random.default_rng(44)
    pfa = 0.02
    pds = np.round(np.linspace(0.06, 0.98, 24), 3)
    k = 4
    vs_delta = []
    for pd in pds:
        b = binary_blanking_bounds(M, k, float(pd), pfa)
        vs_delta.append({"p_d": float(pd), **{kk: float(v) for kk, v in b.items()
                                               if not isinstance(v, bool)}})
    # Monte-Carlo check of unbiasedness and of the closed forms at a few points
    mc = []
    for pd in (0.3, 0.6, 0.8, 0.95):
        S = list(range(k))
        d = np.full(M, pd)
        f = np.full(M, pfa)
        d[S] = 0.0
        f[S] = 0.0
        phi = miss_target(S, M)
        mh, vh = _mc_variance(phi, d, f, 0, n_mc, rng)
        mm, vm = _mc_variance(phi, d, f, M - 1, n_mc, rng)
        b = binary_blanking_bounds(M, k, pd, pfa)
        mc.append({"p_d": pd, "mean_hit": mh, "var_hit": vh, "mean_miss": mm,
                   "var_miss": vm, "cam_hit": b["cam_hit"], "cam_miss": b["cam_miss"]})
    vs_set = []
    for kk in range(1, M):
        b = binary_blanking_bounds(M, kk, 0.8, pfa)
        vs_set.append({"set_size": kk, "floor_sup": b["floor_sup"], "cam_sup": b["cam_sup"],
                       "cam_hit": b["cam_hit"], "cam_miss": b["cam_miss"]})
    rates = np.round(np.linspace(0.05, 0.99, 20), 3)
    fisher = [{"rate": float(r), **fisher_coverage_rate(M, k, 0.8, pfa, float(r))}
              for r in rates]
    b = binary_blanking_bounds(M, k, 0.8, pfa)
    avg_var = [{"rate": float(r), "cam_avg_var": float(r * b["cam_hit"]
                                                       + (1 - r) * b["cam_miss"])}
               for r in rates]
    # partial desensitisation: residual own-channel sensitivity s in [0, 1]
    partial = []
    S = list(range(k))
    phi = miss_target(S, M)
    for s in np.linspace(0.0, 1.0, 11):
        d = np.full(M, 0.8)
        f = np.full(M, pfa)
        d[S] = pfa + (0.8 - pfa) * s
        Kw = unbiased_weights(phi, d, f)
        cam_sup = float(variance_by_hop(Kw[1], d, f).max())
        partial.append({"s": float(s), "cam_sup": cam_sup,
                        "floor_sup": minimax_unbiased_variance(phi, d, f)})
    return {"M": M, "set_size": k, "p_fa": pfa, "vs_delta": vs_delta, "mc": mc,
            "vs_set": vs_set, "fisher": fisher, "avg_var": avg_var, "partial": partial}


# --------------------------------------------------------------------- panel C
ISOLATION = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0)


def panel_c(n_seeds, window) -> dict:
    sensor = SENSORS["typical"]
    out = {"isolation_db": list(ISOLATION), "sweep": {}, "recovery": {}}
    for fa_rise in (0.0, 0.05):
        for gk in ("lfsr", "csprng"):
            key = f"{gk}|fa_rise={fa_rise}"
            out["sweep"][key] = {}
            for iso in ISOLATION:
                si = {"isolation_db": iso, "fa_rise": fa_rise}
                arms = {"CaM (uses partial evidence)": {"si": si, "calibrate_on": "cam"},
                        "CaM (gates own channels)": {"si": {**si, "gate_tx": True},
                                                     "calibrate_on": "cam"}}
                out["sweep"][key][str(iso)] = {
                    arm: mean_rows(run_jobs(_jobs(gk, sensor, kw, n_seeds, window, 45_000)))
                    for arm, kw in arms.items()}
    for rho in (0.0, 0.3, 0.6, 0.9):
        si = {"isolation_db": 10.0, "recovery": rho}
        out["recovery"][str(rho)] = {
            gk: mean_rows(run_jobs(_jobs(gk, sensor,
                                         {"si": si, "si_believed": {"isolation_db": 10.0},
                                          "calibrate_on": "cam"},
                                         n_seeds, window, 46_000)))
            for gk in ("lfsr", "csprng")}
    return out


# --------------------------------------------------------------------- panel D
LT_RATES = (None, 20, 10, 5, 3)


def panel_d(n_seeds, window) -> dict:
    sensor = SENSORS["typical"]
    out = {}
    for gk in ("lfsr", "markov", "csprng"):
        out[gk] = {"CaM": {}, "look-through only": {}}
        for k in LT_RATES:
            out[gk]["CaM"][str(k)] = mean_rows(run_jobs(_jobs(
                gk, sensor, {"si": {"kind": "binary"}, "calibrate_on": "cam",
                             "look_through": k}, n_seeds, window, 47_000)))
            if k is not None:
                out[gk]["look-through only"][str(k)] = mean_rows(run_jobs(_jobs(
                    gk, sensor, {"look_through": k, "calibrate_on": "look_through"},
                    n_seeds, window, 47_000)))
    return {"rates": [str(k) for k in LT_RATES], "results": out}


def compute(*, n_seeds=30, quick=False, **_) -> dict:
    window = 400
    if quick:
        n_seeds, window = 3, 240
    return {"meta": {"M": M, "alpha": ALPHA, "n_seeds": n_seeds, "window": window},
            "panelA": panel_a(n_seeds, window), "panelB": panel_b(),
            "panelC": panel_c(n_seeds, window),
            "panelD": panel_d(n_seeds, window)}


# ----------------------------------------------------------------------- plot
def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    P = style.PALETTE
    acol = {"ideal (no blanking)": P["grey"], "naive": P["vermillion"],
            "look-through 1/5": P["orange"], "IPW (est. propensity)": P["purple"],
            "DR (est. propensity)": P["sky"], "IPW (sensor propensity)": P["green"],
            "CaM": P["blue"]}
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    # A1: full-stream coverage (typical sensor) per generator, labels = tones
    A = results["panelA"]
    for ax, sname in ((axes[0, 0], "typical"), (axes[0, 1], "contested")):
        R = A["results"][sname]
        gens = list(R)
        x = np.arange(len(gens))
        w = 0.8 / len(ARMS_A)
        for i, arm in enumerate(ARMS_A):
            xs = x + (i - (len(ARMS_A) - 1) / 2) * w
            den = [R[g][arm]["denied_frac"] for g in gens]
            bars = ax.bar(xs, den, w, color=acol[arm], label=arm)
            for b_, g in zip(bars, gens):
                ax.text(b_.get_x() + b_.get_width() / 2, 0.03,
                        f"{R[g][arm]['set_size']:.1f}", ha="center", fontsize=7,
                        rotation=90, color="white")
            if arm == "CaM":
                ax.scatter(xs, [1 - R[g][arm]["cam_bound_final"] for g in gens],
                           marker="v", color="k", zorder=4, s=25,
                           label="CaM anytime lower bound on denial")
        ax.axhline(1 - A["alpha"], color="k", ls=":", lw=1)
        ax.set_xticks(x, gens)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("full-stream denial (bars); labels: mean tones")
        ax.set_title(f"A. Self-blanking, {sname} sensor {tuple(A['sensors'][sname])}")
        ax.legend(fontsize=7, loc="lower right")
    # B: variance vs separation
    B = results["panelB"]
    ax = axes[0, 2]
    dl = [r["delta"] for r in B["vs_delta"]]
    ax.semilogy(dl, [r["cam_hit"] for r in B["vs_delta"]], color=P["blue"],
                label="CaM, hit slots (= floor)")
    ax.semilogy(dl, [r["cam_miss"] for r in B["vs_delta"]], color=P["blue"], ls="--",
                label="CaM, miss slots")
    ax.semilogy(dl, [r["floor_miss"] for r in B["vs_delta"]], color=P["vermillion"],
                ls=":", label="HCR floor, miss slots")
    ax.scatter([m["p_d"] - B["p_fa"] for m in B["mc"]], [m["var_hit"] for m in B["mc"]],
               color=P["blue"], s=18, zorder=4, label="Monte Carlo")
    ax.scatter([m["p_d"] - B["p_fa"] for m in B["mc"]], [m["var_miss"] for m in B["mc"]],
               color=P["blue"], s=18, marker="s", zorder=4)
    ax.set_xlabel(r"sensor separation $\Delta = P_d - P_{fa}$")
    ax.set_ylabel("variance of the measured miss bit")
    ax.set_title(f"B. Observability floor (M={B['M']}, |S|={B['set_size']})")
    ax.legend(fontsize=7)
    # C: isolation sweep
    Cc = results["panelC"]
    ax = axes[1, 0]
    iso = Cc["isolation_db"]
    for key, ls in (("lfsr|fa_rise=0.0", "-"), ("csprng|fa_rise=0.0", "--")):
        for arm, col in (("CaM (uses partial evidence)", P["blue"]),
                         ("CaM (gates own channels)", P["orange"])):
            ax.plot(iso, [Cc["sweep"][key][str(i)][arm]["cam_var_sup"] for i in iso],
                    color=col, ls=ls, marker="o", ms=3,
                    label=f"{key.split('|')[0]}: {arm}")
    ax.set_xlabel("own-channel isolation (dB)")
    ax.set_ylabel("mean worst-case variance of CaM measurement")
    ax.set_title("C. Partial desensitisation buys observability")
    ax.legend(fontsize=7)
    ax = axes[1, 1]
    for key, ls in (("lfsr|fa_rise=0.0", "-"), ("csprng|fa_rise=0.0", "--")):
        for arm, col in (("CaM (uses partial evidence)", P["blue"]),
                         ("CaM (gates own channels)", P["orange"])):
            ax.plot(iso, [Cc["sweep"][key][str(i)][arm]["set_size"] for i in iso],
                    color=col, ls=ls, marker="o", ms=3,
                    label=f"{key.split('|')[0]}: {arm}")
    ax.set_xlabel("own-channel isolation (dB)")
    ax.set_ylabel("mean tones")
    ax.set_title("C. ... and fewer tones for the same coverage")
    ax.legend(fontsize=7)
    # D: sensing vs transmission
    D = results["panelD"]
    ax = axes[1, 2]
    for gk, mk in (("lfsr", "o"), ("markov", "s"), ("csprng", "^")):
        R = D["results"][gk]
        for arm, col in (("CaM", P["blue"]), ("look-through only", P["orange"])):
            ks = [k for k in D["rates"] if k in R[arm]]
            ax.plot([abs(R[arm][k]["coverage"] - (1 - ALPHA)) for k in ks],
                    [R[arm][k]["denied_frac"] for k in ks], color=col, marker=mk,
                    ms=4, label=f"{gk}: {arm}")
    ax.set_xlabel("|full-stream coverage - target|")
    ax.set_ylabel("full-stream denial")
    ax.set_title("D. Look-through rate swept (none, 1/20 ... 1/3)")
    ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=30)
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
    for sname, R in results["panelA"]["results"].items():
        for g, rows in R.items():
            print(f"  A {sname:9s} {g:14s} " + " | ".join(
                f"{a}: deny={r['denied_frac']:.3f} cov={r['coverage']:.3f} "
                f"ww={r['worst_window_coverage']:.2f} tones={r['set_size']:.2f}"
                + (f" bound={r['cam_bound_final']:.3f} real={r['cam_bound_real_final']:.3f}"
                   f" viol={r['cam_cs_violated']:.2f}/{r['cam_cs_real_violated']:.2f}"
                   if a == "CaM" else "") for a, r in rows.items()))


if __name__ == "__main__":
    main()

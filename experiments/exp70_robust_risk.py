"""Experiment 70: risk control that survives a wrong sensor model.

CaM (exp68) is unbiased only if the jammer's ``(P_d, P_fa)`` is right. The robust
controller (:class:`fhew.cam.CaMCalibrator` with a ``box``) assumes only that the true
sensor lies in ``P_d in [0.70, 0.90]`` (detection depends on the unknown SNR) and
``P_fa in [0.015, 0.025]`` (a CFAR detector sets it by design) around the nominal
``(0.80, 0.02)``. The mean of the CaM measurement is affine in the sensor, so its
extremes over the box sit at the four corners -- exactly, not on a grid. Two robust
designs make ``u_t`` over-estimate the miss bit for *every* sensor in the box:

* **additive** -- the nominal estimator plus the worst-case bias ``beta_t``;
* **least-favourable corner** -- the estimator built at the box's smallest
  separation, centred so that its mean errs upward; it over-counts misses only on
  miss slots (by at most ``Delta_hi / Delta_lo``), so ``beta_t = 0``.

ACI runs on ``u_t``; a Bennett-mixture supermartingale gives an anytime-valid upper
confidence sequence on the realised full-stream miss rate.

Panel A (binary self-blanking, conformal plan fully funded): **CaM nominal** (trusts
``(0.80, 0.02)``), the two robust designs, and **look-through 1/5** (sensor-free
calibration on silent slots), with the true sensor swept over the box's interior,
corners and one point *outside* it. Panel B: the price of sensor uncertainty -- tones
and coverage of the corner design when the sensor is in fact nominal, as the box
widens in ``P_d`` alone or in ``P_fa`` alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from experiments.cam_jobs import mean_rows, run_jobs
from fhew.logging_utils import load_json, save_json

NAME = "exp70_robust_risk"
M = 16
ALPHA = 0.1
NOMINAL = (0.8, 0.02)
BOX = ((0.7, 0.9), (0.015, 0.025))
TRUTHS = {"nominal (0.80, 0.020)": (0.8, 0.02), "P_d low (0.70, 0.020)": (0.7, 0.02),
          "P_d high (0.90, 0.020)": (0.9, 0.02), "P_fa low (0.80, 0.015)": (0.8, 0.015),
          "P_fa high (0.80, 0.025)": (0.8, 0.025),
          "worst corner (0.70, 0.015)": (0.7, 0.015),
          "OUTSIDE box (0.60, 0.010)": (0.6, 0.01)}
PD_WIDTHS = (0.0, 0.05, 0.1, 0.15, 0.2)
PFA_WIDTHS = (0.0, 0.002, 0.005, 0.01)
GENS = {"lfsr": ("lfsr", {"length": 7}), "markov": ("markov", {"alpha": 0.2}),
        "csprng": ("csprng", {})}
ARMS = {"CaM nominal": {"si": {"kind": "binary"}, "calibrate_on": "cam"},
        "CaM robust (additive)": {"si": {"kind": "binary"}, "calibrate_on": "cam",
                                  "robust_box": BOX, "cam_robust": True,
                                  "robust_design": "nominal"},
        "CaM robust (corner)": {"si": {"kind": "binary"}, "calibrate_on": "cam",
                                "robust_box": BOX, "cam_robust": True,
                                "robust_design": "corner"},
        "look-through 1/5": {"look_through": 5, "calibrate_on": "look_through"}}


def price_sweep(n_seeds: int, window: int) -> dict:
    """Tones and coverage of the corner design when the sensor is in fact *nominal*,
    as the box widens in ``P_d`` alone or in ``P_fa`` alone (the price of robustness)."""
    price = {"p_d": {}, "p_fa": {}}
    for gk in ("lfsr", "csprng"):
        gen, params = GENS[gk]
        price["p_d"][gk], price["p_fa"][gk] = {}, {}
        sweeps = ([("p_d", h, ((NOMINAL[0] - h, NOMINAL[0] + h), (NOMINAL[1],) * 2))
                   for h in PD_WIDTHS]
                  + [("p_fa", h, ((NOMINAL[0],) * 2, (NOMINAL[1] - h, NOMINAL[1] + h)))
                     for h in PFA_WIDTHS])
        for which, h, box in sweeps:
            jobs = [dict(gen=gen, params=params, seed=s, M=M, alpha=ALPHA, gamma=0.03,
                         window=window, true_sensor=NOMINAL, believed_sensor=NOMINAL,
                         si={"kind": "binary"}, calibrate_on="cam", robust_box=box,
                         cam_robust=True, robust_design="corner")
                    for s in C.seeds(n_seeds, base=46_500)]
            price[which][gk][str(h)] = mean_rows(run_jobs(jobs))
    return price


def compute(*, n_seeds=30, quick=False, **_) -> dict:
    window = 400
    if quick:
        n_seeds, window = 3, 240
    out = {}
    for tname, truth in TRUTHS.items():
        out[tname] = {}
        for gk, (gen, params) in GENS.items():
            out[tname][gk] = {}
            for arm, kw in ARMS.items():
                jobs = [dict(gen=gen, params=params, seed=s, M=M, alpha=ALPHA, gamma=0.03,
                             window=window, true_sensor=truth, believed_sensor=NOMINAL, **kw)
                        for s in C.seeds(n_seeds, base=46_000)]
                out[tname][gk][arm] = mean_rows(run_jobs(jobs))
    price = price_sweep(n_seeds, window)
    return {"meta": {"M": M, "alpha": ALPHA, "nominal": NOMINAL, "box": BOX,
                     "n_seeds": n_seeds, "window": window, "delta": 0.05,
                     "pd_widths": list(PD_WIDTHS), "pfa_widths": list(PFA_WIDTHS)},
            "results": out, "price": price}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    P = style.PALETTE
    col = {"CaM nominal": P["vermillion"], "CaM robust (additive)": P["purple"],
           "CaM robust (corner)": P["blue"], "look-through 1/5": P["orange"]}
    R = results["results"]
    truths = list(R)
    fig, axes = plt.subplots(1, 4, figsize=(23, 4.8))
    for ax, gk in zip(axes[:3], GENS):
        x = np.arange(len(truths))
        w = 0.8 / len(ARMS)
        for i, arm in enumerate(ARMS):
            xs = x + (i - (len(ARMS) - 1) / 2) * w
            cov = [R[t][gk][arm]["coverage"] for t in truths]
            bars = ax.bar(xs, cov, w, color=col[arm], label=arm)
            for b_, t in zip(bars, truths):
                r = R[t][gk][arm]
                lab = f"{r['set_size']:.1f}"
                if "cam_cs_violated" in r:
                    lab += f"  v={r['cam_cs_violated']:.1f}"
                ax.text(b_.get_x() + b_.get_width() / 2, 0.03, lab, ha="center",
                        fontsize=6, rotation=90, color="white")
        ax.axhline(1 - ALPHA, color="k", ls=":", lw=1)
        ax.set_xticks(x, [t.replace(" (", "\n(") for t in truths], fontsize=6.5)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("full-stream coverage; labels: tones, CS-violation rate")
        ax.set_title(f"{gk}: true sensor swept, nominal {tuple(NOMINAL)}")
        ax.legend(fontsize=7, loc="lower left")
    ax = axes[3]
    for which, ls, Wk in (("p_d", "-", "pd_widths"), ("p_fa", "--", "pfa_widths")):
        W = results["meta"][Wk]
        scale = 1.0 if which == "p_d" else 10.0
        for gk, col_ in (("lfsr", P["green"]), ("csprng", P["blue"])):
            pr = results["price"][which][gk]
            ax.plot([h * scale for h in W], [pr[str(h)]["set_size"] for h in W],
                    color=col_, ls=ls, marker="o", ms=4,
                    label=f"{gk}: {which} half-width" + (" (x10)" if scale != 1 else ""))
    ax.set_xlabel("box half-width (P_d; P_fa scaled x10)")
    ax.set_ylabel("mean tones (corner design)")
    ax.set_title("B. Price of sensor uncertainty: P_fa is the binding one")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=30)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--price-only", action="store_true",
                   help="recompute only panel B into the existing JSON")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.price_only:
        results = load_json(jpath)
        results["price"] = price_sweep(results["meta"]["n_seeds"], results["meta"]["window"])
        save_json(results, jpath)
    else:
        results = load_json(jpath) if args.plot_only else compute(n_seeds=args.n_seeds,
                                                                  quick=args.quick)
        if not args.plot_only:
            save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for t, G in results["results"].items():
        for g, rows in G.items():
            print(f"  {t:26s} {g:7s} " + " | ".join(
                f"{a}: cov={r['coverage']:.3f} deny={r['denied_frac']:.3f} "
                f"tones={r['set_size']:.2f}"
                + (f" viol={r['cam_cs_violated']:.2f} bound={r['cam_bound_final']:.3f}"
                   if "cam_cs_violated" in r else "") for a, r in rows.items()))
    for which in ("p_d", "p_fa"):
        for g, rows in results["price"][which].items():
            print(f"  price {which:4s} {g:7s} " + " | ".join(
                f"h={h}: cov={r['coverage']:.3f} tones={r['set_size']:.2f}"
                for h, r in rows.items()))


if __name__ == "__main__":
    main()

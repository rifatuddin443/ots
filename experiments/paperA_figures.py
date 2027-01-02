"""Figures 1-5 of Paper A (IEEE two-column sizes, vector PDF).

Reads results/exp68_cam.json, exp69_tone_spend.json, exp70_robust_risk.json and writes
docs/paper/paperA/figures/fig{1..5}_*.pdf. Figure 6 (recorded hop sequences) belongs
to the real-data section and is produced there.

    python -m experiments.paperA_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = Path("results")
OUT = Path("docs/paper/paperA/figures")
COL1, COL2 = 3.5, 7.16          # IEEE column / page width, inches
ALPHA = 0.1

# Okabe-Ito, fixed order by arm; every arm also has its own marker (no colour-only id)
ARM_STYLE = {
    "ideal (no blanking)": ("#999999", "o"),
    "naive": ("#D55E00", "v"),
    "look-through 1/5": ("#E69F00", "s"),
    "IPW (est. propensity)": ("#CC79A7", "P"),
    "DR (est. propensity)": ("#56B4E9", "X"),
    "IPW (sensor propensity)": ("#009E73", "D"),
    "CaM": ("#0072B2", "*"),
}
INK, MUTED = "#222222", "#666666"


def _rc():
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "lines.linewidth": 1.4, "lines.markersize": 4, "legend.frameon": False,
        "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def _load(name):
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _ci(r, k):
    lo, hi = r.get(k + "_ci", [r[k], r[k]])
    return r[k] - lo, hi - r[k]


# ------------------------------------------------------------------- figure 1
def fig1(J):
    A = J["panelA"]["results"]
    sensors = [s for s in ("typical", "contested") if s in A]
    gens = list(A[sensors[0]])
    arms = [a for a in ARM_STYLE if a in A[sensors[0]][gens[0]]]
    fig, axes = plt.subplots(2, len(sensors), figsize=(COL2, 3.6), sharex=True)
    axes = np.atleast_2d(axes).reshape(2, len(sensors))
    x = np.arange(len(gens))
    w = 0.8 / len(arms)
    for j, s in enumerate(sensors):
        for i, arm in enumerate(arms):
            col, mk = ARM_STYLE[arm]
            xs = x + (i - (len(arms) - 1) / 2) * w
            for row, key in ((0, "denied_frac"), (1, "set_size")):
                rs = [A[s][g][arm] for g in gens]
                y = [r[key] for r in rs]
                err = np.array([_ci(r, key) for r in rs]).T
                axes[row, j].errorbar(xs, y, yerr=err, fmt=mk, color=col,
                                      ms=6 if mk == "*" else 4,
                                      elinewidth=0.8, capsize=0,
                                      label=arm if (j == 0 and row == 0) else None)
        axes[0, j].axhline(1 - ALPHA, color=INK, ls=":", lw=0.8)
        axes[0, j].set_title(f"{s} sensor $(P_d,P_{{fa}})$="
                             f"{tuple(J['panelA']['sensors'][s])}")
        axes[0, j].set_ylim(0.65, 1.02)
        axes[1, j].set_ylim(0, 16.5)
        axes[1, j].set_xticks(x, gens)
    axes[0, 0].set_ylabel("full-stream denial")
    axes[1, 0].set_ylabel("mean tones (of $M$=16)")
    fig.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.text(0.5, -0.1, "bars: 95% bootstrap CI over seeds; dotted: target $1-\\alpha$; denial = coverage except on silent look-through slots",
             ha="center", fontsize=6.5, color=MUTED)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- figure 2
def fig2(J):
    B = J["panelB"]
    dl = [r["delta"] for r in B["vs_delta"]]
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    ax.semilogy(dl, [r["cam_miss"] for r in B["vs_delta"]], color="#0072B2", ls="--",
                label="CaM, miss slots")
    ax.semilogy(dl, [r["cam_hit"] for r in B["vs_delta"]], color="#0072B2",
                label="CaM, hit slots = HCR floor")
    ax.semilogy(dl, [r["floor_miss"] for r in B["vs_delta"]], color="#D55E00", ls=":",
                label="HCR floor, miss slots")
    d_mc = [m["p_d"] - B["p_fa"] for m in B["mc"]]
    ax.scatter(d_mc, [m["var_hit"] for m in B["mc"]], color="#0072B2", s=12, zorder=4,
               marker="o", label="Monte Carlo")
    ax.scatter(d_mc, [m["var_miss"] for m in B["mc"]], color="#0072B2", s=12, zorder=4,
               marker="s")
    ax.set_xlabel(r"sensor separation $\Delta = P_d - P_{fa}$")
    ax.set_ylabel("variance of the measured miss bit")
    ax.set_title(f"$M$={B['M']}, $|S|$={B['set_size']}, $P_{{fa}}$={B['p_fa']}")
    ax.legend()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- figure 3
def fig3(J):
    B = J["panelB"]
    r = [a["rate"] for a in B["avg_var"]]
    v = [a["cam_avg_var"] for a in B["avg_var"]]
    sup = max(B["vs_set"][B["set_size"] - 1]["cam_hit"],
              B["vs_set"][B["set_size"] - 1]["cam_miss"])
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    ax.plot(r, v, color="#0072B2", label="realised variance (used by Thm 11 ii')")
    ax.axhline(sup, color="#D55E00", ls="--", label="worst case (used by Thm 11 ii)")
    ax.set_xlabel("denial (coverage) rate $p$")
    ax.set_ylabel("per-slot variance of CaM")
    ax.set_title("The band narrows as the jam succeeds ($P_d+P_{fa}<1$)")
    ax.set_ylim(0, sup * 1.15)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- figure 4
def fig4(J):
    R = J["conditions"]
    keys = [k for k in R if k.startswith("L=")]
    Ls = np.array([int(k[2:]) for k in keys])
    h = np.log(Ls)
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    ax.semilogy(h, [R[k]["oracle law + ACI"]["floor"] for k in keys], color=INK,
                label="Theorem 13 floor (any jammer)")
    for m, col, mk in (("oracle law + ACI", "#009E73", "s"),
                       ("OTS predictor + ACI", "#0072B2", "o")):
        ax.semilogy(h, [R[k][m]["set_size"] for k in keys], color=col, marker=mk,
                    label=m)
    ax.set_xlabel(r"emitter entropy $h=\log L$ (nats)")
    ax.set_ylabel("mean tones")
    ax.set_xticks(h, [f"{L}" for L in Ls])
    ax.set_xlabel("support size $L$ (axis: $h = \\log L$)")
    ax.legend()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------- figure 5
def fig5(J):
    R = J["results"]
    truths = list(R)
    gens = list(R[truths[0]])
    arms = list(R[truths[0]][gens[0]])
    style = {"CaM nominal": ("#D55E00", "v"), "CaM robust (additive)": ("#CC79A7", "D"),
             "CaM robust (corner)": ("#0072B2", "*"), "look-through 1/5": ("#E69F00", "s")}
    g = "markov" if "markov" in gens else gens[0]
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.5),
                             gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    x = np.arange(len(truths))
    w = 0.8 / len(arms)
    for i, arm in enumerate(arms):
        col, mk = style.get(arm, ("#999999", "o"))
        xs = x + (i - (len(arms) - 1) / 2) * w
        for ax, key in ((axes[0], "coverage"), (axes[1], "set_size")):
            rs = [R[t][g][arm] for t in truths]
            err = np.array([_ci(r, key) for r in rs]).T
            ax.errorbar(xs, [r[key] for r in rs], yerr=err, fmt=mk, color=col, ms=4,
                        elinewidth=0.8, label=arm if key == "coverage" else None)
    labels = [t.split(" (")[0] + "\n(" + t.split(" (")[1] for t in truths]
    for ax in axes[:2]:
        ax.set_xticks(x, labels, fontsize=5.5, rotation=35, ha="right")
    axes[0].axhline(1 - ALPHA, color=INK, ls=":", lw=0.8)
    axes[0].set_ylabel("full-stream coverage")
    axes[1].set_ylabel("mean tones")
    axes[0].set_title(f"true sensor swept ({g} hopper)")
    axes[1].set_title("cost of the same runs")
    axes[0].legend(loc="lower left", fontsize=5.5)
    ax = axes[2]
    meta = J["meta"]
    for which, ls, Wk, sc in (("p_d", "-", "pd_widths", 1.0), ("p_fa", "--", "pfa_widths", 10.0)):
        for gk, col in (("lfsr", "#009E73"), ("csprng", "#0072B2")):
            pr = J["price"][which][gk]
            W = meta[Wk]
            ax.plot([h * sc for h in W], [pr[str(h)]["set_size"] for h in W], color=col,
                    ls=ls, marker="o", ms=3,
                    label=f"{gk}, $P_{{{'d' if which == 'p_d' else 'fa'}}}$ box"
                    + (" (width x10)" if sc != 1 else ""))
    ax.set_xlabel("box half-width")
    ax.set_ylabel("mean tones (corner design)")
    ax.set_title("price of sensor uncertainty")
    ax.legend(fontsize=5.5)
    fig.tight_layout()
    return fig


def main():
    _rc()
    OUT.mkdir(parents=True, exist_ok=True)
    J68, J69, J70 = _load("exp68_cam"), _load("exp69_tone_spend"), _load("exp70_robust_risk")
    jobs = [("fig1_arms", fig1, J68), ("fig2_floor", fig2, J68), ("fig3_variance", fig3, J68),
            ("fig4_tonespend", fig4, J69), ("fig5_robust", fig5, J70)]
    for name, fn, J in jobs:
        if J is None:
            print(f"skip {name}: results missing")
            continue
        fig = fn(J)
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=200)
        plt.close(fig)
        print(f"wrote {OUT / name}.pdf")


if __name__ == "__main__":
    main()

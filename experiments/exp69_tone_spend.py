"""Experiment 69: the minimax tone-spend converse (Theorem T) and how close OTS gets.

Theorem T: if the emitter's next hop keeps conditional entropy ``>= h_t`` nats given
everything both sides have seen (average ``h_bar``), any jammer -- adaptive, learned,
randomised -- whose long-run miss (non-denial) rate is ``eps <= 1/2`` must light, on
average, at least ``exp(h_bar - h_b(eps) - eps log M)`` tones. A uniform-on-a-known-
support hopper with ``h = log L`` is matched by the oracle set of average size
``(1 - eps) L``, a constant factor ``(1 - eps) e^{h_b(eps)} M^{eps}`` above the floor.

Hopper: ``c_{t+1} = (pi(c_t) + U_t) mod M`` with a secret permutation ``pi`` and
``U_t`` uniform on ``{0..L-1}``, so ``H(c_{t+1} | past) = log L`` exactly, plus a
*budget-switching* hopper whose ``L`` alternates between 2 and 16 every 150 slots.
Methods, all forming ACI sets at ``alpha = 0.1`` and scored on the true hop:

* **oracle law + ACI** -- the true conditional law (knows ``pi`` and ``L``);
* **OTS predictor + ACI** -- the training-free Fixed-Share predictor, which must learn
  ``pi`` and ``L`` from the lossy sensor; ACI on clean observed labels.

Reported per ``L``: mean set size vs the converse floor at the *realised* miss rate
and vs the oracle size.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.channels import ChannelSet
from fhew.config import prediction_expert_specs
from fhew.logging_utils import load_json, save_json
from fhew.online_conformal import ACICalibrator, predictive_trace, score_trace
from fhew.predict import ChannelPredictor
from fhew.sensor import SensorModel
from fhew.theory import (
    tone_spend_lower_bound,
    uniform_support_oracle_size,
)

NAME = "exp69_tone_spend"
M = 32
ALPHA = 0.1
LS = (1, 2, 4, 8, 16)
SENSOR = (0.95, 0.01)


def hop_tape(L_seq: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """True channels and the secret permutation for an entropy-budget hopper."""
    pi = rng.permutation(M)
    T = len(L_seq)
    c = np.empty(T, dtype=np.int64)
    c[0] = int(rng.integers(M))
    for t in range(1, T):
        c[t] = (pi[c[t - 1]] + int(rng.integers(int(L_seq[t])))) % M
    return c, pi


def oracle_trace(c: np.ndarray, pi: np.ndarray, L_seq: np.ndarray) -> np.ndarray:
    ps = np.zeros((len(c) - 1, M))
    for t in range(len(c) - 1):
        L = int(L_seq[t + 1])
        ps[t, (pi[c[t]] + np.arange(L)) % M] = 1.0 / L
    return ps


def _score(ps, clean, tru, L_seq, warmup):
    cal = ACICalibrator(ALPHA, gamma=0.02)
    sc = score_trace(cal, ps, clean, tru, warmup=warmup)
    miss = 1.0 - sc.coverage
    h_bar = float(np.mean(np.log(L_seq[warmup + 1:])))
    floor = tone_spend_lower_bound(h_bar, min(max(miss, 0.0), 0.5), M)
    oracle = float(np.mean([uniform_support_oracle_size(int(L), miss)
                            for L in L_seq[warmup + 1:]]))
    return {"coverage": sc.coverage, "miss": miss, "set_size": sc.mean_set_size,
            "floor": floor, "oracle_size": oracle, "h_bar": h_bar,
            "ratio_to_floor": sc.mean_set_size / floor}


def run_condition(L_seq, seed, predictor, *, T, warmup):
    rng = np.random.default_rng(seed)
    c, pi = hop_tape(L_seq, rng)
    ch = predictor.channels
    obs = SensorModel(*SENSOR).observe(c, ch, rng)
    ps_ots, clean, tru = predictive_trace(predictor, c, obs)
    ps_orc = oracle_trace(c, pi, L_seq)
    return {"oracle law + ACI": _score(ps_orc, clean, tru, L_seq, warmup),
            "OTS predictor + ACI": _score(ps_ots, clean, tru, L_seq, warmup)}


def compute(*, n_seeds=30, quick=False, **_) -> dict:
    T, warmup = 4000, 1500
    if quick:
        n_seeds, T, warmup = 2, 2000, 800
    ch = ChannelSet.of_size(M)
    predictor = ChannelPredictor(ch, SensorModel(*SENSOR),
                                 specs=prediction_expert_specs(M, lcg_seed_max=64,
                                                               weak_keyspace=64),
                                 horizon=T + 8)
    out = {}
    conds = {f"L={L}": np.full(T, L) for L in LS}
    conds["L switches 2<->16"] = np.where((np.arange(T) // 150) % 2 == 0, 2, 16)
    for name, L_seq in conds.items():
        rows = [run_condition(L_seq, s, predictor, T=T, warmup=warmup)
                for s in C.seeds(n_seeds, base=45_000)]
        out[name] = {m: {k: float(np.mean([r[m][k] for r in rows])) for k in rows[0][m]}
                     for m in rows[0]}
    gap = {str(L): (1 - ALPHA) * math.exp(-(ALPHA * math.log(ALPHA)
                                            + (1 - ALPHA) * math.log(1 - ALPHA)))
           * M ** ALPHA for L in LS}
    return {"meta": {"M": M, "alpha": ALPHA, "T": T, "warmup": warmup, "n_seeds": n_seeds,
                     "sensor": SENSOR, "achiever_gap_constant": gap},
            "conditions": out}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    P = style.PALETTE
    R = results["conditions"]
    keys = [k for k in R if k.startswith("L=")]
    Ls = [int(k[2:]) for k in keys]
    h = np.log(Ls)
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 5))
    ax.semilogy(h, [R[k]["oracle law + ACI"]["floor"] for k in keys], color="k",
                lw=2, label="Theorem T floor (any jammer)")
    ax.semilogy(h, [(1 - ALPHA) * L for L in Ls], color=P["grey"], ls=":",
                label="oracle achiever (1-a)L")
    for m, col, mk in (("oracle law + ACI", P["green"], "s"),
                       ("OTS predictor + ACI", P["blue"], "o")):
        ax.semilogy(h, [R[k][m]["set_size"] for k in keys], color=col, marker=mk,
                    label=m)
    sw = R.get("L switches 2<->16")
    if sw:
        for m, col in (("oracle law + ACI", P["green"]), ("OTS predictor + ACI", P["blue"])):
            ax.scatter([sw[m]["h_bar"]], [sw[m]["set_size"]], color=col, marker="*", s=90)
        ax.scatter([sw["oracle law + ACI"]["h_bar"]], [sw["oracle law + ACI"]["floor"]],
                   color="k", marker="*", s=90, label="budget-switching hopper (stars)")
    ax.set_xlabel(r"emitter entropy budget $\bar h$ (nats per hop)")
    ax.set_ylabel(f"mean tones at {1 - ALPHA:.0%} denial target (M={M})")
    ax.set_title("Minimax tone-spend: no jammer beats the floor")
    ax.legend(fontsize=8)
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
    for k, rows in results["conditions"].items():
        print(f"  {k:20s} " + " | ".join(
            f"{m}: size={r['set_size']:.2f} miss={r['miss']:.3f} floor={r['floor']:.2f} "
            f"oracle={r['oracle_size']:.2f} ratio={r['ratio_to_floor']:.2f}"
            for m, r in rows.items()))


if __name__ == "__main__":
    main()

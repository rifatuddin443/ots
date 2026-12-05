"""Experiment 32: active probing -- the causal adaptive-vs-deterministic test (Section 8).

An adaptive (closed-loop) hopper that has never been jammed hops exactly like its base
generator, so a passive collector cannot tell it from a deterministic one. This
experiment shows that, and shows what a *probe* buys: a brief denial burst on the
predicted channel, followed by a check of whether the next hop still lands where the
predictor said (:mod:`fhew.probe`).

Truth: the same base generator either open loop (evasion off) or closed loop (the
red-team :class:`~fhew.evasion.AdaptiveEvasionGenerator`, evasion on). Bases span the
predictability range: an LFSR (algebraically predictable), a peaky Markov hopper
(statistically predictable) and a keyed CSPRNG (unpredictable -- the boundary).

Policies: ``passive`` (never probe), ``fixed/12`` (the Section 8 fallback schedule),
``always``, ``info-gain`` (the analytic myopic rule
``V = q^b [I(A;O|x) + beta P(decide|x)] - lambda c > 0``, :func:`fhew.probe.probe_value`)
and ``bandit`` (a contextual Thompson-sampling bandit, trained on separate
engagements with the realised information gain minus cost as its reward, then frozen).

* **A -- decision accuracy** per policy, base and truth (undecided counts as wrong).
* **B -- exposure** (probe slots spent per engagement) against accuracy. On the LFSR
  the information-gain rule reaches the always-probe accuracy at about the *same*
  exposure (the saving is not there); where it pays is in *not* probing when probing
  is useless -- zero probes on the CSPRNG, where always-probing spends ~48 slots, and
  far fewer on the peaky Markov hopper, which no policy decides reliably.
* **C -- the learned shape.** The bandit's learned probe value per predictability
  bin, beside the analytic expected information gain: probing pays only where the
  predictor is confident enough for a deflection to be visible.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.evasion import NO_EVASION_CFG, AdaptiveEvasionGenerator, EvasionConfig
from fhew.experts import HypothesisSpec
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.probe import (
    KAPPA_EDGES,
    ActiveProber,
    AdaptivityTest,
    AlwaysProbePolicy,
    BanditProbePolicy,
    FixedScheduleProbePolicy,
    InfoGainProbePolicy,
    NeverProbePolicy,
    ProbeConfig,
    expected_info_gain,
    run_probe_engagement,
)
from fhew.sensor import SensorModel

NAME = "exp32_active_probing"
BASES = {"lfsr": ("lfsr", {"length": 7}), "markov": ("markov", {"alpha": 0.05}),
         "csprng": ("csprng", {})}
BASE_LABELS = {"lfsr": "LFSR", "markov": "Markov (peaky)", "csprng": "CSPRNG"}
TRUTHS = ("open_loop", "adaptive")
POLICIES = ("passive", "fixed/12", "always", "info-gain", "bandit")


def _specs():
    return [HypothesisSpec("lfsr", "lfsr", "deterministic", grid={"length": [5, 6, 7]}),
            HypothesisSpec("markov", "markov", "markov"),
            HypothesisSpec("context_mixing", "markov", "context_mixing"),
            HypothesisSpec("barrage", "none", "barrage")]


def _emitter(base: str, truth: str, rng):
    gen, kw = BASES[base]
    cfg = NO_EVASION_CFG if truth == "open_loop" else EvasionConfig()
    return AdaptiveEvasionGenerator.from_family(gen, ChannelSet.of_size(16), rng,
                                                base_params=kw, config=cfg)


def _policy(name, bandit):
    return {"passive": NeverProbePolicy(), "fixed/12": FixedScheduleProbePolicy(12),
            "always": AlwaysProbePolicy(), "info-gain": InfoGainProbePolicy(),
            "bandit": bandit}[name]


def compute(*, M=C.DEFAULT_M, window=120, n_seeds=30, n_train=240, p_d=0.95,
            p_fa=0.01, quick=False, **_) -> dict:
    if quick:
        n_seeds, n_train = 10, 80
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(p_d=p_d, p_fa=p_fa)
    effect = EffectModel(ch)
    cfg = ProbeConfig()
    pred = ChannelPredictor(ch, sensor, specs=_specs())

    # ---- train the bandit on separate engagements (bases x truths, random keys)
    bandit = BanditProbePolicy(rng=np.random.default_rng(1))
    for i in range(n_train):
        base = list(BASES)[i % len(BASES)]
        truth = TRUTHS[(i // len(BASES)) % 2]
        rng = np.random.default_rng(10_000 + i)
        run_probe_engagement(_emitter(base, truth, rng), pred,
                             ActiveProber(ch, effect, bandit, cfg=cfg), sensor, ch, rng,
                             window=window, truth=truth)
    bandit.explore = False                       # deploy the learned value, frozen

    # ---- evaluate every policy on held-out engagements
    rows = {}
    for pol_name in POLICIES:
        pol = _policy(pol_name, bandit)
        rows[pol_name] = {}
        for base in BASES:
            rows[pol_name][base] = {}
            for truth in TRUTHS:
                res = []
                for s in C.seeds(n_seeds):
                    rng = np.random.default_rng(s)
                    res.append(run_probe_engagement(
                        _emitter(base, truth, rng), pred,
                        ActiveProber(ch, effect, pol, cfg=cfg), sensor, ch, rng,
                        window=window, truth=truth))
                dec = [r.decided_at for r in res if r.decided_at is not None]
                rows[pol_name][base][truth] = {
                    "accuracy": float(np.mean([r.correct for r in res])),
                    "wrong": float(np.mean([r.decision not in (None, truth) for r in res])),
                    "undecided": float(np.mean([r.decision is None for r in res])),
                    "decision_slot": float(np.mean(dec)) if dec else None,
                    "probe_slots": float(np.mean([r.n_probe_slots for r in res])),
                    "landed": float(np.mean([r.n_landed for r in res])),
                    "posterior_final": float(np.mean([r.posterior_final for r in res])),
                }
                if pol_name == "info-gain" and base == "lfsr":
                    rows[pol_name][base][truth]["trace"] = res[0].trace

    # ---- analytic expected IG per kappa bin at the prior, with a typical q per bin
    t = AdaptivityTest(cfg)
    reps = [0.07, 0.27, 0.55, 0.9]               # representative kappa per bin
    qs = [0.08, 0.3, 0.6, 0.93]                  # representative hit rate per bin
    ig = []
    for k, q in zip(reps, qs):
        t.ctrl[:] = 1.0
        t.ctrl[np.searchsorted(KAPPA_EDGES, k, side="right")] = [q * 100, (1 - q) * 100]
        ig.append(float((q ** cfg.burst) * expected_info_gain(t, k)))
    return {
        "meta": {"M": M, "window": window, "n_seeds": n_seeds, "n_train": n_train,
                 "p_d": p_d, "p_fa": p_fa, "probe": vars(cfg) | {"rho_grid": list(cfg.rho_grid)},
                 "kappa_edges": list(KAPPA_EDGES)},
        "rows": rows,
        "bandit": {"value_by_kappa": bandit.value_table(1).tolist(),
                   "value_by_kappa_decided": bandit.value_table(0).tolist(),
                   "visits_by_kappa": bandit.count.sum(axis=(1, 2)).tolist()},
        "analytic_ig_by_kappa": ig,
        "probe_cost": cfg.lam * cfg.exposure_cost * cfg.burst,
    }


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    colors = {"passive": style.PALETTE["grey"], "fixed/12": style.PALETTE["orange"],
              "always": style.PALETTE["sky"], "info-gain": style.PALETTE["blue"],
              "bandit": style.PALETTE["vermillion"]}
    rows = results["rows"]
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(16.5, 4.6),
                                        gridspec_kw={"width_ratios": [1.5, 1.0, 0.9]})
    groups = [(b, t) for b in BASE_LABELS for t in TRUTHS]
    x = np.arange(len(groups))
    w = 0.8 / len(POLICIES)
    for i, pol in enumerate(POLICIES):
        vals = [rows[pol][b][t]["accuracy"] for b, t in groups]
        axA.bar(x + (i - (len(POLICIES) - 1) / 2) * w, vals, w, color=colors[pol], label=pol)
    axA.set_xticks(x, [f"{BASE_LABELS[b]}\n{'open loop' if t == 'open_loop' else 'adaptive'}"
                       for b, t in groups], fontsize=8)
    axA.set_ylim(0, 1.08)
    axA.set_ylabel("correct decision rate (undecided = wrong)")
    axA.set_title("A. Telling an adaptive hopper from a deterministic one")
    axA.legend(fontsize=8, ncol=3, loc="upper right")

    for pol in POLICIES:
        for b, mk in zip(BASE_LABELS, ("o", "s", "^")):
            exp = np.mean([rows[pol][b][t]["probe_slots"] for t in TRUTHS])
            acc = np.mean([rows[pol][b][t]["accuracy"] for t in TRUTHS])
            axB.scatter(exp, acc, color=colors[pol], marker=mk, s=55, zorder=3)
    for b, mk in zip(BASE_LABELS, ("o", "s", "^")):
        axB.scatter([], [], color="#555", marker=mk, label=BASE_LABELS[b])
    axB.set_xlabel("probe slots per engagement (exposure)")
    axB.set_ylabel("mean correct decision rate")
    axB.set_ylim(-0.03, 1.05)
    axB.set_title("B. Information per unit of exposure")
    axB.legend(fontsize=8, loc="center right")

    kb = np.arange(len(results["analytic_ig_by_kappa"]))
    edges = [0] + results["meta"]["kappa_edges"] + [1]
    lbl = [f"{edges[i]:.2f}-{edges[i + 1]:.2f}" for i in range(len(edges) - 1)]
    axC.bar(kb - 0.2, results["analytic_ig_by_kappa"], 0.4, color=style.PALETTE["blue"],
            label="analytic  q^b I(A;O|x), at the prior")
    gross = [v + results["probe_cost"] for v in results["bandit"]["value_by_kappa"]]
    axC.bar(kb + 0.2, gross, 0.4, color=style.PALETTE["vermillion"],
            label="bandit's learned value, before cost")
    axC.axhline(results["probe_cost"], color="#333", ls=":", lw=1, label="probe cost  lambda c")
    axC.axhline(0, color="#333", lw=0.6)
    axC.set_xticks(kb, lbl, fontsize=8)
    axC.set_xlabel("predictability kappa")
    axC.set_ylabel("probe value (nats)")
    axC.set_title("C. Where probing pays")
    axC.legend(fontsize=7.5, loc="upper left")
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
    for pol, per in results["rows"].items():
        cells = []
        for b in BASES:
            for t in TRUTHS:
                d = per[b][t]
                cells.append(f"{b[:4]}/{t[:4]}={d['accuracy']:.2f}({d['probe_slots']:.0f})")
        print(f"  {pol:10s} " + "  ".join(cells))
    print("  bandit value by kappa bin:", [round(v, 3) for v in results["bandit"]["value_by_kappa"]],
          " analytic:", [round(v, 3) for v in results["analytic_ig_by_kappa"]])


if __name__ == "__main__":
    main()

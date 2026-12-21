"""Experiment 33: the learned-adversary row -- DQN, PPO and a hopper that refits.

The adversary library lists *learned* hoppers (Section 11: "DQN, PPO, including
reactive variants"); :mod:`fhew.rl.dqn` supplies the DQN hopper, the reactive variant
that **refits when jammed**, and registry generators for both and for the PPO hopper.
Every learned hopper is pretrained against cheap scripted jammers only, then faced
with jammers it never trained against.

* **A -- denial by hopper and jammer.** Hoppers: an oblivious LFSR, the scripted
  evasion radio (hand rule), the online EXP3 bandit, the PPO hopper, the DQN hopper
  (frozen) and the reactive-refit DQN, with the keyed CSPRNG as the unpredictability
  floor. Jammers: scripted spot, scripted barrage, and the OTS predict-then-allocate
  pipeline.
* **B -- denial over the engagement against the OTS pipeline.** The frozen DQN is a
  deterministic policy, so the OTS predictor learns it and its denial *climbs*; the
  reactive variant detects the climb, re-enters learning and holds its denial near
  the floor; the stochastic PPO policy sits near the floor throughout.

**Reading "below the CSPRNG floor".** Several learned hoppers are denied *less* than
the keyed CSPRNG by the OTS pipeline. That does not contradict Theorem 3
(``docs/theory.md``), whose ceiling bounds what any jammer gets *against* a keyed
hopper. It says the pipeline is exploitable: its funding is a deterministic function
of the sensor history, and a learned hopper that reads the sensed jammed band steers
away from what is funded. It is not a lower game value. A jammer that draws its
channels at random each slot (:class:`fhew.rl.env.RandomBarrageJammer`) holds every
hopper, learned ones included, at the uniform-ceiling rate, and PSRO (exp28) ends up
mixing exactly that jammer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.duel import OTSJammer
from fhew.evasion import AdaptiveEvasionGenerator
from fhew.generators import make_generator
from fhew.logging_utils import load_json, save_json
from fhew.rl.dqn import ReactiveRefitHopper, pretrained_hopper
from fhew.rl.env import (EngagementEnv, GeneratorHopper, OTSJammerPolicy, ScriptedJammer,
                         run_engagement)
from fhew.rl.hopper import OnlineBanditHopper
from fhew.rl.psro import fast_ots_specs
from fhew.sensor import SensorModel

NAME = "exp33_rl_adversaries"
HOPPERS = ("lfsr", "evasion", "exp3_bandit", "ppo", "dqn", "dqn_reactive", "csprng")
HOP_LABELS = {"lfsr": "LFSR (oblivious)", "evasion": "evasion (hand rule)",
              "exp3_bandit": "EXP3 bandit", "ppo": "PPO", "dqn": "DQN (frozen)",
              "dqn_reactive": "DQN, refits when jammed", "csprng": "CSPRNG (floor)"}
JAMMERS = ("spot", "barrage", "ots_pipeline")


def _hopper(name: str, ch: ChannelSet, seed: int):
    rng = np.random.default_rng(seed)
    if name == "lfsr":
        return GeneratorHopper(make_generator("lfsr", ch.size, length=7, rng=rng))
    if name == "csprng":
        return GeneratorHopper(make_generator("csprng", ch.size, rng=rng))
    if name == "evasion":
        return GeneratorHopper(AdaptiveEvasionGenerator.from_family(
            "lfsr", ch, rng, base_params={"length": 7}), label="evasion")
    if name == "exp3_bandit":
        return OnlineBanditHopper(ch, rng=rng)
    if name == "ppo":
        h = pretrained_hopper("ppo", ch.size).freeze()
        h.rng = h.policy.rng = rng
        return h
    if name == "dqn":
        h = pretrained_hopper("dqn", ch.size).freeze()
        h.rng = rng
        return h
    if name == "dqn_reactive":
        return ReactiveRefitHopper(ch, base=pretrained_hopper("dqn", ch.size), rng=rng,
                                   seed=seed)
    raise ValueError(name)


def compute(*, M=C.DEFAULT_M, window=150, n_seeds=30, budget=3.0, max_tones=4,
            p_d=0.95, p_fa=0.01, quick=False, **_) -> dict:
    if quick:
        n_seeds, window = 5, 100
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(p_d=p_d, p_fa=p_fa)
    effect = EffectModel(ch)
    env = EngagementEnv(ch, sensor, effect, window=window)
    jammers = {
        "spot": ScriptedJammer(ch, effect, budget, mode="spot"),
        "barrage": ScriptedJammer(ch, effect, budget, mode="barrage", n_tones=max_tones),
        "ots_pipeline": OTSJammerPolicy(OTSJammer(ch, sensor, effect, budget=budget,
                                                  max_tones=max_tones,
                                                  specs=fast_ots_specs())),
    }
    table, curves, refits = {}, {}, {}
    for hn in HOPPERS:
        table[hn] = {}
        for jn, jam in jammers.items():
            den, traces, rf = [], [], []
            for s in C.seeds(n_seeds):
                h = _hopper(hn, ch, s)
                rec = run_engagement(h, jam, env, np.random.default_rng(1000 + s))
                den.append(rec.denied_frac())
                traces.append(rec.denied.astype(float))
                if hn == "dqn_reactive":
                    rf.append((h.refits, h.refit_slots))
            table[hn][jn] = {"denied_mean": float(np.mean(den)),
                             "denied_std": float(np.std(den))}
            if jn == "ots_pipeline":
                curves[hn] = np.mean(traces, axis=0).tolist()
                if rf:
                    refits = {"refits_mean": float(np.mean([r[0] for r in rf])),
                              "refit_slots_mean": float(np.mean([r[1] for r in rf]))}
    return {"meta": {"M": M, "window": window, "n_seeds": n_seeds, "budget": budget,
                     "max_tones": max_tones, "p_d": p_d, "p_fa": p_fa,
                     "pretraining": "scripted spot/barrage/static mix only"},
            "table": table, "curves_vs_ots": curves, "reactive_refits": refits}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    colors = {"lfsr": style.PALETTE["blue"], "evasion": style.PALETTE["sky"],
              "exp3_bandit": style.PALETTE["purple"], "ppo": style.PALETTE["green"],
              "dqn": style.PALETTE["orange"], "dqn_reactive": style.PALETTE["vermillion"],
              "csprng": style.PALETTE["grey"]}
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14.5, 4.8),
                                   gridspec_kw={"width_ratios": [1.25, 1.0]})
    tab = results["table"]
    x = np.arange(len(JAMMERS))
    w = 0.8 / len(HOPPERS)
    for i, hn in enumerate(HOPPERS):
        vals = [tab[hn][j]["denied_mean"] for j in JAMMERS]
        axA.bar(x + (i - (len(HOPPERS) - 1) / 2) * w, vals, w, color=colors[hn],
                label=HOP_LABELS[hn])
    axA.set_xticks(x, ["scripted spot", "scripted barrage", "OTS pipeline"])
    axA.set_ylabel("fraction of hops denied")
    axA.set_ylim(0, 1.02)
    axA.set_title("A. Learned adversaries vs jammers they never trained against")
    axA.legend(fontsize=7.5, ncol=2, loc="upper left")

    k = 15
    for hn in ("dqn", "dqn_reactive", "ppo", "csprng"):
        c = np.asarray(results["curves_vs_ots"][hn])
        sm = np.convolve(c, np.ones(k) / k, mode="valid")
        axB.plot(np.arange(len(sm)) + k // 2, sm, color=colors[hn], lw=2,
                 label=HOP_LABELS[hn])
    rf = results.get("reactive_refits") or {}
    if rf:
        axB.text(0.98, 0.95, f"reactive DQN: {rf['refits_mean']:.1f} refits, "
                 f"{rf['refit_slots_mean']:.0f} slots learning / engagement",
                 transform=axB.transAxes, ha="right", va="top", fontsize=8)
    axB.set_xlabel("slot")
    axB.set_ylabel(f"denied (rolling mean over {k} slots)")
    axB.set_ylim(0, 0.6)
    axB.set_title("B. Against the OTS pipeline over the engagement")
    axB.legend(fontsize=8, loc="upper left")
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
    for hn, row in results["table"].items():
        print(f"  {hn:13s} " + "  ".join(f"{j}={row[j]['denied_mean']:.3f}" for j in JAMMERS))
    print("  reactive refits:", results["reactive_refits"])


if __name__ == "__main__":
    main()

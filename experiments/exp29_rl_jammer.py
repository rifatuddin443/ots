"""Experiment 29: the end-to-end learned jammer baseline (thesis Section 12).

The OTS jammer is a *pipeline*: a sensor-aware identification bank, a calibrated
next-channel predictor, and a threshold-aware allocator. A fair question is what a
*monolithic learned* jammer -- one policy mapping the sensor stream straight to a
power vector, with no identification, predictor, or calibration -- achieves against
the same adversaries, as the baseline that shows "what the pipeline's structure is
worth" (and what the distribution-free guarantee costs). :mod:`fhew.rl.jammer`
provides it; this experiment measures it.

Protocol (fixed after an audit). Each learned jammer trains against **one key** of
its hopper family, with a fresh trajectory / phase every episode (so it cannot replay
a tape), and is evaluated twice: on fresh trajectories of the *training key*
(``denied_mean``) and on **held-out keys** of the same family (``heldout_mean``).
An earlier version trained and evaluated on one fixed tape, which let the policy
memorise the sequence and overstated what it learned.

Two panels:

* **A -- denial by jammer, per hopper family.** Scripted spot / barrage, the OTS
  pipeline, and the learned PPO jammer, each against an LFSR (structured,
  algebraically predictable), a peaky and a broad first-order Markov (statistically
  predictable), and a keyed CSPRNG (unpredictable). On the training key the learned
  jammer learns a peaky Markov hopper's transition structure (~0.57 denial vs the
  pipeline's ~0.75) but that is *per-key memorisation*: on held-out keys it falls
  to the barrage level (~0.12), while the pipeline, which learns online, keeps
  ~0.65. It cannot crack an LFSR at all (~0.14 vs the pipeline's ~0.82) and both
  floor on the CSPRNG at the uniform ceiling ``G*``. So end-to-end learning
  recovers *a* key's statistics, not the family's structure -- the pipeline's
  online experts are what generalise.
* **B -- learning curves.** Denial vs policy-gradient iteration on the training key
  and on held-out keys: on the peaky Markov the training-key curve climbs
  (~0.15 -> ~0.51) while the held-out curve stays flat at the floor; on the CSPRNG
  both stay at the floor.

A distributionally-robust (CVaR-over-adversaries) training objective is available in
the library (:func:`fhew.rl.jammer.train_jammer_robust`, and the per-episode
``PPOConfig.cvar_alpha``). It is not the headline here because, in this environment,
harder-to-predict adversaries are also inherently *less jammable*, so the worst-case
adversary has little headroom and the robust objective trades mean denial for only a
small worst-case gain -- the predictability boundary bounds robustness too.

Every jammer reads only the sensor stream and acts through the shared
``EffectModel`` (one g and tau), so the comparison is on one physics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.duel import OTSJammer
from fhew.generators import make_generator
from fhew.logging_utils import load_json, save_json
from fhew.rl.agents import PPOConfig
from fhew import theory as TH
from fhew.rl.env import (EngagementEnv, GeneratorHopper, OTSJammerPolicy, ScriptedJammer,
                         family_factory, fixed_key_factory, run_engagement)
from fhew.rl.jammer import RLJammerAgent, train_jammer
from fhew.rl.psro import fast_ots_specs
from fhew.sensor import SensorModel

NAME = "exp29_rl_jammer"

# Hopper families. Training uses ONE key per family (so the structure -- the LFSR's
# m-sequence, the Markov matrix -- is learnable across episodes) but a FRESH trajectory
# every episode (a new Markov path, a random LFSR / CSPRNG phase): the learner can learn
# the emitter, not memorise its tape. (An earlier version rebuilt the generator from the
# same seed each episode, so every episode replayed one identical channel tape; the
# "learned" jammer scored 0.17 on a keyed CSPRNG -- above the 0.12 ceiling of Theorem 3 --
# by memorising it.) Evaluation is on fresh trajectories of the training key AND on
# held-out keys (new emitters of the family).
FAMILIES = {
    "lfsr": ("lfsr", {"length": 7}),
    "markov_peaky": ("markov", {"alpha": 0.05}),
    "markov_broad": ("markov", {"alpha": 0.3}),
    "csprng": ("csprng", {}),
}
FAM_LABELS = {"lfsr": "LFSR", "markov_peaky": "Markov (peaky)",
              "markov_broad": "Markov (broad)", "csprng": "CSPRNG"}


def _train_opponent(fam: str, key_seed: int, M: int = 16) -> GeneratorHopper:
    gen_name, kw = FAMILIES[fam]
    return GeneratorHopper(factory=fixed_key_factory(gen_name, M, key_seed, **kw))


def _heldout_opponent(fam: str, M: int = 16) -> GeneratorHopper:
    gen_name, kw = FAMILIES[fam]
    return GeneratorHopper(factory=family_factory(gen_name, M, **kw))


def _eval(jammer, hop: GeneratorHopper, env, *, n_seeds: int, seed0: int = 500) -> list[float]:
    """Per-episode denial of a (reset-able) jammer; ``hop`` is reseeded every episode."""
    return [run_engagement(hop, jammer, env, np.random.default_rng(seed0 + s)).denied_frac()
            for s in range(n_seeds)]


def compute(*, M=C.DEFAULT_M, window=100, n_seeds=30, budget=3.0, max_tones=4,
            p_d=0.95, p_fa=0.01, train_iters=40, train_episodes=12, cvar_alpha=0.4,
            key_seed=77, quick=False, **_) -> dict:
    if quick:
        n_seeds, train_iters, train_episodes, window = 6, 20, 10, 80
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(p_d=p_d, p_fa=p_fa)
    effect = EffectModel(ch, tau=1.0)
    env = EngagementEnv(ch, sensor, effect, window=window)

    # Fixed jammers (no training).
    spot = ScriptedJammer(ch, effect, budget, mode="spot", label="spot")
    barrage = ScriptedJammer(ch, effect, budget, mode="barrage", n_tones=max_tones,
                             label="barrage")
    ots = OTSJammerPolicy(OTSJammer(ch, sensor, effect, budget=budget, max_tones=max_tones,
                                    specs=fast_ots_specs()), label="ots_pipeline")

    panelA = {}
    for fam in FAMILIES:
        train_opp = _train_opponent(fam, key_seed, M)
        # A learned specialist jammer per family (it knows which family it faces).
        rlj = train_jammer(lambda: train_opp, ch, effect, env, budget=budget,
                           max_tones=max_tones, n_iters=train_iters,
                           episodes_per_iter=train_episodes, cfg=PPOConfig(),
                           rng=np.random.default_rng(10)).freeze()
        row = {}
        for name, jam in (("spot", spot), ("barrage", barrage), ("ots_pipeline", ots),
                          ("rl_jammer", rlj)):
            d = _eval(jam, _train_opponent(fam, key_seed, M), env, n_seeds=n_seeds)
            h = _eval(jam, _heldout_opponent(fam, M), env, n_seeds=n_seeds, seed0=900)
            row[name] = {"denied_mean": float(np.mean(d)), "denied_std": float(np.std(d)),
                         "heldout_mean": float(np.mean(h)), "heldout_std": float(np.std(h))}
        panelA[fam] = row

    # Panel B: learning curves -- denial vs training iteration on a learnable
    # (peaky Markov) hopper and an unlearnable CSPRNG.
    eval_seeds = max(n_seeds, 16)
    total_iters = max(train_iters, 40)
    eval_every = max(4, total_iters // 10)
    curves = {}
    for fam in ("markov_peaky", "csprng"):
        curves[fam] = _learning_curve(ch, effect, env, fam, key_seed, budget, max_tones,
                                      total_iters=total_iters, eval_every=eval_every,
                                      episodes_per_iter=train_episodes, eval_seeds=eval_seeds,
                                      seed=20)
    panelB = {"curves": curves, "eval_every": eval_every, "total_iters": total_iters,
              "eval_seeds": eval_seeds}

    ceiling = TH.uniform_denial_ceiling(effect, budget, max_tones=max_tones)
    return {"meta": {"M": M, "window": window, "n_seeds": n_seeds, "budget": budget,
                     "max_tones": max_tones, "p_d": p_d, "p_fa": p_fa,
                     "train_iters": train_iters, "train_episodes": train_episodes,
                     "cvar_alpha": cvar_alpha, "key_seed": key_seed,
                     "uniform_ceiling": ceiling,
                     "protocol": "train: one key, fresh trajectory/phase per episode; "
                                 "eval: fresh trajectories of the train key (denied_mean) "
                                 "and held-out keys (heldout_mean)"},
            "panelA": panelA, "panelB": panelB}


def _learning_curve(ch, effect, env, fam, key_seed, budget, max_tones, *, total_iters,
                    eval_every, episodes_per_iter, eval_seeds, seed) -> dict:
    """Denial vs training iteration for a learned jammer against one hopper family,
    on fresh trajectories of the training key and on held-out keys."""
    agent = RLJammerAgent(ch, effect, budget, rng=np.random.default_rng(seed),
                          max_tones=max_tones, training=True)
    train_opp = _train_opponent(fam, key_seed, ch.size)
    cfg = PPOConfig()
    rng = np.random.default_rng(seed)

    def eval_denial() -> tuple[float, float]:
        fr = agent.freeze()
        return (float(np.mean(_eval(fr, _train_opponent(fam, key_seed, ch.size), env,
                                    n_seeds=eval_seeds, seed0=800))),
                float(np.mean(_eval(fr, _heldout_opponent(fam, ch.size), env,
                                    n_seeds=eval_seeds, seed0=1300))))

    d0, h0 = eval_denial()
    iters, denial, heldout = [0], [d0], [h0]
    done = 0
    while done < total_iters:
        for _ in range(eval_every):
            for _ in range(episodes_per_iter):
                run_engagement(train_opp, agent, env, rng)
                agent.end_episode()
            agent.learn(cfg)
            done += 1
        d, h = eval_denial()
        iters.append(done)
        denial.append(d)
        heldout.append(h)
    return {"iters": iters, "denial": denial, "heldout": heldout}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Panel A: grouped bars, jammer type per hopper family.
    fams = list(results["panelA"].keys())
    jammers = ["spot", "barrage", "ots_pipeline", "rl_jammer"]
    jlabels = {"spot": "spot", "barrage": "barrage", "ots_pipeline": "OTS pipeline",
               "rl_jammer": "learned PPO jammer"}
    colors = {"spot": style.PALETTE["grey"], "barrage": style.PALETTE["sky"],
              "ots_pipeline": style.PALETTE["blue"], "rl_jammer": style.PALETTE["vermillion"]}
    x = np.arange(len(fams)); w = 0.2
    for k, jm in enumerate(jammers):
        vals = [results["panelA"][f][jm]["denied_mean"] for f in fams]
        axA.bar(x + (k - 1.5) * w, vals, w, label=jlabels[jm], color=colors[jm])
        ho = [results["panelA"][f][jm].get("heldout_mean") for f in fams]
        if all(v is not None for v in ho):
            axA.scatter(x + (k - 1.5) * w, ho, marker="_", s=110, color="k", zorder=3,
                        label="held-out keys" if k == 0 else None)
    axA.set_xticks(x); axA.set_xticklabels([FAM_LABELS[f] for f in fams], fontsize=8)
    axA.set_ylabel("fraction of hops denied"); axA.set_ylim(0, 1.05)
    axA.set_title("A. Learned jammer vs pipeline, per hopper family")
    axA.legend(fontsize=8, loc="upper right", ncol=2)

    # Panel B: learning curves on a learnable vs unlearnable hopper.
    b = results["panelB"]
    cm = {"markov_peaky": style.PALETTE["vermillion"], "csprng": style.PALETTE["grey"]}
    for fam, c in b["curves"].items():
        axB.plot(c["iters"], c["denial"], "-o", ms=4, color=cm[fam],
                 label=f"{FAM_LABELS[fam]}: train key, fresh trajectories")
        if "heldout" in c:
            axB.plot(c["iters"], c["heldout"], "--x", ms=4, color=cm[fam], alpha=0.7,
                     label=f"{FAM_LABELS[fam]}: held-out keys")
    if "uniform_ceiling" in results["meta"]:
        axB.axhline(results["meta"]["uniform_ceiling"], color=style.PALETTE["black"],
                    ls=":", lw=1.0, alpha=0.6, label="uniform ceiling $G^*$ (Thm 3)")
    axB.set_xlabel("policy-gradient training iteration")
    axB.set_ylabel("fraction of hops denied")
    axB.set_ylim(0, max(0.6, max(max(c["denial"]) for c in b["curves"].values()) + 0.08))
    axB.set_title("B. Learned jammer: learns structure, floors on CSPRNG")
    axB.legend(fontsize=7, loc="center right")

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
    if args.plot_only:
        results = load_json(jpath)
    else:
        results = compute(n_seeds=args.n_seeds, quick=args.quick)
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for fam, row in results["panelA"].items():
        print(f"  {fam:13s} " + "  ".join(
            f"{k}={row[k]['denied_mean']:.2f}/{row[k].get('heldout_mean', float('nan')):.2f}"
            for k in ("spot", "barrage", "ots_pipeline", "rl_jammer")) + "  (train key/held-out)")
    b = results["panelB"]
    for fam, c in b["curves"].items():
        print(f"  learning curve {fam:13s}: {c['denial'][0]:.2f} -> {c['denial'][-1]:.2f} "
              f"(held-out {c.get('heldout', [float('nan')])[0]:.2f} -> "
              f"{c.get('heldout', [float('nan')])[-1]:.2f}) over {c['iters'][-1]} iters")
    print(f"  uniform ceiling G* = {results['meta'].get('uniform_ceiling', float('nan')):.3f}")


if __name__ == "__main__":
    main()

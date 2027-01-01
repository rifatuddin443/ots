"""Experiment 71: OTS against the RL / deep-RL frequency hoppers of the literature.

Recent anti-jamming FH work makes the hopper a reinforcement learner (Q-learning,
DQN, DRQN, bandits) and recent FH-*prediction* work makes the jammer one. exp33 tested
OTS against learned hoppers this codebase designed itself; this experiment tests it
against the published schemes, re-implemented from their papers in
:mod:`fhew.rl.literature`, each trained in its own paper's jamming environment first:

* WAH-QL and WAH-DQN (Qi et al., IEEE TVT 2024) in their multi-channel blocking
  environment (fixed ``N x T`` jamming matrix + barrage band);
* HAQL and its SARSA / epsilon-greedy-QL baselines (Zhang et al., China Commun.
  2026), and AFS MA-DRQN (Cheng et al., IEEE OJ-COMS 2025), in the complex
  broadband + narrowband + sweep environment;
* block-shifted RL FH (Zhang, Wu et al., IEEE TVT 2023) and a Tsallis-INF bandit
  hopper (the D-PACT-AFH line, 2026) in the Qi environment;
* a spectrum-waterfall double DQN (Liu 2018 / Chang 2022 / Li 2022) against the
  first-order Markov predictive jammer of Grekhov et al. (2026).

Parts:

* **A -- passive next-hop prediction.** The trained hopper keeps learning while OTS
  watches it through a lossy sensor (strong / typical / contested). OTS is zero-shot.
  Competitors: the classical online predictors of exp23 (Markov-1, PPM, CTW), a
  channel-frequency predictor, and the RL predictors of the FH-prediction literature
  (tabular Q-learning and DQN predictors) *pretrained on streams from the same hopper
  in the same environment*. The ceiling is the **policy oracle**: it knows the
  learner's full internal state and feedback, but not its PN key.
* **B -- channel scaling** (Qi et al.'s axis: wideband, many channels).
* **C -- closed loop.** The trained hopper, still learning, faces jammers at one
  matched budget of tones: random barrage, the Markov predictive jammer, the tabular-Q
  and DQN jammers (online, and DQN pretrained against that hopper), and the OTS
  predict-then-allocate pipeline. Metric: fraction of hops denied.
* **D -- the learning phase.** An untrained hopper learns from scratch in its home
  environment while OTS predicts it: how predictable is an RL hopper *while* it learns?
"""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from experiments.exp23_prediction_baselines import CTW, PPM, Markov1
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.duel import OTSJammer
from fhew.logging_utils import load_json, save_json
from fhew.metrics import bootstrap_ci
from fhew.predict import ChannelPredictor
from fhew.rl import literature as L
from fhew.rl.env import (EngagementEnv, OTSJammerPolicy, RandomBarrageJammer,
                         run_engagement)
from fhew.sensor import SensorModel

NAME = "exp71_rl_literature"

SENSORS = {"strong": (0.95, 0.01), "typical": (0.8, 0.02), "contested": (0.6, 0.05)}
HOPPERS = tuple(L.HOPPERS)
HOP_LABELS = {"wah_ql": "WAH-QL", "wah_dqn": "WAH-DQN", "haql": "HAQL", "sarsa": "SARSA",
              "eps_ql": "eps-QL", "afs_drqn": "AFS MA-DRQN", "block_shift": "block-shift RL",
              "waterfall_ddqn": "waterfall DDQN", "tsallis_inf": "Tsallis-INF"}
PREDICTORS = ("ots", "ots_switch", "markov1", "ppm", "ctw", "frequency", "rl_q", "rl_dqn")
PRED_LABELS = {"ots": "OTS", "ots_switch": "OTS + switch monitor", "markov1": "Markov-1",
               "ppm": "PPM", "ctw": "CTW", "frequency": "channel frequency",
               "rl_q": "Q-learning predictor (pretrained)",
               "rl_dqn": "DQN predictor (pretrained)",
               "oracle": "policy oracle (knows the learner's state, incl. the jamming it senses)"}
JAMMERS = ("random_barrage", "markov_predictive", "q_jammer", "q_jammer_pre", "dqn_jammer",
           "dqn_jammer_pre", "ots")
#: engagements an RL jammer is pretrained for against the very hopper it then faces
N_JAM_PRETRAIN = 20
JAM_LABELS = {"home": "paper's own jammer", "random_barrage": "random barrage",
              "markov_predictive": "Markov predictive", "q_jammer": "Q-learning jammer",
              "q_jammer_pre": "Q-learning jammer (pretrained)",
              "dqn_jammer": "DQN jammer", "dqn_jammer_pre": "DQN jammer (pretrained)",
              "ots": "OTS pipeline"}

#: training budget per hopper: (slots, episode length). The Qi hoppers train on the
#: paper's T = 9-slot episodes (8000 of them, a random initial channel each); the
#: Zhang parameter learners get i_max = 3000 decisions of 20 slots.
TRAIN = {"wah_ql": (72_000, 9), "wah_dqn": (72_000, 9), "haql": (60_000, 200),
         "sarsa": (60_000, 200), "eps_ql": (60_000, 200), "afs_drqn": (20_000, 200),
         "block_shift": (20_000, 200), "waterfall_ddqn": (20_000, 200),
         "tsallis_inf": (10_000, 200)}
STEADY = 60


# ----------------------------------------------------------------- helpers
class Frequency:
    """Predict the most-used channel so far (clean slots): RL hoppers often settle."""

    def __init__(self, M):
        self.M = M
        self.reset()

    def reset(self):
        self.n = np.ones(self.M)

    def observe(self, obs):
        if len(obs.detections) == 1:
            self.n[obs.detections[0].channel] += 1.0

    def predict(self):
        return self.n / self.n.sum()


class _Recorder(L.HopperPolicy):
    """Pass-through that records the oracle view (``last_dist``) behind each hop."""

    def __init__(self, inner):
        self.inner = inner
        self.label = getattr(inner, "label", "hopper")
        self.dists: list[np.ndarray] = []

    def reset(self):
        self.inner.reset()
        self.dists = []

    def act(self, obs):
        a = self.inner.act(obs)
        self.dists.append(np.asarray(self.inner.last_dist, dtype=np.float64).copy())
        return a

    def observe_reward(self, r):
        self.inner.observe_reward(r)


def _setup(M: int, p_d: float = 0.95, p_fa: float = 0.01, window: int = 200):
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(p_d=p_d, p_fa=p_fa)
    effect = EffectModel(ch)
    env = EngagementEnv(ch, sensor, effect, window=window)
    return ch, sensor, effect, env


def trained_hopper(name: str, ch, effect, env, seed: int, *, scale: float = 1.0):
    """A fresh hopper trained in its home environment (the paper's own)."""
    fac, home, _ = L.HOPPERS[name]
    h = fac(ch, seed)
    jam = L.home_jammer(home, ch, effect, seed=seed)
    n, ep = TRAIN[name]
    L.train_hopper(h, jam, env, n_slots=int(n * scale), episode=ep,
                   rng=np.random.default_rng(seed + 11))
    return h, jam


def _calls(pred, observations, kind: str) -> np.ndarray:
    """Row t: the predictor's distribution for channel t+1 after observing 0..t."""
    out = []
    for o in observations[:-1]:
        pred.observe(o)
        p = pred.predict_next() if kind == "ots" else pred.predict()
        out.append(np.asarray(p, dtype=np.float64))
    pred.observe(observations[-1])
    return np.asarray(out)


def _score(P: np.ndarray, true: np.ndarray) -> dict:
    nxt = true[1:]
    order = np.argsort(-P, axis=1)
    hit1 = order[:, 0] == nxt
    hit3 = (order[:, :3] == nxt[:, None]).any(axis=1)
    pt = P[np.arange(len(nxt)), nxt]
    return {"top1": float(hit1.mean()), "top3": float(hit3.mean()),
            "steady": float(hit1[-STEADY:].mean()),
            "logloss": float(np.mean(-np.log(np.maximum(pt, 1e-12))))}


def _oracle(dists: list[np.ndarray], true: np.ndarray) -> dict:
    D = np.asarray(dists[1:len(true)])
    nxt = true[1:]
    mx = D.max(axis=1)
    pt = D[np.arange(len(nxt)), nxt]
    return {"top1": float(mx.mean()), "steady": float(mx[-STEADY:].mean()),
            "logloss": float(np.mean(-np.log(np.maximum(pt, 1e-12))))}


def _deploy(h, jam, env, rng):
    rec_h = _Recorder(h)
    h.learning = True
    rec = run_engagement(rec_h, jam, env, rng)
    return rec, rec_h.dists


def _pretrained_rl(kind, h, jam, env, sensor, ch, seed, n_streams):
    """An RL predictor trained passively on ``n_streams`` streams of this hopper."""
    pred = L.RLPredictor(ch.size, kind=kind, seed=seed)
    hh = copy.deepcopy(h)
    for k in range(n_streams):
        rec = run_engagement(hh, jam, env, np.random.default_rng(seed * 31 + k))
        obs = sensor.observe(rec.true_channel, ch, np.random.default_rng(seed * 37 + k))
        pred.reset()
        for o in obs:
            pred.observe(o)
    pred.reset()
    return pred


# ------------------------------------------------------------------ part A
def job_predict(args) -> dict:
    name, seed, M, window, sensors, n_pre, scale = args
    ch, _, effect, env = _setup(M, window=window)
    h, jam = trained_hopper(name, ch, effect, env, seed, scale=scale)
    rec, dists = _deploy(copy.deepcopy(h), jam, env, np.random.default_rng(seed + 101))
    true = rec.true_channel
    out = {"oracle": _oracle(dists, true), "denied": rec.denied_frac(),
           "distinct": int(len(set(true.tolist())))}
    for sname, (pd, pfa) in sensors.items():
        sensor = SensorModel(pd, pfa)
        obs = sensor.observe(true, ch, np.random.default_rng(seed + 202))
        env_s = replace(env, sensor=sensor)
        row = {}
        row["ots"] = _score(_calls(ChannelPredictor(ch, sensor), obs, "ots"), true)
        row["ots_switch"] = _score(_calls(ChannelPredictor(ch, sensor, monitor=True), obs,
                                          "ots"), true)
        row["markov1"] = _score(_calls(Markov1(M), obs, "b"), true)
        row["ppm"] = _score(_calls(PPM(M), obs, "b"), true)
        row["ctw"] = _score(_calls(CTW(M), obs, "b"), true)
        row["frequency"] = _score(_calls(Frequency(M), obs, "b"), true)
        for kind in ("q", "dqn"):
            pred = _pretrained_rl(kind, h, jam, env_s, sensor, ch, seed, n_pre)
            row[f"rl_{kind}"] = _score(_calls(pred, obs, "b"), true)
        out[sname] = row
    return {"hopper": name, "seed": seed, **out}


# ------------------------------------------------------------------ part B
def job_scaling(args) -> dict:
    name, seed, M, window, scale = args
    ch, sensor, effect, env = _setup(M, window=window)
    h, jam = trained_hopper(name, ch, effect, env, seed, scale=scale)
    rec, dists = _deploy(h, jam, env, np.random.default_rng(seed + 101))
    true = rec.true_channel
    obs = sensor.observe(true, ch, np.random.default_rng(seed + 202))
    return {"hopper": name, "seed": seed, "M": M, "denied": rec.denied_frac(),
            "oracle": _oracle(dists, true),
            "ots": _score(_calls(ChannelPredictor(ch, sensor), obs, "ots"), true),
            "markov1": _score(_calls(Markov1(M), obs, "b"), true),
            "ppm": _score(_calls(PPM(M), obs, "b"), true),
            "frequency": _score(_calls(Frequency(M), obs, "b"), true)}


# ------------------------------------------------------------------ part C
def _jammer(jn, ch, sensor, effect, n_tones, seed, *, h=None, env=None):
    budget = float(effect.costs()[0]) * n_tones
    if jn == "random_barrage":
        return RandomBarrageJammer(ch, effect, budget, max_tones=n_tones, seed=seed)
    if jn == "markov_predictive":
        return L.MarkovPredictiveJammer(ch, effect, n_tones=n_tones)
    if jn in ("q_jammer", "q_jammer_pre", "dqn_jammer", "dqn_jammer_pre"):
        cls = L.QLearningJammer if jn.startswith("q_") else L.DQNJammer
        jam = cls(ch, effect, n_tones=n_tones, seed=seed)
        if jn.endswith("_pre"):               # target-trained against this very hopper
            hh = copy.deepcopy(h)
            for k in range(N_JAM_PRETRAIN):
                run_engagement(hh, jam, env, np.random.default_rng(seed * 41 + k))
        return jam
    if jn == "ots":
        return OTSJammerPolicy(OTSJammer(ch, sensor, effect, budget=budget,
                                         max_tones=n_tones))
    raise ValueError(jn)


def job_closed(args) -> dict:
    name, seed, M, window, n_tones, scale = args
    ch, sensor, effect, env = _setup(M, window=window)
    h, home = trained_hopper(name, ch, effect, env, seed, scale=scale)
    out = {}
    rec = run_engagement(copy.deepcopy(h), home, env, np.random.default_rng(seed + 303))
    out["home"] = {"denied": rec.denied_frac(), "late": float(rec.denied[window // 2:].mean())}
    for jn in JAMMERS:
        jam = _jammer(jn, ch, sensor, effect, n_tones, seed, h=h, env=env)
        rec = run_engagement(copy.deepcopy(h), jam, env, np.random.default_rng(seed + 303))
        out[jn] = {"denied": rec.denied_frac(),
                   "late": float(rec.denied[window // 2:].mean()),
                   "trace": rec.denied.astype(float).tolist()}
    return {"hopper": name, "seed": seed, **out}


# ------------------------------------------------------------------ part D
def job_learning(args) -> dict:
    name, seed, M, window = args
    ch, sensor, effect, env = _setup(M, window=window)
    fac, home, _ = L.HOPPERS[name]
    h = fac(ch, seed)
    jam = L.home_jammer(home, ch, effect, seed=seed)
    rec, dists = _deploy(h, jam, env, np.random.default_rng(seed + 404))
    true = rec.true_channel
    obs = sensor.observe(true, ch, np.random.default_rng(seed + 505))
    P = _calls(ChannelPredictor(ch, sensor, monitor=True), obs, "ots")
    hit = (P.argmax(axis=1) == true[1:]).astype(float)
    orc = np.asarray(dists[1:len(true)]).max(axis=1)
    return {"hopper": name, "seed": seed, "ots_hit": hit.tolist(), "oracle": orc.tolist(),
            "denied": rec.denied.astype(float).tolist()}


# ---------------------------------------------------------------- driver
def _pool_map(fn, jobs, n_jobs):
    if n_jobs <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(n_jobs) as ex:
        return list(ex.map(fn, jobs, chunksize=1))


def _ci(vals) -> dict:
    v = np.asarray(vals, dtype=float)
    lo, hi = bootstrap_ci(v)
    return {"mean": float(v.mean()), "lo": lo, "hi": hi, "n": int(v.size)}


def compute(*, M=C.DEFAULT_M, window=200, n_seeds=20, n_tones=3, n_pre=5,
            scaling_M=(16, 32, 64, 128), scaling_hoppers=("wah_ql", "wah_dqn", "haql"),
            learning_hoppers=("wah_dqn", "haql", "afs_drqn", "waterfall_ddqn", "tsallis_inf"),
            learning_window=900, closed_window=300, n_jobs=4, quick=False,
            parts=("A", "B", "C", "D"), **_) -> dict:
    scale = 1.0
    if quick:
        n_seeds, n_pre, scale = 3, 2, 0.3
        scaling_M, learning_window = (16, 64), 400
    seeds = C.seeds(n_seeds)
    res: dict = {"meta": {"M": M, "window": window, "n_seeds": n_seeds, "n_tones": n_tones,
                          "n_pretrain_streams": n_pre, "sensors": SENSORS,
                          "train_budget": {k: list(v) for k, v in TRAIN.items()},
                          "train_scale": scale, "steady_window": STEADY,
                          "citations": {k: v[2] for k, v in L.HOPPERS.items()},
                          "home_env": {k: v[1] for k, v in L.HOPPERS.items()}}}

    if "A" in parts:
        rows = _pool_map(job_predict, [(h, s, M, window, SENSORS, n_pre, scale)
                                       for h in HOPPERS for s in seeds], n_jobs)
        A = {}
        for h in HOPPERS:
            rr = [r for r in rows if r["hopper"] == h]
            A[h] = {"denied": _ci([r["denied"] for r in rr]),
                    "distinct": _ci([r["distinct"] for r in rr]),
                    "oracle": {m: _ci([r["oracle"][m] for r in rr])
                               for m in ("top1", "steady", "logloss")}}
            for sn in SENSORS:
                A[h][sn] = {p: {m: _ci([r[sn][p][m] for r in rr])
                                for m in ("top1", "top3", "steady", "logloss")}
                            for p in PREDICTORS}
                # paired OTS-minus-best-competitor difference on steady top-1
                comp = [p for p in PREDICTORS if not p.startswith("ots")]
                best = max(comp, key=lambda p: A[h][sn][p]["steady"]["mean"])
                d = [r[sn]["ots"]["steady"] - r[sn][best]["steady"] for r in rr]
                A[h][sn]["ots_minus_best"] = {"best": best, **_ci(d)}
        res["A"] = A

    if "B" in parts:
        rows = _pool_map(job_scaling, [(h, s, m, window, scale) for h in scaling_hoppers
                                       for m in scaling_M for s in seeds[:max(3, n_seeds // 2)]],
                         n_jobs)
        B = {}
        for h in scaling_hoppers:
            B[h] = {}
            for m in scaling_M:
                rr = [r for r in rows if r["hopper"] == h and r["M"] == m]
                B[h][str(m)] = {"denied": _ci([r["denied"] for r in rr]),
                                "oracle": _ci([r["oracle"]["steady"] for r in rr]),
                                **{p: _ci([r[p]["steady"] for r in rr])
                                   for p in ("ots", "markov1", "ppm", "frequency")}}
        res["B"] = B

    if "C" in parts:
        rows = _pool_map(job_closed, [(h, s, M, closed_window, n_tones, scale)
                                      for h in HOPPERS for s in seeds], n_jobs)
        Cres = {}
        for h in HOPPERS:
            rr = [r for r in rows if r["hopper"] == h]
            Cres[h] = {j: {"denied": _ci([r[j]["denied"] for r in rr]),
                           "late": _ci([r[j]["late"] for r in rr])}
                       for j in ("home", *JAMMERS)}
            rl = [j for j in JAMMERS if j not in ("ots", "random_barrage")]
            best = max(rl, key=lambda j: Cres[h][j]["denied"]["mean"])
            Cres[h]["ots_minus_best_competitor"] = {"best": best, **_ci(
                [r["ots"]["denied"] - r[best]["denied"] for r in rr])}
            Cres[h]["ots_minus_random"] = _ci(
                [r["ots"]["denied"] - r["random_barrage"]["denied"] for r in rr])
            Cres[h]["curves"] = {j: np.mean([r[j]["trace"] for r in rr], axis=0).tolist()
                                 for j in ("ots", "dqn_jammer", "random_barrage")}
        res["C"] = Cres

    if "D" in parts:
        rows = _pool_map(job_learning, [(h, s, M, learning_window) for h in learning_hoppers
                                        for s in seeds[:max(3, n_seeds // 2)]], n_jobs)
        D = {}
        for h in learning_hoppers:
            rr = [r for r in rows if r["hopper"] == h]
            D[h] = {k: np.mean([r[k] for r in rr], axis=0).tolist()
                    for k in ("ots_hit", "oracle", "denied")}
        res["D"] = D
    return res


# ------------------------------------------------------------------- plot
def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    P = style.PALETTE
    fig, axs = plt.subplots(2, 2, figsize=(15, 10.5))
    M = results["meta"]["M"]
    hops = [h for h in HOPPERS if h in results.get("A", {})]

    ax = axs[0, 0]
    if hops:
        A = results["A"]
        show = [("ots", P["blue"]), ("ppm", P["sky"]), ("frequency", P["grey"]),
                ("rl_q", P["orange"]), ("rl_dqn", P["vermillion"])]
        x = np.arange(len(hops))
        w = 0.8 / len(show)
        for i, (p, col) in enumerate(show):
            v = [A[h]["strong"][p]["steady"]["mean"] for h in hops]
            ax.bar(x + (i - (len(show) - 1) / 2) * w, v, w, color=col, label=PRED_LABELS[p])
        orc = [A[h]["oracle"]["steady"]["mean"] for h in hops]
        ax.scatter(x, orc, marker="_", s=900, color="k", zorder=5,
                   label="policy oracle (sees the learner's state and jamming)")
        ax.axhline(1 / M, ls=":", color="k", lw=1)
        ax.set_xticks(x, [HOP_LABELS[h] for h in hops], rotation=30, ha="right")
        ax.set_ylabel("steady-state next-hop top-1")
        ax.set_ylim(0, 1.05)
        ax.set_title("A. Passive prediction of published RL hoppers (strong sensor)")
        ax.legend(fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.07))

    ax = axs[0, 1]
    if "C" in results:
        Cr = results["C"]
        show = [("home", P["grey"]), ("random_barrage", P["yellow"]),
                ("markov_predictive", P["purple"]), ("q_jammer_pre", P["orange"]),
                ("dqn_jammer_pre", P["vermillion"]), ("ots", P["blue"])]
        hc = [h for h in HOPPERS if h in Cr]
        x = np.arange(len(hc))
        w = 0.8 / len(show)
        for i, (j, col) in enumerate(show):
            v = [Cr[h][j]["denied"]["mean"] for h in hc]
            ax.bar(x + (i - (len(show) - 1) / 2) * w, v, w, color=col, label=JAM_LABELS[j])
        ax.set_xticks(x, [HOP_LABELS[h] for h in hc], rotation=30, ha="right")
        ax.set_ylabel(f"fraction of hops denied ({results['meta']['n_tones']} tones)")
        ax.set_ylim(0, 1.0)
        ax.set_title("C. Closed loop: jammers against the learning hoppers")
        ax.legend(fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.07))

    ax = axs[1, 0]
    if "B" in results:
        cols = {"wah_ql": P["green"], "wah_dqn": P["vermillion"], "haql": P["purple"]}
        for h, rows in results["B"].items():
            Ms = sorted(int(m) for m in rows)
            ax.plot(Ms, [rows[str(m)]["ots"]["mean"] for m in Ms], "-o", color=cols.get(h),
                    label=f"{HOP_LABELS[h]}: OTS")
            ax.plot(Ms, [rows[str(m)]["oracle"]["mean"] for m in Ms], ":", color=cols.get(h),
                    label=f"{HOP_LABELS[h]}: oracle")
            ax.plot(Ms, [rows[str(m)]["ppm"]["mean"] for m in Ms], "--x", color=cols.get(h),
                    alpha=0.6, label=f"{HOP_LABELS[h]}: PPM")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("number of channels N")
        ax.set_ylabel("steady-state top-1")
        ax.set_ylim(0, 1.05)
        ax.set_title("B. Wideband scaling (strong sensor)")
        ax.legend(fontsize=7, ncol=3)

    ax = axs[1, 1]
    if "D" in results:
        k = 40
        cols = [P["vermillion"], P["purple"], P["orange"], P["green"], P["sky"]]
        for (h, r), col in zip(results["D"].items(), cols):
            for key, ls in (("ots_hit", "-"), ("oracle", ":")):
                c = np.asarray(r[key])
                sm = np.convolve(c, np.ones(k) / k, mode="valid")
                ax.plot(np.arange(len(sm)) + k // 2, sm, ls, color=col,
                        label=f"{HOP_LABELS[h]}" if ls == "-" else None)
        ax.axhline(1 / M, ls=":", color="k", lw=1)
        ax.set_xlabel("slot (hopper learning from scratch)")
        ax.set_ylabel(f"OTS top-1 (solid), oracle (dotted); {k}-slot mean")
        ax.set_ylim(0, 1.05)
        ax.set_title("D. Predicting an RL hopper while it learns")
        ax.legend(fontsize=8)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=20)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--parts", nargs="+", default=["A", "B", "C", "D"])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        results = compute(n_seeds=args.n_seeds, n_jobs=args.jobs, quick=args.quick,
                          parts=tuple(args.parts))
        if jpath.exists() and set(args.parts) != {"A", "B", "C", "D"}:
            old = load_json(jpath)          # merge a partial re-run into the saved file
            old.update({k: v for k, v in results.items()})
            results = old
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    summarize(results)


def summarize(results: dict) -> None:
    for h, row in results.get("A", {}).items():
        s = row["strong"]
        print(f"  A {h:15s} denied={row['denied']['mean']:.2f} oracle={row['oracle']['steady']['mean']:.2f} "
              + " ".join(f"{p}={s[p]['steady']['mean']:.2f}" for p in PREDICTORS)
              + f" | ots-best({s['ots_minus_best']['best']})={s['ots_minus_best']['mean']:+.2f}")
    for h, row in results.get("C", {}).items():
        print(f"  C {h:15s} " + " ".join(f"{j}={row[j]['denied']['mean']:.2f}"
                                          for j in ("home", *JAMMERS)))


if __name__ == "__main__":
    main()

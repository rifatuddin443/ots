"""Experiment 72: OTS against published RL frequency hoppers, each at its paper's parameters.

exp73 put every RL hopper on one common channel count. Here each scheme in
:data:`fhew.rl.lit_papers.PAPERS` keeps its own paper's channel count, jamming
environment, hyperparameters and training budget (WAH-DQN/QL: 8000 nine-slot
episodes on N = 120; MA-DRQN: 500 episodes on 50 channels at 50 hops per slot;
Grekhov's DQN: 1500 steps on 16 channels; the radar QFH: 500 pulse trains of 600
pulses on 600 carriers; ...).

Parts:

* **R -- reproduction.** After its paper's training budget, each scheme's own metric
  (success rate / utility, optimum-hit rate, cumulative success, hit rate, good-quality
  rate, jammed/hops/interceptions per pulse train ...) next to the paper's number.
  OTS is only tested against schemes that behave as their papers report.
* **P -- passive prediction.** The trained scheme keeps learning in its home
  environment while OTS (zero-shot) watches it through a lossy sensor. Competitors:
  Markov-1, PPM, CTW, a frequency predictor and the DDPG predictor of Tuong et al.
  (ICOIN 2026) pretrained on streams of the same scheme. Ceiling: the policy oracle
  (the learner's full state and feedback, not its key).
* **C -- closed loop.** The home jammer is replaced by a jammer with a matched budget
  (3 tones per 16 channels): random barrage, the first-order Markov predictive jammer,
  the surrogate black-box DQN jammer of Arif et al. (JSAC 2026) and OTS. The scheme
  keeps learning, so it can adapt to each jammer. Metric: fraction of slots denied.
"""

from __future__ import annotations

import copy
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # tiny matrices: threads only contend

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
from fhew.rl import lit_papers as LP
from fhew.rl.env import OTSJammerPolicy, RandomBarrageJammer
from fhew.rl.literature import MarkovPredictiveJammer, rollout
from fhew.sensor import SensorModel

NAME = "exp72_rl_paper_protocol"
#: (P_d, expected false alarms per slot). P_fa per channel is that over N, so every
#: scheme's sensor has the false-alarm load of exp73's 16-channel sensors (0.95, 0.01)
#: and (0.8, 0.02): a fixed per-channel P_fa would bury a 600-channel band in ~6 false
#: detections per slot, which starves the count-based baselines of clean slots.
SENSORS = {"strong": (0.95, 0.16), "typical": (0.8, 0.32)}


def sensor_for(name: str, M: int) -> SensorModel:
    pd, fa = SENSORS[name]
    return SensorModel(pd, fa / M)
PREDICTORS = ("ots", "ots_switch", "markov1", "ppm", "ctw", "frequency", "ddpg")
PRED_LABELS = {"ots": "OTS", "ots_switch": "OTS + switch monitor", "markov1": "Markov-1",
               "ppm": "PPM", "ctw": "CTW", "frequency": "frequency",
               "ddpg": "DDPG predictor (Tuong 2026)"}
JAMMERS = ("random_barrage", "markov_predictive", "surrogate_dqn", "ots")
JAM_LABELS = {"home": "paper's own jammer", "random_barrage": "random barrage",
              "markov_predictive": "Markov predictive", "surrogate_dqn":
              "surrogate black-box DQN (Arif 2026)", "ots": "OTS"}
N_DDPG_PRE = 3
STEADY = 500


class Frequency:
    def __init__(self, M):
        self.M = M
        self.n = np.ones(M)

    def observe(self, obs):
        if len(obs.detections) == 1:
            self.n[obs.detections[0].channel] += 1.0

    def predict(self):
        return self.n / self.n.sum()


class _Recorder:
    """Forwards to the hopper and records its oracle view (``last_dist``) per slot."""

    def __init__(self, inner):
        self.inner = inner
        self.dists: list[np.ndarray] = []

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def act(self, obs):
        a = self.inner.act(obs)
        self.dists.append(np.asarray(self.inner.last_dist, float).copy())
        return a

    def end_episode(self, obs):
        if hasattr(self.inner, "end_episode"):
            self.inner.end_episode(obs)
        elif self.inner.learning:
            self.inner.act(obs)


def n_tones(M: int) -> int:
    return max(1, int(round(3 * M / 16)))


def trained(name: str, seed: int):
    spec = LP.PAPERS[name]
    ch = ChannelSet.of_size(spec.M)
    effect = EffectModel(ch)
    h, jam = spec.build(ch, effect, seed)
    rng = np.random.default_rng(seed + 11)
    out = None
    if spec.train_slots:
        out = rollout(h, jam, effect, n_slots=spec.train_slots, episode=spec.episode, rng=rng)
    return spec, ch, effect, h, jam, out


def _calls(pred, observations, kind):
    out = []
    for o in observations[:-1]:
        pred.observe(o)
        out.append(np.asarray(pred.predict_next() if kind == "ots" else pred.predict(), float))
    return np.asarray(out)


def _score(P, true):
    nxt = true[1:]
    hit = P.argmax(axis=1) == nxt
    pt = P[np.arange(len(nxt)), nxt]
    return {"top1": float(hit.mean()), "steady": float(hit[-STEADY:].mean()),
            "logloss": float(np.mean(-np.log(np.maximum(pt, 1e-12))))}


def _stream(spec, h, jam, effect, seed, k=0):
    rec = _Recorder(h)
    r = rollout(rec, jam, effect, n_slots=spec.eval_slots, episode=spec.eval_episode,
                rng=np.random.default_rng(seed * 101 + k))
    return r["channel"], rec.dists[:len(r["channel"])], r["denied"]


# ---------------------------------------------------------------------- jobs
def job(args) -> dict:
    name, seed = args
    spec, ch, effect, h, jam, out = trained(name, seed)
    res = {"paper": name, "seed": seed}
    # R: the paper's own metric
    snap = copy.deepcopy((h, jam))           # the trained state (jammers may hold the hopper)
    h_eval, jam_eval = copy.deepcopy(snap)
    res["R"] = spec.repro(h, jam, effect, out, np.random.default_rng(seed + 7))
    # P: passive prediction of the deployed (still learning) scheme
    true, dists, denied = _stream(spec, h_eval, jam_eval, effect, seed)
    D = np.asarray(dists[1:len(true)])
    mx = D.max(axis=1)
    res["P"] = {"home_denied": float(denied.mean()), "distinct": int(len(set(true.tolist()))),
                "oracle": {"top1": float(mx.mean()), "steady": float(mx[-STEADY:].mean())}}
    M = spec.M
    for sname in SENSORS:
        sensor = sensor_for(sname, M)
        obs = sensor.observe(true, ch, np.random.default_rng(seed + 202))
        row = {"ots": _score(_calls(ChannelPredictor(ch, sensor), obs, "ots"), true),
               "ots_switch": _score(_calls(ChannelPredictor(ch, sensor, monitor=True), obs,
                                           "ots"), true),
               "markov1": _score(_calls(Markov1(M), obs, "b"), true),
               "ppm": _score(_calls(PPM(M), obs, "b"), true),
               "ctw": _score(_calls(CTW(M), obs, "b"), true),
               "frequency": _score(_calls(Frequency(M), obs, "b"), true)}
        dd = LP.DDPGPredictor(M, seed=seed)
        hh, jj = copy.deepcopy(snap)
        for k in range(N_DDPG_PRE):                 # pretrain on fresh streams
            t_k, _, _ = _stream(spec, hh, jj, effect, seed, k + 1)
            dd.reset()
            for o in sensor.observe(t_k, ch, np.random.default_rng(seed * 7 + k)):
                dd.observe(o)
        dd.reset()
        row["ddpg"] = _score(_calls(dd, obs, "b"), true)
        res["P"][sname] = row
    # C: closed loop with a matched budget, the scheme keeps learning
    nt = n_tones(M)
    budget = float(effect.costs()[0]) * nt
    sensor = sensor_for("strong", M)
    res["C"] = {"home": float(denied.mean()), "n_tones": nt}
    for jn in JAMMERS:
        if jn == "random_barrage":
            J = RandomBarrageJammer(ch, effect, budget, max_tones=nt, seed=seed)
        elif jn == "markov_predictive":
            J = MarkovPredictiveJammer(ch, effect, n_tones=nt)
        elif jn == "surrogate_dqn":
            J = LP.SurrogateDQNJammer(ch, effect, n_tones=nt, seed=seed)
        else:
            J = OTSJammerPolicy(OTSJammer(ch, sensor, effect, budget=budget, max_tones=nt))
        hc = copy.deepcopy(snap)[0]
        r = rollout(hc, J, effect, n_slots=spec.eval_slots, episode=spec.eval_episode,
                    rng=np.random.default_rng(seed + 303), sensor=sensor)
        res["C"][jn] = float(r["denied"].mean())
    return res


def _ci(v):
    v = np.asarray(v, float)
    lo, hi = bootstrap_ci(v)
    return {"mean": float(v.mean()), "lo": lo, "hi": hi, "n": int(v.size)}


def compute(*, papers=None, n_seeds=5, n_jobs=4, quick=False, **_) -> dict:
    papers = list(papers or LP.PAPERS)
    if quick:
        n_seeds = 2
    seeds = C.seeds(n_seeds)
    jobs = [(p, s) for p in papers for s in seeds]
    if n_jobs <= 1:
        rows = [job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(n_jobs) as ex:
            rows = list(ex.map(job, jobs, chunksize=1))
    res = {"meta": {"n_seeds": n_seeds, "sensors": SENSORS, "steady_window": STEADY,
                    "papers": {p: {"label": LP.PAPERS[p].label,
                                   "citation": LP.PAPERS[p].citation, "M": LP.PAPERS[p].M,
                                   "train_slots": LP.PAPERS[p].train_slots,
                                   "episode": LP.PAPERS[p].episode,
                                   "eval_slots": LP.PAPERS[p].eval_slots,
                                   "reported": LP.PAPERS[p].reported} for p in papers}}}
    for p in papers:
        rr = [r for r in rows if r["paper"] == p]
        R = {k: _ci([r["R"][k] for r in rr]) for k in rr[0]["R"]}
        Pp = {"home_denied": _ci([r["P"]["home_denied"] for r in rr]),
              "distinct": _ci([r["P"]["distinct"] for r in rr]),
              "oracle": {m: _ci([r["P"]["oracle"][m] for r in rr]) for m in ("top1", "steady")}}
        for sn in SENSORS:
            Pp[sn] = {q: {m: _ci([r["P"][sn][q][m] for r in rr])
                          for m in ("top1", "steady", "logloss")} for q in PREDICTORS}
            comp = [q for q in PREDICTORS if not q.startswith("ots")]
            best = max(comp, key=lambda q: Pp[sn][q]["top1"]["mean"])
            Pp[sn]["ots_minus_best"] = {"best": best, **_ci(
                [r["P"][sn]["ots"]["top1"] - r["P"][sn][best]["top1"] for r in rr])}
        Cc = {j: _ci([r["C"][j] for r in rr]) for j in ("home", *JAMMERS)}
        Cc["n_tones"] = rr[0]["C"]["n_tones"]
        comp = [j for j in JAMMERS if j != "ots"]
        best = max(comp, key=lambda j: Cc[j]["mean"])
        Cc["ots_minus_best"] = {"best": best, **_ci([r["C"]["ots"] - r["C"][best] for r in rr])}
        res[p] = {"R": R, "P": Pp, "C": Cc}
    return res


# ---------------------------------------------------------------------- plot
def plot(results: dict, path) -> Path:
    import matplotlib.pyplot as plt

    Pal = style.PALETTE
    papers = [p for p in results["meta"]["papers"] if p in results]
    labels = [results["meta"]["papers"][p]["label"] + f"\n(N={results['meta']['papers'][p]['M']})"
              for p in papers]
    fig, axs = plt.subplots(2, 1, figsize=(15, 10.5))
    x = np.arange(len(papers))

    ax = axs[0]
    show = [("ots", Pal["blue"]), ("ppm", Pal["sky"]), ("ctw", Pal["green"]),
            ("frequency", Pal["grey"]), ("ddpg", Pal["vermillion"])]
    w = 0.8 / len(show)
    for i, (q, col) in enumerate(show):
        v = [results[p]["P"]["strong"][q]["top1"]["mean"] for p in papers]
        e = [[v[k] - results[p]["P"]["strong"][q]["top1"]["lo"] for k, p in enumerate(papers)],
             [results[p]["P"]["strong"][q]["top1"]["hi"] - v[k] for k, p in enumerate(papers)]]
        ax.bar(x + (i - (len(show) - 1) / 2) * w, v, w, color=col, yerr=e, capsize=2,
               label=PRED_LABELS[q])
    orc = [results[p]["P"]["oracle"]["top1"]["mean"] for p in papers]
    ax.scatter(x, orc, marker="_", s=900, color="k", zorder=5,
               label="policy oracle (learner's state + feedback, no key)")
    ax.scatter(x, [1 / results["meta"]["papers"][p]["M"] for p in papers], marker="_", s=900,
               color="k", alpha=0.35, zorder=5, label="1/N (uniform guess)")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("next-hop top-1 accuracy")
    ax.set_title("P. Passive prediction of each scheme at its paper's parameters (strong sensor)")
    ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.08))

    ax = axs[1]
    show = [("home", Pal["grey"]), ("random_barrage", Pal["yellow"]),
            ("markov_predictive", Pal["purple"]), ("surrogate_dqn", Pal["vermillion"]),
            ("ots", Pal["blue"])]
    w = 0.8 / len(show)
    for i, (j, col) in enumerate(show):
        v = [results[p]["C"][j]["mean"] for p in papers]
        ax.bar(x + (i - (len(show) - 1) / 2) * w, v, w, color=col, label=JAM_LABELS[j])
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("fraction of slots denied (3 tones / 16 channels)")
    ax.set_title("C. Closed loop: matched-budget jammers against each (still learning) scheme")
    ax.legend(fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    return style.save(fig, path)


def summarize(results: dict) -> None:
    for p, meta in results["meta"]["papers"].items():
        if p not in results:
            continue
        r = results[p]
        rep = ", ".join(f"{k}={v['mean']:.3g}" for k, v in r["R"].items())
        print(f"  R {p:15s} ours: {rep} | paper: {meta['reported']}")
        s = r["P"]["strong"]
        print(f"  P {p:15s} oracle={r['P']['oracle']['top1']['mean']:.2f} "
              + " ".join(f"{q}={s[q]['top1']['mean']:.2f}" for q in PREDICTORS)
              + f" | ots-best({s['ots_minus_best']['best']})={s['ots_minus_best']['mean']:+.2f}")
        print(f"  C {p:15s} " + " ".join(f"{j}={r['C'][j]['mean']:.2f}" for j in ("home", *JAMMERS)))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--papers", nargs="+", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if a.plot_only:
        results = load_json(jpath)
    else:
        results = compute(papers=a.papers, n_seeds=a.n_seeds, n_jobs=a.jobs, quick=a.quick)
        if jpath.exists() and a.papers:
            old = load_json(jpath)
            old["meta"]["papers"].update(results["meta"]["papers"])
            results = {**old, **{k: v for k, v in results.items() if k != "meta"},
                       "meta": old["meta"]}
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    summarize(results)


if __name__ == "__main__":
    main()

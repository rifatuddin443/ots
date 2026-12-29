"""Experiment 46: the literature's hop predictors on the Tampere drone links.

exp44 compared OTS with one-line baselines. This one runs the published hop predictors of
:mod:`experiments.rfuav_baselines` (written for the RFUAV recordings; re-implemented from
the papers' abstracts, not their code) on the same twelve drone links.

**Three ways to train the networks.** A Tampere recording is one second or less: a network
trained on its first half gets 19 to 84 labelled hops, and on most DJI links a quarter to
three quarters of the hops it is then tested on go to channels it has never seen. One
protocol would therefore decide the result, so there are three:

* ``half`` -- the papers' own: train on the first half of the link's recording, with the
  true channels as labels, and predict the second half. No part of the half is held out for
  early stopping, unlike in the RFUAV runs: that would be 3 to 15 hops, on which the score
  often never leaves zero, and the network kept is then the first one looked at (measured on
  the TCN: 0.64 against 0.72 on the Inspire 2, 0.67 against 0.86 on the Matrice 100).
* ``sim`` -- train on simulated hoppers with random parameters (the rule-based kinds of
  exp45, at the link's own ``M``) and never on the recording. These are the kinds of rule
  the recordings contain, so the networks are told in advance what OTS's experts are told.
* ``tuned`` -- ``sim``, then fine-tuned on the first half of the recording.

**Training-free methods** run online from the first hop and never see a label: OTS, the two
simple baselines of exp44, and Bluetooth LE parameter recovery. The Parrot Mambo is a
Bluetooth link, so it also gets :class:`BLEFollower`, which knows the standard's channel
numbering, modulus and remapping rule: what a receiver that already knows the protocol gets.

Every method is scored on the same hops, the second half of each recording, as recorded and
through the simulated lossy sensors of exp44 (the same noise draws).

**Simulated hoppers.** Twelve links are few, and OTS was changed after looking at them. The
simulation-trained networks and the training-free methods therefore also run on the same new
episodes of the exp45 kinds, 240 slots each, at two channel counts, scored over the second half.
"""

from __future__ import annotations

import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import rfuav_baselines as B
from experiments import style
from experiments.exp23_prediction_baselines import PPM
from experiments.exp44_tampere_recordings import (
    LOSSY,
    SameStep,
    load_hops,
    predictor_specs,
    run_baseline,
    run_ots,
)
from experiments.exp45_recorded_like_hoppers import SENSORS, draw_hops
from fhew import nn
from fhew.channels import ChannelSet
from fhew.conformal import ConformalChannelPredictor
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.recordings import EMPTY, fit_sensor, resense
from fhew.sensor import SensorModel
from fhew.stats import mean_ci

NAME = "exp46_tampere_literature"
W, K = 32, 16                               # input window (slots) and hop prior (hops)
SIM_KINDS = ("step", "sweep", "sweep_change", "table", "ble")
SIM_SENSORS = ("clean", "light", "contested")
#: simulation training. Steps and learning rates come from learning curves on held-out
#: simulated hoppers at M = 45: the TCN and the attention CNN had levelled off, the two
#: recurrent networks were still gaining slowly, and the Transformer went from 0.34 to 0.48 on
#: clean constant steps with three times the steps. Sizes differ from the module's defaults
#: where those stop short (a TCN 32 wide stays at 0.7 on simulated steps, one 96 wide gets 0.98)
SIM_STEPS = {"tcn": 2500, "cnn_attention": 4000, "tcn_gru": 5000, "cnn_lstm": 5000,
             "transformer": 4000}
SIM_LR = {"transformer": 2e-3}
SIM_KW = {"tcn": {"width": 96}, "tcn_gru": {"width": 48, "hidden": 96},
          "cnn_lstm": {"d": 64, "hidden": 96}, "transformer": {"d": 64}}
#: training runs that failed on held-out *simulated* hoppers and were started again from this
#: seed: the attention CNN got 0.74 (M = 40) and 0.29 (M = 45) on clean constant steps, where
#: its other runs, and these two started again, get 0.90 or more
SIM_RESTART = {("cnn_attention", 40): 1, ("cnn_attention", 45): 1}
DEFAULT_STEPS = 2500


# ------------------------------------------------------------ protocol-aware Bluetooth
class BLEFollower:
    """Bluetooth LE channel selection #1 for a listener that knows the standard.

    The 40 radio channels are 37 data channels and 3 advertising channels (0, 12 and 39 in
    frequency order). On the data channels the link hops ``u -> (u + h) mod 37`` with ``h``
    in 5..16, and a ``u`` outside the link's channel map becomes ``used[u mod len(used)]``.
    ``h`` is voted on by pairs of clean slots and the phase by all of them. A channel leaves
    the map once its turn has come and something else was heard, and never itself.
    """

    ADVERTISING = (0, 12, 39)

    def __init__(self, M: int = 40, *, max_gap: int = 4):
        if M != 40:
            raise ValueError("Bluetooth LE has 40 radio channels")
        self.data = [c for c in range(M) if c not in self.ADVERTISING]
        self.index = {c: i for i, c in enumerate(self.data)}
        self.M, self.N, self.max_gap = M, len(self.data), max_gap
        self.reset()

    def reset(self):
        self.t, self.heard, self.votes = -1, [], np.zeros(self.N)

    def observe(self, obs):
        self.t += 1
        if len(obs.detections) != 1 or obs.detections[0].channel not in self.index:
            return
        c = self.index[obs.detections[0].channel]
        for s, before in reversed(self.heard):
            if self.t - s > self.max_gap:
                break
            for h in range(5, 17):
                self.votes[h] += (before + h * (self.t - s)) % self.N == c
        self.heard.append((self.t, c))

    def predict(self):
        p = np.full(self.M, 1e-3)
        if self.votes.max() >= 2:
            h, N = int(self.votes.argmax()), self.N
            slots, chan = np.array(self.heard).T
            phase = np.bincount((chan - h * slots) % N, minlength=N).argmax()
            turn = (phase + h * slots) % N
            silent = set(turn.tolist()) - set(turn[turn == chan].tolist())
            used = [c for c in range(N) if c not in silent]
            u = int(phase + h * (self.t + 1)) % N
            p[self.data[u if u not in silent or not used else used[u % len(used)]]] = 1.0
        return p / p.sum()


# --------------------------------------------------------------- training on simulation
def sim_batch(M: int, size: int, rng: np.random.Generator, *, sensor: str | None = None,
              slots: int = 120) -> tuple:
    """Windows from freshly drawn hoppers: ``(windows, hop priors, next channels, kinds)``."""
    win = np.zeros((size, W, M + 1), dtype=nn.DTYPE)
    pri, y = np.full((size, K), M), np.zeros(size, dtype=int)
    kind = rng.integers(len(SIM_KINDS), size=size)
    for b in range(size):
        _, hops = draw_hops(SIM_KINDS[kind[b]], slots, rng, M)
        p_d, phantoms = SENSORS[sensor or SIM_SENSORS[rng.integers(len(SIM_SENSORS))]]
        end = int(rng.integers(6, slots))
        seen = hops[max(0, end - W):end]
        mask = rng.random((len(seen), M)) < phantoms / M
        mask[np.arange(len(seen)), seen] = rng.random(len(seen)) < p_d
        n_det = mask.sum(axis=1)
        win[b, W - len(seen):, :M] = mask
        win[b, W - len(seen):, M] = n_det == 0
        clean = mask.argmax(axis=1)[n_det == 1][-K:]
        if len(clean):
            pri[b, K - len(clean):] = clean
        y[b] = hops[end]
    return win, pri, y, kind


def fit_sim(job: tuple, cache: str | None = None) -> dict:
    """Train one network on simulated hoppers and test it on held-out ones.

    ``cache`` is a directory of finished fits, so that a long run can be resumed.
    """
    name, M, seed, steps, lr = job
    if cache:
        size = "".join(f"_{k}{v}" for k, v in SIM_KW.get(name, {}).items())
        kept = Path(cache) / f"{name}{size}_M{M}_s{seed}_{steps}.pkl"
        if not kept.exists():
            out = fit_sim(job)
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_bytes(pickle.dumps(out))
        return pickle.loads(kept.read_bytes())
    rng = np.random.default_rng([seed, M, 46])
    model = B.MODELS[name](M, rng, **SIM_KW.get(name, {}))
    opt = nn.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    start = time.time()
    for step in range(steps):
        opt.lr = lr if step < 0.7 * steps else 0.2 * lr
        win, pri, y, _ = sim_batch(M, 64, rng)
        opt.zero_grad()
        nn.cross_entropy(model(win, pri), y).backward()
        opt.step()
    held = {}
    for sensor in SIM_SENSORS:
        win, pri, y, kind = sim_batch(M, 1500, np.random.default_rng([7, M]), sensor=sensor)
        hit = B.predict(model, win, pri).argmax(axis=1) == y
        held[sensor] = {k: float(hit[kind == i].mean()) for i, k in enumerate(SIM_KINDS)}
    return {"name": name, "M": M, "seed": seed, "state": model.state_dict(), "steps": steps,
            "n_params": model.n_parameters(), "held_out": held,
            "seconds": round(time.time() - start, 1)}


# ----------------------------------------------------------------------- one drone link
def _masks(obs) -> np.ndarray:
    return np.stack([o.detection_mask() for o in obs]).astype(float)


def streams(rec, n_seeds: int) -> dict:
    """The test streams of exp44: ``{condition: [(observations, SensorModel), ...]}``."""
    ch, ref = rec.channels(), rec.reference()
    obs = rec.observations()
    out = {"measured": [(obs, fit_sensor(obs))]}
    for key, (p_d, phantoms) in LOSSY.items():
        sens = SensorModel(p_d=p_d, p_fa=phantoms / rec.M)
        out[key] = [(resense(ref, ch, sens, np.random.default_rng(s)), sens)
                    for s in C.seeds(n_seeds)]
    return out


def training_half(rec, draws: int = 3) -> B.Split:
    """The whole first half as training data: as recorded, and ``draws`` noisy copies per sensor.

    The noise is drawn apart from the test streams'. ``val`` is the training half as
    recorded, so :func:`rfuav_baselines.train` keeps the weights that fit it best.
    """
    ch, ref = rec.channels(), rec.reference()
    masks = {"measured": _masks(rec.observations())}
    for key, (p_d, phantoms) in LOSSY.items():
        sens = SensorModel(p_d=p_d, p_fa=phantoms / rec.M)
        for i in range(draws):
            masks[f"{key}{i}"] = _masks(resense(ref, ch, sens, np.random.default_rng([46, i])))
    s = B.make_split(masks, np.asarray(ref), val_frac=0.0)
    return B.Split(s.M, s.train, s.train[:1], s.test)


def fit_half(name: str, split: B.Split, *, seed: int, steps: int):
    """Train on the recording's first half alone.

    CNN-LSTM keeps its paper's transfer step (pretraining on the generator library). TCN-GRU
    runs at the module's default size: its configuration search needs held-out hops.
    """
    if name == "cnn_lstm":
        return B.fit(name, split, seed=seed, steps=steps)[0]
    return B.train(name, split, seed=seed, steps=steps)[0]


def fine_tune(name: str, state: dict, split: B.Split, *, seed: int = 0, steps: int = 150,
              lr: float = 1e-3, every: int = 15):
    """Continue from simulation weights on the labelled half; keep the step that fits it best.

    Step 0, the untouched simulation weights, is a candidate too.
    """
    rng = np.random.default_rng(seed)
    model = B.MODELS[name](split.M, rng, **SIM_KW.get(name, {}))
    model.load_state_dict(state)
    opt = nn.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    win, pri, y = B._inputs(split.train, W, K)
    vwin, vpri, vy = B._inputs(split.val, W, K)
    score = lambda: float((B.predict(model, vwin, vpri).argmax(1) == vy).mean())
    best, best_acc = model.state_dict(), score()
    for step in range(1, steps + 1):
        i = rng.integers(0, len(y), size=64)
        opt.zero_grad()
        nn.cross_entropy(model(win[i], pri[i]), y[i]).backward()
        opt.step()
        if step % every == 0 and (acc := score()) > best_acc:
            best, best_acc = model.state_dict(), acc
    model.load_state_dict(best)
    return model


def _late(r: dict, start: int) -> tuple[int, int]:
    hits = [h for s, h in zip(r["slots"], r["hits"]) if s >= start]
    return sum(hits), len(hits)


def online_job(job: tuple) -> dict:
    """OTS and the training-free methods on one link."""
    rec, n_seeds = job
    ref, M, ch = np.asarray(rec.reference()), rec.M, rec.channels()
    half = len(ref) // 2
    test = streams(rec, n_seeds)
    models = {"same_step": SameStep(M), "ppm": PPM(M), "ble_recovery": B.BLERecovery(M)}
    if rec.name.startswith("Parrot_mambo"):
        models["ble_follower"] = BLEFollower(M)
    out = {}
    for cond, runs in test.items():
        out[cond] = {}
        scored = {"ots": [run_ots(ConformalChannelPredictor(
            ChannelPredictor(ch, sens, specs=predictor_specs(M), horizon=len(ref) + 8),
            alpha=0.1, gamma=0.03), ref, obs) for obs, sens in runs]}
        for name, m in models.items():
            scored[name] = [run_baseline(m, ref, obs) for obs, _ in runs]
        for name, rs in scored.items():
            late = [_late(r, half) for r in rs]
            out[cond][name] = {"top1": float(np.mean([a / b for a, b in late])),
                               "whole": float(np.mean([r["top1"] for r in rs]))}
    seen = set(ref[:half][ref[:half] != EMPTY].tolist())
    late = ref[half:][ref[half:] != EMPTY]
    return {"name": rec.name, "M": M, "n_slots": len(ref), "n_test": int(late.size),
            "unseen": float(np.mean([c not in seen for c in late])), "conditions": out}


def network_job(job: tuple) -> dict:
    """One network, one seed, one link: the three training protocols on the same hops."""
    rec, name, seed, state, n_seeds, half_steps = job
    ref = np.asarray(rec.reference())
    n, half = len(ref), len(ref) // 2
    split = training_half(rec)
    models = {"half": fit_half(name, split, seed=seed, steps=half_steps)}
    models["sim"] = B.MODELS[name](rec.M, np.random.default_rng(0), **SIM_KW.get(name, {}))
    models["sim"].load_state_dict(state)
    models["tuned"] = fine_tune(name, state, split, seed=seed)
    ends = np.array([t for t in range(5, n - 1) if ref[t + 1] != EMPTY])
    late = ends + 1 >= half
    out = {}
    for cond, runs in streams(rec, n_seeds).items():
        hits = {p: [] for p in models}
        for obs, _ in runs:
            win, pri = B.windows(_masks(obs), ends, W), B.hop_prior(_masks(obs), ends, K)
            for p, m in models.items():
                hits[p].append(B.predict(m, win, pri).argmax(axis=1) == ref[ends + 1])
        out[cond] = {p: {"top1": float(np.mean([h[late].mean() for h in hs])),
                         "whole": float(np.mean([h.mean() for h in hs]))}
                     for p, hs in hits.items()}
        del out[cond]["half"]["whole"], out[cond]["tuned"]["whole"]   # trained on part of it
    return {"link": rec.name, "name": name, "seed": seed, "n_train": int(sum(
        len(y) for *_, y in split.train[:1])), "conditions": out}


# ---------------------------------------------------------------------- simulated hoppers
SIM_M = (32, 45)
SIM_SLOTS = 240


def sim_episode(M: int, kind: str, sensor: str, i: int) -> tuple:
    """Episode ``i`` of a cell, the same for every method: ``(hops, observations, sensor)``."""
    rng = np.random.default_rng([4600, M, SIM_KINDS.index(kind), SIM_SENSORS.index(sensor), i])
    _, hops = draw_hops(kind, SIM_SLOTS, rng, M)
    p_d, phantoms = SENSORS[sensor]
    sens = SensorModel(p_d=p_d, p_fa=phantoms / M)
    return hops, sens.observe(hops, ChannelSet.of_size(M), rng), sens


def sim_online_job(job: tuple) -> dict:
    M, kind, sensor, i = job
    hops, obs, sens = sim_episode(*job)
    ots = ConformalChannelPredictor(ChannelPredictor(
        ChannelSet.of_size(M), sens, specs=predictor_specs(M), horizon=SIM_SLOTS + 8),
        alpha=0.1, gamma=0.03)
    out = {"ots": run_ots(ots, hops, obs)["top1_late"]}
    for name, m in (("same_step", SameStep(M)), ("ppm", PPM(M)),
                    ("ble_recovery", B.BLERecovery(M))):
        out[name] = run_baseline(m, hops, obs)["top1_late"]
    return {"cell": (kind, sensor), "episode": (M, i), "scores": out}


def sim_network_job(job: tuple) -> list[dict]:
    name, M, state, episodes = job
    model = B.MODELS[name](M, np.random.default_rng(0), **SIM_KW.get(name, {}))
    model.load_state_dict(state)
    ends, out = np.arange(SIM_SLOTS // 2 - 1, SIM_SLOTS - 1), []
    for kind in SIM_KINDS:
        for sensor in SIM_SENSORS:
            for i in range(episodes):
                hops, obs, _ = sim_episode(M, kind, sensor, i)
                m = _masks(obs)
                p = B.predict(model, B.windows(m, ends, W), B.hop_prior(m, ends, K))
                out.append({"cell": (kind, sensor), "episode": (M, i), "scores": {
                    f"{name}/sim": float((p.argmax(axis=1) == hops[ends + 1]).mean())}})
    return out


# --------------------------------------------------------------------------- the whole run
ONLINE = ("ots", "same_step", "ppm", "ble_recovery")
PROTOCOLS = ("half", "sim", "tuned")
LABEL = {"tcn": "TCN", "tcn_gru": "TCN-GRU", "cnn_lstm": "CNN-LSTM", "cnn_attention":
         "CNN + attention", "transformer": "Transformer", "ots": "OTS", "same_step":
         "Same step", "ppm": "PPM", "ble_recovery": "BLE recovery", "ble_follower":
         "BLE follower"}
CONDITIONS = ("measured", "light", "contested")


def compute(*, n_seeds: int = 10, net_seeds=(0,), sim_steps: int | None = None,
            half_steps: int = 400, jobs: int = 4, recordings=None, nets=None,
            cache: str | None = None, sim_episodes: int = 20, log=print, **_) -> dict:
    """Train everything and score it. ``sim_steps`` overrides the per-network budgets.

    One training run per network by default: a second run of the TCN moved its means over the
    twelve links by 0.02 at most (single links by up to 0.13).
    """
    recs = [r for r in (recordings or load_hops()) if not r.problems()]
    nets = list(B.MODELS) if nets is None else list(nets)
    fits = [(name, M, s + SIM_RESTART.get((name, M), 0),
             sim_steps or SIM_STEPS.get(name, DEFAULT_STEPS), SIM_LR.get(name, 3e-3))
            for name in nets for s in net_seeds for M in sorted({r.M for r in recs})]
    with ProcessPoolExecutor(jobs) as pool:
        online = pool.map(online_job, [(r, n_seeds) for r in recs])
        trained = []
        for f in pool.map(partial(fit_sim, cache=cache), fits):
            trained.append(f)
            log(f"  simulation-trained {f['name']} M={f['M']} seed {f['seed']} "
                f"{f['seconds']:.0f} s  clean {f['held_out']['clean']}", flush=True)
        state = {(f["name"], f["M"], f["seed"] - SIM_RESTART.get((f["name"], f["M"]), 0)):
                 f.pop("state") for f in trained}
        rows = list(pool.map(network_job, [
            (r, name, s, state[name, r.M, s], n_seeds, half_steps)
            for name in nets for s in net_seeds for r in recs]))
        links = list(online)
        cells = {f"{k}/{s}": {} for k in SIM_KINDS for s in SIM_SENSORS}
        done = list(pool.map(sim_online_job, [(M, k, s, i) for M in SIM_M for k in SIM_KINDS
                                              for s in SIM_SENSORS for i in range(sim_episodes)],
                             chunksize=4))
        for part in pool.map(sim_network_job, [
                (name, M, state[name, M, s], sim_episodes) for name in nets
                for s in net_seeds for M in SIM_M if (name, M, s) in state]):
            done += part
        for d in done:
            for m, v in d["scores"].items():
                cells["/".join(d["cell"])].setdefault(m, {}).setdefault(d["episode"], []).append(v)
        # one value per episode (the mean over training seeds), then the interval over episodes
        simulated = {c: {m: mean_ci([np.mean(v) for v in by_ep.values()])
                         for m, by_ep in row.items()} for c, row in cells.items()}
    for link in links:
        for name in nets:
            mine = [r for r in rows if (r["link"], r["name"]) == (link["name"], name)]
            link["n_train"] = mine[0]["n_train"]
            for cond in CONDITIONS:
                for p in PROTOCOLS:
                    cell = [r["conditions"][cond][p] for r in mine]
                    link["conditions"][cond][f"{name}/{p}"] = {
                        **{k: float(np.mean([c[k] for c in cell])) for k in cell[0]},
                        "by_seed": [c["top1"] for c in cell]}
    held = {name: {sensor: {k: float(np.mean([f["held_out"][sensor][k] for f in trained
                                              if f["name"] == name])) for k in SIM_KINDS}
                   for sensor in SIM_SENSORS} for name in nets}
    return {"meta": {"n_seeds": n_seeds, "net_seeds": list(net_seeds), "nets": nets,
                     "half_steps": half_steps, "conditions": list(CONDITIONS),
                     "sim_kinds": list(SIM_KINDS), "sim_M": list(SIM_M),
                     "sim_slots": SIM_SLOTS, "sim_episodes": sim_episodes, "window": W, "hop_prior": K,
                     "metric": "next-channel top-1 over the second half of each recording",
                     "sim_kw": SIM_KW, "dataset": "Zenodo 4264467"},
            "links": links, "simulated": simulated, "held_out": held, "fits": trained,
            "summary": summarise(links, nets)}


def summarise(links: list[dict], nets) -> dict:
    """Means over links, and OTS against every other method link by link."""
    methods = [*ONLINE[1:], *(f"{n}/{p}" for p in PROTOCOLS for n in nets)]
    out = {}
    for cond in CONDITIONS:
        cell = lambda m: np.array([l["conditions"][cond][m]["top1"] for l in links])
        ots = cell("ots")
        out[cond] = {"ots": {"mean": float(ots.mean())}}
        for m in methods:
            gap = ots - cell(m)
            out[cond][m] = {"mean": float(cell(m).mean()), "ots_better": int((gap > 0.02).sum()),
                            "level": int((abs(gap) <= 0.02).sum()),
                            "ots_worse": int((gap < -0.02).sum())}
    return out


# ------------------------------------------------------------------------- figure and text
def plot(results: dict, path: str | Path) -> Path:
    """Accuracy of every method on every link (rows: methods, columns: links)."""
    import matplotlib.pyplot as plt

    nets, links = results["meta"]["nets"], results["links"]
    rows = [("ots", "OTS"), *((m, LABEL[m]) for m in ONLINE[1:])]
    text = {"half": "own first half", "sim": "simulation", "tuned": "simulation + first half"}
    for p in PROTOCOLS:
        rows += [(f"{n}/{p}", f"{LABEL.get(n, n)}, {text[p]}") for n in nets]
    fig, axes = plt.subplots(1, 3, figsize=(19, 0.36 * len(rows) + 2.6), sharey=True)
    titles = {"measured": "As recorded", "light": "Light simulated loss",
              "contested": "Heavy simulated loss"}
    for ax, cond in zip(axes, CONDITIONS):
        grid = np.array([[l["conditions"][cond][m]["top1"] for l in links] for m, _ in rows])
        grid = np.hstack([grid, grid.mean(axis=1, keepdims=True)])
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i, j in np.ndindex(grid.shape):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if grid[i, j] > 0.6 else "0.15",
                    fontweight="bold" if j == len(links) else "normal")
        ax.set_xticks(range(len(links) + 1), [l["name"].replace("DJI_", "").replace("_", " ")
                                              for l in links] + ["MEAN"], rotation=60,
                      ha="right", fontsize=8)
        ax.set_yticks(range(len(rows)), [t for _, t in rows], fontsize=8)
        for y in np.cumsum([len(ONLINE)] + [len(nets)] * 2) - 0.5:
            ax.axhline(y, color="white", lw=3)
        ax.axvline(len(links) - 0.5, color="white", lw=3)
        ax.set_title(titles[cond], loc="left")
        ax.grid(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    return style.save(fig, path)


def report(results: dict) -> str:
    nets, lines = results["meta"]["nets"], []
    for cond in CONDITIONS:
        s = results["summary"][cond]
        lines.append(f"{cond}: mean top-1 over {len(results['links'])} links "
                     f"(links where OTS is better/level/worse, margin 0.02)")
        for m, v in s.items():
            tail = "" if m == "ots" else (f"   {v['ots_better']:2d} / {v['level']:2d} / "
                                          f"{v['ots_worse']:2d}")
            lines.append(f"  {m:24s} {v['mean']:.3f}{tail}")
    mambo = next((l for l in results["links"] if l["name"].startswith("Parrot")), None)
    if mambo:
        lines.append("Mambo, protocol-aware follower: " + "  ".join(
            f"{c} {mambo['conditions'][c]['ble_follower']['top1']:.3f}" for c in CONDITIONS))
    for sensor in SIM_SENSORS:
        lines.append(f"simulated hoppers, {sensor} sensor, second half: "
                     + "  ".join(results["meta"]["sim_kinds"]))
        for m in next(iter(results["simulated"].values())):
            lines.append(f"  {m:18s} " + "  ".join(
                f"{results['simulated'][f'{k}/{sensor}'][m]['mean']:.3f}" for k in SIM_KINDS))
    lines.append("held-out windows (did training work?), clean sensor:")
    for n in nets:
        lines.append(f"  {n:15s} " + "  ".join(
            f"{k} {v:.2f}" for k, v in results["held_out"][n]["clean"].items()))
    return "\n".join(lines)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Literature hop predictors on the Tampere links.")
    p.add_argument("--n-seeds", type=int, default=10, help="noise draws per simulated sensor")
    p.add_argument("--net-seeds", type=int, default=1, help="training runs per network")
    p.add_argument("--sim-steps", type=int, default=None)
    p.add_argument("--nets", nargs="*", default=None)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--cache", default=None, help="directory of finished fits, to resume a run")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(
        n_seeds=args.n_seeds, net_seeds=tuple(range(args.net_seeds)), nets=args.nets,
        sim_steps=args.sim_steps, jobs=args.jobs, cache=args.cache)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(report(results))
    print(f"[{NAME}] wrote {jpath} and {fig}")


if __name__ == "__main__":
    main()

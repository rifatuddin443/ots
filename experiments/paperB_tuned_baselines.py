"""Paper B, task B4: the literature's trained hop predictors, tuned, against OTS.

The "weak baselines" objection: exp44's literature panel and exp49 run the trained
predictors of :mod:`experiments.rfuav_baselines` (TCN, TCN-GRU, CNN-LSTM, CNN with
temporal attention, phase-space Transformer) at fixed, hand-picked hyperparameters. Here
each network family gets a documented hyperparameter search, selected on a validation
split carved from the **end of the training half only**, and then two stronger-training
arms on top.

Protocol (the literature's: train on the emitter, predict it). Each recording is split in
time at half its slots.

* **Search.** The first ``1 - VAL_FRAC`` of the training half trains, its last
  ``VAL_FRAC`` validates (RFUAV 15 %, as in exp44; Tampere 25 %, because a Tampere half is
  24 to 100 slots). Every configuration of :data:`GRID` trains once (seed 0) for
  ``GRID_STEPS`` Adam steps with a checkpoint every ``EVERY`` steps, so the number of
  steps is searched too. The score is validation top-1 over the validation hops of every
  training condition, ties broken by validation cross-entropy. RFUAV picks a configuration
  per radio (validation sets of 20 to 120 hops per condition); Tampere picks one per
  family for the whole dataset (the mean over its twelve links), because a single link's
  validation part is 6 to 25 hops. The test half is never looked at.
* **Tuned.** The selected configuration is trained again on the *whole* training half
  (training and validation parts) for the selected number of steps, with ``N_SEEDS``
  seeds, and scored on the second half. The "best tuned net" of a link is the family with
  the best validation score (RFUAV per radio, Tampere per dataset); the best family *on
  the test half* is reported as well, as an optimistic bound that uses test labels.
* **Online fine-tuning (label-using, generous).** The tuned best net keeps training while
  it predicts: after each test slot the reference channel of that slot is revealed and the
  net takes one Adam step on a batch of the newest revealed hops plus replayed ones (from
  the training half and the test hops revealed so far). OTS never sees a label; this arm
  does, on every hop. Its learning rate is chosen per dataset by replaying the same
  procedure over the validation part of the training half.
* **Pretrain + fine-tune.** exp49's version: train on simulated hoppers of the recorded
  kinds at the link's channel count (:func:`exp49_tampere_literature.fit_sim`, one
  pretraining per ``M``), then fine-tune on the training part with the step kept on the
  validation part (:func:`exp49_tampere_literature.fine_tune`), ``N_SEEDS`` seeds. It runs
  for the family that is best on validation over the dataset.

OTS runs online over the whole stream with no labels and is scored on exactly the same
hops, through the code path of the earlier experiments: exp44's literature panel for
RFUAV (sensor rates estimated from the first half's detection counts) and exp49's
``online_job`` for Tampere (conformal wrapper, the test streams of exp47).

Sensor conditions: RFUAV "captured" and "very_noisy" (exp44); Tampere "measured", "light"
and "contested" (exp47/49, ``NOISE_DRAWS`` noise draws for the simulated ones). Training
inputs are the detection maps of every sensor condition with the reference channel as
the label, the generous setting of exp44 and exp49.

Usage::

    python -m experiments.paperB_tuned_baselines --quick      # timing run, 2 links each
    python -m experiments.paperB_tuned_baselines --jobs 2
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")     # small matmuls: threads only fight the other jobs

import argparse
import hashlib
import itertools
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments import exp49_tampere_literature as E49
from experiments import rfuav_baselines as LB
from experiments.exp44_rfuav import _specs, load_records, stream
from experiments.exp47_tampere_recordings import (LOSSY, load_hops, predictor_specs,
                                                  run_ots)
from fhew import iq as Q
from fhew import nn
from fhew.channels import ChannelSet
from fhew.conformal import ConformalChannelPredictor
from fhew.config import prediction_expert_specs
from fhew.predict import ChannelPredictor
from fhew.recordings import resense
from fhew.sensor import SensorModel
from fhew.stats import holm, mean_ci, paired_test

NAME = "paperB_tuned_baselines"
ROOT = Path(__file__).resolve().parent.parent
K = 16                                    # hop prior length (the module default)
FAMILIES = ("tcn", "tcn_gru", "cnn_lstm", "cnn_attention", "transformer")
GRID_STEPS, EVERY, BATCH = 200, 40, 32
N_SEEDS = 5
NOISE_DRAWS = 5                           # Tampere: noise draws per simulated condition
VAL_FRAC = {"rfuav": 0.15, "tampere": 0.25}
TEST_CONDITIONS = {"rfuav": ("captured", "very_noisy"),
                   "tampere": ("measured", "light", "contested")}
ONLINE_LRS = (3e-4, 1e-3, 3e-3)
PRETRAIN_STEPS_CAP = 1000                 # exp49 uses 2500-5000; capped for the budget
FRAC = 0.5


# --------------------------------------------------------------------------- the grid
def _grid() -> dict:
    """Hyperparameter grid per family: input window W, size, learning rate, weight decay.

    The training-step count is searched by the checkpoints (``EVERY`` .. ``GRID_STEPS``).
    The nets have no dropout; weight decay is the regulariser on offer (tried on the TCN).
    The grid is a fractional design where a full factorial did not fit the time budget.
    """
    g = {}
    g["tcn"] = [{"W": W, "lr": lr, "wd": 1e-4, "kw": {"width": w}}
                for W, w, lr in itertools.product((16, 32), (32, 96), (1e-3, 3e-3))]
    g["tcn"] += [{"W": 32, "lr": 3e-3, "wd": 1e-2, "kw": {"width": w}} for w in (32, 96)]
    g["tcn_gru"] = [{"W": W, "lr": lr, "wd": 1e-4, "kw": {"width": w, "hidden": h}}
                    for W, (w, h), lr in itertools.product((16, 32), ((32, 48), (48, 96)),
                                                           (1e-3, 3e-3))]
    g["transformer"] = [{"W": W, "lr": lr, "wd": 1e-4, "kw": {"d": d, "W": W}}
                        for W, d, lr in ((16, 32, 1e-3), (16, 32, 3e-3), (16, 64, 3e-3),
                                         (32, 32, 1e-3), (32, 32, 3e-3), (32, 64, 3e-3))]
    g["cnn_lstm"] = [{"W": W, "lr": lr, "wd": 1e-4, "kw": {}}
                     for W, lr in itertools.product((16, 32), (1e-3, 3e-3))]
    g["cnn_attention"] = [{"W": W, "lr": lr, "wd": 1e-4, "kw": {"W": W}}
                          for W, lr in itertools.product((16, 32), (1e-3, 3e-3))]
    return g


GRID = _grid()


def config_label(cfg: dict) -> str:
    """A short, stable text label of a configuration (for tables and JSON keys)."""
    kw = ",".join(f"{k}={v}" for k, v in sorted(cfg["kw"].items()) if k != "W")
    return f"W={cfg['W']},lr={cfg['lr']:g},wd={cfg['wd']:g}" + (f",{kw}" if kw else "")


# ------------------------------------------------------------------------- the links
def is_dji(name: str) -> bool:
    return name.upper().startswith("DJI")


@lru_cache(maxsize=None)
def _rfuav():
    return {r["model"]: r for r in load_records() if "excluded" not in r}


@lru_cache(maxsize=None)
def _tampere():
    return {r.name: r for r in load_hops() if not r.problems()}


def link_names(quick: bool = False) -> list[tuple[str, str]]:
    rf = sorted(_rfuav())
    ta = sorted(_tampere())
    if quick:
        rf = [n for n in rf if n in ("DJI MINI3", "FUTABA T14SG")] or rf[:2]
        ta = [n for n in ta if n in ("DJI_matrice_210_5G", "Yuneec_typhoon_h_2G_weak")] or ta[:2]
    return [("rfuav", n) for n in rf] + [("tampere", n) for n in ta]


@lru_cache(maxsize=None)
def link(dataset: str, name: str) -> dict:
    """Everything one link needs: reference, training masks, test streams, split.

    ``test[cond]`` is a list of ``(observations, masks, sensor_model_or_None)``.
    """
    if dataset == "rfuav":
        rec = _rfuav()[name]
        true = np.asarray(rec["true"])
        obs_by = {s: stream(rec, s)[1] for s in rec["sensors"]}
        masks = {s: np.stack([o.detection_mask() for o in obs]).astype(float)
                 for s, obs in obs_by.items()}
        test = {c: [(obs_by[c], masks[c], None)] for c in TEST_CONDITIONS["rfuav"]}
        M = rec["M"]
    else:
        rec = _tampere()[name]
        true = np.asarray(rec.reference())
        ch = rec.channels()
        # exp49.training_half: as recorded plus three noisy copies per lossy sensor,
        # drawn apart from the test streams
        masks = {"measured": E49._masks(rec.observations())}
        for key, (p_d, phantoms) in LOSSY.items():
            sens = SensorModel(p_d=p_d, p_fa=phantoms / rec.M)
            for i in range(3):
                masks[f"{key}{i}"] = E49._masks(resense(true, ch, sens,
                                                        np.random.default_rng([46, i])))
        test = {c: [(obs, E49._masks(obs), sens) for obs, sens in runs]
                for c, runs in E49.streams(rec, NOISE_DRAWS).items()}
        M = rec.M
    n = len(true)
    start = int(n * FRAC)
    search = LB.make_split(masks, true, frac=FRAC, val_frac=VAL_FRAC[dataset])
    full = LB.make_split(masks, true, frac=FRAC, val_frac=0.0)
    ends = np.array([t for t in range(n - 1) if t + 1 >= start and true[t + 1] >= 0])
    return {"dataset": dataset, "name": name, "M": int(M), "true": true, "n": n,
            "start": start, "masks": masks, "test": test, "search": search,
            "full_train": full.train, "ends": ends, "dji": is_dji(name)}


# -------------------------------------------------------------------------- training
def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def val_scores(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """``(top-1, mean cross-entropy)`` of logits on labels."""
    if len(y) == 0:
        return 0.0, float("nan")
    return (float((logits.argmax(axis=1) == y).mean()),
            float(-log_softmax(logits.astype(float))[np.arange(len(y)), y].mean()))


def better(a: tuple, b: tuple | None) -> bool:
    """Is score ``a = (acc, nll)`` better than ``b``? Higher accuracy, then lower loss."""
    if b is None:
        return True
    if a[0] != b[0]:
        return a[0] > b[0]
    return (a[1] if np.isfinite(a[1]) else np.inf) < (b[1] if np.isfinite(b[1]) else np.inf)


def build(family: str, M: int, cfg: dict, seed: int):
    return LB.MODELS[family](M, np.random.default_rng([seed, 44, 4]), **cfg["kw"])


def train_config(family: str, M: int, cfg: dict, parts, *, seed: int, steps: int,
                 val_parts=None, every: int = EVERY):
    """Adam on cross-entropy; with ``val_parts``, a validation point every ``every`` steps.

    Returns ``(model, curve, states)``: ``curve`` is ``[(step, acc, nll)]`` and ``states``
    the weights at each checkpoint (only when validating).
    """
    model = build(family, M, cfg, seed)
    opt = nn.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    win, pri, y = LB._inputs(parts, cfg["W"], K)
    if val_parts is not None:
        vwin, vpri, vy = LB._inputs(val_parts, cfg["W"], K)
    rng = np.random.default_rng([seed, 4, 44])
    curve, states = [], {}
    for step in range(1, steps + 1):
        i = rng.integers(0, len(y), size=min(BATCH, len(y)))
        opt.zero_grad()
        nn.cross_entropy(model(win[i], pri[i]), y[i]).backward()
        opt.step()
        if val_parts is not None and (step % every == 0 or step == steps):
            acc, nll = val_scores(LB.predict(model, vwin, vpri), vy)
            curve.append((step, acc, nll))
            states[step] = model.state_dict()
    return model, curve, states


def test_hits(model, W: int, L: dict) -> dict:
    """``{cond: [hit vector per stream]}`` on the test hops ``L['ends'] + 1``."""
    out = {}
    y = L["true"][L["ends"] + 1]
    for cond, runs in L["test"].items():
        out[cond] = []
        for _, m, _ in runs:
            p = LB.predict(model, LB.windows(m, L["ends"], W), LB.hop_prior(m, L["ends"], K))
            out[cond].append(p.argmax(axis=1) == y)
    return out


def online_finetune(model, cfg: dict, lr: float, replay_parts, m: np.ndarray,
                    true: np.ndarray, ends: np.ndarray, *, seed: int,
                    recent: int = BATCH // 2) -> np.ndarray:
    """Predict each hop of ``ends + 1`` in turn, then learn from its revealed label.

    After each prediction the reference channel is revealed and one Adam step is taken on
    a batch of the ``recent`` newest revealed hops plus replayed ones drawn uniformly from
    the replay set (``replay_parts``) and every hop revealed so far. Label-using.
    """
    W = cfg["W"]
    opt = nn.Adam(model.parameters(), lr=lr, weight_decay=cfg["wd"])
    win, pri, y = LB.windows(m, ends, W), LB.hop_prior(m, ends, K), true[ends + 1]
    rwin, rpri, ry = LB._inputs(replay_parts, W, K)
    rng = np.random.default_rng([seed, 4, 4, 4])
    hits = np.zeros(len(ends), dtype=bool)
    for i in range(len(ends)):
        with nn.no_grad():
            hits[i] = int(model(win[i:i + 1], pri[i:i + 1]).data.argmax()) == y[i]
        new = np.arange(max(0, i + 1 - recent), i + 1)
        j = rng.integers(0, len(ry) + i + 1, size=BATCH - len(new))
        old_r, old_t = j[j < len(ry)], j[j >= len(ry)] - len(ry)
        tw = np.concatenate([win[new], win[old_t], rwin[old_r]])
        tp = np.concatenate([pri[new], pri[old_t], rpri[old_r]])
        ty = np.concatenate([y[new], y[old_t], ry[old_r]])
        opt.zero_grad()
        nn.cross_entropy(model(tw, tp), ty).backward()
        opt.step()
    return hits


# ---------------------------------------------------------------------------- caching
CACHE = ROOT / "results" / "cache" / NAME


def cached(key: str, fn, *args):
    path = CACHE / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".pkl")
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = fn(*args)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(out))
    tmp.replace(path)
    return out


# ------------------------------------------------------------------------------- jobs
def _grid_job(dataset, name, family, steps):
    L = link(dataset, name)
    sp = L["search"]
    t0 = time.time()
    rows = []
    for ci, cfg in enumerate(GRID[family]):
        _, curve, _ = train_config(family, L["M"], cfg, sp.train, seed=0, steps=steps,
                                   val_parts=sp.val)
        rows.append({"config": ci, "label": config_label(cfg), "curve": curve})
    return {"dataset": dataset, "link": name, "family": family, "rows": rows,
            "seconds": round(time.time() - t0, 1)}


def grid_job(job):
    dataset, name, family, steps = job
    return cached(f"grid|{dataset}|{name}|{family}|{steps}|{GRID_STEPS}|{BATCH}",
                  _grid_job, *job)


def _ots_job(dataset, name):
    """OTS on the test hops, through the earlier experiments' code paths."""
    L = link(dataset, name)
    M, true, ends = L["M"], L["true"], L["ends"]
    want = set((ends + 1).tolist())
    out = {}
    for cond, runs in L["test"].items():
        out[cond] = []
        for obs, m, sens in runs:
            if dataset == "rfuav":         # exp44.literature_panel
                p_d, p_fa = Q.calibrate_sensor(m[:L["start"]].astype(bool))
                ots = ChannelPredictor(ChannelSet.of_size(M), SensorModel(p_d=p_d, p_fa=p_fa),
                                       specs=_specs(M, prediction_expert_specs),
                                       horizon=len(obs) + 8)
                hits = []
                for t in range(len(obs) - 1):
                    ots.observe(obs[t])
                    if t + 1 in want:
                        p = np.asarray(ots.predict_next(), dtype=float)
                        hits.append(np.argsort(-p, kind="stable")[0] == true[t + 1])
                out[cond].append(np.array(hits, dtype=bool))
            else:                          # exp49.online_job
                r = run_ots(ConformalChannelPredictor(
                    ChannelPredictor(ChannelSet.of_size(M), sens if sens is not None
                                     else E49.fit_sensor(obs), specs=predictor_specs(M),
                                     horizon=len(true) + 8), alpha=0.1, gamma=0.03),
                    true, obs)
                slots = np.asarray(r["slots"])
                keep = slots >= L["start"]
                if set(slots[keep].tolist()) != want:
                    raise RuntimeError(f"{name}: OTS scored other hops than the nets")
                out[cond].append(np.asarray(r["hits"], dtype=bool)[keep])
    return {"dataset": dataset, "link": name, "hits": out}


def ots_job(job):
    return cached(f"ots|{job[0]}|{job[1]}|{NOISE_DRAWS}", _ots_job, *job)


def _final_job(dataset, name, family, ci, steps, seed, online_lr):
    """Tuned config on the whole training half; scored offline and (optionally) online."""
    L = link(dataset, name)
    cfg = GRID[family][ci]
    t0 = time.time()
    model, _, _ = train_config(family, L["M"], cfg, L["full_train"], seed=seed, steps=steps)
    out = {"offline": test_hits(model, cfg["W"], L)}
    if online_lr is not None:
        state = model.state_dict()
        out["online"] = {}
        for cond, runs in L["test"].items():
            out["online"][cond] = []
            for _, m, _ in runs:
                model.load_state_dict(state)
                out["online"][cond].append(online_finetune(
                    model, cfg, online_lr, L["full_train"], m, L["true"], L["ends"],
                    seed=seed))
        model.load_state_dict(state)
    out["seconds"] = round(time.time() - t0, 1)
    return {"dataset": dataset, "link": name, "family": family, "seed": seed, **out}


def final_job(job):
    return cached("final|" + "|".join(map(str, job)) + f"|{BATCH}|{NOISE_DRAWS}",
                  _final_job, *job)


def _online_select_job(dataset, name, family, ci, steps):
    """Replay online fine-tuning over the validation part, for each learning rate."""
    L = link(dataset, name)
    cfg = GRID[family][ci]
    sp = L["search"]
    model, _, _ = train_config(family, L["M"], cfg, sp.train, seed=0, steps=steps)
    state = model.state_dict()
    out = {}
    for lr in (0.0, *ONLINE_LRS):
        accs = []
        for m, ends, targets in sp.val:
            if not len(ends):
                continue
            if lr == 0.0:
                with nn.no_grad():
                    p = LB.predict(model, LB.windows(m, ends, cfg["W"]),
                                   LB.hop_prior(m, ends, K))
                accs.append(float((p.argmax(1) == targets).mean()))
                continue
            model.load_state_dict(state)
            accs.append(float(online_finetune(model, cfg, lr, sp.train, m, L["true"], ends,
                                              seed=0).mean()))
            model.load_state_dict(state)
        out[lr] = float(np.mean(accs)) if accs else float("nan")
    return {"dataset": dataset, "link": name, "val_acc_by_lr": out}


def online_select_job(job):
    return cached("onsel|" + "|".join(map(str, job)) + f"|{BATCH}", _online_select_job, *job)


def _pretrain_fit(family, M, steps):
    lr = E49.SIM_LR.get(family, 3e-3)
    return E49.fit_sim((family, M, 0, steps, lr))


def pretrain_fit_job(job):
    return cached("sim|" + "|".join(map(str, job)), _pretrain_fit, *job)


def _pretrain_tune_job(dataset, name, family, state, seed):
    """exp49's fine_tune from the simulation weights, best step kept on validation."""
    L = link(dataset, name)
    model = E49.fine_tune(family, state, L["search"], seed=seed)
    sim = E49.B.MODELS[family](L["M"], np.random.default_rng(0), **E49.SIM_KW.get(family, {}))
    sim.load_state_dict(state)
    return {"dataset": dataset, "link": name, "family": family, "seed": seed,
            "tuned": test_hits(model, E49.W, L), "sim_only": test_hits(sim, E49.W, L)}


def pretrain_tune_job(job):
    dataset, name, family, state, seed = job
    key = hashlib.sha1(b"".join(np.ascontiguousarray(v).tobytes()
                                for _, v in sorted(state.items()))).hexdigest()[:12]
    return cached(f"simtune|{dataset}|{name}|{family}|{seed}|{key}|{NOISE_DRAWS}",
                  _pretrain_tune_job, *job)


# -------------------------------------------------------------------------- selection
def select(grids: list[dict], links: list[tuple]) -> dict:
    """Configuration and steps per (dataset, link, family); best family per link.

    RFUAV: per radio. Tampere: per family over the dataset (mean validation over links).
    """
    by = {(g["dataset"], g["link"], g["family"]): g for g in grids}
    sel = {}
    for dataset in ("rfuav", "tampere"):
        names = [n for d, n in links if d == dataset]
        if not names:
            continue
        for family in FAMILIES:
            if dataset == "rfuav":
                for n in names:
                    best = None
                    for row in by[dataset, n, family]["rows"]:
                        for step, acc, nll in row["curve"]:
                            if better((acc, nll), best and best[0]):
                                best = ((acc, nll), row["config"], step)
                    sel[dataset, n, family] = {"config": best[1], "steps": best[2],
                                               "val_acc": best[0][0], "val_nll": best[0][1]}
            else:
                rows = [by[dataset, n, family]["rows"] for n in names]
                best = None
                for ci in range(len(GRID[family])):
                    steps = [s for s, _, _ in rows[0][ci]["curve"]]
                    for k, step in enumerate(steps):
                        acc = float(np.mean([r[ci]["curve"][k][1] for r in rows]))
                        nll = float(np.nanmean([r[ci]["curve"][k][2] for r in rows]))
                        if better((acc, nll), best and best[0]):
                            best = ((acc, nll), ci, step)
                for n in names:
                    own = by[dataset, n, family]["rows"][best[1]]["curve"]
                    acc_n = [a for s, a, _ in own if s == best[2]][0]
                    sel[dataset, n, family] = {"config": best[1], "steps": best[2],
                                               "val_acc": acc_n, "dataset_val_acc": best[0][0],
                                               "val_nll": best[0][1]}
        for n in names:
            key = "val_acc" if dataset == "rfuav" else "dataset_val_acc"
            fam = max(FAMILIES, key=lambda f: (sel[dataset, n, f][key],
                                               -sel[dataset, n, f]["val_nll"]))
            sel[dataset, n, "best"] = fam
        # dataset-level best family (for the pretraining arm): mean selected validation
        sel[dataset, "best_family"] = max(FAMILIES, key=lambda f: np.mean(
            [sel[dataset, n, f]["val_acc"] for n in names]))
    return sel


# ------------------------------------------------------------------------ the whole run
def _pmap(pool, fn, jobs, log, what):
    out = []
    t0 = time.time()
    for i, r in enumerate(pool.map(fn, jobs) if pool else map(fn, jobs), 1):
        out.append(r)
        if i % max(1, len(jobs) // 10) == 0 or i == len(jobs):
            log(f"  {what}: {i}/{len(jobs)} done, {time.time() - t0:.0f} s", flush=True)
    return out


def compute(*, quick: bool = False, jobs: int = 2, n_seeds: int = N_SEEDS,
            grid_steps: int = GRID_STEPS, pretrain_steps: int | None = None,
            log=print) -> dict:
    global CACHE
    if quick:
        CACHE = CACHE.with_name(NAME + "_quick")
    links = link_names(quick)
    t_start = time.time()
    pool = ProcessPoolExecutor(jobs) if jobs > 1 else None
    try:
        log(f"[{NAME}] {len(links)} links; grid + OTS", flush=True)
        ots = _pmap(pool, ots_job, links, log, "OTS")
        grids = _pmap(pool, grid_job, [(d, n, f, grid_steps) for f in
                                       ("cnn_attention", "cnn_lstm", "transformer",
                                        "tcn_gru", "tcn") for d, n in links], log, "grid")
        sel = select(grids, links)
        # online learning rate (per dataset) and pretraining (dataset-level best family)
        onsel = _pmap(pool, online_select_job, [
            (d, n, sel[d, n, "best"], sel[d, n, sel[d, n, "best"]]["config"],
             sel[d, n, sel[d, n, "best"]]["steps"]) for d, n in links], log, "online lr")
        online_lr = {}
        for d in {d for d, _ in links}:
            rows = [o["val_acc_by_lr"] for o in onsel if o["dataset"] == d]
            online_lr[d] = max(ONLINE_LRS, key=lambda lr: np.nanmean([r[lr] for r in rows]))
        sim_jobs = sorted({(sel[d, "best_family"], link(d, n)["M"],
                            pretrain_steps or min(PRETRAIN_STEPS_CAP,
                                                  E49.SIM_STEPS.get(sel[d, "best_family"],
                                                                    E49.DEFAULT_STEPS)))
                           for d, n in links})
        fits = _pmap(pool, pretrain_fit_job, sim_jobs, log, "pretraining")
        states = {(f["name"], f["M"]): f.pop("state") for f in fits}
        final_jobs = []
        for d, n in links:
            for f in FAMILIES:
                s = sel[d, n, f]
                for seed in range(n_seeds):
                    lr = online_lr[d] if f == sel[d, n, "best"] else None
                    final_jobs.append((d, n, f, s["config"], s["steps"], seed, lr))
        # longest first so the two workers finish together
        final_jobs.sort(key=lambda j: (j[6] is None, j[2] not in ("cnn_attention", "cnn_lstm")))
        finals = _pmap(pool, final_job, final_jobs, log, "tuned nets")
        tunes = _pmap(pool, pretrain_tune_job, [
            (d, n, sel[d, "best_family"], states[sel[d, "best_family"], link(d, n)["M"]], seed)
            for d, n in links for seed in range(n_seeds)], log, "pretrain+fine-tune")
    finally:
        if pool:
            pool.shutdown()
    res = assemble(links, ots, grids, sel, onsel, online_lr, fits, finals, tunes)
    res["meta"].update({"quick": quick, "n_seeds": n_seeds, "grid_steps": grid_steps,
                        "wall_seconds": round(time.time() - t_start, 1), "jobs": jobs})
    return res


def _top1(hit_lists) -> float:
    """Mean over streams of the per-stream top-1."""
    return float(np.mean([h.mean() for h in hit_lists]))


def assemble(links, ots, grids, sel, onsel, online_lr, fits, finals, tunes) -> dict:
    per_link = []
    for d, n in links:
        L = link(d, n)
        row = {"dataset": d, "link": n, "M": L["M"], "dji": L["dji"], "n_slots": L["n"],
               "n_test_hops": int(len(L["ends"])),
               "n_train_hops": int(sum(len(y) for *_, y in L["full_train"][:1])),
               "best_family": sel[d, n, "best"], "selected": {}, "conditions": {}}
        for f in FAMILIES:
            s = sel[d, n, f]
            row["selected"][f] = {**s, "label": config_label(GRID[f][s["config"]])}
        o = next(x for x in ots if (x["dataset"], x["link"]) == (d, n))
        mine = [x for x in finals if (x["dataset"], x["link"]) == (d, n)]
        tn = [x for x in tunes if (x["dataset"], x["link"]) == (d, n)]
        for cond in TEST_CONDITIONS[d]:
            c = {"ots": _top1(o["hits"][cond])}
            for f in FAMILIES:
                seeds = [_top1(x["offline"][cond]) for x in mine if x["family"] == f]
                c[f"tuned/{f}"] = float(np.mean(seeds))
                c[f"tuned/{f}/by_seed"] = seeds
            c["tuned_best"] = c[f"tuned/{row['best_family']}"]
            c["tuned_best/by_seed"] = c[f"tuned/{row['best_family']}/by_seed"]
            c["tuned_oracle"] = max(c[f"tuned/{f}"] for f in FAMILIES)
            c["tuned_oracle_family"] = max(FAMILIES, key=lambda f: c[f"tuned/{f}"])
            on = [_top1(x["online"][cond]) for x in mine if "online" in x]
            c["online_ft"], c["online_ft/by_seed"] = float(np.mean(on)), on
            pt = [_top1(x["tuned"][cond]) for x in tn]
            c["pretrain_ft"], c["pretrain_ft/by_seed"] = float(np.mean(pt)), pt
            c["sim_only"] = float(np.mean([_top1(x["sim_only"][cond]) for x in tn]))
            row["conditions"][cond] = c
        per_link.append(row)
    summary, tests = summarise(per_link)
    curves = {}
    for g in grids:
        for r in g["rows"]:
            curves.setdefault((g["dataset"], g["family"], r["config"]), []).append(r["curve"])
    val_curves = {f"{d}/{f}/{ci}": {"label": config_label(GRID[f][ci]),
                                    "steps": [s for s, _, _ in cs[0]],
                                    "mean_val_acc": np.mean([[a for _, a, _ in c] for c in cs],
                                                            axis=0).tolist()}
                  for (d, f, ci), cs in curves.items()}
    return {"meta": {"name": NAME, "families": list(FAMILIES),
                     "grid": {f: [config_label(c) for c in GRID[f]] for f in FAMILIES},
                     "grid_steps_checkpoints_every": EVERY, "batch": BATCH, "hop_prior": K,
                     "val_frac": VAL_FRAC, "split_frac": FRAC,
                     "selection": {"rfuav": "per radio", "tampere": "per dataset"},
                     "test_conditions": {k: list(v) for k, v in TEST_CONDITIONS.items()},
                     "noise_draws_tampere": NOISE_DRAWS, "online_lrs": list(ONLINE_LRS),
                     "online_lr_selected": online_lr,
                     "online_lr_val": [{k: (v if not isinstance(v, dict) else
                                            {str(a): b for a, b in v.items()})
                                        for k, v in o.items()} for o in onsel],
                     "pretrain_family": {d: sel[d, "best_family"] for d in
                                         {d for d, _ in links}},
                     "pretrain_fits": [{k: v for k, v in f.items()} for f in fits],
                     "grid_seconds": {f"{g['dataset']}/{g['link']}/{g['family']}": g["seconds"]
                                      for g in grids},
                     "metric": "next-channel top-1 over the second half of each recording"},
            "links": per_link, "validation_curves": val_curves, "summary": summary,
            "tests": tests}


ARMS = ("tuned_best", "tuned_oracle", "online_ft", "pretrain_ft")
TESTED_ARMS = ("tuned_best", "online_ft", "pretrain_ft")


def summarise(per_link: list[dict]) -> tuple[dict, list]:
    """Means over links with bootstrap CIs, DJI vs the rest, and Holm-corrected tests."""
    summary, tests = {}, []
    for d in ("rfuav", "tampere"):
        rows = [r for r in per_link if r["dataset"] == d]
        if not rows:
            continue
        summary[d] = {}
        for cond in TEST_CONDITIONS[d]:
            cell = {}
            methods = ["ots", *ARMS, "sim_only", *(f"tuned/{f}" for f in FAMILIES)]
            for m in methods:
                v = np.array([r["conditions"][cond][m] for r in rows])
                dji = np.array([r["dji"] for r in rows])
                cell[m] = {"all": mean_ci(v),
                           "dji": mean_ci(v[dji]) if dji.any() else None,
                           "other": mean_ci(v[~dji]) if (~dji).any() else None}
                if m != "ots":
                    gap = np.array([r["conditions"][cond]["ots"] for r in rows]) - v
                    cell[m]["ots_better"] = int((gap > 0.02).sum())
                    cell[m]["level"] = int((abs(gap) <= 0.02).sum())
                    cell[m]["ots_worse"] = int((gap < -0.02).sum())
            summary[d][cond] = cell
            a = [r["conditions"][cond]["ots"] for r in rows]
            for arm in TESTED_ARMS:
                b = [r["conditions"][cond][arm] for r in rows]
                t = paired_test(a, b) if len(a) > 1 else {"diff": a[0] - b[0],
                                                          "p_wilcoxon": float("nan"),
                                                          "p_bootstrap": 1.0}
                p = t["p_wilcoxon"] if np.isfinite(t["p_wilcoxon"]) else t["p_bootstrap"]
                tests.append({"dataset": d, "condition": cond, "a": "ots", "b": arm,
                              **t, "p_used": p})
    if tests:
        for t, adj in zip(tests, holm([t["p_used"] for t in tests])):
            t["p_holm"] = adj
    return summary, tests


# ------------------------------------------------------------------------------ figure
LABELS = {"ots": "OTS (no labels)", "tuned_best": "Tuned net (val-selected)",
          "tuned_oracle": "Tuned net (best on test)", "online_ft": "Tuned + online FT (labels)",
          "pretrain_ft": "Sim-pretrain + FT"}


def plot(res: dict, path) -> Path:
    import matplotlib.pyplot as plt

    from experiments import style

    colors = {"ots": style.PALETTE["blue"], "tuned_best": style.PALETTE["orange"],
              "tuned_oracle": style.PALETTE["yellow"], "online_ft": style.PALETTE["vermillion"],
              "pretrain_ft": style.PALETTE["purple"]}
    datasets = [d for d in ("rfuav", "tampere") if d in res["summary"]]
    fig, axes = plt.subplots(2, len(datasets), figsize=(6.2 * len(datasets), 8.4),
                             squeeze=False)
    methods = ("ots", *ARMS)
    for j, d in enumerate(datasets):
        ax = axes[0, j]
        conds = TEST_CONDITIONS[d]
        groups = [(c, g) for c in conds for g in ("dji", "other")]
        x = np.arange(len(groups))
        wdt = 0.8 / len(methods)
        for k, m in enumerate(methods):
            vals, lo, hi = [], [], []
            for c, g in groups:
                s = res["summary"][d][c][m][g]
                vals.append(s["mean"] if s else np.nan)
                lo.append(s["mean"] - s["ci"][0] if s else 0)
                hi.append(s["ci"][1] - s["mean"] if s else 0)
            ax.bar(x + (k - (len(methods) - 1) / 2) * wdt, vals, wdt, yerr=[lo, hi],
                   color=colors[m], label=LABELS[m], capsize=2, error_kw={"lw": 0.8})
        n_dji = sum(r["dji"] for r in res["links"] if r["dataset"] == d)
        n_oth = sum(not r["dji"] for r in res["links"] if r["dataset"] == d)
        ax.set_xticks(x, [f"{c}\n{'DJI' if g == 'dji' else 'other'} "
                          f"({n_dji if g == 'dji' else n_oth})" for c, g in groups],
                      fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("next-hop top-1, second half")
        ax.set_title({"rfuav": "RFUAV (16 radios)", "tampere": "Tampere (12 links)"}[d])
        if j == 0:
            handles = ax.get_legend_handles_labels()
        ax = axes[1, j]
        for k, f in enumerate(FAMILIES):
            best = None
            for key, v in res["validation_curves"].items():
                dd, ff, _ = key.split("/")
                if dd == d and ff == f and (best is None or max(v["mean_val_acc"]) >
                                            max(best["mean_val_acc"])):
                    best = v
            allc = [v for key, v in res["validation_curves"].items()
                    if key.startswith(f"{d}/{f}/")]
            col = style.SERIES_COLORS[k]
            for v in allc:
                ax.plot(v["steps"], v["mean_val_acc"], color=col, lw=0.6, alpha=0.35)
            ax.plot(best["steps"], best["mean_val_acc"], color=col, lw=2,
                    label=f"{E49.LABEL[f]} (best: {best['label']})")
        ax.set_xlabel("training steps (batch %d)" % BATCH)
        ax.set_ylabel("validation top-1 (mean over links)")
        ax.set_title("Hyperparameter search: every config (thin), best (thick)", fontsize=10)
        ax.legend(fontsize=6.5, loc="lower right")
    fig.legend(*handles, loc="upper center", ncol=len(methods), fontsize=8.5,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return style.save(fig, path)


# ------------------------------------------------------------------------------- main
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="two links per dataset, 2 seeds")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS)
    ap.add_argument("--grid-steps", type=int, default=GRID_STEPS)
    ap.add_argument("--pretrain-steps", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / f"{NAME}.json"))
    ap.add_argument("--fig", default=str(ROOT / "results" / "figures" / f"{NAME}.png"))
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from --out")
    a = ap.parse_args(argv)
    if a.plot_only:
        plot(json.loads(Path(a.out).read_text()), a.fig)
        return
    if a.quick:
        a.n_seeds, a.grid_steps = min(a.n_seeds, 2), min(a.grid_steps, 100)
        a.pretrain_steps = a.pretrain_steps or 200
        a.out = a.out.replace(".json", "_quick.json")
        a.fig = a.fig.replace(".png", "_quick.png")
    res = compute(quick=a.quick, jobs=a.jobs, n_seeds=a.n_seeds, grid_steps=a.grid_steps,
                  pretrain_steps=a.pretrain_steps)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(_jsonable(res), indent=1))
    plot(res, a.fig)
    for d, conds in res["summary"].items():
        for c, cell in conds.items():
            print(d, c, " ".join(f"{m}={cell[m]['all']['mean']:.3f}" for m in ("ots", *ARMS)))
    for t in res["tests"]:
        print(f"{t['dataset']} {t['condition']} ots-{t['b']}: diff={t['diff']:+.3f} "
              f"p_holm={t['p_holm']:.3g}")
    print(f"wall {res['meta']['wall_seconds']:.0f} s")


if __name__ == "__main__":
    main()

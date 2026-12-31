"""Experiment 45: next-hop prediction on a real drone (DJI Mavic 3 Pro, RFUAV recordings).

Every other experiment is simulated. Here the predictor of Experiment 14 runs, unchanged and
untuned, on the control link of a real DJI Mavic 3 Pro: 2,436 hop slots from two public RFUAV
captures (:mod:`fhew.realdata`). Four questions:

* **A, next hop.** Top-1 / top-3 accuracy, online from a cold start, against training-free
  baselines (most common channel, Markov-1, PPM-C), a repeater that is *told* the link's
  12-slot period, and a temporal convolutional network trained on the *other* capture.
* **B, next 25 ms.** The task of the FHSS-prediction papers (Thiele et al. 2023; Y. Li et al.
  2026): from the past, predict the time-frequency occupancy of the next 25 ms (5 slots).
  Scored by intersection over union with the measured bursts. The comparison networks are a
  CNN on the last 50 ms and the same CNN with temporal attention and the hop indices as an
  extra input. They are re-implemented from the abstracts, on slot-synchronous spectrograms,
  so they stand for the *approach*, not for the authors' code or scores.
* **C, noise.** Next-hop accuracy as white noise is added to the measured bursts.
* **D, recovery.** Accuracy against the number of slots since the link last changed its
  hop pattern (stretches that repeat with one fixed period, found on the whole recording).

``ots`` is the default predictor with the "typical" sensor of Experiment 23 (P_d 0.8,
P_fa 0.02), fixed before any result was seen. The ``+oob`` variants are told when a slot was
empty as a symbol of its own (one hop in six is outside the recorded band); the baselines
get the same variant. Networks: mean of three seeds.
"""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from experiments.exp23_prediction_baselines import PPM, Markov1
from fhew.baselines import torch_available
from fhew.channels import ChannelSet
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.realdata import (N_CHANNELS, detect, load_captures, native_detections,
                           overlap_score, to_observations)
from fhew.sensor import SensorModel
from fhew.stats import holm, paired_test
from fhew.tracker import SwitchTracker

NAME = "exp45_real_mavic3pro"
M = N_CHANNELS
SENSOR = (0.8, 0.02)
OOB = M - 1                    # never used by the link in either capture
PERIOD = 12                    # slots; RFUAV Table 4 gives the pattern period as 60 ms
HORIZON, HISTORY = 5, 10       # 25 ms ahead from 50 ms, in 5 ms slots
SNRS = (-8.0, -10.0, -11.0, -12.0, -13.0, -14.0)
P_FA = 0.01
NET_SEEDS = 3


# ------------------------------------------------------------------- predictors
class Modal:
    """The most common channel so far."""

    def __init__(self, M):
        self.M = M

    def reset(self):
        self.n = np.ones(self.M)

    def observe(self, obs):
        for d in obs.detections:
            self.n[d.channel] += 1

    def predict(self):
        return self.n / self.n.sum()


class Repeater:
    """Repeats what was detected one pattern period ago. Told the period."""

    def __init__(self, M, period=PERIOD):
        self.M, self.period = M, period

    def reset(self):
        self.hist = []

    def observe(self, obs):
        self.hist.append([d.channel for d in obs.detections])

    def predict(self):
        p = np.full(self.M, 1e-3)
        if len(self.hist) >= self.period:
            p[self.hist[-self.period]] = 1.0
        return p / p.sum()


class OTS:
    def __init__(self, horizon, monitor=False, sensor=SENSOR):
        self.p = ChannelPredictor(ChannelSet.of_size(M), SensorModel(*sensor),
                                  horizon=horizon, monitor=monitor)

    def reset(self):
        self.p.reset()

    def observe(self, obs):
        self.p.observe(obs)

    def predict(self):
        return self.p.predict_next()


class Tracker:
    def __init__(self, horizon):
        self.p = SwitchTracker(ChannelSet.of_size(M), SensorModel(*SENSOR), horizon=horizon)

    def reset(self):
        self.p.reset()

    def observe(self, obs):
        self.p.observe(obs)

    def predict(self):
        return self.p.predict_next()


def make(name: str, horizon: int, sensor=SENSOR):
    return {"ots": lambda: OTS(horizon, sensor=sensor), "monitor": lambda: OTS(horizon, monitor=True),
            "tracker": lambda: Tracker(horizon), "ppm": lambda: PPM(M),
            "markov1": lambda: Markov1(M), "modal": lambda: Modal(M),
            "repeat12": lambda: Repeater(M)}[name]()


def run_online(name: str, mask: np.ndarray, *, oob: bool = False,
               sensor=SENSOR) -> np.ndarray:
    """(slots, M): the forecast for slot t made after slots 0..t-1. Row 0 is uniform."""
    obs = to_observations(mask, empty_as=OOB if oob else None)
    model = make(name, len(obs) + HORIZON + 2, sensor)
    model.reset()
    out = np.full((len(obs), M), 1.0 / M)
    for t in range(len(obs) - 1):
        model.observe(obs[t])
        out[t + 1] = model.predict()
    if oob:                    # scoring a hop: "not in band" is not an allowed answer
        out[:, OOB] = 0.0
    return out


def hits(cap, probs: np.ndarray, k: int = 1) -> np.ndarray:
    """Per slot: was the hop among the k likeliest channels? nan where no hop was in band."""
    top = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    h = (top == cap.truth[:, None]).any(1).astype(float)
    h[cap.truth < 0] = np.nan
    return h


def rollout(name: str, mask: np.ndarray, origins, *, oob: bool = False) -> np.ndarray:
    """(origins, HORIZON) channels forecast for slots o..o+HORIZON-1 from slots < o.

    Steps beyond the first feed the model its own best guess as if it had been seen.
    """
    obs = to_observations(mask, empty_as=OOB if oob else None)
    model = make(name, len(obs) + HORIZON + 2)
    model.reset()
    out, want = [], set(int(o) for o in origins)
    guess = np.zeros((1, M), dtype=bool)
    for t in range(len(obs)):
        if t in want:
            sim, calls = copy.deepcopy(model), []
            for h in range(HORIZON):
                c = int(np.argmax(sim.predict()))
                calls.append(-1 if oob and c == OOB else c)
                guess[:] = False
                guess[0, c] = True
                sim.observe(to_observations(guess)[0])
            out.append(calls)
        model.observe(obs[t])
    return np.array(out)


# --------------------------------------------------------------------- networks
def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def train_tcn(masks: np.ndarray, truth: np.ndarray, seed: int, *, steps=1200, ctx=64, M=M,
              shift=True):
    """Causal dilated convolutions over the detection stream; next-channel cross-entropy.

    With ``shift`` the channel labels are cyclically shifted at random in training: the test
    capture uses other channels, so what has to transfer is the pattern.
    """
    torch = _torch()
    nn = torch.nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    class TCN(nn.Module):
        def __init__(self, width=96):
            super().__init__()
            self.inp = nn.Conv1d(M + 1, width, 1)
            self.layers = nn.ModuleList(
                nn.Conv1d(width, width, 3, dilation=2 ** i) for i in range(5))
            self.out = nn.Conv1d(width, M, 1)

        def forward(self, x):                       # (B, T, M+1) -> (B, T, M)
            h = self.inp(x.transpose(1, 2))
            for i, layer in enumerate(self.layers):
                h = h + torch.relu(layer(nn.functional.pad(h, (2 ** (i + 1), 0))))
            return self.out(h).transpose(1, 2)

    net = TCN()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        a = rng.integers(0, len(truth) - ctx, size=32)
        k = rng.integers(0, M, size=32) * int(shift)
        x = np.stack([np.roll(masks[i:i + ctx], s, axis=1) for i, s in zip(a, k)])
        y = np.stack([np.where(truth[i + 1:i + ctx + 1] >= 0,
                               (truth[i + 1:i + ctx + 1] + s) % M, -1) for i, s in zip(a, k)])
        logits = net(torch.from_numpy(_with_empty(x)))
        loss = nn.functional.cross_entropy(logits.reshape(-1, M),
                                           torch.from_numpy(y.reshape(-1)), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


def _with_empty(mask) -> np.ndarray:
    mask = np.asarray(mask, dtype=np.float32)
    return np.concatenate([mask, (mask.sum(-1, keepdims=True) == 0).astype(np.float32)], -1)


def tcn_probs(net, mask: np.ndarray) -> np.ndarray:
    torch = _torch()
    M = mask.shape[1]
    with torch.no_grad():
        p = torch.softmax(net(torch.from_numpy(_with_empty(mask[None])))[0], -1).numpy()
    return np.concatenate([np.full((1, M), 1.0 / M), p[:-1]])


def _windows(cap, origins, history=HISTORY):
    """Past 50 ms as (history, M) log-power maps, and the hop index of each past slot."""
    idx = np.asarray(origins)[:, None] + np.arange(-history, 0)
    M = cap.energy_db.shape[1]
    x = np.clip(cap.energy_db[idx], 0, 50).astype(np.float32) / 50
    return x, np.where(cap.truth[idx] >= 0, cap.truth[idx], M)


def train_cnn(cap, seed: int, *, attention: bool, steps=1500, origins=None,
              HISTORY=HISTORY, HORIZON=HORIZON, shift=True):
    """50 ms log-power map -> channel (or "no hop") of each slot in the next 25 ms.

    ``origins`` restricts the training windows (first slot to forecast) to the given slots.
    """
    M = cap.energy_db.shape[1]
    torch = _torch()
    nn = torch.nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    class Net(nn.Module):
        def __init__(self, width=64):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(24, 24, 3, padding=1), nn.ReLU())
            self.slot = nn.Linear(24 * M, width)
            self.attention = attention
            extra = 0
            if attention:
                self.emb = nn.Embedding(M + 1, width)
                self.pos = nn.Parameter(torch.zeros(HISTORY, width))
                self.att = nn.MultiheadAttention(width, 4, batch_first=True)
                self.prior = nn.Embedding(M + 1, 16)
                extra = 16 * HISTORY
            self.head = nn.Sequential(nn.Linear(width * HISTORY + extra, 256), nn.ReLU(),
                                      nn.Dropout(0.2), nn.Linear(256, HORIZON * (M + 1)))

        def forward(self, x, hop):
            h = self.conv(x[:, None]).transpose(1, 2).flatten(2)     # (B, HISTORY, 24 M)
            h = self.slot(h)
            if self.attention:
                q = h + self.emb(hop) + self.pos
                h = h + self.att(q, q, q, need_weights=False)[0]
                h = torch.cat([h.flatten(1), self.prior(hop).flatten(1)], 1)
            return self.head(h.flatten(1)).reshape(-1, HORIZON, M + 1)

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        o = (rng.integers(HISTORY, len(cap) - HORIZON, size=48) if origins is None
             else rng.choice(origins, size=48))
        x, hop = _windows(cap, o, HISTORY)
        y = cap.truth[o[:, None] + np.arange(HORIZON)]
        k = rng.integers(0, M, size=48) * int(shift)
        x = np.stack([np.roll(a, s, axis=1) for a, s in zip(x, k)])
        hop = np.where(hop < M, (hop + k[:, None]) % M, M)
        y = np.where(y >= 0, (y + k[:, None]) % M, M)
        loss = nn.functional.cross_entropy(
            net(torch.from_numpy(x), torch.from_numpy(hop)).reshape(-1, M + 1),
            torch.from_numpy(y.reshape(-1)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


def cnn_calls(net, cap, origins, history=HISTORY) -> np.ndarray:
    torch = _torch()
    M = cap.energy_db.shape[1]
    x, hop = _windows(cap, origins, history)
    with torch.no_grad():
        c = net(torch.from_numpy(x), torch.from_numpy(hop)).argmax(-1).numpy()
    return np.where(c == M, -1, c)


# ------------------------------------------------------------------------- jobs
ONLINE = (("ots", False), ("ots", True), ("monitor", False), ("tracker", False),
          ("ppm", False), ("ppm", True), ("markov1", False), ("markov1", True),
          ("modal", False), ("repeat12", False))
MULTI = (("ots", False), ("ots", True), ("ppm", True), ("repeat12", True))
#: noise arms: (predictor, out-of-band symbol, sensor matched to the true P_d / P_fa)
NOISY = {"ots": ("ots", False, False), "ots matched": ("ots", False, True),
         "ppm": ("ppm", False, False), "ppm+oob": ("ppm", True, False),
         "markov1": ("markov1", False, False), "repeat12": ("repeat12", False, False)}


def _label(name, oob):
    return name + ("+oob" if oob else "")


def _origins(cap):
    return np.arange(HISTORY, len(cap) - HORIZON + 1, HORIZON)


def _job(job):
    """One unit of work; returns (job, result). Runs in a worker process."""
    caps = load_captures()
    kind, cname, *rest = job
    cap = caps[cname]
    if kind == "online":
        p = run_online(rest[0], native_detections(cap), oob=rest[1])
        return job, (hits(cap, p, 1), hits(cap, p, 3))
    if kind == "multi":
        return job, rollout(rest[0], native_detections(cap), _origins(cap), oob=rest[1])
    if kind == "noisy":
        arm, snr, seed = rest
        name, oob, matched = NOISY[arm]
        rng = np.random.default_rng([seed, int(-10 * snr)])
        mask = detect(cap, snr, P_FA, rng)
        seen = mask[np.arange(len(cap)), np.maximum(cap.truth, 0)][cap.truth >= 0]
        sensor = (float(seen.mean()), P_FA) if matched else SENSOR
        p = run_online(name, mask, oob=oob, sensor=sensor)
        return job, (float(np.nanmean(hits(cap, p))), float(seen.mean()))
    other = next(c for n, c in caps.items() if n != cname)
    if kind == "tcn":
        net = train_tcn(native_detections(other).astype(np.float32), other.truth, rest[0])
        p = tcn_probs(net, native_detections(cap))
        return job, (hits(cap, p, 1), hits(cap, p, 3))
    if kind == "cnn":
        net = train_cnn(other, rest[1], attention=rest[0])
        return job, cnn_calls(net, cap, _origins(cap))
    raise ValueError(kind)


# --------------------------------------------------------------------- analysis
def _cycles(caps, per_cap: dict) -> np.ndarray:
    """Hits per 12-slot cycle over the mean number of hops per cycle.

    The mean of these is the pooled accuracy; the cycle is the unit of resampling because
    hits inside one are not independent.
    """
    got, n_hops = [], []
    for n, cap in caps.items():
        h = per_cap[n]
        for a in range(0, len(cap), PERIOD):
            got.append(np.nansum(h[a:a + PERIOD]))
            n_hops.append(np.isfinite(h[a:a + PERIOD]).sum())
    return np.array(got) / np.mean(n_hops)


def patterns(cap, *, max_period: int = 24) -> list[dict]:
    """Split the hop sequence into stretches that repeat with one fixed period.

    Greedy: from each start take the period whose repetition lasts longest. A stretch ends
    at the first mismatch that is followed by another within 6 slots, so one stray burst from
    another transmitter does not end it. Uses the whole recording: this is for analysis only,
    no predictor sees it.
    """
    x, n, s, out = cap.truth, len(cap), 0, []
    while s < n:
        best = (0, 0)
        for lag in range(2, max_period + 1):
            bad = np.nonzero(x[s + lag:] != x[s:n - lag])[0]
            real = bad[:-1][np.diff(bad) <= 6] if len(bad) > 1 else bad[:0]
            end = s + lag + int(real[0]) if len(real) else n
            if end - s - lag > best[0]:
                best = (end - s - lag, lag)
        gain, lag = best
        end = s + lag + gain if gain else n
        out.append({"start": int(s), "slots": int(end - s), "period": int(lag),
                    "channels": sorted(set(x[s:end].tolist()) - {-1})})
        s = end
    return out


def pattern_age(cap) -> np.ndarray:
    """Slots since the current pattern began."""
    return np.concatenate([np.arange(q["slots"]) for q in patterns(cap)])


def compute(*, noisy_seeds: int = 5, workers: int = 4, **_) -> dict:
    caps = load_captures()
    assert all((c.truth != OOB).all() for c in caps.values())
    jobs = [("online", n, m, o) for n in caps for m, o in ONLINE]
    jobs += [("multi", n, m, o) for n in caps for m, o in MULTI]
    jobs += [("noisy", n, m, s, k) for n in caps for m in NOISY for s in SNRS
             for k in range(noisy_seeds)]
    if torch_available():
        jobs += [("tcn", n, k) for n in caps for k in range(NET_SEEDS)]
        jobs += [("cnn", n, a, k) for n in caps for a in (False, True)
                 for k in range(NET_SEEDS)]
    # long jobs first, so that the pool drains evenly
    order = {"cnn": 0, "tcn": 1, "multi": 2, "online": 3, "noisy": 4}
    jobs.sort(key=lambda j: (order[j[0]], j[1] != "pack2"))
    with ProcessPoolExecutor(workers) as pool:
        res = dict(pool.map(_job, jobs))

    # --- A: next hop
    top1, top3 = {}, {}
    for m, o in ONLINE:
        for d, i in ((top1, 0), (top3, 1)):
            d[_label(m, o)] = {n: res["online", n, m, o][i] for n in caps}
    if torch_available():
        for d, i in ((top1, 0), (top3, 1)):
            d["tcn"] = {n: np.mean([res["tcn", n, k][i] for k in range(NET_SEEDS)], 0)
                        for n in caps}
    next_hop, cyc = {}, {}
    for m in top1:
        pooled = np.concatenate([top1[m][n] for n in caps])
        cyc[m] = _cycles(caps, top1[m])
        rng = np.random.default_rng(0)
        boot = cyc[m][rng.integers(0, len(cyc[m]), (4000, len(cyc[m])))].mean(1)
        next_hop[m] = {"top1": float(np.nanmean(pooled)),
                       "ci": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
                       "top3": float(np.nanmean(np.concatenate([top3[m][n] for n in caps]))),
                       "per_capture": {n: float(np.nanmean(top1[m][n])) for n in caps}}
    others = [m for m in top1 if not m.startswith(("ots", "monitor", "tracker"))]
    tests = {}
    for a in ("ots", "ots+oob"):
        for b in others:
            tests[f"{a} vs {b}"] = paired_test(cyc[a], cyc[b])
    for t, p in zip(tests.values(), holm([t["p_bootstrap"] for t in tests.values()])):
        t["p_holm"] = p

    # --- B: next 25 ms
    calls = {_label(m, o): {n: [res["multi", n, m, o]] for n in caps} for m, o in MULTI}
    if torch_available():
        for a, lab in ((False, "cnn"), (True, "cnn+attention")):
            calls[lab] = {n: [res["cnn", n, a, k] for k in range(NET_SEEDS)] for n in caps}
    calls["perfect"] = {n: [c.truth[_origins(c)[:, None] + np.arange(HORIZON)]]
                        for n, c in caps.items()}
    ahead = {}
    for m, per in calls.items():
        iou, step = [], []
        for n, cap in caps.items():
            slots = _origins(cap)[:, None] + np.arange(HORIZON)
            for c in per[n]:
                iou += [overlap_score(cap, s, q)["iou"] for s, q in zip(slots, c)]
                ok = np.where(cap.truth[slots] >= 0, c == cap.truth[slots], np.nan)
                step.append((ok, len(per[n])))
        rng = np.random.default_rng(0)
        iou = np.array(iou)
        boot = np.nanmean(iou[rng.integers(0, len(iou), (2000, len(iou)))], 1)
        ahead[m] = {"iou": float(np.nanmean(iou)),
                    "iou_se": float(boot.std()),
                    "by_step": [float(np.nanmean(np.concatenate([s[:, h] for s, _ in step])))
                                for h in range(HORIZON)]}

    # --- C: noise (captures weighted by their number of hops)
    w = np.array([(c.truth >= 0).sum() for c in caps.values()], float)
    w /= w.sum()
    noise = {"snr_db": list(SNRS), "p_fa": P_FA, "seeds": noisy_seeds, "p_d": [], "top1": {}}
    for s in SNRS:
        noise["p_d"].append(float(np.mean([w @ [res["noisy", n, "ots", s, k][1] for n in caps]
                                           for k in range(noisy_seeds)])))
    for m in NOISY:
        runs = np.array([[w @ [res["noisy", n, m, s, k][0] for n in caps]
                          for k in range(noisy_seeds)] for s in SNRS])
        noise["top1"][m] = {"mean": runs.mean(1).tolist(), "sd": runs.std(1).tolist()}

    # --- D: recovery after a pattern change
    ages = np.concatenate([pattern_age(c) for c in caps.values()])
    edges = [0, 6, 12, 24, 48, 96, 10 ** 6]
    recovery = {"edges": edges[:-1], "n_patterns": int((ages == 0).sum()), "top1": {},
                "patterns": {n: patterns(c) for n, c in caps.items()}}
    for m in top1:
        h = np.concatenate([top1[m][n] for n in caps])
        recovery["top1"][m] = [float(np.nanmean(h[(ages >= a) & (ages < b)]))
                               for a, b in zip(edges[:-1], edges[1:])]
    return {"meta": {"M": M, "sensor": SENSOR, "chance": 1.0 / M,
                     "slots": {n: len(c) for n, c in caps.items()},
                     "hops": {n: int((c.truth >= 0).sum()) for n, c in caps.items()}},
            "next_hop": next_hop, "tests": tests, "ahead": ahead, "noise": noise,
            "recovery": recovery}


# ------------------------------------------------------------------------- plot
LABELS = {"ots": "OTS (default)", "ots matched": "OTS, sensor matched to the noise", "ots+oob": "OTS + out-of-band symbol",
          "monitor": "OTS + change monitor", "tracker": "OTS switch tracker",
          "ppm": "PPM-C", "ppm+oob": "PPM-C + out-of-band symbol", "markov1": "Markov-1",
          "markov1+oob": "Markov-1 + out-of-band symbol", "modal": "most common channel",
          "repeat12": "repeat 12 slots ago (told the period)",
          "repeat12+oob": "repeat 12 slots ago (told the period)",
          "tcn": "TCN (trained on the other capture)", "cnn": "CNN on 50 ms (trained)",
          "cnn+attention": "CNN + attention + hop prior (trained)",
          "perfect": "perfect forecast (metric ceiling)"}


def _color(m: str) -> str:
    if m.startswith(("ots", "monitor", "tracker")):
        return style.PALETTE["blue"]
    if m.startswith(("tcn", "cnn")):
        return style.PALETTE["orange"]
    return style.PALETTE["grey"]


def plot(r: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9))
    A = r["next_hop"]
    names = sorted(A, key=lambda m: A[m]["top1"])
    v = [A[m]["top1"] for m in names]
    err = [[A[m]["top1"] - A[m]["ci"][0] for m in names],
           [A[m]["ci"][1] - A[m]["top1"] for m in names]]
    ax[0, 0].barh(range(len(names)), v, xerr=np.maximum(err, 0),
                  color=[_color(m) for m in names], error_kw={"lw": 0.9})
    for i, x in enumerate(v):
        ax[0, 0].text(0.01, i, f"{x:.2f}", va="center", color="white", fontsize=8.5)
    ax[0, 0].set_yticks(range(len(names)), [LABELS[m] for m in names], fontsize=8.5)
    ax[0, 0].axvline(r["meta"]["chance"], color="#555", ls=":", lw=1)
    ax[0, 0].set_xlim(0, 1)
    ax[0, 0].set_xlabel("next-hop top-1 accuracy")
    ax[0, 0].set_title("A  Next hop, online from a cold start")

    B = r["ahead"]
    names = sorted(B, key=lambda m: B[m]["iou"])
    v = [B[m]["iou"] for m in names]
    ax[0, 1].barh(range(len(names)), v, xerr=[1.96 * B[m]["iou_se"] for m in names],
                  color=["#cccccc" if m == "perfect" else _color(m) for m in names],
                  error_kw={"lw": 0.9})
    for i, x in enumerate(v):
        ax[0, 1].text(0.01, i, f"{x:.2f}", va="center", fontsize=8.5,
                      color="black" if names[i] == "perfect" else "white")
    ax[0, 1].set_yticks(range(len(names)), [LABELS[m] for m in names], fontsize=8.5)
    ax[0, 1].set_xlim(0, 1)
    ax[0, 1].set_xlabel("time-frequency overlap (IoU), next 25 ms")
    ax[0, 1].set_title("B  Next 25 ms (5 slots)")

    N = r["noise"]
    looks = {"ots": (style.PALETTE["blue"], "o", "-"),
             "ots matched": (style.PALETTE["sky"], "o", "--"),
             "ppm": (style.PALETTE["grey"], "s", "-"),
             "ppm+oob": (style.PALETTE["black"], "s", "--"),
             "markov1": (style.PALETTE["green"], "^", "-"),
             "repeat12": (style.PALETTE["vermillion"], "D", "-")}
    for m, (c, mk, ls) in looks.items():
        ax[1, 0].errorbar(N["snr_db"], N["top1"][m]["mean"], yerr=N["top1"][m]["sd"],
                          color=c, marker=mk, ls=ls, ms=5, label=LABELS[m], capsize=2)
    ax[1, 0].plot(N["snr_db"], N["p_d"], color="#999", ls="--", lw=1,
                  label="share of hops detected")
    ax[1, 0].invert_xaxis()
    ax[1, 0].set_ylim(0, 1.02)
    ax[1, 0].set_xlabel("SNR of the median hop after added noise (dB)")
    ax[1, 0].set_ylabel("next-hop top-1")
    ax[1, 0].set_title(f"C  Added noise ($P_{{fa}}$ = {N['p_fa']:g} per channel)")
    ax[1, 0].legend(fontsize=8)

    D = r["recovery"]
    e = D["edges"]
    ticks = [f"{a}-{b - 1}" for a, b in zip(e[:-1], e[1:])] + [f"{e[-1]}+"]
    looks = {"ots": (style.PALETTE["blue"], "o", "-"),
             "ots+oob": (style.PALETTE["sky"], "o", "--"),
             "ppm+oob": (style.PALETTE["black"], "s", "--"),
             "repeat12": (style.PALETTE["vermillion"], "D", "-")}
    if "tcn" in D["top1"]:
        looks["tcn"] = (style.PALETTE["orange"], "^", "-")
    for m, (c, mk, ls) in looks.items():
        ax[1, 1].plot(range(len(e)), D["top1"][m], color=c, marker=mk, ls=ls, ms=5,
                      label=LABELS[m])
    ax[1, 1].set_xticks(range(len(e)), ticks)
    ax[1, 1].set_ylim(0, 1.02)
    ax[1, 1].set_xlabel("slots since the hop pattern changed (5 ms each)")
    ax[1, 1].set_ylabel("next-hop top-1")
    ax[1, 1].set_title(f"D  Recovery after a pattern change ({D['n_patterns']} patterns)")
    ax[1, 1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--noisy-seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        r = load_json(jpath)
    else:
        r = compute(noisy_seeds=args.noisy_seeds, workers=args.workers)
        save_json(r, jpath)
    fig = plot(r, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    print(f"  slots {r['meta']['slots']}  hops {r['meta']['hops']}  chance {1 / M:.3f}")
    print("  A next hop            top1  [95% CI]       top3   per capture")
    for m, d in sorted(r["next_hop"].items(), key=lambda kv: -kv[1]["top1"]):
        print(f"    {m:14s} {d['top1']:8.3f}  [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}] "
              f"{d['top3']:7.3f}   " + "  ".join(f"{x:.3f}" for x in d["per_capture"].values()))
    for k, t in r["tests"].items():
        print(f"    {k:28s} {t['diff']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] "
              f"p_holm={t['p_holm']:.4f}")
    print("  B next 25 ms          IoU    top1 by step ahead")
    for m, d in sorted(r["ahead"].items(), key=lambda kv: -kv[1]["iou"]):
        print(f"    {m:14s} {d['iou']:8.3f} ±{1.96 * d['iou_se']:.3f}   "
              + " ".join(f"{x:.2f}" for x in d["by_step"]))
    print("  C noise   SNR " + " ".join(f"{s:6.0f}" for s in r["noise"]["snr_db"]))
    print("            P_d " + " ".join(f"{s:6.2f}" for s in r["noise"]["p_d"]))
    for m, d in r["noise"]["top1"].items():
        print(f"    {m:11s}" + " ".join(f"{x:6.2f}" for x in d["mean"]))
    for n, q in r["recovery"]["patterns"].items():
        print(f"  {n} patterns (start:slots/period) "
              + " ".join(f"{d['start']}:{d['slots']}/{d['period']}" for d in q))
    print(f"  D slots since change {r['recovery']['edges']}")
    for m, d in r["recovery"]["top1"].items():
        print(f"    {m:14s}" + " ".join(f"{x:6.2f}" for x in d))


if __name__ == "__main__":
    main()

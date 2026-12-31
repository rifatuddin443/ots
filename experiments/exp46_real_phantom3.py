"""Experiment 46: next-hop prediction on a DJI Phantom 3 (DroneRFa recordings).

The dataset and drone Y. Li et al. (CNIOT 2026) report on. Twelve recordings, four at each of
the three distances, chosen before any of them was looked at; a thirteenth
(``T0001_D00_S0000``) was used to read off the slot timing, the raster and the channel count
and is not scored.

The link steps by a fixed number of channels modulo 37 and skips one value, so its cycle
(36 hops, 252 ms) is longer than the 0.1 s for which DroneRFa is continuous. Within a stretch
no channel repeats: copying the past is useless, the rule has to be inferred.

* **A, next hop.** ``cold``: the predictor starts from nothing in every 0.1 s stretch (at most
  13 hops seen). ``carry``: it keeps its state across the gaps, which reach it as one empty
  slot; the first hop after a gap is not scored for anyone.
* **B, next 25 ms.** From at least 50 ms of the same stretch, the next 4 hops, as intersection
  over union of hop rectangles on the slot grid (1 = all four right).
* **C.** ``cold`` accuracy against the number of hops seen.
* **D.** ``carry`` accuracy against distance.

OTS is the default predictor with the sensor of Experiment 45, M = 37. ``M=36`` and ``M=40``
show what a wrong channel count does (36 channels are actually used; about 40 fit the band).
``same step`` adds the last observed step again, modulo 37: two lines of code that know what
kind of rule to look for. The networks (as in Experiment 45) are trained on the setup
recording and the eight test recordings of the *other two* distances; mean of three seeds.
"""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import common as C
from experiments import style
from experiments.exp23_prediction_baselines import PPM, Markov1
from experiments.exp45_real_mavic3pro import (NET_SEEDS, SENSOR, Modal, cnn_calls, tcn_probs,
                                              train_cnn, train_tcn)
from fhew.baselines import torch_available
from fhew.channels import ChannelSet
from fhew.config import prediction_expert_specs
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.realdata import PHANTOM3, load_stretches, to_observations
from fhew.sensor import SensorModel
from fhew.stats import holm, paired_test

NAME = "exp46_real_phantom3"
M = PHANTOM3.n_channels
SETUP = "T0001_D00_S0000"
HISTORY, HORIZON = 7, 4                    # 49 ms and 25 ms in 7 ms slots
DISTANCES = {"D00": "20-40 m", "D01": "40-80 m", "D10": "80-150 m"}


# ------------------------------------------------------------------- predictors
class OTS:
    """The default predictor on ``size`` channels; channel ``first`` of the table is its 0."""

    def __init__(self, size=M, first=0, any_modulus=False):
        self.size, self.first = size, first
        self.p = ChannelPredictor(ChannelSet.of_size(size), SensorModel(*SENSOR), horizon=700,
                                  specs=prediction_expert_specs(size, any_modulus=any_modulus))

    def reset(self):
        self.p.reset()

    def observe(self, mask_row):
        row = np.zeros(self.size, dtype=bool)
        src = mask_row[self.first:self.first + self.size]
        row[:len(src)] = src
        self.p.observe(to_observations(row[None])[0])

    def predict(self):
        out = np.zeros(M)
        p = self.p.predict_next()[:M - self.first]
        out[self.first:self.first + len(p)] = p
        return out


class Counter:
    """Adapter for the counting baselines of Experiments 23 and 44."""

    def __init__(self, model):
        self.m = model

    def reset(self):
        self.m.reset()

    def observe(self, mask_row):
        self.m.observe(to_observations(mask_row[None])[0])

    def predict(self):
        return self.m.predict()


class SameStep:
    """Last channel plus the last step, modulo M."""

    def reset(self):
        self.last = self.step = None

    def observe(self, mask_row):
        ch = np.nonzero(mask_row)[0]
        c = int(ch[0]) if len(ch) == 1 else None
        if c is None:
            self.last = None               # keeps the step, needs one clean hop to go on
            return
        if self.last is not None:
            self.step = (c - self.last) % M
        self.last = c

    def predict(self):
        p = np.full(M, 1e-3)
        if self.last is not None and self.step is not None:
            p[(self.last + self.step) % M] = 1.0
        return p / p.sum()


MODELS = {"ots": lambda: OTS(), "ots M=36": lambda: OTS(36, first=1),
          "ots M=40": lambda: OTS(40), "ppm": lambda: Counter(PPM(M)),
          "markov1": lambda: Counter(Markov1(M)), "modal": lambda: Counter(Modal(M)),
          "same step": lambda: SameStep()}
NO_DETECTION = np.zeros(M, dtype=bool)


def run(model, stretches, *, carry: bool, ahead: bool = False):
    """Forecasts for one recording: per stretch (slots, M) next-hop probabilities, and with
    ``ahead`` the ``HORIZON`` channels forecast from every slot >= HISTORY."""
    model.reset()
    probs, multi = [], []
    for s in stretches:
        if not carry:
            model.reset()
        mask = s.detections()
        p = np.full((len(s), M), 1.0 / M)
        calls = {}
        for t in range(len(s)):
            if t:
                p[t] = model.predict()
            if ahead and HISTORY <= t <= len(s) - HORIZON:
                sim, c = copy.deepcopy(model), []
                for _ in range(HORIZON):
                    c.append(int(np.argmax(sim.predict())))
                    row = NO_DETECTION.copy()
                    row[c[-1]] = True
                    sim.observe(row)
                calls[t] = c
            model.observe(mask[t])
        model.observe(NO_DETECTION)        # the gap
        probs.append(p)
        multi.append(calls)
    return probs, multi


def hits(stretches, probs) -> list[np.ndarray]:
    """Per stretch: next hop right? nan for the first slot and for slots without a label."""
    out = []
    for s, p in zip(stretches, probs):
        h = (p.argmax(1) == s.truth).astype(float)
        h[s.truth < 0] = np.nan
        h[0] = np.nan
        out.append(h)
    return out


def window_iou(s, t: int, calls) -> float:
    """IoU of forecast and measured hops in the ``HORIZON`` slots from ``t`` (labelled ones)."""
    truth = s.truth[t:t + HORIZON]
    ok = truth >= 0
    if not ok.any():
        return float("nan")
    h = (np.asarray(calls)[ok] == truth[ok]).sum()
    return float(h / (2 * ok.sum() - h))


# --------------------------------------------------------------------- networks
def join(recordings) -> SimpleNamespace:
    """All stretches as one stream with an empty, unlabelled slot at each gap."""
    truth, energy, mask, origins, n = [], [], [], [], 0
    for stretches in recordings:
        for s in stretches:
            first = s.truth.copy()
            first[0] = -1                  # not predictable across a gap
            truth += [first, [-1]]
            energy += [s.energy_db, np.zeros((1, M))]
            mask += [s.detections(), NO_DETECTION[None]]
            origins += list(range(n + HISTORY, n + len(s) - HORIZON + 1))
            n += len(s) + 1
    return SimpleNamespace(truth=np.concatenate(truth).astype(int),
                           energy_db=np.concatenate(energy),
                           mask=np.concatenate(mask).astype(np.float32),
                           origins=np.array(origins))


def _train_set(recs, distance):
    return join([r for n, r in recs.items() if distance not in n or n == SETUP])


# ------------------------------------------------------------------------- jobs
def _job(job):
    recs = load_stretches()
    kind, name, *rest = job
    if kind == "online":
        st = recs[name]
        carry = rest[1]
        probs, multi = run(MODELS[rest[0]](), st, carry=carry,
                           ahead=rest[0] in ("ots", "same step", "ppm"))
        iou = [[window_iou(s, t, c) for t, c in calls.items()] for s, calls in zip(st, multi)]
        return job, (hits(st, probs), iou)
    train = _train_set(recs, name)
    tests = {n: r for n, r in recs.items() if name in n and n != SETUP}
    if kind == "tcn":
        net = train_tcn(train.mask, train.truth, rest[0], M=M, shift=False)
        out = {}
        for n, st in tests.items():
            j = join([st])
            p, a, probs = tcn_probs(net, j.mask), 0, []
            for s in st:
                probs.append(p[a:a + len(s)])
                a += len(s) + 1
            out[n] = hits(st, probs)
        return job, out
    net = train_cnn(train, rest[1], attention=rest[0], origins=train.origins,
                    HISTORY=HISTORY, HORIZON=HORIZON, shift=False)
    out = {}
    for n, st in tests.items():
        out[n] = []
        for s in st:
            o = np.arange(HISTORY, len(s) - HORIZON + 1)
            out[n].append([window_iou(s, t, c)
                           for t, c in zip(o, cnn_calls(net, s, o, HISTORY))] if len(o) else [])
    return job, out


# --------------------------------------------------------------------- analysis
def _ratio_ci(per_stretch: list[np.ndarray], seed=0) -> tuple[float, list[float], np.ndarray]:
    """Pooled mean over slots; 95% CI and per-stretch terms from resampling stretches."""
    num = np.array([np.nansum(h) for h in per_stretch])
    den = np.array([np.isfinite(h).sum() for h in per_stretch], float)
    idx = np.random.default_rng(seed).integers(0, len(num), (4000, len(num)))
    boot = num[idx].sum(1) / den[idx].sum(1)
    return (float(num.sum() / den.sum()), [float(v) for v in np.quantile(boot, [0.025, 0.975])],
            num / den.mean())


def compute(*, workers: int = 4, **_) -> dict:
    recs = load_stretches()
    names = [n for n in recs if n != SETUP]
    jobs = [("online", n, m, c) for n in names for m in MODELS for c in (False, True)]
    if torch_available():
        jobs = ([("cnn", d, a, k) for d in DISTANCES for a in (False, True)
                 for k in range(NET_SEEDS)]
                + [("tcn", d, k) for d in DISTANCES for k in range(NET_SEEDS)] + jobs)
    with ProcessPoolExecutor(workers) as pool:
        res = dict(pool.map(_job, jobs))

    per: dict[str, dict[str, list]] = {}
    for m in MODELS:
        for c, lab in ((False, "cold"), (True, "carry")):
            per[f"{m} | {lab}"] = {n: res["online", n, m, c][0] for n in names}
    if torch_available():
        per["tcn | carry"] = {
            n: [np.mean(x, 0) for x in zip(*(res["tcn", n.split("_")[1], k][n]
                                             for k in range(NET_SEEDS)))] for n in names}
    next_hop, terms = {}, {}
    for k, d in per.items():
        flat = [h for n in names for h in d[n]]
        top1, ci, terms[k] = _ratio_ci(flat)
        by_dist = {}
        for dist in DISTANCES:
            v, c, _t = _ratio_ci([h for n in names if dist in n for h in d[n]])
            by_dist[dist] = {"top1": v, "ci": c}
        seen = [float(np.nanmean([h[t] for h in flat if len(h) > t])) for t in range(1, 14)]
        next_hop[k] = {"top1": top1, "ci": ci, "by_distance": by_dist, "by_hops_seen": seen}
    tests = {}
    for lab in ("cold", "carry"):
        for m in MODELS:
            if m != "ots":
                tests[f"ots vs {m} | {lab}"] = paired_test(terms[f"ots | {lab}"],
                                                           terms[f"{m} | {lab}"])
    if torch_available():
        tests["ots vs tcn | carry"] = paired_test(terms["ots | carry"], terms["tcn | carry"])
    for t, p in zip(tests.values(), holm([t["p_bootstrap"] for t in tests.values()])):
        t["p_holm"] = p

    ahead = {}
    arms = {f"{m} | {lab}": {n: res["online", n, m, c][1] for n in names}
            for m in ("ots", "same step", "ppm") for c, lab in ((False, "cold"), (True, "carry"))}
    if torch_available():
        for a, lab in ((False, "cnn"), (True, "cnn+attention")):
            runs = [{n: res["cnn", n.split("_")[1], a, k][n] for n in names}
                    for k in range(NET_SEEDS)]
            arms[lab] = {n: [np.mean(x, 0) if len(x[0]) else [] for x in zip(*(r[n] for r in runs))]
                         for n in names}
    for k, d in arms.items():
        v, ci, _t = _ratio_ci([np.asarray(w, float) for n in names for w in d[n]])
        ahead[k] = {"iou": v, "ci": ci}

    steps = np.concatenate([np.diff(s.truth)[(s.truth[1:] >= 0) & (s.truth[:-1] >= 0)] % M
                            for n in names for s in recs[n]])
    u, c = np.unique(steps, return_counts=True)
    return {"meta": {"M": M, "sensor": SENSOR, "chance": 1 / 36, "recordings": names,
                     "stretches": int(sum(len(recs[n]) for n in names)),
                     "slots": int(sum(len(s) for n in names for s in recs[n])),
                     "hops": int(sum((s.truth >= 0).sum() for n in names for s in recs[n])),
                     "labelled": {d: float(np.mean(np.concatenate(
                         [s.truth >= 0 for n in names if d in n for s in recs[n]])))
                         for d in DISTANCES},
                     "steps": {int(a): int(b) for a, b in
                               sorted(zip(u, c), key=lambda x: -x[1])[:6]},
                     "n_steps": int(len(steps))},
            "next_hop": next_hop, "tests": tests, "ahead": ahead}


# ------------------------------------------------------------------------- plot
LABELS = {"ots": "OTS (default, 37 channels)", "ots M=36": "OTS told 36 channels",
          "ots M=40": "OTS told 40 channels", "ppm": "PPM-C", "markov1": "Markov-1",
          "modal": "most common channel", "same step": "same step again (mod 37)",
          "tcn": "TCN (trained on this link)", "cnn": "CNN on 50 ms (trained on this link)",
          "cnn+attention": "CNN + attention + hop prior (trained on this link)"}


def _color(m: str) -> str:
    return (style.PALETTE["blue"] if m == "ots" else style.PALETTE["sky"] if m.startswith("ots")
            else style.PALETTE["orange"] if m.startswith(("tcn", "cnn"))
            else style.PALETTE["grey"])


def plot(r: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9))
    A = r["next_hop"]
    models = sorted({k.split(" | ")[0] for k in A},
                    key=lambda m: A.get(f"{m} | carry", {}).get("top1", 0))
    y = np.arange(len(models))
    for off, lab, alpha in ((0.2, "carry", 1.0), (-0.2, "cold", 0.55)):
        for i, m in enumerate(models):
            d = A.get(f"{m} | {lab}")
            if d is None:
                continue
            ax[0, 0].barh(i + off, d["top1"], 0.38, color=_color(m), alpha=alpha,
                          xerr=[[max(d["top1"] - d["ci"][0], 0)], [max(d["ci"][1] - d["top1"], 0)]],
                          error_kw={"lw": 0.8})
            ax[0, 0].text(min(d["ci"][1], 1.0) + 0.01, i + off, f"{d['top1']:.2f} {lab}",
                          va="center", fontsize=7.5)
    ax[0, 0].axvline(r["meta"]["chance"], color="#555", ls=":", lw=1)
    ax[0, 0].set_yticks(y, [LABELS[m] for m in models], fontsize=8.5)
    ax[0, 0].set_xlim(0, 1.15)
    ax[0, 0].set_xlabel("next-hop top-1 accuracy")
    ax[0, 0].set_title("A  Next hop (cold = restart every 0.1 s)")

    B = r["ahead"]
    names = sorted(B, key=lambda m: B[m]["iou"])
    for i, m in enumerate(names):
        d = B[m]
        ax[0, 1].barh(i, d["iou"], color=_color(m.split(" | ")[0]),
                      alpha=0.55 if m.endswith("cold") else 1.0,
                      xerr=[[max(d["iou"] - d["ci"][0], 0)], [max(d["ci"][1] - d["iou"], 0)]],
                      error_kw={"lw": 0.8})
        ax[0, 1].text(min(d["ci"][1], 1.0) + 0.01, i, f"{d['iou']:.2f}", va="center", fontsize=8)
    ax[0, 1].set_yticks(range(len(names)),
                        [LABELS[m.split(" | ")[0]] + (", " + m.split(" | ")[1] if " | " in m else "")
                         for m in names], fontsize=8)
    ax[0, 1].set_xlim(0, 1.1)
    ax[0, 1].set_xlabel("overlap (IoU) of the hops in the next 25 ms")
    ax[0, 1].set_title("B  Next 25 ms from at least 50 ms")

    looks = {"ots | cold": (style.PALETTE["blue"], "o"), "ots M=36 | cold": (style.PALETTE["sky"], "o"),
             "same step | cold": (style.PALETTE["black"], "D"),
             "ppm | cold": (style.PALETTE["grey"], "s")}
    for k, (c, mk) in looks.items():
        ax[1, 0].plot(range(1, 14), A[k]["by_hops_seen"], color=c, marker=mk, ms=5,
                      label=LABELS[k.split(" | ")[0]])
    ax[1, 0].set_ylim(0, 1.02)
    ax[1, 0].set_xlabel("hops seen since a cold start (7 ms each)")
    ax[1, 0].set_ylabel("next-hop top-1")
    ax[1, 0].set_title("C  How many hops it takes")
    ax[1, 0].legend(fontsize=8)

    looks = {"ots | carry": (style.PALETTE["blue"], "o"),
             "same step | carry": (style.PALETTE["black"], "D"),
             "ppm | carry": (style.PALETTE["grey"], "s"),
             "tcn | carry": (style.PALETTE["orange"], "^")}
    for k, (c, mk) in looks.items():
        if k in A:
            d = [A[k]["by_distance"][x] for x in DISTANCES]
            v = np.array([x["top1"] for x in d])
            e = np.array([[a - x["ci"][0], x["ci"][1] - a] for a, x in zip(v, d)]).T
            ax[1, 1].errorbar(range(3), v, yerr=np.maximum(e, 0), color=c, marker=mk, ms=5,
                              capsize=2, label=LABELS[k.split(" | ")[0]])
    ax[1, 1].set_xticks(range(3), [f"{v}\n({r['meta']['labelled'][k]:.0%} of hops seen)"
                                   for k, v in DISTANCES.items()])
    ax[1, 1].set_ylim(0, 1.02)
    ax[1, 1].set_ylabel("next-hop top-1")
    ax[1, 1].set_title("D  Distance (state carried across gaps)")
    ax[1, 1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        r = load_json(jpath)
    else:
        r = compute(workers=args.workers)
        save_json(r, jpath)
    fig = plot(r, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    m = r["meta"]
    print(f"  {len(m['recordings'])} recordings, {m['stretches']} stretches, {m['slots']} slots, "
          f"{m['hops']} hops; labelled {m['labelled']}")
    print(f"  steps mod {M}: {m['steps']} of {m['n_steps']}")
    print("  A next hop                 top1  [95% CI]        by distance")
    for k, d in sorted(r["next_hop"].items(), key=lambda kv: -kv[1]["top1"]):
        print(f"    {k:22s} {d['top1']:.3f}  [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]  "
              + " ".join(f"{x['top1']:.3f}" for x in d["by_distance"].values()))
    for k, t in r["tests"].items():
        print(f"    {k:28s} {t['diff']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] "
              f"p_holm={t['p_holm']:.4f}")
    print("  B next 25 ms, IoU")
    for k, d in sorted(r["ahead"].items(), key=lambda kv: -kv[1]["iou"]):
        print(f"    {k:22s} {d['iou']:.3f}  [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]")
    print("  C cold, by hops seen 1..13")
    for k in ("ots | cold", "ots M=36 | cold", "ots M=40 | cold", "same step | cold", "ppm | cold"):
        print(f"    {k:22s} " + " ".join(f"{x:.2f}" for x in r["next_hop"][k]["by_hops_seen"]))


if __name__ == "__main__":
    main()

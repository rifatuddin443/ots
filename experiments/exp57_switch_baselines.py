"""Experiment 57: is the switch tracker worth its cost? Baselines at matched ARL.

exp18 reports how :class:`fhew.tracker.SwitchTracker` behaves, with nothing to compare
it with and no false-alarm budget. This experiment adds both.

Panel A (operating characteristic). Every detector is scored on the same episodes at the
same average run length (ARL): the mean number of hops to the first false alarm on a
hopper that never switches. In-control runs are one algorithm for ``NULL_T`` hops; switch
runs change algorithm at hop ``SWITCH_AT``. The threshold of each detector is swept
offline over its recorded statistic, so the delay is read at the same ARL for all.

    * ``cusum``, ``bocpd``, ``conformal_e``: the loss detectors of :mod:`fhew.regime`;
    * ``e_sr``: the anytime-valid Shiryaev-Roberts e-detector, forecast vs uniform;
    * ``tracker``: the run-length posterior rule of the tracker (exp18);
    * ``tracker_e_sr``: the anytime-valid rule on the tracker's own segments.

The two ``e_sr`` rules state their ARL in advance. Panel A also checks that number
against the measured one, per algorithm.

Panel B (closed loop). exp18's random switch plans. Each detector runs at the threshold
panel A gives it for ``TARGET_ARL``; detect-then-restart arms use
:class:`fhew.regime.RestartingPredictor` with the tracker's own experts, so only the
switch handling differs. ``fixed_share`` never restarts; ``oracle`` is told every switch.
Plans and seeds are disjoint from panel A.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from experiments.exp18_switch_tracking import ACC_BINS, ALGORITHMS, switch_plan
from fhew.channels import ChannelSet
from fhew.experts import HypothesisSpec
from fhew.generators import make_generator
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.regime import RestartingPredictor, make_detector
from fhew.sensor import SensorModel
from fhew.tracker import ExpertLibrary, SwitchTracker, tracker_bank_specs, universal_specs

NAME = "exp57_switch_baselines"
SENSORS = {"strong": (0.95, 0.01), "typical": (0.8, 0.02)}
NULL_T, SWITCH_AT, POST = 400, 100, 60
PLAN_T = 400
TARGET_ARL = 500
#: share floor of a restarted predictor: a larger one adapts to the new source and hides
#: the switch from its own detector (the same reason the tracker's segments use it)
RESTART_SHARE = 1e-4
BASELINES = ("cusum", "bocpd", "conformal_e", "e_sr")
DETECTORS = BASELINES + ("tracker", "tracker_e_sr")
#: swept settings, as make_detector keywords. BOCPD's hazard alone does not order its
#: false-alarm rate, so it also sweeps how long a run must grow before it may collapse.
GRIDS = {
    "cusum": [{"h": float(h), "warmup": 18, "ewma": 0.03} for h in np.geomspace(2, 400, 28)],
    "bocpd": [{"hazard": float(h), "min_grow": g} for g in (8, 20, 40)
              for h in np.geomspace(3, 1e12, 14)],
    "conformal_e": [{"alpha": float(a)} for a in np.geomspace(0.5, 1e-7, 24)],
    "e_sr": [{"arl": float(a)} for a in np.geomspace(5, 1e6, 32)],
    "tracker": [{"switch_level": float(o / (1 + o))} for o in np.geomspace(0.05, 1e8, 40)],
    "tracker_e_sr": [{"arl": float(a)} for a in np.geomspace(5, 1e9, 40)],
}


@lru_cache(maxsize=1)
def _library() -> ExpertLibrary:
    return ExpertLibrary.build(ChannelSet.of_size(C.DEFAULT_M), max(NULL_T, PLAN_T) + 2)


@lru_cache(maxsize=None)
def _predictor(sensor_name: str, alpha: float) -> ChannelPredictor:
    M = C.DEFAULT_M
    specs = tracker_bank_specs(M) + universal_specs() + [HypothesisSpec("barrage", "none", "barrage")]
    return ChannelPredictor(ChannelSet.of_size(M), SensorModel(*SENSORS[sensor_name]),
                            specs=specs, horizon=max(NULL_T, PLAN_T) + 2, alpha=alpha)


def _stream(plan, T: int, sensor: SensorModel, rng):
    """True channels and observations of a ``[(start, algorithm), ..]`` plan."""
    ch = ChannelSet.of_size(C.DEFAULT_M)
    starts, seq, gen = dict(plan), [], None
    for t in range(T):
        if t in starts:
            gen = make_generator(starts[t], ch.size, rng=rng, **C.draw_episode_params(starts[t], rng))
        seq.append(gen.next_channel())
    seq = np.asarray(seq, dtype=np.int64)
    return seq, sensor.observe(seq, ch, rng)


# ------------------------------------------------------------------- panel A
def _trace(job):
    """Detector statistics of one episode, with no detector allowed to act."""
    sensor_name, plan, T, seed = job
    sensor = SensorModel(*SENSORS[sensor_name])
    _, obs = _stream(plan, T, sensor, np.random.default_rng(seed))
    pred = RestartingPredictor(_predictor(sensor_name, RESTART_SHARE))
    loss = np.full(T, np.nan)
    for t, o in enumerate(obs):
        if len(o.detections) == 1:
            loss[t] = -np.log(max(pred.predict_next()[o.detections[0].channel], 1e-12))
        pred.observe(o)
    lib = _library()
    tr = SwitchTracker(lib.channels, sensor, library=lib, switch_level=2.0)
    p_sw, log_sr = np.empty(T), np.empty(T)
    for t, o in enumerate(obs):
        p_sw[t] = tr.observe(o).p_switch
        log_sr[t] = tr.log_sr
    return {"plan": plan, "loss": loss, "log_e": np.array(pred._log_e), "p_switch": p_sw,
            "log_sr": log_sr}


def first_alarm(trace: dict, detector: str, kw: dict, start: int = 0) -> int | None:
    """First slot ``>= start`` at which the detector alarms (``None``: never).

    A pre-``start`` alarm of a recursive detector resets it, as it would in use.
    """
    if detector == "tracker":
        hit = np.flatnonzero(trace["p_switch"][start:] >= kw["switch_level"])
        return start + int(hit[0]) if hit.size else None
    if detector == "tracker_e_sr":
        hit = np.flatnonzero(trace["log_sr"][start:] >= np.log(kw["arl"]))
        return start + int(hit[0]) if hit.size else None
    det = make_detector(detector, **kw)
    xs = trace["log_e"] if detector == "e_sr" else trace["loss"]
    for t, x in enumerate(xs):
        if np.isfinite(x) and det.update(float(x)) and t >= start:
            return t
    return None


def _arl(taus: list, T: int) -> float:
    """Exposure / alarms: the ARL estimate with runs censored at ``T`` hops."""
    n = sum(t is not None for t in taus)
    hops = sum(T if t is None else t + 1 for t in taus)
    return hops / n if n else float("inf")


def _sweep(args):
    det, nulls, switches = args
    rows = []
    for kw in GRIDS[det]:
        taus = [first_alarm(tr, det, kw) for tr in nulls]
        delays = []
        for tr in switches:
            if first_alarm({k: (v if k == "plan" else v[:SWITCH_AT]) for k, v in tr.items()},
                           det, kw) is not None:
                continue                      # already alarmed before the switch
            a = first_alarm(tr, det, kw, SWITCH_AT)
            delays.append(None if a is None else a - SWITCH_AT)
        by_algo = {}
        for tr, tau in zip(nulls, taus):
            by_algo.setdefault(tr["plan"][0][1], []).append(tau)
        # a missed switch costs the whole observed tail: this keeps the mean comparable
        capped = [POST if d is None else d for d in delays]
        rows.append({
            "threshold": kw, "arl": _arl(taus, NULL_T), "n_alarms": sum(t is not None for t in taus),
            "arl_by_algo": {a: _arl(v, NULL_T) for a, v in by_algo.items()},
            "detect_rate": float(np.mean([d is not None for d in delays])) if delays else None,
            "mean_delay_capped": float(np.mean(capped)) if delays else None,
            "median_delay": float(np.median(capped)) if delays else None, "n_switch": len(delays),
        })
    return det, rows


def at_arl(rows: list[dict], target: float) -> dict:
    """The fastest swept setting whose measured ARL reaches ``target``."""
    ok = [r for r in rows if r["arl"] >= target and r["mean_delay_capped"] is not None]
    if not ok:
        raise ValueError(f"no swept setting reaches ARL {target}")
    return min(ok, key=lambda r: r["mean_delay_capped"])


# ------------------------------------------------------------------- panel B
def _closed_loop(job):
    sensor_name, seed, thresholds = job
    sensor = SensorModel(*SENSORS[sensor_name])
    rng = np.random.default_rng(seed)
    plan = switch_plan(rng, PLAN_T)
    seq, obs = _stream(plan, PLAN_T, sensor, rng)
    lib, out = _library(), {}

    def score(system, oracle=False):
        starts, hits, t0 = {s for s, _ in plan[1:]}, [], time.time()
        for t, o in enumerate(obs):
            if oracle and t in starts:
                system.restart(t)
            hits.append(bool(system.predict_top1() == seq[t]))
            system.observe(o)
        ms = 1000 * (time.time() - t0) / PLAN_T
        regs = []
        for i, (s, _) in enumerate(plan):
            e = plan[i + 1][0] if i + 1 < len(plan) else PLAN_T
            dets = [d for d in system.switches if s <= d[0] < e]
            regs.append({"n": len(dets), "delay": dets[0][0] - s if i and dets else None,
                         "date_err": dets[0][1] - s if i and dets else None})
        first = plan[1][0]
        bins = {f"{lo}-{hi}": [hits[s + k - 1] for s, _ in plan[1:] for k in range(lo, hi + 1)
                               if s + k - 1 < PLAN_T] for lo, hi in ACC_BINS}
        return {"top1": float(np.mean(hits[first:])), "bins": bins, "regimes": regs, "ms": ms}

    out["fixed_share"] = score(RestartingPredictor(_predictor(sensor_name, 0.02)))
    base = _predictor(sensor_name, RESTART_SHARE)
    for d in BASELINES:
        out[d] = score(RestartingPredictor(base, make_detector(d, **thresholds[d])))
    out["tracker"] = score(SwitchTracker(lib.channels, sensor, library=lib, **thresholds["tracker"]))
    out["tracker_e_sr"] = score(SwitchTracker(lib.channels, sensor, library=lib, detector="e_sr",
                                              **thresholds["tracker_e_sr"]))
    out["oracle"] = score(RestartingPredictor(base), oracle=True)
    return sensor_name, out


def _paired_ci(d: np.ndarray, n_boot: int = 4000) -> list[float]:
    rng = np.random.default_rng(0)
    m = rng.choice(d, size=(n_boot, d.size)).mean(axis=1)
    return [float(d.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def _summarise(runs: list[dict]) -> dict:
    out = {}
    for s in runs[0]:
        regs = [r for run in runs for r in run[s]["regimes"]]
        sw = [r for run in runs for r in run[s]["regimes"][1:]]
        det = [r for r in sw if r["delay"] is not None]
        fa = sum(r["n"] for r in regs) - len(det)
        top = np.array([run[s]["top1"] for run in runs])
        ref = np.array([run["tracker"]["top1"] for run in runs])
        out[s] = {
            "top1": float(top.mean()), "top1_minus_tracker": _paired_ci(top - ref),
            "top1_since_switch": {b: float(np.mean([x for run in runs for x in run[s]["bins"][b]]))
                                  for b in runs[0][s]["bins"]},
            "n_switches": len(sw), "detect_rate": len(det) / len(sw),
            "delay_median": float(np.median([r["delay"] for r in det])) if det else None,
            "delay_p90": float(np.percentile([r["delay"] for r in det], 90)) if det else None,
            "dated_within_1": float(np.mean([abs(r["date_err"]) <= 1 for r in det])) if det else None,
            "false_alarms_per_100_hops": 100 * fa / (PLAN_T * len(runs)),
            "ms_per_hop": float(np.mean([run[s]["ms"] for run in runs])),
        }
    return out


def compute(*, n_seeds=4, n_plans=16, workers: int | None = None, quick=False, **_) -> dict:
    n_seeds = max(1, min(int(n_seeds), 4))             # tens of seconds per tracked episode
    if quick:
        n_seeds, n_plans = 1, 4
    jobs, rng = [], np.random.default_rng(44)
    for name in SENSORS:
        for i, a in enumerate(ALGORITHMS):
            for k in range(n_seeds):
                jobs.append((name, [(0, a)], NULL_T, 44_000 + 101 * i + k))
                b = str(rng.choice([x for x in ALGORITHMS if x != a]))
                jobs.append((name, [(0, a), (SWITCH_AT, b)], SWITCH_AT + POST, 45_000 + 101 * i + k))
    sensors = {}
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        traces = list(pool.map(_trace, jobs))
        for name in SENSORS:
            mine = [t for j, t in zip(jobs, traces) if j[0] == name]
            nulls = [t for t in mine if len(t["plan"]) == 1]
            switches = [t for t in mine if len(t["plan"]) == 2]
            sensors[name] = {"A": dict(pool.map(_sweep, [(d, nulls, switches) for d in DETECTORS]))}
        plans = [(name, s, {d: at_arl(sensors[name]["A"][d], TARGET_ARL)["threshold"]
                            for d in DETECTORS})
                 for name in SENSORS for s in C.seeds(n_plans, base=1800)]
        loops = list(pool.map(_closed_loop, plans))
    for name in SENSORS:
        sensors[name]["B"] = _summarise([o for n, o in loops if n == name])
    return {"meta": {"M": C.DEFAULT_M, "null_hops": NULL_T, "n_null": n_seeds * len(ALGORITHMS),
                     "switch_at": SWITCH_AT, "post": POST, "n_plans": n_plans, "plan_hops": PLAN_T,
                     "target_arl": TARGET_ARL, "sensors": SENSORS}, "sensors": sensors}


LABELS = {"fixed_share": "Fixed-Share, no restart", "cusum": "CUSUM + restart",
          "bocpd": "BOCPD on loss + restart", "conformal_e": "conformal e + restart",
          "e_sr": "e-SR + restart", "tracker": "SwitchTracker (posterior)",
          "tracker_e_sr": "SwitchTracker (e-SR)", "oracle": "oracle restart"}
COLORS = {"fixed_share": "grey", "cusum": "orange", "bocpd": "yellow", "conformal_e": "purple",
          "e_sr": "sky", "tracker": "blue", "tracker_e_sr": "green", "oracle": "black"}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    S = results["sensors"]
    fig, axes = plt.subplots(len(S), 3, figsize=(19, 4.6 * len(S)), squeeze=False,
                             gridspec_kw={"wspace": 0.62, "hspace": 0.38})

    def color(k):
        return style.PALETTE.get(COLORS[k], "#222222")

    for (name, s), (a, b, c) in zip(S.items(), axes):
        for d in DETECTORS:
            top = max(r["arl"] for r in s["A"][d] if np.isfinite(r["arl"]))
            grid = np.geomspace(50, min(top, 5000), 60)      # fewer than ~4 alarms beyond
            a.plot(grid, [at_arl(s["A"][d], g)["mean_delay_capped"] for g in grid], 
                   ls="--" if d == "tracker_e_sr" else "-", color=color(d), label=LABELS[d])
        a.set_xscale("log")
        a.set_xlabel("measured ARL at least (hops to a false alarm)")
        a.set_ylabel(f"mean delay (missed = {results['meta']['post']})")
        a.set_title(f"{name}: delay at matched false-alarm rate", loc="left", fontsize=10)
        lim = (5, 2e4)
        b.plot(lim, lim, "--", color=style.PALETTE["grey"], lw=1, label="measured = stated")
        for d in ("e_sr", "tracker_e_sr"):
            rows = [r for r in s["A"][d] if np.isfinite(r["arl"])]
            b.plot([r["threshold"]["arl"] for r in rows], [r["arl"] for r in rows], "o-", ms=3,
                   color=color(d), label=LABELS[d])
        b.set_xscale("log"); b.set_yscale("log")
        b.set_xlabel("stated ARL"); b.set_ylabel("measured ARL")
        b.set_title("Does the stated ARL hold?", loc="left", fontsize=10)
        names = list(s["B"])
        y = np.arange(len(names))[::-1]
        c.barh(y, [s["B"][k]["top1"] for k in names], color=[color(k) for k in names], height=0.6)
        for yi, k in zip(y, names):
            c.text(s["B"][k]["top1"] + 0.01, yi, f"{s['B'][k]['top1']:.2f}  ({s['B'][k]['ms_per_hop']:.0f} ms/hop)",
                   va="center", fontsize=8)
        c.set_yticks(y, [LABELS[k] for k in names], fontsize=8)
        c.set_xlim(0, 1)
        c.set_xlabel("next-hop top-1 after the first switch")
        c.set_title(f"Closed loop at ARL {results['meta']['target_arl']}", loc="left", fontsize=10)
        a.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0)); b.legend(fontsize=7.5)
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--n-seeds", type=int, default=4)
    p.add_argument("--n-plans", type=int, default=16)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        results = compute(n_seeds=args.n_seeds, n_plans=args.n_plans, quick=args.quick)
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for name, s in results["sensors"].items():
        print(name)
        for d in DETECTORS:
            for target in (200, 500, 1000):
                r = at_arl(s["A"][d], target)
                print(f"  A {d:13s} ARL>={target}: got {r['arl']:.0f} detect {r['detect_rate']} "
                      f"mean delay {r['mean_delay_capped']} median {r['median_delay']} (n={r['n_switch']}) {r['threshold']}")
        for d in ("e_sr", "tracker_e_sr"):
            print(f"  stated->measured {d}: " + ", ".join(
                f"{r['threshold']['arl']:.0f}->{r['arl']:.0f}" for r in s["A"][d][::3]))
        for k, v in s["B"].items():
            print(f"  B {k:13s} top1 {v['top1']:.3f} vs tracker {np.round(v['top1_minus_tracker'], 3)} "
                  f"bins {np.round(list(v['top1_since_switch'].values()), 2)} detect {v['detect_rate']:.2f} "
                  f"delay {v['delay_median']}/{v['delay_p90']} dated {v['dated_within_1']} "
                  f"FA/100 {v['false_alarms_per_100_hops']:.2f} {v['ms_per_hop']:.1f} ms")


if __name__ == "__main__":
    main()

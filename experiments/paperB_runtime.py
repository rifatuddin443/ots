"""Paper B, task B6: per-slot compute time of the predictor on the real links.

exp25 times the predictor on simulated streams. Here the default
:class:`~fhew.predict.ChannelPredictor` (``observe`` + ``predict_next``, one slot) is timed
on the recorded streams that Paper B reports, single-threaded (OMP/MKL/OpenBLAS threads
set to 1 before NumPy loads):

* **RFUAV** (exp44 protocol): the captured stream of one radio per channel count
  M = 16, 23, 31, 32, 47, in exp44's cold-start 120-slot engagements;
* **Tampere** (exp47): the twelve measured streams, one pass each;
* **Mavic 3 Pro** (exp45): the first capture, one online pass from a cold start
  (757 slots, M = 32) -- the longest stream, so the growth of the per-slot cost with
  history shows here;
* **Phantom 3** (exp46): two test recordings, state carried across stretches, M = 37.

For each link the per-slot wall times give the median and 95th percentile, set against
the link's slot period (``t_slot`` of the RFUAV records, the fitted hop period of a
Tampere recording, 5 ms for the Mavic 3 Pro, 7 ms for the Phantom 3). Real time means
the 95th percentile is below the slot period. Per-group cost: the same streams run with
one expert group only (plus the uniform floor); the mixture overhead is the floor-only
arm. Group costs do not add up exactly to the full bank (shared mixture work, caches).

The machine is shared: other jobs may load it while this runs. ``--subset`` re-times a
small subset; run it once with nothing else of ours running and compare.
"""

from __future__ import annotations

import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import platform  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from experiments import common as C  # noqa: E402
from experiments.paperB_real_ablation import GROUPS, base_specs, group_of  # noqa: E402
from fhew.channels import ChannelSet  # noqa: E402
from fhew.logging_utils import load_json, save_json  # noqa: E402
from fhew.predict import ChannelPredictor  # noqa: E402
from fhew.sensor import SensorModel  # noqa: E402

NAME = "paperB_runtime"
RFUAV_PICK = {16: "FLYSKY FS I6X", 23: "FUTABA T14SG", 31: "FUTABA T10J",
              32: "FLYSKY EL 18", 47: "FRSKY X14"}
SUBSET = ("rfuav/FRSKY X14", "rfuav/FLYSKY EL 18", "tampere/DJI_mavic_pro_2G",
          "mavic3pro/pack1")


def cpu_info() -> dict:
    model, cores = None, 0
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = model or line.split(":", 1)[1].strip()
                cores += 1
    except OSError:
        pass
    try:
        load = os.getloadavg()
    except OSError:
        load = None
    return {"cpu": model or platform.processor() or platform.machine(),
            "logical_cpus": cores or os.cpu_count(), "python": platform.python_version(),
            "numpy": np.__version__, "threads": 1, "loadavg_at_start": load,
            "platform": platform.platform()}


def only_group_specs(M: int, group: str | None) -> list:
    """Experts of one group plus the floor (``group=None``: the floor alone)."""
    return [s for s in base_specs(M) if group_of(s.label) in ("floor", group)]


# ------------------------------------------------------------------------ streams
def streams(which: set | None = None):
    """(key, M, slot_s, list of episodes, carry) for every timed link."""
    out = []
    from experiments import exp44_rfuav as E
    from fhew import iq as Q
    recs = {r["model"]: r for r in E.load_records() if "excluded" not in r}
    for M, model in RFUAV_PICK.items():
        key = f"rfuav/{model}"
        if which and key not in which:
            continue
        rec = recs[model]
        _true, obs = E.stream(rec, "captured")
        p_d, p_fa = Q.calibrate_sensor(np.stack([o.detection_mask() for o in obs]))
        w = min(E.WINDOW, len(obs))
        starts = list(range(0, len(obs) - w + 1, w))
        if len(starts) > 6:
            starts = [starts[i] for i in np.linspace(0, len(starts) - 1, 6).astype(int)]
        eps = [[type(o)(slot=i, detections=o.detections, n_channels=M)
                for i, o in enumerate(obs[a:a + w])] for a in starts]
        out.append((key, M, float(rec["t_slot"]), SensorModel(p_d=p_d, p_fa=p_fa), eps, w + 8))
    from experiments import exp47_tampere_recordings as T
    from fhew.recordings import fit_sensor
    for rec in T.load_hops():
        key = f"tampere/{rec.name}"
        if rec.problems() or (which and key not in which):
            continue
        obs = rec.observations()
        out.append((key, rec.M, float(rec.timing.period_s), fit_sensor(obs), [obs],
                    len(obs) + 8))
    from experiments import exp45_real_mavic3pro as E45
    from fhew.realdata import load_captures, native_detections, to_observations
    if not which or "mavic3pro/pack1" in which:
        obs = to_observations(native_detections(load_captures()["pack1"]))
        out.append(("mavic3pro/pack1", E45.M, 5e-3, SensorModel(*E45.SENSOR), [obs],
                    len(obs) + 8))
    from experiments import exp46_real_phantom3 as E46
    from fhew.realdata import load_stretches
    st = load_stretches()
    for name in ("T0001_D00_S0001", "T0001_D10_S1101"):
        key = f"phantom3/{name}"
        if which and key not in which:
            continue
        eps = []
        for s in st[name]:                 # carried state: one episode, a gap between stretches
            eps += list(to_observations(s.detections())) + list(
                to_observations(np.zeros((1, E46.M), bool)))
        out.append((key, E46.M, 7e-3, SensorModel(*E45.SENSOR), [eps], 700))
    return out


def time_stream(M, sensor, episodes, horizon, specs) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    pred = ChannelPredictor(ChannelSet.of_size(M), sensor, specs=specs, horizon=horizon)
    build = time.perf_counter() - t0
    ms = []
    for ep in episodes:
        pred.reset()
        for o in ep:
            t = time.perf_counter()
            pred.observe(o)
            pred.predict_next()
            ms.append(1e3 * (time.perf_counter() - t))
    return np.asarray(ms), build


def _stats(ms: np.ndarray) -> dict:
    return {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "p99_ms": float(np.percentile(ms, 99)), "max_ms": float(ms.max()),
            "mean_ms": float(ms.mean()), "n_slots": int(ms.size)}


def compute(*, subset: bool = False, groups: bool = True) -> dict:
    t_start = time.time()
    meta = cpu_info()
    links = {}
    for key, M, slot_s, sensor, eps, horizon in streams(set(SUBSET) if subset else None):
        ms, build = time_stream(M, sensor, eps, horizon, base_specs(M))
        st = _stats(ms)
        row = {"M": M, "slot_ms": 1e3 * slot_s, "build_s": build, "full": st,
               "p95_over_slot": st["p95_ms"] / (1e3 * slot_s),
               "real_time_p95": bool(st["p95_ms"] < 1e3 * slot_s),
               "n_experts": len(base_specs(M))}
        # cost against position in the stream (history growth)
        q = np.array_split(ms, 4)
        row["median_by_quarter_ms"] = [float(np.median(x)) for x in q]
        if groups and not subset:
            row["groups"] = {}
            for g in (None, *GROUPS):
                sp = only_group_specs(M, g)
                if g is not None and len(sp) == len(only_group_specs(M, None)):
                    continue                                     # group absent at this M
                gm, _ = time_stream(M, sensor, eps, horizon, sp)
                row["groups"][g or "floor_only"] = _stats(gm)
        links[key] = row
        print(f"  {key:38s} M={M:2d} slot={1e3 * slot_s:6.2f} ms  median "
              f"{st['median_ms']:6.2f} ms  p95 {st['p95_ms']:6.2f} ms", flush=True)
    meta["loadavg_at_end"] = os.getloadavg()
    meta["wall_s"] = time.time() - t_start
    return {"meta": meta, "links": links}


def report(res: dict, title: str = "") -> str:
    m = res["meta"]
    lines = [f"{title} {m['cpu']} ({m['logical_cpus']} logical CPUs), 1 thread, "
             f"load {m['loadavg_at_start']}"]
    lines.append(f"  {'link':38s} {'M':>3s} {'slot ms':>8s} {'med ms':>7s} {'p95 ms':>7s} "
                 f"{'p95/slot':>8s} RT")
    for k, r in res["links"].items():
        lines.append(f"  {k:38s} {r['M']:3d} {r['slot_ms']:8.2f} {r['full']['median_ms']:7.2f} "
                     f"{r['full']['p95_ms']:7.2f} {r['p95_over_slot']:8.2f} "
                     f"{'yes' if r['real_time_p95'] else 'NO'}")
        if "groups" in r:
            lines.append("      only-group medians (ms): " + ", ".join(
                f"{g}={v['median_ms']:.2f}" for g, v in r["groups"].items()))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--subset", action="store_true",
                   help="re-time a small subset (run with nothing else of ours running)")
    p.add_argument("--no-groups", action="store_true")
    p.add_argument("--print-only", action="store_true")
    a = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    res = load_json(jpath) if jpath.exists() else {}
    if not a.print_only:
        run = compute(subset=a.subset, groups=not a.no_groups)
        res["subset_quiet" if a.subset else "loaded"] = run
        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        save_json(res, jpath)
        print(f"[{NAME}] wrote {jpath}")
    for k, v in res.items():
        print(report(v, k))


if __name__ == "__main__":
    main()

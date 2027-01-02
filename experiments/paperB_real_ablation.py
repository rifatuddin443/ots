"""Paper B, task B5: expert-group ablation of the next-hop predictor on the real links.

exp61 ablates the predictor on simulated generators. This script asks the same question
on recorded radios: does the *method* (the sensor-aware Fixed-Share mixture and the
particular structural experts) do the work, or just the size of the bank? Every arm runs
the unchanged engagement protocol of the experiment the real link comes from, so the
``full`` arm reproduces that experiment's OTS number:

* **RFUAV, 16 radios** (exp44): ``score_record``'s protocol -- up to six disjoint,
  cold-start 120-slot engagements per recording, sensor ``(P_d, P_fa)`` calibrated from the
  detection counts, all three recorded sensor conditions (``captured``, ``noisy``,
  ``very_noisy``). Per-link value: mean top-1 over engagements.
* **Tampere, 12 links** (exp47): ``run_ots`` (conformal wrapper, warm-up 5) on the stream
  as ``measured`` (fitted sensor) and on the recorded hop sequence through the simulated
  ``contested`` sensor (P_d 0.6, 0.8 phantoms per slot), ``n_seeds`` noise seeds, the same
  seeds as exp47. Per-link value: top-1 (mean over seeds for the simulated-loss arm).
* **Mavic 3 Pro** (exp45, section A): online from a cold start over each of the two
  captures, native detections, sensor (0.8, 0.02). Per-block value: top-1 on 100-slot
  blocks (the two captures alone are too few units for a test).
* **Phantom 3** (exp46): the twelve test recordings, state carried across stretches
  (``carry``), sensor (0.8, 0.02), M = 37. Per-stretch value: top-1 of the stretch.

**Arms.** ``full`` is ``prediction_expert_specs(M)`` with the register experts dropped
for a non-power-of-two M (exactly what exp44/exp47 use). ``minus_<group>`` leaves one
expert group out; ``only_<groups>`` keeps just those groups. The ``barrage`` uniform floor
is kept in every arm (it is the mixture's H_0 floor, not an expert that predicts).
``sensor_unaware`` is the full bank told ``P_d = 1, P_fa = 0`` (the naive likelihood of
exp7): every miss and ghost is then "impossible" for an exact expert.

**Statistics.** Per dataset and condition: mean top-1 with a bootstrap 95% CI over links
(blocks / stretches for the two single-drone sets), and for every arm the paired
difference ``arm - full`` (paired bootstrap CI, bootstrap and Wilcoxon p), Holm-adjusted
over the arms of that dataset and condition. Links are few (12-16); a CI over links says
how the mean varies across these radios, not across radio types at large.
"""

from __future__ import annotations

import argparse
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # single-threaded workers (set before numpy)

import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from experiments import common as C  # noqa: E402
from fhew.config import prediction_expert_specs  # noqa: E402
from fhew.logging_utils import load_json, save_json  # noqa: E402
from fhew.stats import holm, mean_ci, paired_test  # noqa: E402
from fhew.tracker import POWER_OF_TWO_FAMILIES, is_power_of_two  # noqa: E402

NAME = "paperB_real_ablation"

# ---------------------------------------------------------------- expert groups
#: expert label -> group. Every label ``prediction_expert_specs`` can emit (default
#: arguments, neural off) must be here; :func:`group_of` raises on an unknown one so a
#: new expert cannot silently fall outside every ablation.
GROUPS: dict[str, tuple[str, ...]] = {
    # the identification bank (one expert per known family) plus wide Berlekamp-Massey
    "identification": ("lfsr", "filtered_lfsr", "lcg", "lcg_full", "weak_seed", "chaos",
                       "markov", "bm_wide"),
    "rule_search": ("rule_search",),
    "seed_beams": ("seed_beam_weak", "seed_beam_lcg"),
    "sweep": ("sweep",),
    "cycle": ("cycle",),
    "universal": ("context_mixing", "phase_space"),
    "extended": ("pary_bm", "without_replacement", "subband"),
}
#: kept in every arm: the uniform floor of the mixture
FLOOR = ("barrage",)

ARMS: dict[str, tuple[str, tuple[str, ...]]] = {
    "full": ("all", ()),
    **{f"minus_{g}": ("minus", (g,)) for g in GROUPS},
    "minus_sweep_cycle": ("minus", ("sweep", "cycle")),
    "only_identification": ("only", ("identification",)),
    "only_rule_search": ("only", ("rule_search",)),
    "only_sweep_cycle": ("only", ("sweep", "cycle")),
    "only_universal": ("only", ("universal",)),
    "sensor_unaware": ("all", ()),
}
UNAWARE = (1.0, 0.0)


def group_of(label: str) -> str:
    if label in FLOOR:
        return "floor"
    for g, labels in GROUPS.items():
        if label in labels:
            return g
    raise KeyError(f"expert {label!r} belongs to no ablation group")


def base_specs(M: int) -> list:
    """The default predictor's experts for ``M`` channels (as exp44 / exp47 build them)."""
    specs = prediction_expert_specs(M)
    if not is_power_of_two(M):
        specs = [s for s in specs if s.family not in POWER_OF_TWO_FAMILIES]
    return specs


def arm_specs(M: int, arm: str, specs: list | None = None) -> list:
    """The experts of ``arm`` for ``M`` channels."""
    specs = base_specs(M) if specs is None else specs
    for s in specs:
        group_of(s.label)
    mode, groups = ARMS[arm]
    if mode == "all":
        return list(specs)
    if mode == "minus":
        return [s for s in specs if group_of(s.label) not in groups]
    return [s for s in specs if group_of(s.label) in groups + ("floor",)]


def groups_present(M: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for s in base_specs(M):
        out.setdefault(group_of(s.label), []).append(s.label)
    return out


def _sensor(arm: str, default):
    from fhew.sensor import SensorModel
    if arm == "sensor_unaware":
        return SensorModel(*UNAWARE)
    return default


# ------------------------------------------------------------------- RFUAV (exp44)
def rfuav_job(job) -> dict:
    """One (radio, sensor condition): per arm, mean top-1 over exp44's engagements."""
    from experiments import exp44_rfuav as E
    from fhew import iq as Q
    from fhew.channels import ChannelSet
    from fhew.predict import ChannelPredictor
    from fhew.sensor import SensorModel

    model, cond, arms, max_windows = job
    rec = next(r for r in E.load_records() if r["model"] == model)
    M, ch = rec["M"], ChannelSet.of_size(rec["M"])
    true, obs = E.stream(rec, cond)
    p_d, p_fa = Q.calibrate_sensor(np.stack([o.detection_mask() for o in obs]))
    sensor = SensorModel(p_d=p_d, p_fa=p_fa)
    window = min(E.WINDOW, len(obs))
    starts = range(0, len(obs) - window + 1, window)
    if len(starts) > max_windows:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_windows).astype(int)]
    wins = [(true[a:a + window], [type(o)(slot=i, detections=o.detections, n_channels=M)
                                  for i, o in enumerate(obs[a:a + window])]) for a in starts]
    out = {"dataset": "rfuav", "condition": cond, "link": model, "M": M, "arms": {}}
    for arm in arms:
        t0 = time.perf_counter()
        pred = ChannelPredictor(ch, _sensor(arm, sensor), specs=arm_specs(M, arm),
                                horizon=window + 8)
        runs = []
        for tw, ow in wins:
            pred.reset()
            runs.append(E._score(pred.observe, pred.predict_next, tw, ow)["top1"])
        out["arms"][arm] = {"top1": float(np.mean(runs)), "secs": time.perf_counter() - t0}
    return out


# ----------------------------------------------------------------- Tampere (exp47)
def tampere_job(job) -> dict:
    from experiments import exp47_tampere_recordings as T
    from fhew.conformal import ConformalChannelPredictor
    from fhew.predict import ChannelPredictor
    from fhew.recordings import fit_sensor, resense
    from fhew.sensor import SensorModel

    name, cond, arms, n_seeds = job
    rec = next(r for r in T.load_hops() if r.name == name)
    ch, M = rec.channels(), rec.M
    ref, obs = rec.reference(), rec.observations()
    n = len(obs)
    if cond == "measured":
        sensor, streams = fit_sensor(obs), [obs]
    else:
        p_d, phantoms = T.LOSSY[cond]
        sensor = SensorModel(p_d=p_d, p_fa=phantoms / M)
        streams = [resense(ref, ch, sensor, np.random.default_rng(s))
                   for s in C.seeds(n_seeds)]
    out = {"dataset": "tampere", "condition": cond, "link": name, "M": M, "arms": {}}
    for arm in arms:
        t0 = time.perf_counter()
        cp = ConformalChannelPredictor(
            ChannelPredictor(ch, _sensor(arm, sensor), specs=arm_specs(M, arm), horizon=n + 8),
            alpha=0.1, gamma=0.03)
        vals = [T.run_ots(cp, ref, o)["top1"] for o in streams]
        out["arms"][arm] = {"top1": float(np.mean(vals)), "by_seed": vals,
                            "secs": time.perf_counter() - t0}
    return out


# ------------------------------------------------------------- Mavic 3 Pro (exp45)
BLOCK = 100


def mavic_job(job) -> dict:
    from experiments import exp45_real_mavic3pro as E
    from fhew.channels import ChannelSet
    from fhew.predict import ChannelPredictor
    from fhew.realdata import load_captures, native_detections, to_observations
    from fhew.sensor import SensorModel

    cname, _cond, arms, _ = job
    cap = load_captures()[cname]
    obs = to_observations(native_detections(cap))
    M = E.M
    out = {"dataset": "mavic3pro", "condition": "captured", "link": cname, "M": M,
           "arms": {}}
    for arm in arms:
        t0 = time.perf_counter()
        pred = ChannelPredictor(ChannelSet.of_size(M), _sensor(arm, SensorModel(*E.SENSOR)),
                                specs=arm_specs(M, arm), horizon=len(obs) + E.HORIZON + 2)
        p = np.full((len(obs), M), 1.0 / M)
        for t in range(len(obs) - 1):
            pred.observe(obs[t])
            p[t + 1] = pred.predict_next()
        h = E.hits(cap, p, 1)
        blocks = [float(np.nanmean(h[a:a + BLOCK])) for a in range(0, len(h), BLOCK)
                  if np.isfinite(h[a:a + BLOCK]).sum() >= 20]
        out["arms"][arm] = {"top1": float(np.nanmean(h)), "blocks": blocks,
                            "n": int(np.isfinite(h).sum()), "hits": float(np.nansum(h)),
                            "secs": time.perf_counter() - t0}
    return out


# --------------------------------------------------------------- Phantom 3 (exp46)
class _P3:
    def __init__(self, arm, M):
        from experiments import exp45_real_mavic3pro as E45
        from fhew.channels import ChannelSet
        from fhew.predict import ChannelPredictor
        from fhew.sensor import SensorModel
        self.M = M
        self.p = ChannelPredictor(ChannelSet.of_size(M), _sensor(arm, SensorModel(*E45.SENSOR)),
                                  horizon=700, specs=arm_specs(M, arm))

    def reset(self):
        self.p.reset()

    def observe(self, row):
        from fhew.realdata import to_observations
        self.p.observe(to_observations(np.asarray(row, bool)[None])[0])

    def predict(self):
        return self.p.predict_next()


def phantom_job(job) -> dict:
    from experiments import exp46_real_phantom3 as E
    from fhew.realdata import load_stretches

    name, _cond, arms, _ = job
    st = load_stretches()[name]
    out = {"dataset": "phantom3", "condition": "captured", "link": name, "M": E.M,
           "arms": {}}
    for arm in arms:
        t0 = time.perf_counter()
        probs, _ = E.run(_P3(arm, E.M), st, carry=True)
        h = E.hits(st, probs)
        out["arms"][arm] = {"stretch_hits": [float(np.nansum(x)) for x in h],
                            "stretch_n": [int(np.isfinite(x).sum()) for x in h],
                            "secs": time.perf_counter() - t0}
    return out


JOBS = {"rfuav": rfuav_job, "tampere": tampere_job, "mavic3pro": mavic_job,
        "phantom3": phantom_job}


CACHE_DIR = Path("results/cache") / NAME


def _cache_path(job) -> Path:
    import hashlib
    import json
    key = json.dumps([job[0], job[1], job[2], sorted(job[3]), job[4]])
    tag = hashlib.sha1(key.encode()).hexdigest()[:12]
    safe = "".join(c if c.isalnum() else "_" for c in f"{job[0]}_{job[1]}_{job[2]}")
    return CACHE_DIR / f"{safe}_{tag}.json"


def _run(job):
    """Run one job, or read it from the per-link cache (so a killed run resumes)."""
    path = _cache_path(job)
    if path.exists():
        return load_json(path)
    t0 = time.time()
    out = JOBS[job[0]](job[1:])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_json(out, tmp)
    tmp.replace(path)
    print(f"[{NAME}] done {job[0]}/{job[1]}/{job[2]} in {time.time() - t0:.0f}s", flush=True)
    return out


def make_jobs(datasets, arms, *, n_seeds: int, max_windows: int, quick: bool) -> list:
    jobs = []
    if "rfuav" in datasets:
        from experiments.exp44_rfuav import load_records
        recs = [r for r in load_records() if "excluded" not in r]
        conds = ("captured",) if quick else ("captured", "noisy", "very_noisy")
        recs = recs[:3] if quick else recs
        # largest M first so the pool drains evenly
        recs = sorted(recs, key=lambda r: -r["M"] * r["n_slots"])
        jobs += [("rfuav", r["model"], c, arms, max_windows) for r in recs for c in conds]
    if "tampere" in datasets:
        from experiments.exp47_tampere_recordings import load_hops
        recs = [r for r in load_hops() if not r.problems()]
        recs = recs[:3] if quick else recs
        jobs += [("tampere", r.name, c, arms, n_seeds) for r in recs
                 for c in ("measured", "contested")]
    if "mavic3pro" in datasets:
        from fhew.realdata import load_captures
        jobs += [("mavic3pro", n, "captured", arms, 0) for n in load_captures()]
    if "phantom3" in datasets:
        from experiments.exp46_real_phantom3 import SETUP
        from fhew.realdata import load_stretches
        names = [n for n in load_stretches() if n != SETUP]
        jobs += [("phantom3", n, "captured", arms, 0) for n in (names[:2] if quick else names)]
    return jobs


# ------------------------------------------------------------------------ analysis
def _units(rows, arm) -> np.ndarray:
    """The paired units of one dataset/condition for one arm."""
    ds = rows[0]["dataset"]
    if ds in ("rfuav", "tampere"):
        return np.array([r["arms"][arm]["top1"] for r in rows])
    if ds == "mavic3pro":
        return np.concatenate([r["arms"][arm]["blocks"] for r in rows])
    hits = np.concatenate([r["arms"][arm]["stretch_hits"] for r in rows])
    n = np.concatenate([r["arms"][arm]["stretch_n"] for r in rows]).astype(float)
    keep = n > 0
    return hits[keep] / n[keep]


def _pooled(rows, arm) -> float:
    ds = rows[0]["dataset"]
    if ds == "mavic3pro":
        return float(sum(r["arms"][arm]["hits"] for r in rows)
                     / sum(r["arms"][arm]["n"] for r in rows))
    if ds == "phantom3":
        return float(sum(sum(r["arms"][arm]["stretch_hits"]) for r in rows)
                     / sum(sum(r["arms"][arm]["stretch_n"]) for r in rows))
    return float(np.mean(_units(rows, arm)))


UNIT = {"rfuav": "radio", "tampere": "link", "mavic3pro": f"{BLOCK}-slot block",
        "phantom3": "stretch"}


def summarise(done: list[dict], arms) -> dict:
    tables = {}
    for key in sorted({(d["dataset"], d["condition"]) for d in done}):
        rows = sorted([d for d in done if (d["dataset"], d["condition"]) == key],
                      key=lambda d: d["link"])
        full = _units(rows, "full")
        tab = {"unit": UNIT[key[0]], "n_units": int(full.size),
               "links": [r["link"] for r in rows], "arms": {}}
        tests = {}
        for arm in arms:
            u = _units(rows, arm)
            tab["arms"][arm] = {**mean_ci(u), "pooled": _pooled(rows, arm),
                                "per_link": ({r["link"]: r["arms"][arm]["top1"] for r in rows}
                                             if key[0] != "phantom3" else None),
                                "secs": float(sum(r["arms"][arm]["secs"] for r in rows))}
            if arm != "full":
                tests[arm] = paired_test(u, full)
        for arm, p in zip(tests, holm([t["p_bootstrap"] for t in tests.values()])):
            tests[arm]["p_holm"] = p
            tab["arms"][arm]["vs_full"] = tests[arm]
        tables[f"{key[0]}/{key[1]}"] = tab
    return tables


def compute(*, datasets=("rfuav", "tampere", "mavic3pro", "phantom3"), arms=tuple(ARMS),
            n_seeds: int = 10, max_windows: int = 6, workers: int = 2,
            quick: bool = False) -> dict:
    t0 = time.time()
    jobs = make_jobs(datasets, list(arms), n_seeds=n_seeds, max_windows=max_windows,
                     quick=quick)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(_run, jobs))
    else:
        done = [_run(j) for j in jobs]
    Ms = sorted({d["M"] for d in done})
    return {"meta": {"arms": {a: {"mode": m, "groups": list(g)} for a, (m, g) in ARMS.items()
                              if a in arms},
                     "groups": {g: list(v) for g, v in GROUPS.items()}, "floor": list(FLOOR),
                     "groups_present_by_M": {int(M): groups_present(M) for M in Ms},
                     "sensor_unaware": list(UNAWARE), "n_seeds": n_seeds,
                     "max_windows": max_windows, "tampere_conditions": ["measured", "contested"],
                     "rfuav_window": 120, "quick": quick, "workers": workers,
                     "wall_s": time.time() - t0},
            "tables": summarise(done, list(arms)), "raw": done}


# ------------------------------------------------------------------------- output
SHOW = ("rfuav/captured", "rfuav/very_noisy", "tampere/measured", "tampere/contested",
        "mavic3pro/captured", "phantom3/captured")


def plot(results: dict, path: str | Path) -> Path:
    """One panel per dataset/condition: top-1 of every arm with its 95% CI over units;
    the full bank is the dashed line, arms that differ from it after Holm are filled."""
    import matplotlib.pyplot as plt

    from experiments import style

    keys = [k for k in SHOW if k in results["tables"]] or list(results["tables"])
    arms = list(results["meta"]["arms"])
    ncol = min(3, len(keys))
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 0.32 * len(arms) * nrow + 1.2),
                             sharey=True, squeeze=False)
    y = np.arange(len(arms))[::-1]
    col = {"full": style.PALETTE["black"], "sensor_unaware": style.PALETTE["red"]}
    for ax, k in zip(axes.flat, keys):
        tab = results["tables"][k]
        for yi, a in zip(y, arms):
            d = tab["arms"][a]
            sig = a != "full" and d["vs_full"]["p_holm"] < 0.05
            c = col.get(a, style.PALETTE["orange"] if a.startswith("only")
                        else style.PALETTE["blue"])
            ax.errorbar(d["mean"], yi, xerr=[[d["mean"] - d["ci"][0]], [d["ci"][1] - d["mean"]]],
                        fmt="o", color=c, mfc=c if (sig or a == "full") else "white",
                        ms=5, capsize=2, lw=1)
        ax.axvline(tab["arms"]["full"]["mean"], color=style.PALETTE["grey"], ls="--", lw=0.9)
        ax.set_title(f"{k}  (n={tab['n_units']} {tab['unit']}s)", fontsize=9)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("next-hop top-1")
        ax.set_yticks(y)
        ax.set_yticklabels(arms, fontsize=8)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.suptitle("Expert-group ablation on real links (filled: differs from full, Holm p<0.05)",
                 y=1.0, fontsize=10)
    fig.tight_layout()
    return style.save(fig, path)


def report(results: dict) -> str:
    lines = []
    for k, tab in results["tables"].items():
        lines.append(f"\n{k}  (n={tab['n_units']} {tab['unit']}s)")
        lines.append(f"  {'arm':22s} {'top1':>6s} {'95% CI':>15s} {'diff':>7s} "
                     f"{'diff CI':>17s} {'p_holm':>7s}")
        for a, d in tab["arms"].items():
            vs = d.get("vs_full")
            tail = (f" {vs['diff']:+7.3f} [{vs['ci'][0]:+.3f},{vs['ci'][1]:+.3f}] "
                    f"{vs['p_holm']:7.4f}") if vs else ""
            lines.append(f"  {a:22s} {d['mean']:6.3f} [{d['ci'][0]:.3f},{d['ci'][1]:.3f}]"
                         + tail)
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--datasets", nargs="+", default=["rfuav", "tampere", "mavic3pro",
                                                     "phantom3"])
    p.add_argument("--n-seeds", type=int, default=10)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--print-only", action="store_true")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    jpath = Path(a.out) if a.out else C.RESULTS_DIR / f"{NAME}.json"
    if a.print_only:
        res = load_json(jpath)
    else:
        res = compute(datasets=tuple(a.datasets), n_seeds=a.n_seeds, workers=a.workers,
                      quick=a.quick)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        save_json(res, jpath)
        if not a.quick:
            fig = plot(res, C.FIG_DIR / f"{NAME}.png")
            print(f"[{NAME}] wrote {jpath} and {fig}")
        print(f"[{NAME}] wall {res['meta']['wall_s']:.0f}s")
    print(report(res))


if __name__ == "__main__":
    main()

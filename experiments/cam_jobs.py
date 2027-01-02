"""Shared closed-loop job for the CaM experiments (exp68, exp70).

One job = one ``run_duel`` with the conformal jam plan under a given sensing model and
calibration rule, reduced to the full-stream metrics the CaM theorems talk about. Jobs
are plain dicts so they can run in a process pool.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from fhew.allocator import EffectModel
from fhew.cam import CaMCalibrator, binary_family
from fhew.channels import ChannelSet
from fhew.config import prediction_expert_specs
from fhew.duel import OTSJammer, run_duel
from fhew.evasion import NO_EVASION_CFG, AdaptiveEvasionGenerator, EvasionConfig
from fhew.online_conformal import worst_window
from fhew.reweight import MODES as REWEIGHT_MODES
from fhew.reweight import ReweightCalibrator
from fhew.selfint import SelfInterferenceModel, SensorFamily
from fhew.sensor import SensorModel

WARMUP = 20


@lru_cache(maxsize=8)
def _specs(M: int):
    return prediction_expert_specs(M, lcg_seed_max=256, weak_keyspace=256)


def _model(spec: dict | None, p_d: float, p_fa: float) -> SelfInterferenceModel | None:
    """``None`` -> no self-interference; ``{"kind": "binary"}`` -> binary blanking;
    otherwise keyword arguments of :class:`SelfInterferenceModel`."""
    if spec is None:
        return None
    spec = dict(spec)
    kind = spec.pop("kind", "si")
    if kind == "binary":
        return SelfInterferenceModel.binary(p_d, p_fa)
    return SelfInterferenceModel(p_d, p_fa, **spec)


def duel_job(job: dict) -> dict:
    """Run one engagement. Keys:

    ``gen, params, evade, M, seed, window, alpha, gamma, budget_tones``;
    ``true_sensor (p_d, p_fa)`` and ``believed_sensor`` (default: true);
    ``si`` (true self-interference spec), ``si_believed`` (default: ``si``);
    ``calibrate_on`` ('clean' | 'look_through' | 'cam' | 'ipw' | 'dr' | 'ipw_sensor'),
    ``look_through``;
    ``robust_box`` ((pd_lo, pd_hi), (pfa_lo, pfa_hi)) and ``cam_robust``.
    """
    M = int(job.get("M", 16))
    ch = ChannelSet.of_size(M)
    pd, pfa = job["true_sensor"]
    bpd, bpfa = job.get("believed_sensor", job["true_sensor"])
    believed_sensor = SensorModel(bpd, bpfa)
    effect = EffectModel(ch)
    budget = float(job.get("budget_tones", M)) * float(effect.costs().max())
    si_true = _model(job.get("si"), pd, pfa)
    si_bel_spec = job.get("si_believed", job.get("si"))
    si_bel = _model(si_bel_spec, bpd, bpfa)
    if si_bel is not None:
        si_bel = si_bel.memoryless()
    cam = None
    calibrate_on = job.get("calibrate_on", "clean")
    if calibrate_on in REWEIGHT_MODES:
        fam = (binary_family if si_bel_spec is None or si_bel_spec.get("kind") == "binary"
               else SensorFamily(si_bel))
        cam = ReweightCalibrator(M, calibrate_on, (bpd, bpfa), family=fam)
        calibrate_on = "cam"          # same ACI-on-a-measurement step as CaM
    elif calibrate_on == "cam":
        if si_bel_spec is None or si_bel_spec.get("kind") == "binary":
            fam = binary_family
        else:
            fam = SensorFamily(si_bel)
        cam = CaMCalibrator(M, (bpd, bpfa), family=fam, box=job.get("robust_box"),
                            delta=float(job.get("delta", 0.05)),
                            design=job.get("robust_design", "corner"))
    jam = OTSJammer(ch, believed_sensor, effect, budget=budget, plan="conformal",
                    alpha=float(job.get("alpha", 0.1)), gamma=float(job.get("gamma", 0.03)),
                    specs=_specs(M), cam=cam, cam_robust=bool(job.get("cam_robust", False)),
                    horizon=int(job.get("window", 400)) + 8)
    rng = np.random.default_rng(int(job["seed"]))
    cfg = EvasionConfig() if job.get("evade") else NO_EVASION_CFG
    em = AdaptiveEvasionGenerator.from_family(job["gen"], ch, rng,
                                              base_params=dict(job.get("params", {})),
                                              config=cfg)
    res = run_duel(em, jam, believed_sensor, ch, rng, window=int(job.get("window", 400)),
                   look_through=job.get("look_through"),
                   calibrate_on=calibrate_on,
                   self_interference=si_true, believed_interference=si_bel)
    sl = [r for r in res.slots if r.slot >= WARMUP and r.set_size > 0]
    cov = np.array([r.covered for r in sl], dtype=float)
    out = {
        "coverage": float(cov.mean()) if cov.size else float("nan"),
        "worst_window_coverage": worst_window(cov.tolist(), 50) if cov.size else float("nan"),
        "set_size": float(np.mean([r.set_size for r in sl])) if sl else float("nan"),
        "denied_frac": float(np.mean([r.denied for r in sl])) if sl else float("nan"),
        "look_through_frac": float(np.mean([r.look_through for r in sl])) if sl else 0.0,
    }
    # CaM diagnostics: the measurements, their variance, and the anytime bound
    booked = [r for r in res.slots if np.isfinite(r.e_hat)]
    if booked and job.get("calibrate_on") in REWEIGHT_MODES:
        miss = np.array([0.0 if r.covered else 1.0 for r in booked])
        out.update({"cam_mean_e_hat": float(np.mean([r.e_hat for r in booked])),
                    "cam_true_miss": float(miss.mean())})
    elif booked:
        miss = np.array([0.0 if r.covered else 1.0 for r in booked])
        run_miss = np.cumsum(miss) / np.arange(1, miss.size + 1)
        bound = np.array([r.cam_bound for r in booked])
        bound_r = np.array([r.cam_bound_real for r in booked])
        log = jam.cam_log
        if np.isfinite(bound_r).any():
            out.update({"cam_bound_real_final": float(bound_r[-1]),
                        "cam_cs_real_violated": bool(np.any(run_miss > bound_r + 1e-12))})
        out.update({
            "cam_mean_e_hat": float(np.mean([r.e_hat for r in booked])),
            "cam_true_miss": float(miss.mean()),
            "cam_bound_final": float(bound[-1]),
            "cam_cs_violated": bool(np.any(run_miss > bound + 1e-12)),
            "cam_var_sup": float(np.mean([m["v"] for m in log])),
            "cam_beta": float(np.mean([m["beta"] for m in log])),
            "cam_var_hit": float(np.nanmean([m["v_hit"] for m in log])),
            "cam_var_miss": float(np.nanmean([m["v_miss"] for m in log])),
        })
    return out


def run_jobs(jobs: list[dict], processes: int | None = None) -> list[dict]:
    if processes == 1 or len(jobs) <= 1:
        return [duel_job(j) for j in jobs]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(processes) as pool:
        return pool.map(duel_job, jobs, chunksize=1)


def mean_rows(rows: list[dict], *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean and standard error of every metric over seeds, plus a percentile-bootstrap
    95% CI (``<key>_ci``) and the per-seed values (``<key>_raw``, in seed order, so
    arms run on the same seeds can be compared pairwise -- :mod:`experiments.paperA_stats`).
    """
    keys = rows[0].keys()
    out = {}
    rng = np.random.default_rng(seed)
    for k in keys:
        vals = [r.get(k, float("nan")) for r in rows]
        if isinstance(vals[0], bool):
            out[k] = float(np.mean(vals))
            out[k + "_raw"] = [float(v) for v in vals]
            continue
        v = np.array(vals, dtype=float)
        fin = np.isfinite(v)
        out[k + "_raw"] = [float(x) for x in v]
        if not fin.any():
            out[k] = out[k + "_se"] = float("nan")
            out[k + "_ci"] = [float("nan"), float("nan")]
            continue
        vf = v[fin]
        out[k] = float(vf.mean())
        out[k + "_se"] = float(vf.std() / np.sqrt(max(1, vf.size)))
        if vf.size > 1:
            boots = vf[rng.integers(0, vf.size, size=(n_boot, vf.size))].mean(1)
            out[k + "_ci"] = [float(x) for x in np.quantile(boots, [0.025, 0.975])]
        else:
            out[k + "_ci"] = [float(vf[0]), float(vf[0])]
    return out

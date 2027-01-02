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
from fhew.replay import RecordedReceiver, TapeEmitter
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
    ``calibrate_on`` ('clean' | 'look_through' | 'cam'), ``look_through``;
    ``robust_box`` ((pd_lo, pd_hi), (pfa_lo, pfa_hi)) and ``cam_robust``.

    **Recorded hops** (exp74). ``tape`` (a channel per slot, ``-1`` = outside the band)
    replaces ``gen`` / ``params`` / ``evade`` with :class:`fhew.replay.TapeEmitter`.
    ``mask`` (slots x channels, the recording's own detections) replaces the simulated
    sensor with :class:`fhew.replay.RecordedReceiver`: binary blanking when ``si`` is
    given or ``look_through`` is set, none otherwise. ``true_sensor`` is then what the
    jammer believes (it has no other model of a recorded receiver).
    """
    if job.get("mask") is not None:
        return _recorded_job(job)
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
    if job.get("calibrate_on") == "cam":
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
    if job.get("tape") is not None:
        em = TapeEmitter(job["tape"])
    else:
        cfg = EvasionConfig() if job.get("evade") else NO_EVASION_CFG
        em = AdaptiveEvasionGenerator.from_family(job["gen"], ch, rng,
                                                  base_params=dict(job.get("params", {})),
                                                  config=cfg)
    res = run_duel(em, jam, believed_sensor, ch, rng, window=_window(job),
                   look_through=job.get("look_through"),
                   calibrate_on=job.get("calibrate_on", "clean"),
                   self_interference=si_true, believed_interference=si_bel)
    return _metrics(res, jam)


def _window(job: dict) -> int:
    w = int(job.get("window", 400))
    if job.get("tape") is not None:
        w = min(w, len(job["tape"]))
    return w


def _recorded_job(job: dict) -> dict:
    """One engagement on a recording's own detections (see :func:`duel_job`)."""
    mask = np.asarray(job["mask"], dtype=bool)
    M = int(mask.shape[1])
    if job.get("tape") is None or len(job["tape"]) != mask.shape[0]:
        raise ValueError("a recorded mask needs the recording's tape, slot for slot")
    ch = ChannelSet.of_size(M)
    bpd, bpfa = job["true_sensor"]
    believed_sensor = SensorModel(bpd, bpfa)
    effect = EffectModel(ch)
    budget = float(job.get("budget_tones", M)) * float(effect.costs().max())
    blank = job.get("si") is not None or job.get("look_through") is not None
    receiver = RecordedReceiver(mask, bpd, bpfa, blank=blank)
    cam = None
    if job.get("calibrate_on") == "cam":
        cam = CaMCalibrator(M, (bpd, bpfa), family=binary_family, box=job.get("robust_box"),
                            delta=float(job.get("delta", 0.05)),
                            design=job.get("robust_design", "corner"))
    window = _window(job)
    jam = OTSJammer(ch, believed_sensor, effect, budget=budget, plan="conformal",
                    alpha=float(job.get("alpha", 0.1)), gamma=float(job.get("gamma", 0.03)),
                    specs=_specs(M), cam=cam, cam_robust=bool(job.get("cam_robust", False)),
                    horizon=window + 8)
    rng = np.random.default_rng(int(job.get("seed", 0)))
    res = run_duel(TapeEmitter(job["tape"]), jam, believed_sensor, ch, rng, window=window,
                   look_through=job.get("look_through"),
                   calibrate_on=job.get("calibrate_on", "clean"),
                   self_interference=receiver)
    return _metrics(res, jam)


def _metrics(res, jam: OTSJammer) -> dict:
    """Full-stream metrics of one engagement.

    ``coverage`` / ``denied_frac`` count every scored slot, an out-of-band hop as a
    miss; ``coverage_inband`` scores only the slots whose hop was in band. For CaM the
    anytime bound is checked against two running miss rates over the booked slots:
    the full-stream one (``cam_cs_violated``, out-of-band = miss) and the in-band one
    (``cam_cs_violated_inband``, ``1[c in band and c not in S]``), which is what CaM
    is unbiased for under binary blanking (:mod:`fhew.replay`).
    """
    sl = [r for r in res.slots if r.slot >= WARMUP and r.set_size > 0]
    cov = np.array([r.covered for r in sl], dtype=float)
    inb = np.array([r.true_channel >= 0 for r in sl], dtype=bool)
    out = {
        "coverage": float(cov.mean()) if cov.size else float("nan"),
        "coverage_inband": float(cov[inb].mean()) if inb.any() else float("nan"),
        "oob_frac": float(1.0 - inb.mean()) if inb.size else float("nan"),
        "worst_window_coverage": worst_window(cov.tolist(), 50) if cov.size else float("nan"),
        "set_size": float(np.mean([r.set_size for r in sl])) if sl else float("nan"),
        "denied_frac": float(np.mean([r.denied for r in sl])) if sl else float("nan"),
        "look_through_frac": float(np.mean([r.look_through for r in sl])) if sl else 0.0,
        "n_scored": len(sl),
    }
    # CaM diagnostics: the measurements, their variance, and the anytime bound
    booked = [r for r in res.slots if np.isfinite(r.e_hat)]
    if booked:
        miss = np.array([0.0 if r.covered else 1.0 for r in booked])
        miss_in = np.array([1.0 if (r.true_channel >= 0 and not r.covered) else 0.0
                            for r in booked])
        steps = np.arange(1, miss.size + 1)
        run_miss = np.cumsum(miss) / steps
        run_miss_in = np.cumsum(miss_in) / steps
        bound = np.array([r.cam_bound for r in booked])
        log = jam.cam_log
        out.update({
            "cam_mean_e_hat": float(np.mean([r.e_hat for r in booked])),
            "cam_true_miss": float(miss.mean()),
            "cam_true_miss_inband": float(miss_in.mean()),
            "cam_bound_final": float(bound[-1]),
            "cam_cs_violated": bool(np.any(run_miss > bound + 1e-12)),
            "cam_cs_violated_inband": bool(np.any(run_miss_in > bound + 1e-12)),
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


def mean_rows(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        if isinstance(vals[0], bool):
            out[k] = float(np.mean(vals))
        else:
            v = np.array(vals, dtype=float)
            out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            out[k + "_se"] = (float(np.nanstd(v) / np.sqrt(max(1, np.isfinite(v).sum())))
                              if np.isfinite(v).any() else float("nan"))
    return out

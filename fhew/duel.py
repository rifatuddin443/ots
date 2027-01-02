"""The closed-loop engagement: the OTS jammer against a reactive adversary.

Experiments exp1-exp25 score the OTS against a *fixed tape* -- a hop sequence drawn
once and sensed, indifferent to the jammer. That is right for measuring
identification and prediction, but it cannot measure what happens when the two sides
actually interact: when the transmitter evades the jam it is receiving
(:mod:`fhew.evasion`) and feeds the collector deceptive detections
(:mod:`fhew.deception`), and the jammer in turn re-predicts and re-allocates against
a moving, lying target. This module runs that loop.

Each slot is resolved from **history alone**, so neither side sees the other's
current move:

    1. The jam power committed for this slot (planned last slot from the prediction)
       lands on the emitter's current channel -> the realised denial.
    2. The sensor observes the emitter's current channel; deception overlays decoy
       detections; the OTS ingests the (corrupted) observation.
    3. The OTS predicts the next channel and commits next slot's jam plan.
    4. The emitter receives *this slot's* jamming feedback (denial + sensed band),
       folds it into its pressure/hot-map, and -- without any sight of the plan just
       committed -- chooses next slot's channel (deflect / spread / re-key).

So the jammer predicts where the emitter will go; the emitter reacts to where it has
already been jammed; they move simultaneously. The result records, per slot, the
realised jam effect on the true channel (the operational "fraction denied"), the
OTS's next-hop hit, its predictability ``kappa`` and tone count, and the adversary's
pressure and re-key count.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fhew.allocator import (
    AllocationController,
    CDTController,
    EffectModel,
    predictability,
)
from fhew.channels import ChannelSet
from fhew.conformal import ConformalChannelPredictor, jam_set_from_conformal
from fhew.deception import DeceptionEmitter
from fhew.evasion import AdaptiveEvasionGenerator, JammingFeedback
from fhew.predict import ChannelPredictor
from fhew.sensor import Observation, SensorModel


class OTSJammer:
    """The OTS side of the duel: predict the next channel, then plan a jam over it.

    Wraps a :class:`~fhew.predict.ChannelPredictor` and an
    :class:`~fhew.allocator.EffectModel` + allocation. ``plan`` picks how the
    predictive distribution becomes a power vector:

    * ``"knapsack"`` -- the threshold-aware greedy knapsack with a
      confidence-scaled tone cap (the Control-room behaviour);
    * ``"conformal"`` -- fund the ACI conformal set (the calibrated jam plan of
      ``exp24``), with the tone count set by the data;
    * ``"reactive"`` -- follow the observed channel when the emitter dwells longer
      than the reaction latency, else fall back to the knapsack.

    It consumes only observations (possibly deception-corrupted) and never the true
    channel -- including for **calibration**. Both online calibrators learn from
    erasure feedback inside :meth:`observe`: when a slot's observation is clean (one
    detection ``c_hat``), the CDT knob books the effect forgone by the power it
    committed for that slot, ``1 - g(power[c_hat])``, and the ACI level books whether
    ``c_hat`` was in the conformal set it committed. On a missed / false-alarm /
    decoy-cluttered slot neither updates. (``c_hat`` is a false alarm with
    probability ``epsilon``: Proposition 1's and 7's label-noise term.)

    ``lam0`` / ``cdt_alpha`` / ``cdt_eta`` configure the CDT knob (the coverage-mass
    target of :func:`~fhew.allocator.greedy_knapsack`); ``lam0 = 1`` starts from the
    spend-the-budget plan. ``tone_rule="kappa"`` swaps in the earlier uncalibrated
    confidence-to-tones map (ablation). With ``plan="conformal"``,
    ``set_calibrator`` picks the set calibrator: ``"aci"`` (default, Proposition 1),
    ``"dtaci"`` or ``"saocp"`` (the strongly adaptive rules of
    :mod:`fhew.online_conformal`, compared in exp41).
    """

    def __init__(self, channels: ChannelSet, sensor: SensorModel, effect: EffectModel, *,
                 budget: float = 3.0, specs=None, plan: str = "knapsack",
                 max_tones: int = 3, reaction_latency: float = 2.0,
                 alpha: float = 0.1, gamma: float = 0.03, lam0: float = 1.0,
                 cdt_alpha: float | None = None, cdt_eta: float = 0.05,
                 tone_rule: str = "cdt", monitor: bool = False, set_calibrator: str = "aci",
                 cam=None, cam_robust: bool = False, horizon: int = 256):
        if plan not in ("knapsack", "conformal", "reactive"):
            raise ValueError("plan must be 'knapsack', 'conformal' or 'reactive'")
        if set_calibrator not in ("aci", "dtaci", "saocp"):
            raise ValueError("set_calibrator must be 'aci', 'dtaci' or 'saocp'")
        self.channels = channels
        self.M = channels.size
        self.effect = effect
        self.budget = float(budget)
        self.plan = plan
        self.max_tones = int(max_tones)
        self._alpha, self._gamma, self._lam0 = float(alpha), float(gamma), float(lam0)
        self._cdt_alpha = float(alpha if cdt_alpha is None else cdt_alpha)
        self._cdt_eta = float(cdt_eta)
        self._tone_rule = tone_rule
        self._reaction_latency = float(reaction_latency)
        # ``horizon`` must cover the engagement: the deterministic experts precompute
        # trajectories that long (a blanked stream has too few clean slots for the
        # recovery experts to re-lock once they run out)
        self.pred = ChannelPredictor(channels, sensor, specs=specs, monitor=monitor,
                                     horizon=horizon)
        self.cpred = (ConformalChannelPredictor(self.pred, alpha=alpha, gamma=gamma)
                      if plan == "conformal" else None)
        # optional strongly adaptive set calibrators (fhew.online_conformal); "aci"
        # keeps the ConformalChannelPredictor rule above
        self.set_calibrator = set_calibrator
        self.setcal = None
        if plan == "conformal" and set_calibrator != "aci":
            from fhew.online_conformal import DtACICalibrator, SAOCPCalibrator
            self.setcal = (DtACICalibrator(alpha) if set_calibrator == "dtaci"
                           else SAOCPCalibrator(alpha))
        # CaM (fhew.cam.CaMCalibrator): measure the miss bit on every slot through the
        # known sensor; with cam_robust the ACI step uses the box-robust u_t >= e_t
        self.cam = cam
        self.cam_robust = bool(cam_robust)
        self.cam_log: list[dict] = []
        # IPW baseline (run_duel calibrate_on="ipw"): the MAR propensity of a clean label
        self._ipw_n = 0
        self._ipw_obs = 0
        self._pending_p: np.ndarray | None = None
        # The allocator + its CDT knob are cheap to rebuild, which is how reset()
        # returns them to a clean state so one OTSJammer can be reused across duels
        # (the expensive predictor is only reset, never rebuilt).
        self._new_allocator()
        from fhew.dwell import DwellTracker
        self.dwell = DwellTracker()
        self._last_p = channels.uniform()
        self._pending_power: np.ndarray | None = None   # committed for the next slot
        self._pending_set: list[int] | None = None

    def _new_allocator(self) -> None:
        self.alloc = AllocationController(
            self.effect, self.budget, reaction_latency=self._reaction_latency,
            cdt=CDTController(alpha=self._cdt_alpha, eta=self._cdt_eta, lam0=self._lam0),
            max_tones=self.max_tones, tone_rule=self._tone_rule)

    def reset(self) -> None:
        self.pred.reset()
        if self.cpred is not None:
            self.cpred.alpha_t = self.cpred.alpha
        if self.setcal is not None:
            self.setcal.reset()
        self._pending_p = None
        self._new_allocator()
        from fhew.dwell import DwellTracker
        self.dwell = DwellTracker()
        self._last_p = self.channels.uniform()
        self._pending_power = None
        self._pending_set = None
        self.cam_log = []
        self._ipw_n = 0
        self._ipw_obs = 0
        if self.cam is not None:
            self.cam.reset()

    def observe(self, obs: Observation, *, calibrate: bool = True,
                tx_power: np.ndarray | None = None, cam: bool = False,
                ipw: bool = False) -> None:
        """Ingest one slot's observation; on a clean slot, calibrate on its label.

        The power / set committed last slot were *for* this slot, so a clean label
        ``c_hat`` here is exactly the erasure-feedback signal both calibrators need.
        ``calibrate=False`` ingests the slot without calibrating (used by
        :func:`run_duel`'s look-through mode on self-blanked slots). ``cam`` / ``ipw``
        calibrate ACI on every slot instead (:meth:`_cam_step`, :meth:`_ipw_step`).
        """
        c_hat = self._clean(obs)
        if cam:
            self._cam_step(obs, tx_power)
        elif ipw:
            self._ipw_step(c_hat)
        elif calibrate and c_hat is not None and self._pending_power is not None:
            self.alloc.book(self._pending_power, c_hat)
            if self.setcal is not None and self._pending_p is not None:
                self.setcal.update(self._pending_p, c_hat)
            elif self.cpred is not None and self._pending_set is not None:
                self.cpred.calibrate(c_hat in self._pending_set)
        self._pending_power = None
        self._pending_set = None
        self._pending_p = None
        self.pred.observe(obs)
        self.dwell.update(obs)

    def _cam_step(self, obs: Observation, tx_power: np.ndarray | None) -> None:
        """One CaM-ACI step: measure this slot's miss bit and update ``alpha_t``."""
        if self.cam is None or self.cpred is None or self.setcal is not None:
            raise ValueError("CaM calibration needs plan='conformal', set_calibrator='aci' "
                             "and a CaMCalibrator")
        if self._pending_set is None:
            return
        power = np.zeros(self.M) if tx_power is None else np.asarray(tx_power, float)
        m = self.cam.measure(obs.detection_mask(), power, self._pending_set)
        if not m.get("ok"):
            return
        self.cpred.calibrate_estimate(m["u"] if self.cam_robust else m["e_hat"])
        m["bound"] = self.cam.book(m)
        m["set_size"] = len(self._pending_set)
        self.cam_log.append(m)

    #: smallest propensity the IPW baseline divides by (weights are capped at 20)
    IPW_FLOOR = 0.05

    def _ipw_step(self, c_hat: int | None) -> None:
        """One inverse-propensity ACI step (the missing-at-random baseline).

        The label is observed when the slot is clean. ``pi_t`` is the share of clean
        slots so far (Laplace-smoothed, floored at :attr:`IPW_FLOOR`; past slots only,
        so it is predictable), and ACI books ``e_t = 1[clean] 1[c_hat not in S_t] / pi_t``
        on every slot. That is unbiased for the miss bit if observing the label is
        independent of it (MAR). Under binary self-blanking it is not: a covered hop is
        never heard, so a clean label on a hit slot can only be a lone false alarm, and
        the propensity depends on the miss bit itself (missing not at random).
        """
        if self.cpred is None or self.setcal is not None:
            raise ValueError("IPW calibration needs plan='conformal', set_calibrator='aci'")
        if self._pending_set is None:
            return
        pi = max((self._ipw_obs + 1.0) / (self._ipw_n + 2.0), self.IPW_FLOOR)
        seen = c_hat is not None
        e = (float(c_hat not in self._pending_set) / pi) if seen else 0.0
        self.cpred.calibrate_estimate(e)
        self._ipw_n += 1
        self._ipw_obs += int(seen)

    def predict_next(self) -> np.ndarray:
        self._last_p = self.pred.predict_next()
        return self._last_p

    @staticmethod
    def _clean(obs: Observation) -> int | None:
        return obs.detections[0].channel if len(obs.detections) == 1 else None

    def plan_power(self, p: np.ndarray, observed_channel: int | None = None
                   ) -> tuple[np.ndarray, int, float, list[int] | None]:
        """Return ``(power, n_tones, kappa, conformal_set)`` for the next slot."""
        kappa = predictability(p, self.channels)
        conf_set = None
        if self.plan == "conformal":
            if self.setcal is not None:
                self._pending_p = np.asarray(p, dtype=np.float64).copy()
                conf_set = self.setcal.prediction_set(self._pending_p)
            else:
                conf_set = self.cpred.prediction_set()
            power = jam_set_from_conformal(conf_set, self.effect, self.budget,
                                           channels=self.channels)
        elif self.plan == "reactive":
            power, _mode = self.alloc.allocate(
                p, observed_channel=observed_channel,
                dwell_estimate=self.dwell.estimate(), current_run=self.dwell.current_run)
        else:  # knapsack
            power, _mode = self.alloc.allocate(p)
        n_tones = int((power > 1e-12).sum())
        self._pending_power = power.copy()
        self._pending_set = conf_set
        return power, n_tones, kappa, conf_set

    @property
    def lam(self) -> float:
        """The CDT knob currently in force."""
        return float(self.alloc.cdt.lam)

    def calibration_summary(self) -> dict:
        """CDT (Prop. 7) and ACI state after an engagement, for reporting."""
        out = {"cdt": self.alloc.cdt.summary()}
        if self.setcal is not None:
            out["set_calibrator"] = {"name": self.setcal.name,
                                     "threshold": float(self.setcal.threshold()),
                                     "n_updates": self.setcal.n_updates,
                                     "miss_rate": (self.setcal.n_miss
                                                   / max(1, self.setcal.n_updates))}
        elif self.cpred is not None:
            out["aci_alpha_t"] = float(self.cpred.alpha_t)
        return out


@dataclass
class DuelSlot:
    """One slot of the engagement (truth fields are for scoring only)."""

    slot: int
    true_channel: int
    effect_on_true: float          # realised jam effect on the channel actually used
    denied: bool
    predicted_next: int            # OTS top-1 call for the next channel
    pred_hit: bool                 # did the top-1 call match the realised next channel?
    kappa: float
    n_tones: int
    pressure: float                # adversary's denial pressure after this slot
    rekeys: int                    # cumulative re-keys so far
    n_decoys: int
    lam: float = float("nan")      # CDT knob used to plan the NEXT slot
    clean_label: int = -1          # the single detection if the slot was clean, else -1
    funded_hit: bool = False       # was the realised next hop in the planned (funded) set?
    look_through: bool = False     # a silent look-through slot (run_duel look_through mode)
    plan_effect: float = float("nan")  # effect the committed plan WOULD have had (even if silent)
    set_size: int = 0              # size of the conformal set committed for THIS slot
    covered: bool = False          # was THIS slot's hop inside the set committed for it?
    e_hat: float = float("nan")    # CaM measurement of THIS slot's miss bit (cam mode)
    cam_bound: float = float("nan")  # anytime upper bound on the running miss rate (cam)


@dataclass
class DuelResult:
    slots: list[DuelSlot] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def aggregate(self, warmup: int = 5) -> dict:
        """Headline metrics over slots past ``warmup`` (the OTS cold-start)."""
        s = [r for r in self.slots if r.slot >= warmup]
        if not s:
            return {}
        eff = np.array([r.effect_on_true for r in s])
        den = np.array([r.denied for r in s], dtype=float)
        hit = np.array([r.pred_hit for r in s if r.predicted_next is not None], dtype=float)
        kap = np.array([r.kappa for r in s])
        ton = np.array([r.n_tones for r in s])
        lam = np.array([r.lam for r in s])
        return {
            "denied_frac": float(den.mean()),
            "mean_effect": float(eff.mean()),
            "nexthop_top1": float(hit.mean()) if hit.size else float("nan"),
            "kappa_mean": float(kap.mean()),
            "mean_tones": float(ton.mean()),
            "lam_mean": float(np.nanmean(lam)) if np.isfinite(lam).any() else float("nan"),
            "funded_coverage": float(np.mean([r.funded_hit for r in s[:-1]])) if len(s) > 1
            else float("nan"),
            "rekeys": int(self.slots[-1].rekeys),
            "pressure_final": float(self.slots[-1].pressure),
            "n_slots": len(s),
        }


def blank_jammed(obs: Observation, power: np.ndarray, *, aware: bool = True) -> Observation:
    """Remove detections on the channels the jammer is transmitting on (self-blanking).

    With ``aware=True`` the observation also records those channels as ``blanked``,
    so the sensor-aware emission treats them as unobserved rather than as misses
    (the jammer knows where it transmitted). ``aware=False`` hides that too.
    """
    on = np.asarray(power) > 1e-12
    if not on.any():
        return obs
    return Observation(slot=obs.slot, n_channels=obs.n_channels,
                       detections=tuple(d for d in obs.detections if not on[d.channel]),
                       blanked=frozenset(int(c) for c in np.flatnonzero(on)) if aware
                       else frozenset())


def run_duel(emitter: AdaptiveEvasionGenerator, jammer: OTSJammer,
             sensor: SensorModel, channels: ChannelSet, rng: np.random.Generator, *,
             window: int = 160, deception: DeceptionEmitter | None = None,
             deny_threshold: float = 0.5, look_through: int | None = None,
             calibrate_on: str = "clean", self_interference=None,
             believed_interference=None) -> DuelResult:
    """Run one closed-loop engagement and return the per-slot record + metadata.

    ``emitter`` evades; ``jammer`` predicts and jams; optional ``deception`` overlays
    decoy detections on what the jammer senses. Both sides are resolved from history
    only (see the module docstring), so the result is a fair game, not a replay.

    **Look-through (self-blanking).** A jammer's own transmission desensitises its
    receiver on the channels it is jamming. With ``look_through = k`` every ``k``-th
    slot is a *look-through* slot -- the jammer stays silent and senses the whole
    band -- and on every other slot detections on the channels it is transmitting on
    are removed from what it senses. The label a calibrator then sees is censored
    exactly when the jam was on target (a hop inside the funded set is invisible), so
    ``calibrate_on="clean"`` (calibrate on any clean slot, the naive rule) reads
    almost every booked label as a miss and drives both ACI and CDT to over-spend.
    ``calibrate_on="look_through"`` calibrates only on look-through slots, where
    nothing is blanked, which restores an unbiased label at the cost of the silent
    slots. Without ``look_through`` nothing is blanked and ``calibrate_on`` is moot.

    **Self-interference / CaM.** ``self_interference`` (a
    :class:`fhew.selfint.SelfInterferenceModel`) replaces ``sensor`` + binary blanking:
    every transmitting slot is sensed through it (binary blanking is
    ``SelfInterferenceModel.binary``), with the per-channel parameters of
    ``believed_interference`` (default: its memoryless self) attached for the
    likelihood. ``calibrate_on="cam"`` calibrates ACI on *every* slot from the CaM
    measurement of the miss bit (:mod:`fhew.cam`; needs ``jammer.cam``).
    ``calibrate_on="ipw"`` is the inverse-propensity baseline
    (:meth:`OTSJammer._ipw_step`): every slot, the clean label weighted by one over
    the estimated probability of seeing one.

    **Out-of-band hops.** An emitter may return a negative channel
    (:data:`fhew.replay.OUT_OF_BAND`): a recorded hop that fell outside the band the
    jammer senses and jams (:class:`fhew.replay.TapeEmitter`). Such a slot cannot be
    denied or covered, and the sensor sees only its false alarms there.
    """
    if calibrate_on not in ("clean", "look_through", "cam", "ipw"):
        raise ValueError("calibrate_on must be 'clean', 'look_through', 'cam' or 'ipw'")
    if self_interference is not None:
        self_interference.reset()
    emitter.reset()
    jammer.reset()
    if deception is not None:
        deception.reset()
    M = channels.size

    power_cur = np.zeros(M, dtype=np.float64)   # committed for slot 0 (nothing yet)
    c_cur = emitter.next_channel(None)          # c_0: no feedback has arrived
    result = DuelResult(meta={"window": window, "plan": jammer.plan,
                              "deception": deception is not None,
                              "feedback_mode": emitter.cfg.feedback_mode})
    result.meta["look_through"] = look_through
    result.meta["calibrate_on"] = calibrate_on
    for t in range(window):
        # 1. realised jamming on the current slot (power committed last slot); a
        #    look-through slot transmits nothing
        lt_slot = look_through is not None and t % int(look_through) == 0
        power_tx = np.zeros(M, dtype=np.float64) if lt_slot else power_cur
        in_band = int(c_cur) >= 0           # a replayed hop can fall outside the band
        eff = jammer.effect.effect_on(power_tx, c_cur) if in_band else 0.0
        denied = bool(eff >= deny_threshold)

        # 2. sense the true channel, then let deception corrupt what the OTS sees
        set_now = jammer._pending_set
        if self_interference is not None:
            o_real = self_interference.observe(c_cur, power_tx, rng, slot=t,
                                               believed=believed_interference)
        else:
            o_real = sensor.observe([c_cur], channels, rng, start_slot=t)[0]
        if deception is not None:
            o, decoys = deception.corrupt(o_real, rng)
        else:
            o, decoys = o_real, ()
        if self_interference is None and look_through is not None and not lt_slot:
            o = blank_jammed(o, power_tx)

        # 3. OTS ingests the (corrupted) observation and plans next slot's jam
        calibrate = look_through is None or calibrate_on == "clean" or lt_slot
        n_cam = len(jammer.cam_log)
        jammer.observe(o, calibrate=calibrate, tx_power=power_tx,
                       cam=calibrate_on == "cam", ipw=calibrate_on == "ipw")
        cam_m = jammer.cam_log[-1] if len(jammer.cam_log) > n_cam else {}
        p_next = jammer.predict_next()
        power_next, n_tones, kappa, _set = jammer.plan_power(
            p_next, observed_channel=jammer._clean(o))
        pred_top1 = int(np.argmax(p_next))

        # 4. adversary gets THIS slot's feedback and picks the next channel
        jammed_mask = (power_tx > 1e-12) if emitter.cfg.feedback_mode == "spectrum" else None
        fb = JammingFeedback(slot=t, effect_on_self=float(eff), denied=denied,
                             jammed_mask=jammed_mask)
        c_next = emitter.next_channel(fb) if t < window - 1 else None
        # (no calibration here: the jammer calibrates itself in observe() from the
        # next slot's clean observed label -- the true c_next is for scoring only)

        result.slots.append(DuelSlot(
            slot=t, true_channel=int(c_cur), effect_on_true=float(eff), denied=denied,
            predicted_next=pred_top1,
            pred_hit=bool(c_next is not None and pred_top1 == c_next),
            kappa=float(kappa), n_tones=int(n_tones), pressure=float(emitter.pressure),
            rekeys=int(emitter.rekeys), n_decoys=len(decoys), lam=jammer.lam,
            clean_label=-1 if jammer._clean(o) is None else int(jammer._clean(o)),
            funded_hit=bool(c_next is not None and int(c_next) >= 0
                            and power_next[int(c_next)] > 1e-12),
            look_through=bool(lt_slot),
            plan_effect=(float(jammer.effect.effect_on(power_cur, c_cur)) if in_band
                         else 0.0),
            set_size=0 if set_now is None else len(set_now),
            covered=bool(set_now is not None and int(c_cur) in set_now),
            e_hat=float(cam_m.get("e_hat", float("nan"))),
            cam_bound=float(cam_m.get("bound", float("nan")))))

        power_cur = power_next
        c_cur = c_next if c_next is not None else c_cur
    result.meta["calibration"] = jammer.calibration_summary()
    return result

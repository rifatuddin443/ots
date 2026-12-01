"""Layer 5: active probing as an information-gain test (thesis Section 8).

Passive observation cannot separate a deterministic (open-loop) hopper from an
adaptive (closed-loop) one that has so far behaved identically: an evader that has
never been jammed hops *exactly* as its base generator does
(:class:`~fhew.evasion.AdaptiveEvasionGenerator` guarantees this), so no passive
statistic -- however powerful -- can tell them apart. The only way to learn whether
the emitter has a control loop is to **intervene**: jam it briefly and watch whether
its hops change. That makes the probe a causal test, and it is the one piece of
evidence no passive classifier can produce.

The pieces:

* **The intervention.** A *probe* is a short burst of denial on the predictor's top-1
  channel (``burst`` consecutive slots, funded just past the threshold ``tau``),
  followed by ``window`` *outcome* slots. A burst counts only if every probe was a
  **confirmed hit** -- a clean detection on the probed channel -- so the emitter was
  actually jammed; this is observable, so the test never peeks at the truth.

* **The test** (:class:`AdaptivityTest`). The outcome on each outcome slot is
  ``O = 1[clean detection == top-1 prediction]``. Under open loop the probe is
  irrelevant: ``P(O=1) = q``, the predictor's hit rate in the same confidence
  regime, estimated online from *control* slots that no probe touched. Under closed
  loop the emitter deflects: ``P(O=1) = q (1 - rho)`` with an unknown reaction
  strength ``rho`` (a grid prior, so the alternative is composite and the test does
  not assume how hard the adversary reacts). The posterior ``P(adaptive)`` is
  updated by Bayes; declare when it leaves ``[1 - c, c]``.

* **The probe-or-not rule.** Probing is not free -- it spends budget, reveals the
  jammer and trains a learning adversary -- so its value is information minus cost,

      V(x) = I(A; O | x) - lambda c(x),

  with ``A`` the adversary type and ``x`` the context (predictability ``kappa``, the
  set width, the time remaining). :func:`expected_info_gain` computes the first term
  in closed form from the current posterior and ``q(x)``.
  :class:`InfoGainProbePolicy` probes when the analytic ``V > 0``;
  :class:`BanditProbePolicy` *learns* ``V`` per context by Thompson sampling, with
  the realised information gain (the KL from prior to posterior) minus the cost as
  its reward, so it discovers where probing pays off rather than being told.
  :class:`FixedScheduleProbePolicy` (a sparse fixed schedule) is the fallback and the
  ablation baseline, as Section 8 specifies.

* **The side-loop** (:class:`ActiveProber`, :func:`run_probe_engagement`). The probe
  runs off the predictor as a side-loop of the duel: it reads the predictor's next-hop
  distribution, emits a power vector only on probe slots, and books outcomes into the
  test. It consumes only observations (information parity holds).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from fhew.allocator import EffectModel, predictability
from fhew.channels import ChannelSet
from fhew.sensor import Observation, SensorModel

#: kappa bin edges used for the q(x) calibration and the bandit contexts
KAPPA_EDGES = (0.15, 0.4, 0.7)
#: fraction-of-engagement-remaining edges for the bandit's time context
TIME_EDGES = (0.33, 0.66)


def kappa_bin(kappa: float) -> int:
    return int(np.searchsorted(KAPPA_EDGES, float(kappa), side="right"))


def time_bin(frac_remaining: float) -> int:
    return int(np.searchsorted(TIME_EDGES, float(frac_remaining), side="right"))


def _h(p: float) -> float:
    """Binary entropy in nats."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


# --------------------------------------------------------------------- the test
@dataclass
class ProbeConfig:
    """Shape of one probe and the test's priors."""

    burst: int = 2                         # consecutive denial slots per probe
    window: int = 1                        # outcome slots scored after the burst
    rho_grid: tuple[float, ...] = (0.3, 0.5, 0.7, 0.9)   # reaction strengths (prior)
    prior_adaptive: float = 0.5
    declare: float = 0.95                  # declare when P(adaptive) leaves [1-c, c]
    exposure_cost: float = 0.02            # cost per probe slot, in nats-equivalent
    lam: float = 1.0                       # lambda: weight of cost against information
    cooldown: int = 2                      # control slots between probes
    decision_bonus: float = 0.3            # beta: value of reaching a declaration (nats)
    stop_when_decided: bool = True         # no new probes once the test has declared


class AdaptivityTest:
    """Bayesian test of open-loop vs closed-loop from probe outcomes.

    Hypotheses: ``open`` (probing has no effect) and ``adaptive(rho)`` for each
    ``rho`` in ``rho_grid`` (the post-probe hit rate is scaled by ``1 - rho``). The
    baseline hit rate ``q`` per kappa bin is learned from control slots with a
    ``Beta(1, 1)`` prior, so the test is calibrated to the predictor actually in use.
    """

    def __init__(self, cfg: ProbeConfig | None = None):
        self.cfg = cfg or ProbeConfig()
        self.reset()

    def reset(self) -> None:
        K = len(self.cfg.rho_grid)
        pa = float(np.clip(self.cfg.prior_adaptive, 1e-6, 1 - 1e-6))
        self.log_w = np.log(np.r_[1.0 - pa, np.full(K, pa / K)])   # [open, rho_1..K]
        self.ctrl = np.ones((len(KAPPA_EDGES) + 1, 2))              # Beta(hits, misses)
        self.n_outcomes = 0

    # ---------------------------------------------------------------- control
    def observe_control(self, kappa: float, hit: bool) -> None:
        self.ctrl[kappa_bin(kappa), 0 if hit else 1] += 1.0

    def q(self, kappa: float) -> float:
        a, b = self.ctrl[kappa_bin(kappa)]
        return float(a / (a + b))

    # ------------------------------------------------------------- posterior
    def _match_probs(self, q: float) -> np.ndarray:
        rho = np.asarray(self.cfg.rho_grid)
        return np.r_[q, q * (1.0 - rho)]

    def posterior_adaptive(self) -> float:
        w = np.exp(self.log_w - self.log_w.max())
        w /= w.sum()
        return float(1.0 - w[0])

    def update(self, kappa: float, matched: bool) -> float:
        """Book one outcome; return the realised information gain (KL, nats)."""
        before = self.posterior_adaptive()
        m = np.clip(self._match_probs(self.q(kappa)), 1e-6, 1 - 1e-6)
        self.log_w += np.log(m if matched else 1.0 - m)
        self.log_w -= self.log_w.max()
        self.n_outcomes += 1
        after = self.posterior_adaptive()
        return _kl_bernoulli(after, before)

    def decision(self) -> str | None:
        pa = self.posterior_adaptive()
        if pa >= self.cfg.declare:
            return "adaptive"
        if pa <= 1.0 - self.cfg.declare:
            return "open_loop"
        return None


def _kl_bernoulli(p: float, q: float) -> float:
    p = min(max(p, 1e-12), 1 - 1e-12)
    q = min(max(q, 1e-12), 1 - 1e-12)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def expected_info_gain(test: AdaptivityTest, kappa: float, n_outcomes: int | None = None
                       ) -> float:
    """``I(A; O | x)``: mutual information between the adversary type and the outcome.

    ``A`` is binary (open / adaptive, the latter marginalised over ``rho``) and the
    outcome is the ``window`` post-probe hit indicators. Closed form for one outcome
    slot (``window = 1``); for longer windows the slots are treated as conditionally
    independent given the type and the MI is computed over the joint hit count.
    """
    cfg = test.cfg
    n = int(cfg.window if n_outcomes is None else n_outcomes)
    w = np.exp(test.log_w - test.log_w.max())
    w /= w.sum()
    m = np.clip(test._match_probs(test.q(kappa)), 1e-9, 1 - 1e-9)        # per hypothesis
    from math import comb
    # P(k hits | h) for k = 0..n, per hypothesis h
    ks = np.arange(n + 1)
    lik = np.array([[comb(n, k) * mh ** k * (1 - mh) ** (n - k) for k in ks] for mh in m])
    pk = w @ lik                                                           # marginal
    pa = 1.0 - w[0]
    if pa <= 0 or pa >= 1:
        return 0.0
    lik_adapt = (w[1:] @ lik[1:]) / pa
    lik_open = lik[0]
    H_marg = -float(np.sum(pk * np.log(np.maximum(pk, 1e-300))))
    H_cond = (w[0] * -float(np.sum(lik_open * np.log(np.maximum(lik_open, 1e-300))))
              + pa * -float(np.sum(lik_adapt * np.log(np.maximum(lik_adapt, 1e-300)))))
    return max(0.0, H_marg - H_cond)


def prob_decide(test: AdaptivityTest, kappa: float) -> float:
    """Probability that one more (landed) probe's outcome makes the test declare.

    The one-step lookahead that gives the probe rule its decision term: without it a
    myopic ``I - lambda c`` rule stops probing once each further outcome moves the
    posterior only a little, which can be just short of the declaration threshold.
    """
    if test.decision() is not None:
        return 0.0
    m = np.clip(test._match_probs(test.q(kappa)), 1e-9, 1 - 1e-9)
    w = np.exp(test.log_w - test.log_w.max())
    w /= w.sum()
    p_match = float(w @ m)
    out = 0.0
    for matched, prob in ((True, p_match), (False, 1.0 - p_match)):
        lw = test.log_w + np.log(m if matched else 1.0 - m)
        ww = np.exp(lw - lw.max())
        pa = 1.0 - ww[0] / ww.sum()
        if pa >= test.cfg.declare or pa <= 1.0 - test.cfg.declare:
            out += prob
    return out


def probe_value(test: AdaptivityTest, kappa: float) -> float:
    """``V(x) = q^b [I(A;O|x) + beta P(decide|x)] - lambda c``: the probe-or-not score.

    ``q^b`` is the chance the ``b``-slot burst lands (every probe a confirmed hit).
    With ``decision_bonus = 0`` this is exactly the Section 8 rule ``I - lambda c``.
    """
    cfg = test.cfg
    land = test.q(kappa) ** cfg.burst
    return (land * (expected_info_gain(test, kappa)
                    + cfg.decision_bonus * prob_decide(test, kappa))
            - _probe_cost(cfg))


# ------------------------------------------------------------------ policies
@dataclass(frozen=True)
class ProbeContext:
    """What a probe-or-not policy may read (all observable)."""

    t: int
    horizon: int
    kappa: float
    set_width: int            # channels needed to cover 90% of the predictive mass
    frac_remaining: float
    posterior: float = 0.5    # the test's current P(adaptive): how undecided we are


class ProbePolicy:
    """Decide whether to start a probe now. Learners also get the realised reward."""

    label = "policy"

    def reset(self) -> None:
        return None

    def decide(self, ctx: ProbeContext, test: AdaptivityTest) -> bool:  # pragma: no cover
        raise NotImplementedError

    def reward(self, ctx: ProbeContext, r: float) -> None:
        return None


class NeverProbePolicy(ProbePolicy):
    """Passive observation only (the baseline that provably cannot decide)."""

    label = "passive"

    def decide(self, ctx, test):
        return False


class AlwaysProbePolicy(ProbePolicy):
    """Probe at every opportunity (maximum information, maximum exposure)."""

    label = "always"

    def decide(self, ctx, test):
        return True


class FixedScheduleProbePolicy(ProbePolicy):
    """A fixed sparse schedule: one probe every ``period`` slots (Section 8 fallback)."""

    label = "fixed"

    def __init__(self, period: int = 12, offset: int = 6):
        self.period, self.offset = int(period), int(offset)
        self.label = f"fixed/{self.period}"

    def decide(self, ctx, test):
        return ctx.t >= self.offset and (ctx.t - self.offset) % self.period == 0


def _probe_cost(cfg: ProbeConfig) -> float:
    return cfg.lam * cfg.exposure_cost * cfg.burst


class InfoGainProbePolicy(ProbePolicy):
    """The analytic rule: probe when ``V(x) > 0`` (:func:`probe_value`).

    ``V`` is the information gain plus the decision term, discounted by the chance
    the burst lands, minus the probe cost; zero when too little time remains to see
    the outcome.
    """

    label = "info-gain"

    def decide(self, ctx, test):
        cfg = test.cfg
        if ctx.horizon - ctx.t <= cfg.burst + cfg.window:
            return False
        return probe_value(test, ctx.kappa) > 0.0


class BanditProbePolicy(ProbePolicy):
    """A contextual bandit that *learns* the probe value per context.

    Context = (kappa bin, test-uncertainty bin, time-remaining bin) -- the test's own
    uncertainty matters because a probe is worth little once the posterior has all
    but decided, however confident the predictor is. Each context keeps a
    Gaussian posterior on the mean reward of probing (realised information gain minus
    the probe cost); the reward of not probing is 0. Thompson sampling probes when
    the sampled mean is positive. Its state persists across :meth:`reset` (call
    :meth:`forget` to wipe it), so it can be trained over many engagements and then
    deployed -- the learned value surface is :meth:`value_table`.
    """

    label = "bandit"

    def __init__(self, *, prior_mean: float = 0.05, prior_var: float = 0.05,
                 noise_var: float = 0.02, rng: np.random.Generator | None = None,
                 explore: bool = True, declare: float = 0.95):
        self.prior_mean, self.prior_var, self.noise_var = prior_mean, prior_var, noise_var
        self.declare = float(declare)
        self.rng = rng or np.random.default_rng(0)
        self.explore = bool(explore)
        self.forget()

    def forget(self) -> None:
        shape = (len(KAPPA_EDGES) + 1, 2, len(TIME_EDGES) + 1)
        self.prec = np.full(shape, 1.0 / self.prior_var)           # posterior precision
        self.mean = np.full(shape, self.prior_mean)
        self.count = np.zeros(shape, dtype=np.int64)

    def context_index(self, ctx: ProbeContext) -> tuple[int, int, int]:
        # 1 = central uncertainty, 0 = leaning one way but not yet declared
        undecided = int(0.2 < ctx.posterior < 0.8)
        return kappa_bin(ctx.kappa), undecided, time_bin(ctx.frac_remaining)

    def decide(self, ctx, test):
        if ctx.horizon - ctx.t <= test.cfg.burst + test.cfg.window:
            return False
        i = self.context_index(ctx)
        if self.explore:
            draw = self.rng.normal(self.mean[i], 1.0 / math.sqrt(self.prec[i]))
        else:
            draw = self.mean[i]
        return bool(draw > 0.0)

    def reward(self, ctx, r):
        i = self.context_index(ctx)
        p0 = self.prec[i]
        p1 = p0 + 1.0 / self.noise_var
        self.mean[i] = (p0 * self.mean[i] + r / self.noise_var) / p1
        self.prec[i] = p1
        self.count[i] += 1

    def value_table(self, undecided: int | None = 1) -> np.ndarray:
        """Learned probe value per kappa bin at central uncertainty (``undecided=1``;
        ``0`` for the leaning-but-undeclared slice, ``None`` for both), averaged
        over the time bins weighted by visits (the prior where unvisited)."""
        mean = self.mean if undecided is None else self.mean[:, undecided:undecided + 1]
        cnt = self.count if undecided is None else self.count[:, undecided:undecided + 1]
        out = np.empty(mean.shape[0])
        for k in range(mean.shape[0]):
            c = cnt[k].astype(float)
            out[k] = (float((mean[k] * c).sum() / c.sum()) if c.sum() > 0
                      else self.prior_mean)
        return out


# ---------------------------------------------------------------- side-loop
def set_width(p: np.ndarray, mass: float = 0.9) -> int:
    """Smallest number of channels covering ``mass`` of the predictive."""
    s = np.sort(np.asarray(p, dtype=np.float64))[::-1]
    return int(np.searchsorted(np.cumsum(s), mass * s.sum()) + 1)


class ActiveProber:
    """Drive probe bursts off a predictor and book their outcomes into the test.

    One instance runs alongside one engagement. Each slot, after the predictor has
    ingested the observation, call :meth:`step` with the observation and the
    predictor's next-hop distribution; it returns the power vector to commit for the
    next slot (zeros unless a probe is under way). States: ``idle`` -> ``burst``
    (``cfg.burst`` slots jamming the top-1 channel) -> ``outcome`` (``cfg.window``
    slots of watching) -> ``cooldown`` -> ``idle``.
    """

    def __init__(self, channels: ChannelSet, effect: EffectModel, policy: ProbePolicy, *,
                 cfg: ProbeConfig | None = None, horizon: int = 120):
        self.channels = channels
        self.effect = effect
        self.policy = policy
        self.cfg = cfg or ProbeConfig()
        self.test = AdaptivityTest(self.cfg)
        self.horizon = int(horizon)
        self.reset()

    def reset(self) -> None:
        self.test.reset()
        self.policy.reset()
        self.state = "idle"
        self.k = 0                      # slots spent in the current state
        self._pred_for_now: int | None = None
        self._kappa_for_now: float = 0.0
        self._probed_channel: int | None = None
        self._hits_ok = True
        self._ctx: ProbeContext | None = None
        self._ig = 0.0
        self._undecided_at_start = True
        self.n_probe_slots = 0
        self.n_bursts = 0
        self.n_landed = 0
        self.decided_at: int | None = None
        self.trace: list[float] = []

    def _power_on(self, c: int) -> np.ndarray:
        power = np.zeros(self.channels.size)
        power[int(c)] = float(self.effect.costs()[int(c)])
        return power

    def step(self, t: int, obs: Observation, p_next: np.ndarray) -> np.ndarray:
        """Score this slot, then return the power to commit for slot ``t + 1``."""
        clean = obs.detections[0].channel if len(obs.detections) == 1 else None
        # 1. score what happened on THIS slot against what was predicted for it
        if self._pred_for_now is not None and clean is not None:
            hit = clean == self._pred_for_now
            if self.state == "burst":
                self._hits_ok &= (clean == self._probed_channel)
            elif self.state == "outcome":
                if self._hits_ok:
                    self._ig += self.test.update(self._kappa_for_now, hit)
            else:
                self.test.observe_control(self._kappa_for_now, hit)
        elif self.state == "burst":
            self._hits_ok = False       # an unconfirmed probe: the burst does not count
        self.trace.append(self.test.posterior_adaptive())
        if self.decided_at is None and self.test.decision() is not None:
            self.decided_at = t

        # 2. advance the state machine
        self.k += 1
        if self.state == "burst" and self.k >= self.cfg.burst:
            self.state, self.k = "outcome", 0
        elif self.state == "outcome" and self.k >= self.cfg.window:
            landed = self._hits_ok
            self.n_landed += int(landed)
            decided_now = self._undecided_at_start and self.test.decision() is not None
            r = self._ig + self.cfg.decision_bonus * float(decided_now) - _probe_cost(self.cfg)
            if self._ctx is not None:
                self.policy.reward(self._ctx, r)
            self.state, self.k, self._ig = "cooldown", 0, 0.0
        elif self.state == "cooldown" and self.k >= self.cfg.cooldown:
            self.state, self.k = "idle", 0

        # 3. plan next slot
        top1 = int(np.argmax(p_next))
        kappa = predictability(p_next, self.channels)
        self._pred_for_now, self._kappa_for_now = top1, kappa
        decided = self.test.decision() is not None
        if self.state == "idle" and not (decided and self.cfg.stop_when_decided):
            ctx = ProbeContext(t=t, horizon=self.horizon, kappa=kappa,
                               set_width=set_width(p_next),
                               frac_remaining=1.0 - t / max(1, self.horizon),
                               posterior=self.test.posterior_adaptive())
            if self.policy.decide(ctx, self.test):
                self.state, self.k = "burst", 0
                self._ctx, self._hits_ok, self._ig = ctx, True, 0.0
                self._undecided_at_start = not decided
                self.n_bursts += 1
        if self.state == "burst":
            self._probed_channel = top1
            self.n_probe_slots += 1
            return self._power_on(top1)
        return np.zeros(self.channels.size)


@dataclass
class ProbeResult:
    truth: str                      # "adaptive" | "open_loop" (scoring only)
    decision: str | None
    decided_at: int | None
    posterior_final: float
    n_probe_slots: int
    n_bursts: int
    n_landed: int
    trace: list[float] = field(default_factory=list)

    @property
    def correct(self) -> bool:
        return self.decision == self.truth


def run_probe_engagement(emitter, predictor, prober: ActiveProber, sensor: SensorModel,
                         channels: ChannelSet, rng: np.random.Generator, *,
                         window: int = 120, truth: str = "open_loop",
                         stop_on_decision: bool = False) -> ProbeResult:
    """One reconnaissance engagement with the probe side-loop in charge of the jammer.

    ``emitter`` is an :class:`~fhew.evasion.AdaptiveEvasionGenerator` (closed loop
    with evasion on, or open loop with :data:`~fhew.evasion.NO_EVASION_CFG`);
    ``predictor`` anything with ``observe(obs)`` / ``predict_next()`` / ``reset()``.
    Each slot is resolved from history alone, exactly as in :func:`fhew.duel.run_duel`.
    """
    from fhew.evasion import JammingFeedback

    emitter.reset()
    predictor.reset()
    prober.horizon = int(window)
    prober.reset()
    M = channels.size
    power_cur = np.zeros(M)
    c_cur = emitter.next_channel(None)
    for t in range(window):
        eff = prober.effect.effect_on(power_cur, c_cur)
        obs = sensor.observe([c_cur], channels, rng, start_slot=t)[0]
        predictor.observe(obs)
        p_next = predictor.predict_next()
        power_next = prober.step(t, obs, p_next)
        fb = JammingFeedback(slot=t, effect_on_self=float(eff), denied=bool(eff >= 0.5),
                             jammed_mask=power_cur > 1e-12)
        if stop_on_decision and prober.decided_at is not None:
            break
        c_cur = emitter.next_channel(fb)
        power_cur = power_next
    return ProbeResult(truth=truth, decision=prober.test.decision(),
                       decided_at=prober.decided_at,
                       posterior_final=prober.test.posterior_adaptive(),
                       n_probe_slots=prober.n_probe_slots, n_bursts=prober.n_bursts,
                       n_landed=prober.n_landed, trace=list(prober.trace))

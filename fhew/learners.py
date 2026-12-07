"""Learning-rule identification: put the *learner* in the hypothesis bank.

Every family in :mod:`fhew.experts` so far describes an **oblivious** emitter -- a
generator whose channel sequence does not depend on the jamming it receives (LFSR,
LCG, Markov, chaos, CSPRNG). A fielded anti-jam radio is not oblivious: it *learns*
which channels are being denied and adapts, and the obvious question a reviewer asks
is "real adversaries adapt -- can you still identify them?". This module answers it by
adding a new kind of hypothesis to the *same* bank: a hypothesis over the emitter's
**learning rule and its hyper-parameters**, scored by the *same* detection-level
likelihood as every generator family.

The idea. A no-regret / bandit learner is a deterministic state machine driven by the
feedback it receives: given the channels it has used and the reward it got on each, its
next-hop sampling distribution is pinned down. A passive EW node that is *also the
jammer* knows the one extra thing needed to replay that machine -- **its own committed
jamming power each slot** (information it legitimately has; it placed the power). So a
learner-hypothesis for, say, ``EXP3(eta=0.08)``:

    1. reads the clean hop ``c_t`` from the sensor (as every predictor expert does);
    2. computes the reward the emitter received, ``r_t = 1 - g(power_t, c_t)``, from the
       jam log and the shared effect model (the jammer's own physics);
    3. advances the EXP3 state with ``(c_t, r_t)`` and emits its next-hop distribution;
    4. is scored by that distribution through the reduced emission -- identical to the
       generator experts.

The bank's e-process / MSPRT then stops on "this emitter is EXP3 with ``eta ~ 0.08``",
with the none-of-the-above class ``H_0`` still active, so a learner outside the grid
(or an oblivious generator) is not forced into a learner label. Five learner families
are provided, each over a parameter grid: ``EXP3(eta)``, ``Exp3-IX(eta)``,
``Q-learning(alpha, eps)``, ``Hedge(eta)`` (full-feedback, spectrum mode) and
``follower-avoid(k)``.

**Information parity.** A learner-hypothesis reads only the observation stream and the
jammer's own committed power -- never the emitter's internal weights, its RNG, or the
reward on a channel it did not use (except ``Hedge``, which is the explicit
full-spectrum-feedback model and reads only the publicly sensed jammed band). On a
missed / false-alarm slot the chosen arm is unknown, so the learner state is *held*
(gap-robust, with a small honest drift that the mixture down-weights).

**Identifiability.** ``eta`` is recoverable only if the jamming is *persistently
exciting* for the learner -- if the jammer never jams, every ``eta`` leaves the weights
flat and the likelihood in ``eta`` is flat too. :func:`fisher_information_eta` and
:func:`persistent_excitation` make this measurable; see ``docs/theory.md`` (Prop. 5) and
``exp39``.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.evasion import JammingFeedback
from fhew.generators import Generator, register
from fhew.likelihood import StepResult
from fhew.sensor import Observation, SensorModel


# --------------------------------------------------------------------- jam log
class JamLog:
    """The jammer's own committed power per slot (the side information a replay needs).

    The driver records ``power[t]`` -- the power vector active during slot ``t`` -- before
    the bank processes slot ``t``, so a learner-hypothesis reading ``power_at(t)`` in its
    ``observe_clean`` sees exactly the jamming the emitter experienced on that slot.
    """

    def __init__(self):
        self.power: list[np.ndarray] = []

    def reset(self) -> None:
        self.power = []

    def record(self, power: np.ndarray) -> None:
        self.power.append(np.asarray(power, dtype=np.float64))

    def power_at(self, t: int) -> np.ndarray | None:
        return self.power[t] if 0 <= t < len(self.power) else None


# ------------------------------------------------------------------- learners
class LearnerModel(abc.ABC):
    """A replayable no-regret / bandit learner over ``M`` channel-arms.

    Deterministic given its inputs: :meth:`predict` is the next-hop sampling
    distribution, :meth:`update` advances the state from one (arm, reward, jammed-band)
    observation. ``needs_spectrum`` marks learners that read the full jammed band.
    """

    name: str = "learner"
    needs_spectrum: bool = False

    def __init__(self, M: int, eff_mask: np.ndarray):
        self.M = int(M)
        self.mask = np.asarray(eff_mask, dtype=bool)
        self.k = int(self.mask.sum())
        self.reset()

    @abc.abstractmethod
    def reset(self) -> None:
        ...

    @abc.abstractmethod
    def predict(self) -> np.ndarray:
        ...

    @abc.abstractmethod
    def update(self, channel: int, reward: float, jammed_mask: np.ndarray | None) -> None:
        ...

    def params(self) -> dict:  # pragma: no cover - cosmetic
        return {}

    def _masked_softmax(self, logw: np.ndarray) -> np.ndarray:
        z = np.where(self.mask, logw, -np.inf)
        z = z - np.max(z[self.mask])
        w = np.where(self.mask, np.exp(z), 0.0)
        return w / w.sum()


class Exp3Learner(LearnerModel):
    """EXP3 with gain feedback and explicit exploration ``gamma`` (Auer et al.)."""

    name = "exp3"

    def __init__(self, M, eff_mask, *, eta: float = 0.08, gamma: float = 0.07):
        self.eta = float(eta)
        self.gamma = float(np.clip(gamma, 0.0, 1.0))   # fixed exploration, decoupled from eta
        super().__init__(M, eff_mask)

    def reset(self):
        self.logw = np.zeros(self.M)

    def predict(self):
        p = self._masked_softmax(self.logw)
        return (1.0 - self.gamma) * p + self.gamma * self.mask / self.k

    def update(self, channel, reward, jammed_mask=None):
        p = self.predict()
        a = int(channel)
        if not self.mask[a]:
            return
        est = float(reward) / max(p[a], 1e-12)       # importance-weighted gain
        self.logw[a] += self.eta * est / self.k
        self.logw -= self.logw.max()

    def params(self):
        return {"eta": self.eta, "gamma": self.gamma}


class Exp3IXLearner(LearnerModel):
    """Exp3-IX: loss feedback with implicit exploration ``gamma_ix`` (Neu 2015)."""

    name = "exp3ix"

    def __init__(self, M, eff_mask, *, eta: float = 0.1, gamma_ix: float | None = None):
        self.eta = float(eta)
        self.gamma_ix = float(eta / 2 if gamma_ix is None else gamma_ix)
        super().__init__(M, eff_mask)

    def reset(self):
        self.logw = np.zeros(self.M)

    def predict(self):
        return self._masked_softmax(self.logw)

    def update(self, channel, reward, jammed_mask=None):
        p = self.predict()
        a = int(channel)
        if not self.mask[a]:
            return
        loss = 1.0 - float(reward)
        est = loss / (p[a] + self.gamma_ix)          # implicit-exploration loss estimate
        self.logw[a] -= self.eta * est
        self.logw -= self.logw.max()

    def params(self):
        return {"eta": self.eta, "gamma_ix": self.gamma_ix}


class QLearner(LearnerModel):
    """Stateless (bandit) Q-learning with epsilon-greedy action selection."""

    name = "qlearn"

    def __init__(self, M, eff_mask, *, alpha: float = 0.3, eps: float = 0.1):
        self.alpha = float(alpha)
        self.eps = float(eps)
        super().__init__(M, eff_mask)

    def reset(self):
        self.Q = np.where(self.mask, 0.0, -np.inf)

    def predict(self):
        q = self.Q.copy()
        best = np.flatnonzero(self.mask & (q >= np.max(q[self.mask]) - 1e-12))
        p = self.eps * self.mask / self.k
        p[best] += (1.0 - self.eps) / len(best)
        return p / p.sum()

    def update(self, channel, reward, jammed_mask=None):
        a = int(channel)
        if self.mask[a]:
            self.Q[a] += self.alpha * (float(reward) - self.Q[a])

    def params(self):
        return {"alpha": self.alpha, "eps": self.eps}


class HedgeLearner(LearnerModel):
    """Hedge / multiplicative weights on the *full* per-channel loss (spectrum feedback).

    A spectrum-sensing radio sees which channels carried jamming energy, so it can run a
    full-information expert update on the sensed jammed band (``jammed_mask`` as the loss
    vector) rather than a bandit estimate. Valid only in spectrum mode.
    """

    name = "hedge"
    needs_spectrum = True

    def __init__(self, M, eff_mask, *, eta: float = 0.5):
        self.eta = float(eta)
        super().__init__(M, eff_mask)

    def reset(self):
        self.logw = np.zeros(self.M)

    def predict(self):
        return self._masked_softmax(self.logw)

    def update(self, channel, reward, jammed_mask=None):
        if jammed_mask is None:
            return
        loss = np.asarray(jammed_mask, dtype=np.float64)
        self.logw -= self.eta * loss
        self.logw -= self.logw.max()

    def params(self):
        return {"eta": self.eta}


class FollowerAvoidLearner(LearnerModel):
    """Avoid the ``k`` most-recently-jammed channels; hop uniformly over the rest.

    A simple reactive rule (the deterministic end of the learner spectrum): keep a
    recency-decayed hot map from the sensed jammed band and place zero mass on its top-``k``
    channels. Uses spectrum feedback; ``reward`` is ignored.
    """

    name = "follower_avoid"
    needs_spectrum = True

    def __init__(self, M, eff_mask, *, k: int = 3, memory: float = 0.6):
        self.k = int(k)
        self.memory = float(memory)
        super().__init__(M, eff_mask)

    def reset(self):
        self.hot = np.zeros(self.M)

    def predict(self):
        avail = self.mask.copy()
        if self.k > 0 and self.hot.any():
            hot_rank = np.argsort(np.where(self.mask, self.hot, -np.inf))[::-1][:self.k]
            avail[hot_rank] = False
            if not avail.any():
                avail = self.mask.copy()
        return avail / avail.sum()

    def update(self, channel, reward, jammed_mask=None):
        self.hot *= (1.0 - self.memory)
        if jammed_mask is not None:
            self.hot += self.memory * np.asarray(jammed_mask, dtype=np.float64)
        elif channel is not None:
            self.hot[int(channel)] += self.memory * (1.0 - float(reward))

    def params(self):
        return {"k": self.k, "memory": self.memory}


_LEARNERS = {c.name: c for c in (Exp3Learner, Exp3IXLearner, QLearner, HedgeLearner,
                                 FollowerAvoidLearner)}


def register_learner(cls: type[LearnerModel]) -> type[LearnerModel]:
    """Add a learner class to the registry :func:`make_learner` draws from."""
    _LEARNERS[cls.name] = cls
    return cls


def make_learner(rule: str, M: int, eff_mask: np.ndarray, **params) -> LearnerModel:
    if rule not in _LEARNERS and rule.startswith("dp_"):
        import fhew.private_learners  # noqa: F401  (registers the private rules on import)
    if rule not in _LEARNERS:
        raise ValueError(f"unknown learner '{rule}'; have {sorted(_LEARNERS)}")
    return _LEARNERS[rule](M, eff_mask, **params)


# ------------------------------------------------------------- the hypothesis
# Local import of the predictor base keeps fhew.experts the single owner of the
# Hypothesis hierarchy while this module adds a new leaf.
from fhew.experts import _PredictorHypothesis  # noqa: E402


class LearnerHypothesis(_PredictorHypothesis):
    """A hypothesis that the emitter is a specific learner replayed from the jam log.

    Plugs into the bank exactly like the generator experts: scored by the reduced
    emission on its replayed next-hop distribution. It reads the jammer's committed
    power from a shared :class:`JamLog` to reconstruct the reward feedback the emitter
    received, so it needs no access to the emitter's internals.
    """

    def __init__(self, label: str, channels: ChannelSet, *, rule: str, params: dict,
                 jam_log: JamLog, effect: EffectModel, feedback_mode: str = "spectrum",
                 deny_threshold: float = 0.5, floor: float = 0.005):
        self.rule = rule
        self._params = dict(params)
        self.jam_log = jam_log
        self.effect = effect
        self.feedback_mode = feedback_mode
        self.deny_threshold = float(deny_threshold)
        self.floor = float(floor)          # smoothing so a desynced gap never gives -inf
        self._mask = np.zeros(channels.size, dtype=bool)
        self._mask[channels.effective_indices()] = True
        self._u = self._mask / max(1, self._mask.sum())
        super().__init__(channels=channels, label=label)

    def _reset_model(self) -> None:
        self.learner = make_learner(self.rule, self.M, self._mask, **self._params)
        self._slot = 0

    def observe_clean(self, channel: int | None) -> None:
        t = self._slot
        self._slot += 1
        power = self.jam_log.power_at(t)
        # On a missed / ambiguous slot the chosen arm is unknown. Only when the learner
        # is *peaked* (near-deterministic -- an epsilon-greedy Q or a follower-avoid)
        # impute it with the mode of its current distribution, so the replay stays synced
        # through erasures; a smooth learner (EXP3, Hedge) would be corrupted by a wrong
        # peaked update, so there we hold the state instead.
        ch = channel
        if ch is None:
            dist = self.learner.predict()
            if float(dist.max()) >= 0.4:
                ch = int(np.argmax(dist))
        if ch is not None and power is not None:
            reward = 1.0 - float(self.effect.effect_on(power, int(ch)))
            mask = (power > 1e-12) if self.feedback_mode == "spectrum" else None
            self.learner.update(int(ch), reward, mask)
        self.prior = (1.0 - self.floor) * self.learner.predict() + self.floor * self._u
        self._last_predict = self.prior.copy()

    def _forget_model(self, retain: float) -> None:
        if retain <= 0.0:
            self._reset_model()

    def params(self) -> dict:
        return {"rule": self.rule, **self._params}


# -------------------------------------------------------------- learner emitter
class LearnerEmitter(Generator):
    """Truth-side emitter driven by a :class:`LearnerModel` (reacts to jamming feedback).

    ``next_channel`` accepts an optional :class:`~fhew.evasion.JammingFeedback`, updates
    the learner from it, and samples the next hop from the learner's distribution. Called
    with no feedback it samples from the current distribution (open-loop start). This is
    the adaptive counterpart of the oblivious registry generators, so a learner adversary
    can be drawn as ground truth.
    """

    name = "learner"

    def __init__(self, n_channels: int, *, rule: str = "exp3", params: dict | None = None,
                 seed: int = 0, feedback_mode: str = "spectrum",
                 effect: EffectModel | None = None):
        super().__init__(n_channels)
        self.rule = rule
        self._params = dict(params or {})
        self._seed = int(seed)
        self.feedback_mode = feedback_mode
        self._ch = ChannelSet.of_size(n_channels)
        self._mask = np.zeros(n_channels, dtype=bool)
        self._mask[self._ch.effective_indices()] = True
        self.effect = effect or EffectModel(self._ch)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               rule: str = "exp3", params: dict | None = None, seed: int | None = None,
               feedback_mode: str = "spectrum", effect: EffectModel | None = None):
        rng = rng or np.random.default_rng()
        if seed is None:
            seed = int(rng.integers(0, 2 ** 31 - 1))
        return cls(n_channels, rule=rule, params=params, seed=seed,
                   feedback_mode=feedback_mode, effect=effect)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.learner = make_learner(self.rule, self.n_channels, self._mask, **self._params)
        self._last: Optional[int] = None

    def next_channel(self, feedback: JammingFeedback | None = None) -> int:
        if feedback is not None and self._last is not None:
            reward = 1.0 - float(feedback.effect_on_self)
            mask = feedback.jammed_mask if self.feedback_mode == "spectrum" else None
            self.learner.update(self._last, reward, mask)
        p = self.learner.predict()
        c = int(self._rng.choice(self.n_channels, p=p))
        self._last = c
        return c

    def describe(self) -> dict:
        return {"name": self.name, "rule": self.rule, "learned": True, **self._params}


@register("learner_exp3")
class _Exp3Emitter(LearnerEmitter):
    name = "learner_exp3"

    @classmethod
    def create(cls, n_channels, rng=None, eta: float = 0.08, seed=None, **kw):
        return LearnerEmitter.create(n_channels, rng=rng, rule="exp3",
                                     params={"eta": eta}, seed=seed, **kw)


@register("learner_qlearn")
class _QEmitter(LearnerEmitter):
    name = "learner_qlearn"

    @classmethod
    def create(cls, n_channels, rng=None, alpha: float = 0.3, eps: float = 0.1, seed=None, **kw):
        return LearnerEmitter.create(n_channels, rng=rng, rule="qlearn",
                                     params={"alpha": alpha, "eps": eps}, seed=seed, **kw)


@register("learner_hedge")
class _HedgeEmitter(LearnerEmitter):
    name = "learner_hedge"

    @classmethod
    def create(cls, n_channels, rng=None, eta: float = 0.5, seed=None, **kw):
        return LearnerEmitter.create(n_channels, rng=rng, rule="hedge",
                                     params={"eta": eta}, seed=seed, **kw)


# ------------------------------------------------------------------- the spec
def learner_specs(channels: ChannelSet, jam_log: JamLog, effect: EffectModel, *,
                  feedback_mode: str = "spectrum",
                  eta_grid=(0.02, 0.05, 0.08, 0.15, 0.3),
                  qalpha_grid=(0.1, 0.3, 0.6), qeps_grid=(0.05, 0.2),
                  k_grid=(1, 3, 5), include=("exp3", "exp3ix", "qlearn", "hedge",
                                             "follower_avoid")):
    """Build :class:`LearnerHypothesis` objects over the learner parameter grids.

    Returns a list of ``(label, hypothesis)``; the bank builder consumes the hypotheses
    and the labels report which learner / parameter each is. ``hedge`` and
    ``follower_avoid`` are included only in spectrum feedback mode.
    """
    out = []

    def add(rule, params, label):
        h = LearnerHypothesis(label, channels, rule=rule, params=params, jam_log=jam_log,
                              effect=effect, feedback_mode=feedback_mode)
        out.append((label, h))

    if "exp3" in include:
        for eta in eta_grid:
            add("exp3", {"eta": eta}, f"exp3(eta={eta:g})")
    if "exp3ix" in include:
        for eta in eta_grid:
            add("exp3ix", {"eta": eta}, f"exp3ix(eta={eta:g})")
    if "qlearn" in include:
        for a in qalpha_grid:
            for e in qeps_grid:
                add("qlearn", {"alpha": a, "eps": e}, f"qlearn(a={a:g},e={e:g})")
    if feedback_mode == "spectrum":
        if "hedge" in include:
            for eta in eta_grid:
                add("hedge", {"eta": eta}, f"hedge(eta={eta:g})")
        if "follower_avoid" in include:
            for k in k_grid:
                add("follower_avoid", {"k": k}, f"follower_avoid(k={k})")
    return out


# ------------------------------------------------------------------- the driver
@dataclass
class IdentificationResult:
    """Outcome of a closed-loop learning-rule identification run."""

    declared: bool
    declared_label: str | None
    tau_stop: int | None
    posterior: dict = field(default_factory=dict)
    top_label: str = ""
    true_label: str = ""
    jam_log: JamLog | None = None


def run_learner_identification(emitter: Generator, jammer, bank, jam_log: JamLog,
                               sensor: SensorModel, channels: ChannelSet,
                               effect: EffectModel, rng: np.random.Generator, *,
                               window: int = 160, feedback_mode: str = "spectrum",
                               deny_threshold: float = 0.5,
                               true_label: str = "") -> IdentificationResult:
    """Run a closed loop where a jammer excites the emitter and ``bank`` identifies it.

    ``jammer`` is any object with ``reset()``, ``observe(obs)`` and
    ``plan(obs, rng) -> power`` (see :class:`ReactiveSpotJammer`); it provides the
    *excitation* the learner responds to. ``bank`` is a :class:`fhew.experts.HypothesisBank`
    whose hypotheses include :class:`LearnerHypothesis` objects sharing ``jam_log``. The
    driver records the committed power to ``jam_log`` *before* the bank sees each slot, so
    the learner replays are exact.
    """
    emitter.reset()
    jammer.reset()
    bank.reset()
    jam_log.reset()
    M = channels.size
    power_cur = np.zeros(M, dtype=np.float64)
    c_cur = _emit(emitter, None)
    for t in range(window):
        eff = float(effect.effect_on(power_cur, c_cur))
        denied = eff >= deny_threshold
        jam_log.record(power_cur)                     # record BEFORE the bank sees slot t
        obs = sensor.observe([c_cur], channels, rng, start_slot=t)[0]
        bank.update(obs)
        power_next = np.asarray(jammer.plan(obs, rng), dtype=np.float64)
        mask = (power_cur > 1e-12) if feedback_mode == "spectrum" else None
        fb = JammingFeedback(slot=t, effect_on_self=eff, denied=bool(denied),
                             jammed_mask=mask)
        c_next = _emit(emitter, fb) if t < window - 1 else None
        power_cur = power_next
        c_cur = c_next if c_next is not None else c_cur
    out = bank.output()
    return IdentificationResult(
        declared=out.declared, declared_label=out.declared_label, tau_stop=out.tau_stop,
        posterior={lab: float(p) for lab, p in zip(out.labels, out.posterior)},
        top_label=out.top_label, true_label=true_label, jam_log=jam_log)


def _emit(gen, feedback):
    """Call ``next_channel`` with feedback when the generator accepts it."""
    import inspect

    try:
        n = len(inspect.signature(gen.next_channel).parameters)
    except (TypeError, ValueError):  # pragma: no cover
        n = 0
    return int(gen.next_channel(feedback) if n >= 1 else gen.next_channel())


class ReactiveSpotJammer:
    """A reactive follower jammer: fund the most-recently-observed channel to ``tau``.

    The minimal source of *persistent excitation* for a learner -- it chases wherever the
    emitter was last seen, so the emitter's reward on its current channel keeps changing,
    which is what makes the learning rate observable (Prop. 5). Its power is what the
    learner experts replay from the jam log.
    """

    def __init__(self, channels: ChannelSet, effect: EffectModel, budget: float, *,
                 n_tones: int = 1, decay: float = 0.7):
        self.channels = channels
        self.effect = effect
        self.budget = float(budget)
        self.n_tones = int(n_tones)
        self.decay = float(decay)
        self.reset()

    def reset(self):
        self.occ = np.zeros(self.channels.size)

    def observe(self, obs: Observation):  # pragma: no cover - parity with other jammers
        return None

    def plan(self, obs: Observation, rng=None) -> np.ndarray:
        self.occ *= self.decay
        for d in obs.detections:
            self.occ[d.channel] += 1.0
        power = np.zeros(self.channels.size)
        costs = self.effect.costs()
        chans = np.argsort(self.occ)[::-1][:self.n_tones] if self.occ.any() else []
        remaining = self.budget
        for c in chans:
            pay = min(costs[int(c)], remaining)
            if pay <= 0:
                break
            power[int(c)] = pay
            remaining -= pay
        return power


# ------------------------------------------------------------- identifiability
def replay_loglik_vs_eta(rule: str, channels: ChannelSet, eff_mask: np.ndarray,
                         channels_seq: np.ndarray, jam_log: JamLog, effect: EffectModel,
                         eta: float, *, feedback_mode: str = "spectrum") -> float:
    """Mean per-slot log-probability a learner with ``eta`` assigns to the realised hops.

    The exact (sensor-free) replay likelihood used by the identifiability analysis: the
    learner is advanced on the *true* channel sequence and scored by the probability it
    placed on each realised next hop -- ``(1/(T-1)) sum_t log p_eta(c_{t+1} | c_{1:t})``.
    """
    learner = make_learner(rule, channels.size, eff_mask, eta=eta)
    c = np.asarray(channels_seq, dtype=int)
    ll = 0.0
    n = 0
    for t in range(len(c) - 1):
        p = learner.predict()
        ll += float(np.log(max(p[c[t + 1]], 1e-300)))
        n += 1
        power = jam_log.power_at(t)
        if power is not None:
            r = 1.0 - float(effect.effect_on(power, int(c[t])))
            mask = (power > 1e-12) if feedback_mode == "spectrum" else None
            learner.update(int(c[t]), r, mask)
    return ll / max(n, 1)


def fisher_information_eta(rule: str, channels: ChannelSet, eff_mask: np.ndarray,
                          channels_seq: np.ndarray, jam_log: JamLog, effect: EffectModel,
                          eta: float, *, h: float = 1e-3, feedback_mode: str = "spectrum"
                          ) -> float:
    """Observed Fisher information of ``eta`` (per slot): ``-d^2/deta^2`` of the mean
    replay log-likelihood, by central differences. Positive and bounded away from zero
    means ``eta`` is locally identifiable from this engagement (Prop. 5)."""
    def L(x):
        return replay_loglik_vs_eta(rule, channels, eff_mask, channels_seq, jam_log,
                                    effect, x, feedback_mode=feedback_mode)
    return float(-(L(eta + h) - 2 * L(eta) + L(eta - h)) / (h * h))


def persistent_excitation(jam_log: JamLog, channels: ChannelSet, effect: EffectModel
                          ) -> float:
    """A scalar measure of how exciting the jamming was: the mean over slots of the
    spread (max - min over effective channels) of the per-channel reward ``1 - g``.

    Zero iff every effective channel offered the same reward every slot (no jamming, or
    uniform jamming) -- the degenerate case in which no learner's weights move and ``eta``
    is unidentifiable. The identifiability proposition ties ``fisher_information_eta`` to
    this being bounded away from zero.
    """
    mask = np.zeros(channels.size, dtype=bool)
    mask[channels.effective_indices()] = True
    spreads = []
    for power in jam_log.power:
        g = effect.effect(power)
        r = (1.0 - g)[mask]
        spreads.append(float(r.max() - r.min()))
    return float(np.mean(spreads)) if spreads else 0.0


def build_identification_bank(channels: ChannelSet, horizon: int, sensor: SensorModel,
                              jam_log: JamLog, effect: EffectModel, *,
                              generator_specs=None, feedback_mode: str = "spectrum",
                              learner_kwargs: dict | None = None,
                              stopping: dict | None = None, h0_prior_floor: float = 0.2,
                              extra_learners=None):
    """A :class:`fhew.experts.HypothesisBank` over generator *and* learner hypotheses.

    ``generator_specs`` (default: the conference bank + context-mixing) describe the
    oblivious families; the learner hypotheses are added over their parameter grids
    (:func:`learner_specs`). H_0 stays active, so an emitter that is neither an in-grid
    learner nor an in-bank generator routes to *unknown*. ``extra_learners`` is an
    optional list of further ``(label, hypothesis)`` pairs (e.g. the privacy-aware
    hypotheses of :mod:`fhew.private_learners`), appended after the learner grid; their
    labels are returned with the learner labels.
    """
    from fhew.config import default_bank_specs
    from fhew.experts import (H0Hypothesis, HypothesisBank, HypothesisSpec,
                              build_hypothesis)
    from fhew.likelihood import make_emission
    from fhew.stopping import make_stopping_rule

    if generator_specs is None:
        # the oblivious families only: a universal predictor (context mixing) would
        # absorb any *learnable* emitter and defeat rule identification, so it is left
        # to the prediction mixture, not the identification bank.
        generator_specs = default_bank_specs(channels.size)
    gen_hyps = [build_hypothesis(sp, channels, horizon) for sp in generator_specs]
    gen_labels = [sp.label for sp in generator_specs]
    learners = learner_specs(channels, jam_log, effect, feedback_mode=feedback_mode,
                             **(learner_kwargs or {}))
    learners = list(learners) + list(extra_learners or [])
    learner_labels = [lab for lab, _ in learners]
    learner_hyps = [h for _, h in learners]
    h0 = H0Hypothesis(channels, mode="uniform")
    bank = HypothesisBank(channels, h0, gen_hyps + learner_hyps,
                          emission=make_emission(sensor=sensor, kind="sensor_aware"),
                          stopping=make_stopping_rule(**(stopping or {"kind": "msprt",
                                                                      "delta": 0.05})),
                          h0_floor=h0_prior_floor)
    bank.labels[1:1 + len(gen_labels)] = gen_labels
    bank.labels[1 + len(gen_labels):] = learner_labels
    return bank, gen_labels, learner_labels

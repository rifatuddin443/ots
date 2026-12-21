"""Differentially private adaptive hoppers, and the jammer's best attack on them.

:mod:`fhew.learners` shows that a *non-private* adaptive hopper (EXP3, Exp3-IX, Hedge)
is identifiable from the passive stream once the jammer excites it (``exp39``,
Proposition 5): its next-hop law is a deterministic function of the losses the jammer
inflicted, so the jammer replays it exactly from its own power log. A keyed CSPRNG
protects an *oblivious* hopper (Theorem 3), but it cannot protect an *adaptive* one --
the CSPRNG hides the individual draws, not how the sampling law moves in response to
jamming, and that response is what the replay reads.

This module gives the adaptive hopper the analogous protection. The hopper privatises
its own feedback before learning from it (**input perturbation**, the local Laplace
mechanism): every loss entry it observes -- one (slot, channel) cell of the sensed
jammed band for Hedge, the slot's reward for EXP3 / Exp3-IX -- is released as
``loss + Laplace(sensitivity / eps)`` and only the released value ever reaches the
learner. Everything downstream (weights, sampling law, chosen channels) is
post-processing, so

* the hopper's whole action sequence is ``eps``-differentially private with respect
  to any single loss entry, and ``k * eps`` for a probe that changes ``k`` entries
  (group privacy) -- :func:`group_epsilon`;
* any jammer, however it processes the hopper's channels, gains at most
  ``KL <= (k eps)^2 / 2`` nats (pure DP => zCDP, Bun & Steinke 2016) and total-variation
  ``tanh(k eps / 2)`` of distinguishing power about whether a ``k``-entry probe
  happened -- :func:`kl_bound`, :func:`tv_bound`; the lossy sensor only shrinks these
  further (data processing; Proposition 4).

The jammer side is the strongest attack we can build, not a strawman. It knows the
mechanism (Kerckhoffs) and the jam log, but not the hopper's Laplace draws: a
privacy-aware hypothesis ``(rule, eta, eps)`` marginalises that unknown noise and plugs
into the same identification bank, scored by the same detection-level likelihood, with
``H_0`` still active. For Hedge the noise enters the logits additively as a random walk,
so :class:`PrivateHedgeGaussianHypothesis` tracks it with a Gaussian (Laplace-
approximation) filter; a particle filter (:class:`PrivateLearnerHypothesis`) covers
EXP3 / Exp3-IX, whose noise is importance-weighted and clipped, and is far less
efficient in the ``M``-dimensional noise space. Both reduce exactly to the non-private
replay at ``eps = inf``.

What ``exp42`` finds is a **negative result** (Proposition 8):

* *Privacy of the losses is not secrecy of the learner.* The losses are the jammer's
  own power plus interference it senses, so the jammer already knows them; DP hides
  nothing it needs. The privacy-aware bank recovers the rule, the rate and ``eps``.
* *Scale confounding.* Without excitation a private Hedge hopper's law depends on
  ``(eta, eps)`` only through ``eta / eps`` (exactly, under common random numbers);
  excitation breaks the tie.
* *Evasion is capped, and the hopper gets sticky.* A jam can raise the chance of
  leaving the current channel by at most ``e^eps`` over the spontaneous switching rate.
  Input-perturbation noise accumulates as a random walk, so the private hopper turns
  into a perturbed leader whose spontaneous switching rate falls toward zero: it sits
  on one channel, which is exactly what a follower jammer exploits. Strong input
  perturbation is worse than not learning at all.

The privacy plain Hedge already has from fresh sampling (:func:`hedge_sampling_epsilon`)
is the alternative; at small ``eta`` it gives a usable window-level guarantee without the
random walk.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.evasion import JammingFeedback
from fhew.experts import _PredictorHypothesis
from fhew.learners import (Exp3IXLearner, Exp3Learner, HedgeLearner, JamLog,
                           build_identification_bank, register_learner)
from fhew.sensor import SensorModel

#: base rules that have a private (input-perturbed) version
PRIVATE_BASE_RULES = ("hedge", "exp3", "exp3ix")


# ------------------------------------------------------------ privacy accounting
def noise_scale(eps: float | None, sensitivity: float = 1.0) -> float:
    """Laplace scale ``sensitivity / eps``; ``0`` for ``eps`` in ``{None, inf}`` (no privacy)."""
    if eps is None or not np.isfinite(eps):
        return 0.0
    if eps <= 0:
        raise ValueError("eps must be positive")
    return float(sensitivity) / float(eps)


def group_epsilon(eps: float, k: int = 1) -> float:
    """Privacy loss of a probe that changes ``k`` loss entries (group privacy): ``k * eps``."""
    return float(k) * float(eps)


def kl_bound(eps: float, k: int = 1) -> float:
    """Max KL (nats) between the hopper's action laws with / without a ``k``-entry probe.

    ``eps``-DP implies ``eps^2/2``-zero-concentrated DP (Bun & Steinke 2016, Prop. 3.3),
    whose Renyi divergences of every order ``alpha > 1`` are at most ``alpha eps^2 / 2``;
    letting ``alpha -> 1`` gives ``KL <= eps^2 / 2``. Group privacy replaces ``eps`` by
    ``k eps``.
    """
    return 0.5 * group_epsilon(eps, k) ** 2


def hedge_sampling_epsilon(eta: float, T: int, delta: float = 1e-5,
                           sensitivity: float = 1.0) -> float:
    """The privacy plain Hedge already has from its *fresh sampling* over ``T`` slots.

    One Hedge draw is the exponential mechanism on the cumulative loss, so it is
    ``eps0 = 2 eta sensitivity``-DP in one loss entry; the entry influences every later
    draw, so ``T`` draws compose. Returns the smaller of basic composition ``T eps0`` and
    advanced composition ``eps0 sqrt(2 T ln(1/delta)) + T eps0 (e^{eps0} - 1)`` (Dwork,
    Rothblum & Vadhan 2010), i.e. an ``(eps, delta)`` guarantee for the window -- the
    yardstick ``exp42`` compares input perturbation against.
    """
    e0 = 2.0 * float(eta) * float(sensitivity)
    basic = T * e0
    adv = e0 * np.sqrt(2.0 * T * np.log(1.0 / delta)) + T * e0 * np.expm1(e0)
    return float(min(basic, adv))


def evasion_check(eta: float, eps: float | None, *, M: int = 16, t0: int = 100,
                  n_paths: int = 4000, n_tones: int = 3, seed: int = 0) -> dict:
    """Measure Proposition 8 (c) on the private Hedge hopper: a jam caps the escape.

    ``n_paths`` independent hoppers (private Hedge, rate ``eta``, budget ``eps``) face the
    same oblivious random ``n_tones``-tone jamming for ``t0`` slots. At slot ``t0`` each
    sits on its sampled channel ``c``; in one world the jammer also hits ``c`` that slot
    (one extra loss entry), in the other it does not -- same noise, same history. Returns
    the marginal switching probabilities ``P(c_{t0+1} != c | jam)`` and ``| no jam)``,
    their ratio (DP bounds it by ``e^eps``), and the stickiness ``P(stay | no jam)``.
    """
    rng = np.random.default_rng(seed)
    s = noise_scale(eps)
    logw = np.zeros((n_paths, M))
    jam = np.zeros((t0 + 1, M))
    for t in range(t0 + 1):
        jam[t, rng.choice(M, n_tones, replace=False)] = 1.0

    def soft(z):
        z = z - z.max(axis=1, keepdims=True)
        w = np.exp(z)
        return w / w.sum(axis=1, keepdims=True)

    for t in range(t0):
        z = rng.laplace(0.0, 1.0, size=(n_paths, M)) if s > 0 else 0.0
        logw -= eta * (jam[t] + s * z)
    p = soft(logw)
    u = rng.random(n_paths)
    c = np.minimum((np.cumsum(p, axis=1) < u[:, None]).sum(axis=1), M - 1)
    z = rng.laplace(0.0, 1.0, size=(n_paths, M)) if s > 0 else np.zeros((n_paths, M))
    rows = np.arange(n_paths)
    out = {}
    for world, hit in (("jam", 1.0), ("no_jam", 0.0)):
        loss = np.tile(jam[t0], (n_paths, 1))
        loss[rows, c] = hit
        p1 = soft(logw - eta * (loss + s * z))
        out[world] = float(np.mean(1.0 - p1[rows, c]))
    ratio = out["jam"] / max(out["no_jam"], 1e-300)
    return {"eps": None if eps is None or not np.isfinite(eps) else float(eps),
            "eta": float(eta), "t0": int(t0), "p_switch_jam": out["jam"],
            "p_switch_no_jam": out["no_jam"], "ratio": float(ratio),
            "bound": float(np.exp(eps)) if eps is not None and np.isfinite(eps) else None,
            "stickiness": 1.0 - out["no_jam"]}


def tv_bound(eps: float, k: int = 1) -> float:
    """Max total-variation distance: ``(e^{k eps} - 1) / (e^{k eps} + 1) = tanh(k eps / 2)``.

    The hypothesis-testing view of ``eps``-DP: any test has
    ``alpha + e^eps beta >= 1`` and ``beta + e^eps alpha >= 1``, so
    ``1 - alpha - beta <= tanh(eps / 2)``.
    """
    return float(np.tanh(group_epsilon(eps, k) / 2.0))


# --------------------------------------------------------------- private learners
class _PrivateFeedbackMixin:
    """Laplace input perturbation of the learner's feedback.

    The noise generator is seeded and re-seeded on :meth:`reset`, so a hopper's run is
    reproducible; the jammer never sees the seed (its hypotheses marginalise the noise).
    Unit Laplace draws are scaled by ``noise_scale`` so runs at different ``eps`` share
    common random numbers.
    """

    def _init_privacy(self, eps, sensitivity, clip, noise_seed):
        self.eps = float("inf") if eps is None else float(eps)
        self.sensitivity = float(sensitivity)
        self.clip = None if clip is None else float(clip)
        self.noise_seed = int(noise_seed)
        self.scale = noise_scale(self.eps, self.sensitivity)

    def _reset_noise(self):
        self._noise_rng = np.random.default_rng(self.noise_seed)

    def _privatise(self, x):
        x = np.asarray(x, dtype=np.float64)
        if self.scale > 0:
            x = x + self.scale * self._noise_rng.laplace(0.0, 1.0, size=x.shape)
        if self.clip is not None:                    # post-processing: keeps the guarantee
            x = np.clip(x, -self.clip, 1.0 + self.clip)
        return x

    def privacy_params(self) -> dict:
        return {"eps": self.eps, "sensitivity": self.sensitivity, "clip": self.clip}


@register_learner
class PrivateHedgeLearner(_PrivateFeedbackMixin, HedgeLearner):
    """Hedge on the privatised sensed jammed band (one Laplace draw per channel per slot).

    Each (slot, channel) loss entry is ``eps``-DP; a probe that changes the jammed band
    on ``k`` channels costs ``k * eps``. No clipping by default, so the law keeps the
    exact ``eta / eps`` scale structure of Proposition 8 (b).
    """

    name = "dp_hedge"

    def __init__(self, M, eff_mask, *, eta: float = 0.5, eps: float | None = 1.0,
                 sensitivity: float = 1.0, clip: float | None = None, noise_seed: int = 0):
        self._init_privacy(eps, sensitivity, clip, noise_seed)
        super().__init__(M, eff_mask, eta=eta)

    def reset(self):
        super().reset()
        self._reset_noise()

    def update(self, channel, reward, jammed_mask=None):
        if jammed_mask is None:
            return
        loss = self._privatise(np.asarray(jammed_mask, dtype=np.float64))
        self.logw -= self.eta * loss
        self.logw -= self.logw.max()

    def params(self):
        return {"eta": self.eta, **self.privacy_params()}


@register_learner
class PrivateExp3Learner(_PrivateFeedbackMixin, Exp3Learner):
    """EXP3 on the privatised reward (Tossou & Dimitrakakis 2017-style input perturbation).

    The noisy reward is clipped to ``[-clip, 1 + clip]`` (post-processing) before the
    importance weighting, which otherwise amplifies the Laplace tail by ``1 / p``.
    """

    name = "dp_exp3"

    def __init__(self, M, eff_mask, *, eta: float = 0.08, gamma: float = 0.07,
                 eps: float | None = 1.0, sensitivity: float = 1.0, clip: float | None = 1.0,
                 noise_seed: int = 0):
        self._init_privacy(eps, sensitivity, clip, noise_seed)
        super().__init__(M, eff_mask, eta=eta, gamma=gamma)

    def reset(self):
        super().reset()
        self._reset_noise()

    def update(self, channel, reward, jammed_mask=None):
        p = self.predict()
        a = int(channel)
        if not self.mask[a]:
            return
        r = float(self._privatise(float(reward)))
        self.logw[a] += self.eta * (r / max(p[a], 1e-12)) / self.k
        self.logw -= self.logw.max()

    def params(self):
        return {"eta": self.eta, "gamma": self.gamma, **self.privacy_params()}


@register_learner
class PrivateExp3IXLearner(_PrivateFeedbackMixin, Exp3IXLearner):
    """Exp3-IX on the privatised reward (clipped, as for :class:`PrivateExp3Learner`)."""

    name = "dp_exp3ix"

    def __init__(self, M, eff_mask, *, eta: float = 0.1, gamma_ix: float | None = None,
                 eps: float | None = 1.0, sensitivity: float = 1.0, clip: float | None = 1.0,
                 noise_seed: int = 0):
        self._init_privacy(eps, sensitivity, clip, noise_seed)
        super().__init__(M, eff_mask, eta=eta, gamma_ix=gamma_ix)

    def reset(self):
        super().reset()
        self._reset_noise()

    def update(self, channel, reward, jammed_mask=None):
        p = self.predict()
        a = int(channel)
        if not self.mask[a]:
            return
        loss = 1.0 - float(self._privatise(float(reward)))
        self.logw[a] -= self.eta * loss / (p[a] + self.gamma_ix)
        self.logw -= self.logw.max()

    def params(self):
        return {"eta": self.eta, "gamma_ix": self.gamma_ix, **self.privacy_params()}


# ---------------------------------------------------- the privacy-aware hypothesis
class PrivateLearnerHypothesis(_PredictorHypothesis):
    """"The emitter is a private ``rule`` with rate ``eta`` and budget ``eps``" -- noise unknown.

    The strongest jammer: it knows the mechanism and the jam log, but not the hopper's
    Laplace draws. It carries ``n_particles`` copies of the learner, each advanced with
    its own noise, weights them by the detection-level likelihood of every slot, and
    scores the bank with the weighted mixture -- a sequential Monte Carlo estimate of the
    marginal likelihood, so the bank's posterior over ``(rule, eta, eps)`` stays a
    (particle-approximate) Bayes posterior.

    Gap handling mirrors :class:`fhew.learners.LearnerHypothesis` exactly (hold the state
    on a missed slot, impute the mode when a particle's law is peaked), so at
    ``eps = inf`` with one particle it reproduces the non-private replay.
    """

    def __init__(self, label: str, channels: ChannelSet, *, rule: str, params: dict,
                 jam_log: JamLog, effect: EffectModel, feedback_mode: str = "spectrum",
                 n_particles: int = 48, seed: int = 0, floor: float = 0.005,
                 ess_frac: float = 0.5, impute_peak: float = 0.4):
        if rule not in PRIVATE_BASE_RULES:
            raise ValueError(f"no private version of '{rule}'; have {PRIVATE_BASE_RULES}")
        self.rule = rule
        self._params = dict(params)
        self.eta = float(params["eta"])
        self.eps = float(params.get("eps", float("inf")) or float("inf"))
        self.sensitivity = float(params.get("sensitivity", 1.0))
        default_clip = None if rule == "hedge" else 1.0
        self.clip = params.get("clip", default_clip)
        self.gamma = float(np.clip(params.get("gamma", 0.07), 0.0, 1.0))
        gi = params.get("gamma_ix")
        self.gamma_ix = float(self.eta / 2 if gi is None else gi)
        self.scale = noise_scale(self.eps, self.sensitivity)
        self.jam_log = jam_log
        self.effect = effect
        self.feedback_mode = feedback_mode
        self.N = int(n_particles)
        self.seed = int(seed)
        self.floor = float(floor)
        self.ess_frac = float(ess_frac)
        self.impute_peak = float(impute_peak)
        self._mask = np.zeros(channels.size, dtype=bool)
        self._mask[channels.effective_indices()] = True
        self._k = int(self._mask.sum())
        self._u = self._mask / max(1, self._k)
        super().__init__(channels=channels, label=label)

    # ---- particle machinery ----
    def _reset_model(self) -> None:
        self.logw = np.zeros((self.N, self.M))
        self.logwts = np.full(self.N, -np.log(self.N))
        self._noise_rng = np.random.default_rng(self.seed)
        self._resample_rng = np.random.default_rng(self.seed + 7919)
        self._slot = 0
        self._log_e = None
        self.n_resamples = 0

    def _softmax_rows(self, logw: np.ndarray) -> np.ndarray:
        z = np.where(self._mask, logw, -np.inf)
        z = z - z.max(axis=1, keepdims=True)
        w = np.where(self._mask, np.exp(z), 0.0)
        return w / w.sum(axis=1, keepdims=True)

    def particle_predictive(self) -> np.ndarray:
        """Each particle's next-hop law, ``(N, M)`` -- the learner's ``predict()``, vectorised."""
        p = self._softmax_rows(self.logw)
        if self.rule == "exp3":
            p = (1.0 - self.gamma) * p + self.gamma * self._u
        return p

    def particle_weights(self) -> np.ndarray:
        w = np.exp(self.logwts - self.logwts.max())
        return w / w.sum()

    def ess(self) -> float:
        w = self.particle_weights()
        return float(1.0 / np.sum(w * w))

    def _privatise(self, x: np.ndarray) -> np.ndarray:
        if self.scale > 0:
            x = x + self.scale * self._noise_rng.laplace(0.0, 1.0, size=x.shape)
        if self.clip is not None:
            x = np.clip(x, -float(self.clip), 1.0 + float(self.clip))
        return x

    def _resample(self) -> None:
        w = self.particle_weights()
        u = (self._resample_rng.random() + np.arange(self.N)) / self.N   # systematic
        idx = np.minimum(np.searchsorted(np.cumsum(w), u), self.N - 1)
        self.logw = self.logw[idx].copy()
        self.logwts = np.full(self.N, -np.log(self.N))
        self.n_resamples += 1

    # ---- the prequential hooks ----
    def step(self, log_emission: np.ndarray):
        self._log_e = np.asarray(log_emission, dtype=np.float64)
        return super().step(log_emission)

    def observe_clean(self, channel: int | None) -> None:
        t = self._slot
        self._slot += 1
        P = self.particle_predictive()                       # the law used for slot t
        if self._log_e is not None:                          # 1. weight by slot t's evidence
            m = float(self._log_e.max())
            e = np.exp(self._log_e - m)
            Pf = (1.0 - self.floor) * P + self.floor * self._u
            lik = Pf @ e
            self.logwts = self.logwts + np.log(np.maximum(lik, np.finfo(float).tiny))
            self.logwts -= self.logwts.max()
        if self.ess() < self.ess_frac * self.N:              # 2. resample on degeneracy
            self._resample()
            P = self.particle_predictive()
        power = self.jam_log.power_at(t)
        if power is not None:                                # 3. advance each particle
            if channel is not None:
                ch = np.full(self.N, int(channel))
            else:                                            # gap: impute only peaked laws
                peaked = P.max(axis=1) >= self.impute_peak
                ch = np.where(peaked, P.argmax(axis=1), -1)
            act = ch >= 0
            if self.rule == "hedge":
                if self.feedback_mode == "spectrum" and act.any():
                    jm = (np.asarray(power) > 1e-12).astype(np.float64)
                    loss = self._privatise(np.tile(jm, (self.N, 1)))
                    self.logw[act] -= self.eta * loss[act]
            else:
                g = self.effect.effect(power)
                rows = np.flatnonzero(act)
                rows = rows[self._mask[ch[rows]]]
                r = self._privatise(1.0 - g[np.maximum(ch, 0)])  # one draw per particle
                if rows.size:
                    a = ch[rows]
                    pa = P[rows, a]
                    if self.rule == "exp3":
                        self.logw[rows, a] += self.eta * (r[rows] / np.maximum(pa, 1e-12)) / self._k
                    else:                                    # exp3ix
                        self.logw[rows, a] -= self.eta * (1.0 - r[rows]) / (pa + self.gamma_ix)
            self.logw -= self.logw.max(axis=1, keepdims=True)
        mix = self.particle_weights() @ self.particle_predictive()   # 4. next-hop predictive
        self.prior = (1.0 - self.floor) * mix + self.floor * self._u
        self._last_predict = self.prior.copy()

    def _forget_model(self, retain: float) -> None:
        if retain <= 0.0:
            self._reset_model()

    @property
    def n_particles(self) -> int:
        return self.N

    def params(self) -> dict:
        return {"rule": f"dp_{self.rule}", **self._params}


class PrivateHedgeGaussianHypothesis(_PredictorHypothesis):
    """Private Hedge ``(eta, eps)`` tracked by a Gaussian (Laplace-approximation) filter.

    For private Hedge the noise enters the logits *additively*:
    ``p_t = softmax(-eta (L_{t-1} + y_{t-1}))`` with ``L`` the cumulative sensed loss (the
    jammer knows it: it is its own power plus the interference it senses) and ``y`` the
    hopper's cumulative Laplace noise, a random walk with per-step variance ``2 s^2``
    (``s = sensitivity / eps``) on every channel. The jammer's posterior over ``y`` is
    kept as a Gaussian ``N(m, P)`` -- the random walk is Gaussian-approximated (a sum of
    Laplace steps), and each slot's evidence is folded in with one Newton step on
    ``log sum_c p_c(y) e_c`` (``e`` the slot's detection-level emission, so missed /
    false-alarm slots are handled exactly as soft evidence rather than by a gap rule).

    That is far more efficient than a particle filter in the ``M``-dimensional noise
    space (``exp42`` documents the comparison), so it is the privacy-aware Hedge
    hypothesis used by the Kerckhoffs jammer. The predictive is the posterior mean of the
    softmax, by Monte Carlo with fixed standard-normal draws (common random numbers). At
    ``eps = inf`` it is the exact Hedge replay that updates on every slot.
    """

    def __init__(self, label: str, channels: ChannelSet, *, params: dict, jam_log: JamLog,
                 effect: EffectModel | None = None, feedback_mode: str = "spectrum",
                 n_mc: int = 256, seed: int = 0, floor: float = 0.005):
        self.rule = "hedge"
        self._params = dict(params)
        self.eta = float(params["eta"])
        eps = params.get("eps", float("inf"))
        self.eps = float("inf") if eps is None else float(eps)
        self.sensitivity = float(params.get("sensitivity", 1.0))
        self.scale = noise_scale(self.eps, self.sensitivity)
        self.q = 2.0 * self.scale ** 2                       # per-step variance of y
        self.jam_log = jam_log
        self.feedback_mode = feedback_mode
        self.floor = float(floor)
        self.n_mc = int(n_mc)
        self.seed = int(seed)
        self._mask = np.zeros(channels.size, dtype=bool)
        self._mask[channels.effective_indices()] = True
        self._idx = np.flatnonzero(self._mask)
        self._u = self._mask / max(1, self._mask.sum())
        k = self._idx.size
        self._xi = np.random.default_rng(self.seed).standard_normal((self.n_mc, k))
        super().__init__(channels=channels, label=label)

    def _reset_model(self) -> None:
        k = self._idx.size
        self.L = np.zeros(k)                 # cumulative known loss on effective channels
        self.m = np.zeros(k)                 # posterior mean of the cumulative noise y
        self.P = np.zeros((k, k))            # posterior covariance of y
        self._slot = 0
        self._log_e = None

    def _pi(self, y: np.ndarray) -> np.ndarray:
        z = -self.eta * (self.L + y)
        z = z - z.max(axis=-1, keepdims=True)
        w = np.exp(z)
        return w / w.sum(axis=-1, keepdims=True)

    def _predictive_eff(self) -> np.ndarray:
        if self.q == 0.0 or not np.any(self.P):
            return self._pi(self.m)
        P = 0.5 * (self.P + self.P.T)
        # Cholesky, not an eigendecomposition: P is near-isotropic, so its eigenvectors
        # are not unique and the fixed draws would be rotated differently for different
        # (eta, eps); the Cholesky factor is unique and scales exactly (chol(P/c^2) =
        # chol(P)/c), which is what makes the eta/eps ridge exact under common draws.
        try:
            R = np.linalg.cholesky(P)                         # P = R R^T
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(P)
            R = V * np.sqrt(np.clip(w, 0.0, None))
        ys = self.m + self._xi @ R.T
        return self._pi(ys).mean(axis=0)

    def step(self, log_emission: np.ndarray):
        self._log_e = np.asarray(log_emission, dtype=np.float64)
        return super().step(log_emission)

    def observe_clean(self, channel: int | None) -> None:
        t = self._slot
        self._slot += 1
        if self._log_e is not None and self.q > 0.0:          # 1. measurement update
            le = self._log_e[self._idx]
            e = np.exp(le - le.max())
            e = (1.0 - self.floor) * e + self.floor * e.mean()  # the bank's floor, in effect
            pi = self._pi(self.m)
            rho = pi * e
            rho = rho / rho.sum()
            g = -self.eta * (rho - pi)                        # grad of log sum_c pi_c e_c
            H = self.eta ** 2 * ((np.diag(rho) - np.outer(rho, rho))
                                 - (np.diag(pi) - np.outer(pi, pi)))
            wv, V = np.linalg.eigh(0.5 * (H + H.T))
            F = (V * np.clip(-wv, 0.0, None)) @ V.T           # PSD curvature (Gauss-Newton)
            k = self._idx.size
            Pn = np.linalg.solve(np.eye(k) + self.P @ F, self.P)
            self.m = self.m + Pn @ g
            self.P = 0.5 * (Pn + Pn.T)
        power = self.jam_log.power_at(t)                      # 2. time update
        if power is not None and self.feedback_mode == "spectrum":
            self.L = self.L + (np.asarray(power) > 1e-12)[self._idx].astype(np.float64)
            self.L -= self.L.min()                            # softmax-invariant shift
            self.m -= self.m.mean()                           # (keeps both bounded)
            if self.q > 0.0:
                self.P = self.P + self.q * np.eye(self._idx.size)
        full = np.zeros(self.M)                               # 3. next-hop predictive
        full[self._idx] = self._predictive_eff()
        self.prior = (1.0 - self.floor) * full + self.floor * self._u
        self._last_predict = self.prior.copy()

    def _forget_model(self, retain: float) -> None:
        if retain <= 0.0:
            self._reset_model()

    def params(self) -> dict:
        return {"rule": "dp_hedge", **self._params}


def private_label(rule: str, eta: float, eps: float) -> str:
    return f"dp_{rule}(eta={eta:g},eps={eps:g})"


def parse_label(label: str | None) -> dict:
    """``'dp_hedge(eta=0.15,eps=1)' -> {'family': 'dp_hedge', 'base': 'hedge', 'eta': 0.15,
    'eps': 1.0, 'private': True}``; generator / ``H_0`` labels parse to their family."""
    if label in (None, "H0", "unknown"):
        return {"family": "unknown", "base": "unknown", "private": False}
    fam, _, rest = label.partition("(")
    out = {"family": fam, "base": fam[3:] if fam.startswith("dp_") else fam,
           "private": fam.startswith("dp_")}
    for kv in rest.rstrip(")").split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                out[k.strip()] = v
    return out


def private_learner_specs(channels: ChannelSet, jam_log: JamLog, effect: EffectModel, *,
                          feedback_mode: str = "spectrum", rules=("hedge",),
                          eta_grid=(0.05, 0.08, 0.15, 0.3),
                          eps_grid=(0.3, 1.0, 3.0, 10.0, float("inf")), n_particles: int = 64,
                          hedge_inference: str = "gaussian", n_mc: int = 256,
                          seed: int = 0, grid=None):
    """Privacy-aware hypotheses over ``rules x eta_grid x eps_grid`` (or an explicit
    ``grid`` of ``(rule, eta, eps)`` triples). ``eps = inf`` in the grid is the exact
    non-private replay, updated on every slot (Hedge's update does not depend on the
    hopper's own channel, so it needs no gap rule).

    Private Hedge is tracked by :class:`PrivateHedgeGaussianHypothesis` (default) or by
    the particle filter (``hedge_inference="particle"``); private EXP3 / Exp3-IX, whose
    noise is importance-weighted and clipped, by :class:`PrivateLearnerHypothesis`. All
    share ``seed`` -- common random numbers across hypotheses, which keeps their
    comparison low-variance and makes the ``eta / eps`` invariance of Proposition 8 (b)
    hold exactly, not just in law."""
    if grid is None:
        grid = [(r, e, p) for r in rules for e in eta_grid for p in eps_grid]
    out = []
    for rule, eta, eps in grid:
        if rule == "hedge" and feedback_mode != "spectrum":
            continue
        label = private_label(rule, eta, eps)
        params = {"eta": eta, "eps": eps}
        if rule == "hedge" and hedge_inference == "gaussian":
            h = PrivateHedgeGaussianHypothesis(label, channels, params=params,
                                               jam_log=jam_log, effect=effect,
                                               feedback_mode=feedback_mode, n_mc=n_mc,
                                               seed=seed)
        else:
            h = PrivateLearnerHypothesis(label, channels, rule=rule, params=params,
                                         jam_log=jam_log, effect=effect,
                                         feedback_mode=feedback_mode,
                                         n_particles=n_particles, seed=seed)
        out.append((label, h))
    return out


def build_private_identification_bank(channels: ChannelSet, horizon: int,
                                      sensor: SensorModel, jam_log: JamLog,
                                      effect: EffectModel, *, dp_aware: bool = True,
                                      private_kwargs: dict | None = None, **kw):
    """The ``exp39`` identification bank, plus privacy-aware hypotheses when ``dp_aware``.

    ``dp_aware=False`` is the *naive* jammer of ``exp39`` (it only knows non-private
    learners); ``dp_aware=True`` is the Kerckhoffs jammer that also hypothesises private
    learners and marginalises their noise.
    """
    extra = (private_learner_specs(channels, jam_log, effect, **(private_kwargs or {}))
             if dp_aware else [])
    return build_identification_bank(channels, horizon, sensor, jam_log, effect,
                                     extra_learners=extra, **kw)


# --------------------------------------------------------------------- jammers
class BankPredictiveJammer:
    """Fund the ``n_tones`` most likely next channels under the identification bank.

    The jammer that *uses* an identification: once the bank's posterior concentrates on a
    learner (and, for a private one, its filter on the hopper's noise state), its
    posterior-weighted next-hop law is the jammer's forecast. The driver updates the bank
    before calling :meth:`plan`, so the forecast is for the slot being planned.
    """

    def __init__(self, bank, channels: ChannelSet, effect: EffectModel, budget: float, *,
                 n_tones: int = 3):
        self.bank = bank
        self.channels = channels
        self.effect = effect
        self.budget = float(budget)
        self.n_tones = int(n_tones)

    def reset(self):
        pass

    def observe(self, obs):  # pragma: no cover - parity with other jammers
        return None

    def plan(self, obs, rng=None) -> np.ndarray:
        p = self.bank.predict()
        power = np.zeros(self.channels.size)
        costs = self.effect.costs()
        remaining = self.budget
        for c in np.argsort(p)[::-1][:self.n_tones]:
            pay = min(costs[int(c)], remaining)
            if pay <= 0:
                break
            power[int(c)] = pay
            remaining -= pay
        return power


# --------------------------------------------------------------------- driver
@dataclass
class EngagementResult:
    """One closed-loop engagement: what the bank concluded and what the hopper got through."""

    top_label: str
    declared_label: str | None
    tau_stop: int | None
    posterior: dict
    success_rate: float          # slots whose total effect stayed below the deny threshold
    jammer_denial: float         # slots denied by the jammer's own power
    interference_hits: float     # slots spent on a statically interfered channel
    kappa: float                 # the bank's final predictability score
    forecast_gain: float         # mean log(M * p_hat(c_t)): nats/slot the forecast beats uniform
    top3_hit: float              # fraction of slots whose true channel was in the top-3 forecast
    jam_log: JamLog = field(repr=False, default=None)


def run_private_engagement(emitter, jammer, bank, jam_log: JamLog, sensor: SensorModel,
                           channels: ChannelSet, effect: EffectModel,
                           rng: np.random.Generator, *, window: int = 200,
                           interference: np.ndarray | None = None,
                           deny_threshold: float = 0.5, feedback_mode: str = "spectrum"
                           ) -> EngagementResult:
    """Closed loop of :func:`fhew.learners.run_learner_identification`, plus a static
    interferer and per-slot throughput accounting.

    ``interference`` is a fixed power vector (partial-band interference) present every
    slot -- the reason an adaptive hopper learns at all; uniform hopping keeps landing on
    it. The jammer senses it, so the jam log records the *total* power (interference plus
    the jammer's plan), and the hopper's reward and jammed band are computed from the
    same total.
    """
    from fhew.learners import _emit

    emitter.reset()
    jammer.reset()
    bank.reset()
    jam_log.reset()
    M = channels.size
    interf = np.zeros(M) if interference is None else np.asarray(interference, float)
    bad = interf > 1e-12
    jam_cur = np.zeros(M)
    c_cur = _emit(emitter, None)
    ok = jd = ih = 0
    gain = hit = 0.0
    for t in range(window):
        p_hat = bank.predict()                           # the forecast for slot t
        gain += float(np.log(max(M * p_hat[c_cur], 1e-300)))
        hit += float(c_cur in np.argsort(p_hat)[::-1][:3])
        total = jam_cur + interf
        eff = float(effect.effect_on(total, c_cur))
        denied = eff >= deny_threshold
        ok += int(not denied)
        jd += int(float(effect.effect_on(jam_cur, c_cur)) >= deny_threshold)
        ih += int(bad[c_cur])
        jam_log.record(total)
        obs = sensor.observe([c_cur], channels, rng, start_slot=t)[0]
        bank.update(obs)
        jam_next = np.asarray(jammer.plan(obs, rng), dtype=np.float64)
        mask = (total > 1e-12) if feedback_mode == "spectrum" else None
        fb = JammingFeedback(slot=t, effect_on_self=eff, denied=bool(denied), jammed_mask=mask)
        c_next = _emit(emitter, fb) if t < window - 1 else None
        jam_cur = jam_next
        c_cur = c_next if c_next is not None else c_cur
    out = bank.output()
    return EngagementResult(
        top_label=out.top_label, declared_label=out.declared_label, tau_stop=out.tau_stop,
        posterior={lab: float(p) for lab, p in zip(out.labels, out.posterior)},
        success_rate=ok / window, jammer_denial=jd / window, interference_hits=ih / window,
        kappa=float(out.kappa), forecast_gain=gain / window, top3_hit=hit / window,
        jam_log=jam_log)


class UniformHopper:
    """The non-adaptive baseline: uniform hopping from a keyed generator (Theorem 3)."""

    name = "uniform"

    def __init__(self, n_channels: int, seed: int = 0):
        self.n_channels = int(n_channels)
        self._seed = int(seed)
        self.reset()

    def reset(self):
        self._rng = np.random.default_rng(self._seed)

    def next_channel(self, feedback=None) -> int:
        return int(self._rng.integers(0, self.n_channels))

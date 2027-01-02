"""Published RL / deep-RL frequency-hopping schemes, re-implemented to test OTS against.

``exp33`` tests OTS against the learned hoppers this codebase designed for itself
(a linear PPO hopper, a DQN over a hot map, an EXP3 bandit). A reviewer will ask the
obvious follow-up: *what about the hoppers the anti-jamming literature actually
publishes?* This module re-implements them from their papers, at the channel level
(the level OTS observes), so OTS can be scored on the emitters a fielded RL-based
FH radio would run. Every scheme keeps its paper's MDP -- state, action set, reward
and exploration rule -- and the docstring of each class lists where it departs from
the paper and why.

Hoppers (truth side, :class:`~fhew.rl.env.HopperPolicy`):

* :class:`WAHQLHopper` / :class:`WAHDQNHopper` -- Qi, Zhang, Qi and Peng, "Deep
  reinforcement learning based hopping strategy for wideband anti-jamming wireless
  communications", IEEE TVT 73(3), 2024 (WAH-QL and WAH-DQN). State ``(n, x)``: the
  channel just used and whether it was jammed; action: the next channel; reward
  eq. (4): ``G - L*1[jammed] - H*1[hopped]``.
* :class:`ParamQHopper` -- Zhang, Zhao and Zheng, "Intelligent anti-jamming
  decision-making of frequency hopping communication based on Q-learning in complex
  electromagnetic environment", China Communications 23(2), 2026 (HAQL, and the
  SARSA and epsilon-greedy-QL baselines it is compared with). The agent chooses the
  FH *parameters* (hopping pattern, frequency interval, hopping rate, power); reward
  eq. (3): ``+5`` if the energy efficiency did not drop.
* :class:`AFSDRQNHopper` -- Cheng et al., "Deep reinforcement learning-based
  anti-jamming approach for fast frequency hopping systems", IEEE OJ-COMS, 2025
  (MA-DRQN): a multi-action deep Q-network picks an *available frequency set* and a
  keyed PN generator hops inside it.
* :class:`BlockShiftedRLHopper` -- Zhang, Wu et al., "RL-based frequency hopping with
  block-shifted patterns", IEEE TVT, 2023: a keyed base pattern shifted block-wise by
  an offset an RL agent chooses.
* :class:`WaterfallDDQNHopper` -- the spectrum-waterfall DRL line (Liu et al. 2018;
  Chang et al., IEEE Access 2022; Li et al., IEEE TWC 2022): a double DQN over a
  stacked window of sensed spectrum, with a channel-switch cost in the reward.
* :class:`TsallisINFHopper` -- the adversarial-bandit line (e.g. D-PACT-AFH, 2026,
  built on Tsallis-FTRL): 1/2-Tsallis-INF over channels with importance-weighted
  denial losses.

Jamming environments (the papers' own, :class:`~fhew.rl.env.JammerPolicy`):

* :class:`QiBlockingJammer` -- Qi et al.'s multi-channel blocking jammer (a random
  jamming-pattern matrix redrawn every sweep cycle, each channel hit once per cycle)
  plus their fixed barrage band.
* :class:`ZhangComplexJammer` -- Zhang et al.'s complex environment: broadband,
  narrowband and swept jamming at graded powers.
* :class:`MarkovPredictiveJammer` -- the first-order-Markov predictive jammer of
  Grekhov et al. (arXiv 2026, "DQN-based resilient drone communication: neutralizing
  first-order Markov jammers").

RL jammers / predictors (the *FH-prediction* side of the literature, competitors to
OTS): :class:`QLearningJammer` (tabular Q-learning, as in the Q-learning jamming of
frequency-agile emitters, e.g. Han et al., IEEE TAES 2025) and :class:`DQNJammer` (a
deep Q-network over a window of sensed spectrum, as in the DRL jammers facing
DRL-based FH, e.g. Zhang and Wu, IEEE TIFS 2025). Both also run as passive
next-channel predictors (:class:`RLPredictor`) fed only by the sensor stream.

Information parity is the same as everywhere else in ``fhew``: a hopper reads only
:class:`~fhew.rl.env.HopperObs` (its own denial, the effect on its own hop, and in
spectrum mode the sensed jammed band); a jammer or predictor reads only sensor
:class:`~fhew.sensor.Observation` objects (and, as a jammer, the outcome of its own
jamming, the repo's convention for learning jammers).

Every hopper exposes ``last_dist``: the distribution its most recent :meth:`act`
sampled from, **as seen by an observer who knows the learner's full internal state
and feedback but not its PN key**. ``mean(max(last_dist))`` is the best next-hop
top-1 any passive predictor could reach without the key (the *policy oracle*
ceiling used by ``exp73``).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from fhew import nn
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.rl.env import HopperObs, HopperPolicy, JammerPolicy
from fhew.sensor import Observation


def _mask_of(channels: ChannelSet) -> np.ndarray:
    m = np.zeros(channels.size, dtype=bool)
    m[channels.effective_indices()] = True
    return m


def _clean(obs: Observation | None) -> Optional[int]:
    if obs is None or len(obs.detections) != 1:
        return None
    return int(obs.detections[0].channel)


def _argmax_dist(q: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Uniform over the (masked) argmax ties."""
    qq = np.where(mask, q, -np.inf)
    best = qq >= qq.max() - 1e-12
    return best / best.sum()


def _eps_greedy_dist(q: np.ndarray, mask: np.ndarray, eps: float) -> np.ndarray:
    p = eps * mask / mask.sum() + (1.0 - eps) * _argmax_dist(q, mask)
    return p / p.sum()


# ============================================================== a small DQN core
@dataclass
class QNetConfig:
    hidden: tuple[int, ...] = (40, 40)
    activation: str = "tanh"           # "tanh" (Qi et al.) | "relu"
    lr: float = 1e-3
    gamma: float = 0.5
    batch: int = 64
    buffer: int = 10_000
    warmup: int = 200
    train_every: int = 4
    target_sync: int = 120             # transitions between target syncs (Qi: T_q)
    double: bool = False
    loss: str = "mse"                  # "mse" (Qi eq. 14) | "huber"
    optimizer: str = "adam"            # "adam" | "sgd_momentum" (Qi eq. 15)
    momentum: float = 0.9
    input_scale: float = 1.0           # multiply inputs (Qi: states normalised to [0, 1])


class _MomentumSGD:
    """Gradient descent with an additional momentum term (Qi et al. eq. 15)."""

    def __init__(self, params, lr: float, momentum: float = 0.9, clip_norm: float = 10.0):
        self.params = list(params)
        self.lr, self.mu, self.clip = float(lr), float(momentum), clip_norm
        self.v = [np.zeros_like(p.data) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        gn = float(np.sqrt(sum(float((p.grad.astype(np.float64) ** 2).sum())
                               for p in self.params if p.grad is not None)))
        scale = self.clip / (gn + 1e-12) if self.clip and gn > self.clip else 1.0
        for p, v in zip(self.params, self.v):
            if p.grad is None:
                continue
            v *= self.mu
            v -= self.lr * scale * p.grad
            p.data = (p.data + v).astype(p.data.dtype)


class _QNet:
    """MLP Q-network, target network and replay buffer (numpy autograd)."""

    def __init__(self, dim: int, n_actions: int, cfg: QNetConfig, seed: int = 0):
        self.cfg = cfg
        self.n_actions = int(n_actions)
        act = nn.tanh if cfg.activation == "tanh" else nn.relu
        r = np.random.default_rng(seed)
        sizes = [dim, *cfg.hidden, n_actions]
        self.q = nn.MLP(sizes, r, act=act, out_scale=0.1)
        self.q_t = nn.MLP(sizes, r, act=act)
        self.q_t.copy_from(self.q)
        if cfg.optimizer == "sgd_momentum":
            self.opt = _MomentumSGD(self.q.parameters(), cfg.lr, cfg.momentum)
        else:
            self.opt = nn.Adam(self.q.parameters(), lr=cfg.lr, clip_norm=10.0)
        self.buf: deque = deque(maxlen=cfg.buffer)
        self.rng = np.random.default_rng(seed + 1)
        self.n_push = 0

    def values(self, phi: np.ndarray) -> np.ndarray:
        with nn.no_grad():
            return self.q(nn.Tensor(phi[None].astype(nn.DTYPE))).data[0].astype(np.float64)

    def push(self, s, a, r, s2, done=False) -> None:
        self.buf.append((s, int(a), float(r), s2, bool(done)))
        self.n_push += 1
        c = self.cfg
        if len(self.buf) >= c.warmup and self.n_push % c.train_every == 0:
            self._learn()
        if self.n_push % c.target_sync == 0:
            self.q_t.copy_from(self.q)

    def _learn(self) -> None:
        c = self.cfg
        B = min(c.batch, len(self.buf))
        idx = self.rng.integers(0, len(self.buf), size=B)
        S, A, R, S2, D = zip(*(self.buf[i] for i in idx))
        S = np.stack(S).astype(nn.DTYPE)
        S2 = np.stack(S2).astype(nn.DTYPE)
        A = np.asarray(A)
        R = np.asarray(R, dtype=nn.DTYPE)
        D = np.asarray(D, dtype=nn.DTYPE)
        with nn.no_grad():
            q2 = self.q_t(nn.Tensor(S2)).data
            if c.double:
                a2 = self.q(nn.Tensor(S2)).data.argmax(axis=1)
                nxt = q2[np.arange(B), a2]
            else:
                nxt = q2.max(axis=1)
        target = R + c.gamma * (1.0 - D) * nxt
        self.opt.zero_grad()
        qsa = self.q(nn.Tensor(S))[np.arange(B), A]
        loss = nn.mse(qsa, target) if c.loss == "mse" else nn.huber(qsa, target)
        loss.backward()
        self.opt.step()


# ================================================================ jammer models
class _ObliviousJammer(JammerPolicy):
    """A jammer whose pattern ignores the sensor (the papers' environments).

    ``act`` is called at slot ``t`` and returns the power for slot ``t + 1``, so the
    internal clock starts at 1. A fresh pattern key per episode comes through
    :meth:`reseed` (the hook :func:`fhew.rl.env.run_engagement` calls).
    """

    def __init__(self, channels: ChannelSet, effect: EffectModel, seed: int = 0):
        self.channels = channels
        self.M = channels.size
        self.effect = effect
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reseed(self, key_rng: np.random.Generator) -> None:
        self._rng = key_rng

    def reset(self) -> None:
        self.t = 0

    def levels(self, t: int) -> np.ndarray:  # pragma: no cover - abstract
        """Jamming power in units of the per-channel denial cost, at slot ``t``."""
        raise NotImplementedError

    def act(self, obs: Observation) -> np.ndarray:
        self.t += 1
        return self.levels(self.t) * self.effect.costs()


class QiBlockingJammer(_ObliviousJammer):
    """Qi et al. (TVT 2024) multi-channel blocking jamming plus a fixed barrage band.

    The jamming-pattern matrix ``J`` (their eq. 2 and Fig. 4) covers ``T`` slots made of
    ``T / t_cycle`` sweep cycles; in each cycle every channel is attacked in exactly one
    slot, ``m = N / t_cycle`` channels per slot (eq. 1), with a fresh random pattern per
    cycle. Jammed entries are strong (the paper's ``j > 0.5``). A barrage band of
    ``barrage_frac`` of the channels at the top of the band is jammed throughout (their
    40-45 MHz of 45 MHz).

    ``fixed=True`` (the paper's setting): ``J`` is drawn once from ``seed`` and the same
    ``T``-slot matrix recurs -- it is the environment the agent learns over thousands of
    ``T``-slot episodes, which is why their state carries the slot index (``T x 2N``
    states). ``fixed=False`` redraws every sweep cycle from the episode key, so the
    jammer is fresh-random and there is no pattern to learn (a harder variant).
    """

    def __init__(self, channels: ChannelSet, effect: EffectModel, *, t_cycle: int = 3,
                 T: int = 9, barrage_frac: float = 1.0 / 9.0, fixed: bool = True,
                 seed: int = 0):
        self.t_cycle = int(t_cycle)
        self.T = int(T)
        self.fixed = bool(fixed)
        nb = int(round(channels.size * barrage_frac))
        self.band = np.arange(channels.size - nb, channels.size) if nb > 0 else np.array([], int)
        self._J = self._draw(channels.size, np.random.default_rng(seed + 104729))
        super().__init__(channels, effect, seed)

    def _draw(self, M: int, rng: np.random.Generator) -> np.ndarray:
        J = np.zeros((self.T, M))
        for c0 in range(0, self.T, self.t_cycle):
            groups = np.array_split(rng.permutation(M), self.t_cycle)
            for k, g in enumerate(groups):
                if c0 + k < self.T:
                    J[c0 + k, g] = 1.0
        return J

    def reseed(self, key_rng: np.random.Generator) -> None:
        if not self.fixed:
            self._rng = key_rng

    def levels(self, t: int) -> np.ndarray:
        k = t % self.T
        if not self.fixed and k == 0:
            self._J = self._draw(self.M, self._rng)
        lv = self._J[k].copy()
        lv[self.band] = 1.0
        return lv

    def jammed(self, t: int) -> np.ndarray:
        """The jammed mask at slot ``t`` of the fixed pattern (for tests and figures)."""
        lv = self._J[t % self.T].copy()
        lv[self.band] = 1.0
        return lv > 0


class ZhangComplexJammer(_ObliviousJammer):
    """Zhang et al. (China Comm. 2026) complex environment: broadband + narrowband + sweep.

    Levels are in units of the denial cost, so ``>= 1`` denies and below 1 only
    degrades SINR: broadband over a fixed band at ``0.9`` (degrades), two fixed
    narrowband channels at ``1.4`` and a linear sweep ``sweep_width`` channels wide at
    ``1.2``, moving one channel per slot (their Fig. 3-8 environments). The band and
    narrowband positions are drawn per episode key.
    """

    def __init__(self, channels: ChannelSet, effect: EffectModel, *, band_frac: float = 0.25,
                 n_narrow: int = 2, sweep_width: int = 2, seed: int = 0):
        self.band_frac = float(band_frac)
        self.n_narrow = int(n_narrow)
        self.sweep_width = int(sweep_width)
        super().__init__(channels, effect, seed)

    def reset(self) -> None:
        super().reset()
        nb = max(1, int(round(self.M * self.band_frac)))
        start = int(self._rng.integers(0, self.M - nb + 1))
        self._band = np.arange(start, start + nb)
        self._narrow = self._rng.choice(self.M, size=self.n_narrow, replace=False)
        self._sweep0 = int(self._rng.integers(0, self.M))

    def levels(self, t: int) -> np.ndarray:
        lv = np.zeros(self.M)
        lv[self._band] = 0.9
        lv[self._narrow] = np.maximum(lv[self._narrow], 1.4)
        sw = (self._sweep0 + t + np.arange(self.sweep_width)) % self.M
        lv[sw] = np.maximum(lv[sw], 1.2)
        return lv


class MarkovPredictiveJammer(JammerPolicy):
    """First-order Markov predictive jammer (Grekhov et al., 2026).

    Counts transitions between consecutive *clean* sensor sightings and jams the
    ``n_tones`` most likely successors of the last sighting (Laplace-smoothed).
    """

    def __init__(self, channels: ChannelSet, effect: EffectModel, *, n_tones: int = 3,
                 label: str = "markov_predictive"):
        self.channels = channels
        self.M = channels.size
        self.effect = effect
        self.n_tones = int(n_tones)
        self.label = label
        self.reset()

    def reset(self) -> None:
        self.counts = np.ones((self.M, self.M))
        self.last: Optional[int] = None

    def predict(self) -> np.ndarray:
        if self.last is None:
            return np.full(self.M, 1.0 / self.M)
        r = self.counts[self.last]
        return r / r.sum()

    def act(self, obs: Observation) -> np.ndarray:
        c = _clean(obs)
        if c is not None:
            if self.last is not None:
                self.counts[self.last, c] += 1.0
            self.last = c
        p = self.predict()
        power = np.zeros(self.M)
        top = np.argsort(p)[::-1][:self.n_tones]
        power[top] = self.effect.costs()[top]
        return power


# ================================================================ hopper base
class _LitHopper(HopperPolicy):
    """Shared plumbing: own-reward bookkeeping and the ``last_dist`` oracle view."""

    label = "lit_hopper"

    def __init__(self, channels: ChannelSet, *, rng: np.random.Generator | None = None,
                 learning: bool = True, seed: int = 0):
        self.channels = channels
        self.M = channels.size
        self.mask = _mask_of(channels)
        self.rng = rng or np.random.default_rng(seed)
        self.learning = bool(learning)
        self.last_dist = np.full(self.M, 1.0 / self.M)

    def _sample(self, p: np.ndarray) -> int:
        self.last_dist = p
        return int(self.rng.choice(self.M, p=p))

    def _random_channel(self) -> int:
        p = self.mask / self.mask.sum()
        return self._sample(p)


# ------------------------------------------------------------------ WAH-QL / DQN
@dataclass
class WAHConfig:
    """Qi et al. Table I (gains in packets/ms) and their exploration schedule."""

    G: float = 100.0            # transmission gain g(n)
    L: float = 100.0            # jamming loss l(n)
    H: float = 10.0             # hopping loss h
    alpha: float = 0.5          # QL learning rate
    gamma: float = 0.5          # discount
    eps_start: float = 0.005    # "epsilon converges from 0.005 ..."
    eps_decay: float = 0.99     # "epsilon <- 0.99 epsilon" per step
    eps_floor: float = 5e-5     # "... to the threshold 5e-5"
    T: int = 9                  # slots per episode; the state carries t mod T
    init_stay_penalty: bool = True   # Q(s, stay) = -H initially, as the paper writes

    def reward(self, jammed: bool, hopped: bool) -> float:
        """Eq. (4): g - 1[jammed] l - 1[hopped] h."""
        return self.G - self.L * float(jammed) - self.H * float(hopped)


class WAHQLHopper(_LitHopper):
    """WAH-QL (Qi et al., TVT 2024, Algorithm 1): tabular Q over ``(n, x) x n'``.

    The state is ``(t mod T, n, x)`` -- the paper's ``T x 2N`` state space: the slot
    within the ``T``-slot jamming pattern, the channel used and whether it was jammed.
    Departures from the paper: argmax ties are broken at random (the paper does not
    say; a fixed lowest-index tie-break would make the hopper trivially predictable,
    so the random choice is the harder test for OTS), and exploration restarts at
    ``eps_start`` each training episode and decays per slot to ``eps_floor``.
    """

    label = "wah_ql"

    def __init__(self, channels: ChannelSet, *, cfg: WAHConfig | None = None, **kw):
        super().__init__(channels, **kw)
        self.cfg = cfg or WAHConfig()
        M, T = self.M, self.cfg.T
        # Section III-A: "if a_{t+1} = a_t, the corresponding values in Q-table is
        # initialized as -H. In other cases, Q(s, a) starts out as zero."
        self.Q = np.zeros((T * 2 * M, M))
        if self.cfg.init_stay_penalty:
            for t in range(T):
                for n in range(M):
                    self.Q[t * 2 * M + 2 * n:t * 2 * M + 2 * n + 2, n] = -self.cfg.H
        else:   # the opposite reading: a hop costs H, so a hop starts at -H
            self.Q[:] = -self.cfg.H
            for t in range(T):
                for n in range(M):
                    self.Q[t * 2 * M + 2 * n:t * 2 * M + 2 * n + 2, n] = 0.0
        self.eps = self.cfg.eps_start
        self.reset()

    def reset(self) -> None:
        self.cur: Optional[int] = None
        self.prev_state: Optional[int] = None
        self.prev_chan: Optional[int] = None
        self.t = 0
        self.eps = self.cfg.eps_start if self.learning else self.cfg.eps_floor

    def start_episode(self) -> None:
        """A new T-slot episode: slot index 0, a random initial channel (Alg. 1 l. 4)."""
        self.cur, self.prev_state, self.prev_chan, self.t = None, None, None, 0

    def _policy(self, s: int) -> np.ndarray:
        return _eps_greedy_dist(self.Q[s], self.mask, self.eps)

    def act(self, obs: HopperObs | None) -> int:
        if obs is None or self.cur is None:
            self.cur = self._random_channel()
            self.prev_state, self.prev_chan = None, None
            return self.cur
        s = (self.t % self.cfg.T) * 2 * self.M + 2 * self.cur + int(obs.denied)
        self.t += 1
        if self.learning and self.prev_state is not None:
            c = self.cfg
            r = c.reward(obs.denied, self.cur != self.prev_chan)
            q = self.Q[self.prev_state, self.cur]
            self.Q[self.prev_state, self.cur] = (1 - c.alpha) * q + c.alpha * (
                r + c.gamma * self.Q[s][self.mask].max())
        a = self._sample(self._policy(s))
        self.prev_state, self.prev_chan = s, self.cur
        self.cur = a
        if self.learning:
            self.eps = max(self.cfg.eps_floor, self.eps * self.cfg.eps_decay)
        return a


class WAHDQNHopper(_LitHopper):
    """WAH-DQN (Qi et al., TVT 2024, Algorithm 2): the WAH-QL MDP with a BP Q-network.

    Input: the state ``(t mod T, n, x)`` as one-hot slot and channel and the jam bit,
    in ``[0, 1]``;
    network: two hidden layers of 40 tanh units (their Fig. 3); replay pool
    ``C_memo = 10^4``; target network synced every ``T_q = 120`` transitions; MSE loss
    (eq. 14); rewards scaled by ``1/G``. The defaults here are a cheaper variant (Adam, a
    batch of 64 every 4 transitions, exploration from ``eps_start = 0.1``) used by
    exp73; the paper-exact configuration -- momentum SGD (eq. 15), ``n_batch = 4000``
    every ``T_p = 40`` transitions, ``eps`` 0.005 -> 5e-5 at x0.99 per step, 8000
    episodes -- is :data:`fhew.rl.lit_papers.PAPERS` ``["wah_dqn"]`` (exp72).
    """

    label = "wah_dqn"

    def __init__(self, channels: ChannelSet, *, cfg: WAHConfig | None = None,
                 net: QNetConfig | None = None, eps_start: float = 0.1,
                 eps_decay: float = 0.999, seed: int = 0, **kw):
        super().__init__(channels, seed=seed, **kw)
        self.cfg = cfg or WAHConfig()
        self.net_cfg = net or QNetConfig(hidden=(40, 40), activation="tanh",
                                         gamma=self.cfg.gamma)
        self.qn = _QNet(self.cfg.T + self.M + 1, self.M, self.net_cfg, seed=seed)
        self.eps_start, self.eps_decay = float(eps_start), float(eps_decay)
        self.eps = self.eps_start
        self.reset()

    def _phi(self, n: int, x: bool) -> np.ndarray:
        T = self.cfg.T
        v = np.zeros(T + self.M + 1)
        v[self.t % T] = 1.0
        v[T + n] = 1.0
        v[-1] = float(x)
        return v

    def reset(self) -> None:
        self.cur: Optional[int] = None
        self.prev_phi: Optional[np.ndarray] = None
        self.prev_chan: Optional[int] = None
        self.t = 0

    def start_episode(self) -> None:
        self.reset()

    def act(self, obs: HopperObs | None) -> int:
        if obs is None or self.cur is None:
            self.cur = self._random_channel()
            self.prev_phi, self.prev_chan = None, None
            return self.cur
        phi = self._phi(self.cur, obs.denied)
        self.t += 1
        if self.learning and self.prev_phi is not None:
            r = self.cfg.reward(obs.denied, self.cur != self.prev_chan) / self.cfg.G
            self.qn.push(self.prev_phi, self.cur, r, phi)
        eps = self.eps if self.learning else self.cfg.eps_floor
        a = self._sample(_eps_greedy_dist(self.qn.values(phi), self.mask, eps))
        self.prev_phi, self.prev_chan = phi, self.cur
        self.cur = a
        if self.learning:
            self.eps = max(self.cfg.eps_floor, self.eps * self.eps_decay)
        return a


# ------------------------------------------------------- HAQL / SARSA / eps-QL
@dataclass
class ZhangConfig:
    """Zhang, Zhao and Zheng (China Commun. 2026) Section IV, verbatim.

    The 0-60 MHz band is ``M = 60`` channels of 1 MHz; a slot is one hop at the fastest
    hop rate (1/4000 s), so hop rate ``v`` dwells ``4000 / v`` slots; the ``T = 100``
    future slots are one decision window.
    """

    powers: tuple[float, ...] = (150.0, 200.0, 250.0, 300.0)     # P (mW)
    rates: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0)           # R (Mbps)
    hop_rates: tuple[float, ...] = (500.0, 1000.0, 2000.0, 4000.0)   # V (hop/s)
    intervals: tuple[int, ...] = (1, 2, 4, 8)                    # W (MHz = channels)
    n_sequences: int = 8                                         # "8 kinds of sequences"
    T: int = 100                                                 # future time slots
    n0: float = 1e-7                                             # noise (mW)
    theta: float = 0.7                                           # learning rate
    gamma: float = 0.1                                           # discount
    tau0: float = 1.0
    i_max: int = 20_000                                          # iterations per run
    beta: float = 4500.0                                         # eq. (12)
    reward: float = 5.0                                          # eq. (3)
    eps: float = 0.1            # SARSA / eps-greedy QL exploration (not given: assumed)
    j_max: float = 200.0        # mW attributed to a sensed jammed channel (closed loop)

    @property
    def dims(self) -> tuple[int, int, int, int, int]:
        """State dimensions (p, r, v, F, W): 4 x 4 x 4 x 8 x 4 = 2048 states."""
        return (len(self.powers), len(self.rates), len(self.hop_rates), self.n_sequences,
                len(self.intervals))


class ZhangEEModel:
    """The energy-efficiency table ``Phi(s)`` of eq. (1) for one decision window.

    ``jam_mw`` is the ``T x M`` interference waterfall (mW) the radio predicts for
    the window; ``h`` the ``T`` Rayleigh channel gains (mean 1). For state
    ``s = (p, r, v, F, W)`` the radio hops on sequence ``F`` quantised to the ``W``-MHz
    carrier grid, dwelling ``4000 / v`` slots; a ``W``-MHz signal at grid point ``c``
    occupies channels ``c .. c + W - 1`` and suffers their mean interference.
    ``Phi = (1/T) sum_t W log2(1 + h_t p / (J_t + n0)) / p`` over the slots that meet
    constraint (c) ``W log2(1 + SINR_t) >= r`` (a slot that violates it carries nothing).
    """

    def __init__(self, cfg: ZhangConfig, M: int, sequences: np.ndarray):
        self.cfg, self.M = cfg, int(M)
        self.seq = np.asarray(sequences)            # (n_sequences, length) in [0, M)

    def channels(self, v: int, F: int, W: int, hop0: int, T: int) -> np.ndarray:
        """Carrier (lowest occupied channel) per slot for parameters (v, F, W)."""
        c = self.cfg
        dwell = int(round(max(c.hop_rates) / c.hop_rates[v]))
        w = c.intervals[W]
        idx = hop0 + np.arange(T) // dwell
        u = self.seq[F, idx % self.seq.shape[1]]
        return (w * (u // w)) % self.M

    def table(self, jam_mw: np.ndarray, h: np.ndarray, hop0: int = 0) -> np.ndarray:
        c = self.cfg
        T = jam_mw.shape[0]
        nP, nR, nV, nF, nW = c.dims
        cum = np.concatenate([np.zeros((T, 1)), np.cumsum(jam_mw, axis=1)], axis=1)
        phi = np.zeros(c.dims)
        P = np.asarray(c.powers)[:, None]
        R = np.asarray(c.rates)[:, None]
        for v in range(nV):
            for F in range(nF):
                for W in range(nW):
                    w = c.intervals[W]
                    ch = self.channels(v, F, W, hop0, T)
                    hi = np.minimum(ch + w, self.M)
                    J = (cum[np.arange(T), hi] - cum[np.arange(T), ch]) / (hi - ch)
                    cap = w * np.log2(1.0 + h[None, :] * P / (J[None, :] + c.n0))  # (nP, T)
                    for r in range(nR):
                        ok = cap >= R[r]
                        phi[:, r, v, F, W] = (cap * ok).mean(axis=1) / P[:, 0]
        return phi.reshape(-1)


class ZhangQSolver:
    """HAQL (Alg. 1) and the SARSA / eps-greedy QL baselines on one ``Phi`` table.

    State: the 5-tuple ``(p, r, v, F, W)`` (2048 states); action set eq. (2): the
    union of the five parameter sets (4 + 4 + 4 + 8 + 4 = 24 actions), each setting
    one parameter; reward eq. (3): ``+5`` if ``Phi(s') >= Phi(s)``. HAQL: random
    actions while ``rand < 1 - eps'`` with ``eps' = (tanh(I - beta) + 1) / 2``
    (eq. 12), otherwise ``argmax pi`` of the Boltzmann policy on ``Q + H`` (eqs. 7-10)
    with the adaptive ``tau`` of eq. (8).

    Output. Algorithm 1 returns ``s* = argmax_s max_a Q(s, a)``, but under reward
    eq. (3) every state has a reward-5 self-transition (an action that sets a
    parameter to its current value), so ``max_a Q`` is ``5 / (1 - gamma)`` almost
    everywhere and that argmax is arbitrary (0 of 5 runs found the optimum in
    Zhang's environment 1). ``output="best_visited"`` (default) returns the
    highest-``Phi`` state the agent evaluated during its ``i_max`` iterations -- what a
    radio that measures ``Phi`` of every parameter set it tries would deploy -- and
    reproduces the ranking of the paper's Table 1; ``output="q_argmax"`` is the
    literal rule.
    """

    def __init__(self, cfg: ZhangConfig, kind: str = "haql", output: str = "best_visited"):
        if kind not in ("haql", "sarsa", "eps_ql"):
            raise ValueError("kind must be 'haql', 'sarsa' or 'eps_ql'")
        if output not in ("best_visited", "q_argmax"):
            raise ValueError("output must be 'best_visited' or 'q_argmax'")
        self.cfg, self.kind, self.output = cfg, kind, output
        dims = cfg.dims
        self.nS = int(np.prod(dims))
        self.offsets = np.cumsum((0,) + dims)[:-1]          # action blocks
        self.nA = int(sum(dims))
        # transition table: next[s, a] = s with parameter block(a) set to value(a)
        idx = np.array(np.unravel_index(np.arange(self.nS), dims)).T      # (nS, 5)
        nxt = np.empty((self.nS, self.nA), np.int64)
        for k, (off, d) in enumerate(zip(self.offsets, dims)):
            for v in range(d):
                j = idx.copy()
                j[:, k] = v
                nxt[:, off + v] = np.ravel_multi_index(j.T, dims)
        self.next = nxt

    def solve(self, phi: np.ndarray, rng: np.random.Generator, s0: int | None = None,
              i_max: int | None = None) -> tuple[int, np.ndarray]:
        c = self.cfg
        i_max = int(i_max or c.i_max)
        nA = self.nA
        Q = np.zeros((self.nS, nA))
        r_sum = np.zeros(nA)
        n_a = np.zeros(nA)
        s = int(rng.integers(self.nS)) if s0 is None else int(s0)
        u = rng.random((i_max, 2))
        ra = rng.integers(nA, size=(i_max, 2))
        a = self._pick(Q, s, 0, u[0], ra[0], r_sum, n_a, i_max)
        best_s, best_phi = s, phi[s]
        for I in range(i_max):
            s2 = int(self.next[s, a])
            if phi[s2] > best_phi:
                best_s, best_phi = s2, phi[s2]
            r = c.reward if phi[s2] >= phi[s] - 1e-15 else 0.0
            r_sum[a] += r
            n_a[a] += 1
            a2 = self._pick(Q, s2, I + 1, u[(I + 1) % i_max], ra[(I + 1) % i_max],
                            r_sum, n_a, i_max)
            boot = Q[s2, a2] if self.kind == "sarsa" else Q[s2].max()
            Q[s, a] = (1.0 - c.theta) * Q[s, a] + c.theta * (r + c.gamma * boot)
            s, a = s2, a2
        self.visited_best = best_s
        if self.output == "best_visited":
            return best_s, Q
        best = Q.max(axis=1)
        top = np.flatnonzero(best >= best.max() - 1e-12)
        s_star = s if s in top else int(top[0])
        return s_star, Q

    def _pick(self, Q, s, I, u, ra, r_sum, n_a, i_max) -> int:
        c = self.cfg
        q = Q[s]
        if self.kind == "haql":
            eps_p = (np.tanh(I - c.beta) + 1.0) / 2.0
            if u[0] < 1.0 - eps_p:
                return int(ra[0])
            avg = np.where(n_a > 0, r_sum / np.maximum(n_a, 1), -np.inf)
            a_g = int(np.argmax(avg))
            w = I / i_max
            H = (1.0 - w) * (q[a_g] - q) + w * (q[int(ra[1])] - q.mean())
            z = q + H                      # argmax pi(a|s) = argmax (Q + H) / tau
            best = np.flatnonzero(z >= z.max() - 1e-12)
            return int(best[int(ra[1]) % len(best)])
        if u[0] < c.eps:
            return int(ra[0])
        best = np.flatnonzero(q >= q.max() - 1e-12)
        return int(best[int(ra[1]) % len(best)])


def zhang_waterfall(env: int, M: int, T: int, t0: int = 0,
                    rng: np.random.Generator | None = None) -> np.ndarray:
    """Zhang et al.'s jamming environments 1-4 (Figs. 3, 6-8), ``T x M`` in mW.

    Reconstructed from the figures: Gaussian noise plus broadband, narrowband and
    swept jamming (colour scale up to 200 mW). Env 1: a 15-MHz broadband block at
    60 mW, two 2-MHz narrowband tones at 200 mW, a 4-MHz sweep at 160 mW crossing the
    band every 60 slots. Env 2: "only the low-frequency part is subject to lighter
    jamming" -- 10-60 MHz jammed at 80-200 mW, 0-10 MHz at 20 mW. Env 3: two sweeps
    and a wide broadband block. Env 4: dense narrowband comb.
    """
    t = t0 + np.arange(T)[:, None]
    f = np.arange(M)[None, :]
    J = np.zeros((T, M))
    if env == 1:
        J += np.where((f >= 30) & (f < 45), 60.0, 0.0)
        J += np.where((f == 8) | (f == 9) | (f == 52) | (f == 53), 200.0, 0.0)
        J = np.maximum(J, np.where(((f - t) % M) < 4, 160.0, 0.0))
    elif env == 2:
        J += np.where(f < 10, 20.0, 80.0 + 120.0 * (((f // 5) % 3) == 0))
    elif env == 3:
        J += np.where((f >= 5) & (f < 30), 60.0, 0.0)
        J = np.maximum(J, np.where(((f - 2 * t) % M) < 5, 180.0, 0.0))
        J = np.maximum(J, np.where(((f + t) % M) < 3, 150.0, 0.0))
    elif env == 4:
        J += np.where((f % 6) < 2, 200.0, 0.0)
        J = np.maximum(J, np.where((f >= 48), 100.0, 0.0))
    else:
        raise ValueError(env)
    return J


class ParamQHopper(_LitHopper):
    """HAQL / SARSA / eps-QL parameter learners as a channel-level hopper.

    Every ``T = 100`` slots the radio predicts the next window's interference from
    its own sensing (the mean sensed jamming of the last window, ``j_max`` mW per
    jammed channel -- the paper's "parameters of the jamming are first estimated by
    spectrum sensing and the channel states of the future T slots are predicted"),
    builds the ``Phi`` table of eq. (1), runs ``i_max`` iterations of its learner
    and hops with the resulting parameters ``s*`` for the window. ``last_dist``
    without the PN key: uniform over the ``W``-MHz grid at a hop, a point mass
    inside a dwell.
    """

    def __init__(self, channels: ChannelSet, *, kind: str = "haql",
                 cfg: ZhangConfig | None = None, seed: int = 0, **kw):
        super().__init__(channels, seed=seed, **kw)
        self.kind = kind
        self.label = kind
        self.cfg = cfg or ZhangConfig()
        self.solver = ZhangQSolver(self.cfg, kind)
        seq = np.random.default_rng(seed + 7).integers(0, self.M, size=(self.cfg.n_sequences,
                                                                        4096))
        self.model = ZhangEEModel(self.cfg, self.M, seq)
        self.prior: Optional[np.ndarray] = None      # optional known waterfall (T x M)
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.hop0 = int(self.rng.integers(4096))
        self.sensed = np.zeros((self.cfg.T, self.M))
        self.s_star: Optional[int] = None
        self._plan: Optional[np.ndarray] = None

    def decide(self, jam_mw: np.ndarray) -> int:
        h = self.rng.rayleigh(np.sqrt(2.0 / np.pi), size=jam_mw.shape[0])   # mean 1
        phi = self.model.table(jam_mw, h, self.hop0)
        s_star, _ = self.solver.solve(phi, self.rng)
        return s_star

    def params(self, s: int) -> tuple[int, int, int, int, int]:
        return tuple(int(x) for x in np.unravel_index(s, self.cfg.dims))

    def _new_window(self) -> None:
        c = self.cfg
        pred = (self.prior if self.prior is not None
                else np.repeat(self.sensed.mean(axis=0, keepdims=True), c.T, axis=0) * c.j_max)
        self.s_star = self.decide(pred)
        _p, _r, v, F, W = self.params(self.s_star)
        self._plan = self.model.channels(v, F, W, self.hop0, c.T)
        self._dwell = int(round(max(c.hop_rates) / c.hop_rates[v]))
        self._w = c.intervals[W]
        self.hop0 += -(-c.T // self._dwell)
        self.sensed = np.zeros((c.T, self.M))

    def act(self, obs: HopperObs | None) -> int:
        c = self.cfg
        k = self.t % c.T
        if obs is not None and obs.jammed_mask is not None:
            self.sensed[(k - 1) % c.T] = np.asarray(obs.jammed_mask, float)
        elif obs is not None and obs.last_channel is not None:
            self.sensed[(k - 1) % c.T, obs.last_channel] = float(obs.effect_on_self)
        if k == 0:
            self._new_window()
        ch = int(self._plan[k])
        p = np.zeros(self.M)
        if k % self._dwell == 0:
            p[(self._w * np.arange(-(-self.M // self._w))) % self.M] = 1.0
        else:
            p[ch] = 1.0
        self.last_dist = p / p.sum()
        self.t += 1
        return ch


# ------------------------------------------------------------------ AFS-DRQN
class AFSDRQNHopper(_LitHopper):
    """MA-DRQN available-frequency-set hopper (Cheng et al., IEEE OJ-COMS 2025).

    Every ``epoch`` slots a multi-action deep Q-network picks the ``K`` channels of
    the available frequency set (AFS): one Q-head per channel, the top-``K`` heads
    after epsilon-greedy (random ``K``-subset with probability ``eps``). Inside the
    epoch a keyed PN generator hops uniformly over the AFS, which is what keeps the
    FFH sequence unpredictable. Each chosen head is rewarded with the fraction of the
    epoch its channel was jam-free (from the sensed spectrum). State: the last
    ``history`` slots of the sensed jammed mask, flattened. Departure: the recurrent
    (LSTM) layer of DRQN is replaced by frame stacking over ``history`` slots.
    ``last_dist`` is uniform over the AFS (the PN key is unknown to an observer).
    """

    label = "afs_drqn"

    def __init__(self, channels: ChannelSet, *, K: int | None = None, epoch: int = 10,
                 history: int = 4, eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_decay_decisions: int = 400, seed: int = 0, **kw):
        super().__init__(channels, seed=seed, **kw)
        self.K = int(K or max(2, self.M // 4))
        self.epoch = int(epoch)
        self.history = int(history)
        self.eps_start, self.eps_end = float(eps_start), float(eps_end)
        self.eps_decay = int(eps_decay_decisions)
        self.n_dec = 0
        cfg = QNetConfig(hidden=(64, 64), activation="relu", gamma=0.5, batch=32,
                         warmup=64, train_every=1, target_sync=50, double=True,
                         loss="huber")
        self.qn = _QNet(self.M * self.history, self.M, cfg, seed=seed)
        self.reset()

    @property
    def eps(self) -> float:
        if not self.learning:
            return self.eps_end
        f = min(1.0, self.n_dec / max(1, self.eps_decay))
        return self.eps_start + f * (self.eps_end - self.eps_start)

    def reset(self) -> None:
        self.hist = deque([np.zeros(self.M)] * self.history, maxlen=self.history)
        self.afs: Optional[np.ndarray] = None
        self.k_slot = 0
        self.jam_acc = np.zeros(self.M)
        self.prev_phi: Optional[np.ndarray] = None

    def _phi(self) -> np.ndarray:
        return np.concatenate(list(self.hist))

    def _choose_afs(self) -> None:
        phi = self._phi()
        if self.learning and self.prev_phi is not None and self.afs is not None:
            free = 1.0 - self.jam_acc / self.epoch
            for a in self.afs:
                self.qn.push(self.prev_phi, int(a), float(free[a]), phi)
        eff = np.flatnonzero(self.mask)
        if self.rng.random() < self.eps:
            self.afs = self.rng.choice(eff, size=min(self.K, len(eff)), replace=False)
        else:
            q = np.where(self.mask, self.qn.values(phi), -np.inf)
            order = np.argsort(q + 1e-9 * self.rng.random(self.M))[::-1]
            self.afs = order[:self.K]
        self.prev_phi = phi
        self.jam_acc = np.zeros(self.M)
        self.n_dec += 1

    def act(self, obs: HopperObs | None) -> int:
        if obs is not None:
            jm = (np.asarray(obs.jammed_mask, dtype=float) if obs.jammed_mask is not None
                  else np.zeros(self.M))
            if obs.jammed_mask is None and obs.last_channel is not None:
                jm[obs.last_channel] = float(obs.denied)
            self.hist.append(jm)
            self.jam_acc += jm
        if self.afs is None or self.k_slot % self.epoch == 0:
            self._choose_afs()
        self.k_slot += 1
        p = np.zeros(self.M)
        p[self.afs] = 1.0 / len(self.afs)
        return self._sample(p)


# ------------------------------------------------------------- block-shifted RL
class BlockShiftedRLHopper(_LitHopper):
    """RL-based FH with block-shifted patterns (Zhang, Wu et al., IEEE TVT 2023).

    Transmitter and receiver share a keyed base pattern ``b_t``; every ``block`` slots
    an RL agent picks an offset ``delta`` and the radio hops on ``(b_t + delta) mod M``
    for the block, so only the offset needs synchronising. The agent is epsilon-greedy
    Q-learning over offsets (stateless, reward = fraction of the block not denied).
    ``last_dist`` is uniform: without the key, the shifted base pattern is uniform.
    """

    label = "block_shift_rl"

    def __init__(self, channels: ChannelSet, *, block: int = 8, alpha: float = 0.3,
                 eps: float = 0.1, seed: int = 0, **kw):
        super().__init__(channels, seed=seed, **kw)
        self.block = int(block)
        self.alpha, self.eps_v = float(alpha), float(eps)
        self.Q = np.zeros(self.M)
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.delta = int(self.rng.integers(self.M))
        self.acc = 0.0
        self.key = np.random.default_rng(int(self.rng.integers(2 ** 31)))

    def act(self, obs: HopperObs | None) -> int:
        if obs is not None:
            self.acc += 1.0 - float(obs.denied)
        if self.t > 0 and self.t % self.block == 0:
            if self.learning:
                self.Q[self.delta] += self.alpha * (self.acc / self.block - self.Q[self.delta])
            eps = self.eps_v if self.learning else 0.0
            if self.rng.random() < eps:
                self.delta = int(self.rng.integers(self.M))
            else:
                self.delta = int(self.rng.choice(np.flatnonzero(self.Q >= self.Q.max() - 1e-12)))
            self.acc = 0.0
        self.t += 1
        base = int(self.key.integers(self.M))
        c = (base + self.delta) % self.M
        self.last_dist = self.mask / self.mask.sum()
        if not self.mask[c]:
            c = int(self.rng.choice(np.flatnonzero(self.mask)))
        return c


# ---------------------------------------------------------- waterfall double DQN
class WaterfallDDQNHopper(_LitHopper):
    """Double DQN over a stacked spectrum waterfall (Liu 2018; Chang 2022; Li 2022).

    State: the last ``history`` slots of the sensed jammed mask plus a one-hot of the
    channel just used; action: the next channel; reward: ``1 - effect - c_switch *
    1[hopped]`` (Chang et al.'s channel-switch cost). Departure: an MLP over the
    stacked waterfall instead of the CNN of Liu et al. (the waterfall here is ``M x
    history``, small enough that convolution buys nothing).
    """

    label = "waterfall_ddqn"

    def __init__(self, channels: ChannelSet, *, history: int = 6, c_switch: float = 0.1,
                 eps_start: float = 1.0, eps_end: float = 0.02, eps_decay_steps: int = 6000,
                 seed: int = 0, **kw):
        super().__init__(channels, seed=seed, **kw)
        self.history = int(history)
        self.c_switch = float(c_switch)
        self.eps_start, self.eps_end = float(eps_start), float(eps_end)
        self.eps_decay = int(eps_decay_steps)
        self.n_steps = 0
        cfg = QNetConfig(hidden=(64, 64), activation="relu", gamma=0.6, batch=64,
                         warmup=256, train_every=2, target_sync=500, double=True,
                         loss="huber")
        self.qn = _QNet(self.M * (self.history + 1), self.M, cfg, seed=seed)
        self.reset()

    @property
    def eps(self) -> float:
        if not self.learning:
            return self.eps_end
        f = min(1.0, self.n_steps / max(1, self.eps_decay))
        return self.eps_start + f * (self.eps_end - self.eps_start)

    def reset(self) -> None:
        self.hist = deque([np.zeros(self.M)] * self.history, maxlen=self.history)
        self.cur: Optional[int] = None
        self.prev: Optional[tuple[np.ndarray, int, Optional[int]]] = None

    def _phi(self) -> np.ndarray:
        oh = np.zeros(self.M)
        if self.cur is not None:
            oh[self.cur] = 1.0
        return np.concatenate([*self.hist, oh])

    def act(self, obs: HopperObs | None) -> int:
        if obs is not None:
            jm = (np.asarray(obs.jammed_mask, dtype=float) if obs.jammed_mask is not None
                  else np.zeros(self.M))
            if obs.jammed_mask is None and obs.last_channel is not None:
                jm[obs.last_channel] = float(obs.denied)
            self.hist.append(jm)
        phi = self._phi()
        if obs is not None and self.learning and self.prev is not None:
            s, a, before = self.prev
            r = 1.0 - float(obs.effect_on_self) - self.c_switch * float(
                before is not None and a != before)
            self.qn.push(s, a, r, phi)
        if obs is None:
            a = self._random_channel()
        else:
            a = self._sample(_eps_greedy_dist(self.qn.values(phi), self.mask, self.eps))
        self.prev = (phi, a, self.cur)
        self.cur = a
        self.n_steps += 1
        return a


# ---------------------------------------------------------------- Tsallis-INF
class TsallisINFHopper(_LitHopper):
    """1/2-Tsallis-INF over channels (Zimmert and Seldin; the D-PACT-AFH line, 2026).

    Loss on the chosen channel is the realised jamming effect, importance-weighted by
    its sampling probability; ``p_t = argmin <p, L_hat> - (4/eta_t) sum sqrt(p)`` with
    ``eta_t = 2 / sqrt(t)``, solved by Newton's method on the normaliser.
    """

    label = "tsallis_inf"

    def reset(self) -> None:
        self.L = np.zeros(self.M)
        self.t = 0
        self.a: Optional[int] = None
        self.p = self.mask / self.mask.sum()

    def __init__(self, channels: ChannelSet, **kw):
        super().__init__(channels, **kw)
        self.reset()

    def _weights(self) -> np.ndarray:
        eta = 2.0 / np.sqrt(max(1, self.t))
        L = np.where(self.mask, self.L, np.inf)
        x = L[self.mask].min() - 2.0 / eta          # ensures L - x > 0
        for _ in range(50):
            w = np.where(self.mask, 4.0 / (eta * (L - x)) ** 2, 0.0)
            f = w.sum() - 1.0
            if abs(f) < 1e-10:
                break
            df = np.where(self.mask, 8.0 / (eta ** 2 * (L - x) ** 3), 0.0).sum()
            x = min(x - f / df, L[self.mask].min() - 1e-9)
        return w / w.sum()

    def act(self, obs: HopperObs | None) -> int:
        if obs is not None and self.a is not None and self.learning:
            self.L[self.a] += float(obs.effect_on_self) / max(self.p[self.a], 1e-6)
        self.t += 1
        self.p = self._weights()
        self.a = self._sample(self.p)
        return self.a


# ===================================================== RL jammers and predictors
class RLPredictor:
    """An RL next-channel predictor/jammer core fed only by the sensor stream.

    ``kind="q"``: tabular Q-learning with state = last clean sighting (or "none"),
    action = the channel predicted (jammed) next, epsilon-greedy. ``kind="dqn"``: a
    deep Q-network whose state is the last ``history`` detection masks. The reward is
    supplied by the caller: as a passive predictor, a hit on the next clean sighting
    (:meth:`observe`); as a jammer, the realised effect (:class:`QLearningJammer`,
    :class:`DQNJammer`).
    """

    def __init__(self, M: int, *, kind: str = "q", alpha: float = 0.5, gamma: float = 0.3,
                 eps: float = 0.1, history: int = 4, seed: int = 0):
        if kind not in ("q", "dqn"):
            raise ValueError("kind must be 'q' or 'dqn'")
        self.M = int(M)
        self.kind = kind
        self.alpha, self.gamma, self.eps = float(alpha), float(gamma), float(eps)
        self.history = int(history)
        self.rng = np.random.default_rng(seed)
        if kind == "q":
            self.Q = np.zeros((self.M + 1, self.M))
        else:
            cfg = QNetConfig(hidden=(64, 64), activation="relu", gamma=gamma, batch=32,
                             warmup=64, train_every=2, target_sync=200, double=True,
                             loss="huber")
            self.qn = _QNet(self.M * self.history, self.M, cfg, seed=seed)
        self.learning = True
        self.reset()

    def reset(self) -> None:
        self.last: Optional[int] = None
        self.hist = deque([np.zeros(self.M)] * self.history, maxlen=self.history)
        self.pending: Optional[tuple] = None

    def state(self):
        if self.kind == "q":
            return self.M if self.last is None else self.last
        return np.concatenate(list(self.hist))

    def q_values(self) -> np.ndarray:
        s = self.state()
        return self.Q[s].copy() if self.kind == "q" else self.qn.values(s)

    def ingest(self, obs: Observation) -> None:
        self.hist.append(obs.detection_mask().astype(float))
        c = _clean(obs)
        if c is not None:
            self.last = c

    def choose(self) -> int:
        q = self.q_values()
        eps = self.eps if self.learning else 0.0
        if self.rng.random() < eps:
            a = int(self.rng.integers(self.M))
        else:
            a = int(self.rng.choice(np.flatnonzero(q >= q.max() - 1e-12)))
        self.pending = (self.state(), a)
        return a

    def learn(self, reward: float) -> None:
        if self.pending is None or not self.learning:
            return
        s, a = self.pending
        s2 = self.state()
        if self.kind == "q":
            self.Q[s, a] += self.alpha * (reward + self.gamma * self.Q[s2].max() - self.Q[s, a])
        else:
            self.qn.push(s, a, reward, s2)

    def predict(self) -> np.ndarray:
        """Softmax-free ranking as a distribution: mass on the greedy action(s)."""
        q = self.q_values()
        z = np.exp((q - q.max()) / 0.05)
        return z / z.sum()

    # ----------------------------------------------------------- passive mode
    def observe(self, obs: Observation) -> None:
        """Passive predictor: reward the pending guess with a hit on a clean sighting."""
        c = _clean(obs)
        if self.pending is not None and c is not None:
            self.ingest(obs)
            self.learn(1.0 if c == self.pending[1] else 0.0)
        else:
            self.ingest(obs)
        self.choose()


class _RLJammerBase(JammerPolicy):
    def __init__(self, channels: ChannelSet, effect: EffectModel, *, n_tones: int = 3,
                 core: RLPredictor):
        self.channels = channels
        self.M = channels.size
        self.effect = effect
        self.n_tones = int(n_tones)
        self.core = core

    def reset(self) -> None:
        self.core.reset()

    def act(self, obs: Observation) -> np.ndarray:
        self.core.ingest(obs)
        a = self.core.choose()
        q = self.core.q_values()
        q[a] = np.inf
        top = np.argsort(q + 1e-9 * self.core.rng.random(self.M))[::-1][:self.n_tones]
        power = np.zeros(self.M)
        power[top] = self.effect.costs()[top]
        return power

    def observe_reward(self, reward: float) -> None:
        self.core.learn(float(reward))

    def drop_pending(self) -> None:
        self.core.pending = None


class QLearningJammer(_RLJammerBase):
    """Tabular Q-learning jammer (state: last sighting; Han et al. TAES 2025 style)."""

    label = "q_jammer"

    def __init__(self, channels, effect, *, n_tones=3, seed=0, **kw):
        super().__init__(channels, effect, n_tones=n_tones,
                         core=RLPredictor(channels.size, kind="q", seed=seed, **kw))


class DQNJammer(_RLJammerBase):
    """Deep-Q jammer over a window of sensed spectrum (Zhang and Wu, TIFS 2025 style)."""

    label = "dqn_jammer"

    def __init__(self, channels, effect, *, n_tones=3, seed=0, **kw):
        super().__init__(channels, effect, n_tones=n_tones,
                         core=RLPredictor(channels.size, kind="dqn", seed=seed, **kw))


# ================================================================ registry
#: hopper name -> (factory(channels, seed), home environment name, citation)
HOPPERS: dict[str, tuple[Callable, str, str]] = {
    "wah_ql": (lambda ch, s: WAHQLHopper(ch, seed=s), "qi",
               "Qi et al., IEEE TVT 2024 (WAH-QL)"),
    "wah_dqn": (lambda ch, s: WAHDQNHopper(ch, seed=s), "qi",
                "Qi et al., IEEE TVT 2024 (WAH-DQN)"),
    "haql": (lambda ch, s: ParamQHopper(ch, kind="haql", seed=s), "zhang",
             "Zhang et al., China Commun. 2026 (HAQL)"),
    "sarsa": (lambda ch, s: ParamQHopper(ch, kind="sarsa", seed=s), "zhang",
              "SARSA baseline of Zhang et al. 2026"),
    "eps_ql": (lambda ch, s: ParamQHopper(ch, kind="eps_ql", seed=s), "zhang",
               "eps-greedy QL baseline of Zhang et al. 2026"),
    "afs_drqn": (lambda ch, s: AFSDRQNHopper(ch, seed=s), "zhang",
                 "Cheng et al., IEEE OJ-COMS 2025 (MA-DRQN / AFS)"),
    "block_shift": (lambda ch, s: BlockShiftedRLHopper(ch, seed=s), "qi",
                    "Zhang, Wu et al., IEEE TVT 2023 (block-shifted RL FH)"),
    "waterfall_ddqn": (lambda ch, s: WaterfallDDQNHopper(ch, seed=s), "markov",
                       "Liu 2018 / Chang 2022 / Li 2022 (waterfall DRL); Grekhov 2026 env"),
    "tsallis_inf": (lambda ch, s: TsallisINFHopper(ch, seed=s), "qi",
                    "Tsallis-INF bandit (D-PACT-AFH line, 2026)"),
}


def home_jammer(name: str, channels: ChannelSet, effect: EffectModel, *, seed: int = 0,
                n_tones: int = 3) -> JammerPolicy:
    """The jamming environment a hopper's paper trains and evaluates it in."""
    if name == "qi":
        return QiBlockingJammer(channels, effect, t_cycle=3, T=9, fixed=True, seed=seed)
    if name == "qi_redraw":
        return QiBlockingJammer(channels, effect, t_cycle=3, T=9, fixed=False, seed=seed)
    if name == "zhang":
        return ZhangComplexJammer(channels, effect, seed=seed)
    if name == "markov":
        return MarkovPredictiveJammer(channels, effect, n_tones=n_tones)
    raise ValueError(name)


def train_hopper(hopper: _LitHopper, jammer: JammerPolicy, env, *, n_slots: int,
                 rng: np.random.Generator, episode: int = 200) -> _LitHopper:
    """Train a hopper in its environment for ``n_slots`` (episodes of ``episode`` slots)."""
    from dataclasses import replace

    from fhew.rl.env import run_engagement

    ep_env = replace(env, window=int(episode))
    hopper.learning = True
    for _ in range(max(1, int(n_slots) // int(episode))):
        run_engagement(hopper, jammer, ep_env, rng)
    return hopper


def rollout(hopper: _LitHopper, jammer: JammerPolicy, effect: EffectModel, *, n_slots: int,
            episode: int, rng: np.random.Generator, deny_threshold: float = 0.5,
            sensor=None) -> dict:
    """Fast paper-protocol rollout: ``n_slots`` in episodes of ``episode`` slots.

    Each episode resets the jammer and starts the hopper from a random channel
    (``act(None)``), as in the papers' training loops; unlike
    :func:`fhew.rl.env.run_engagement` the jammer's slot-``t`` power is applied at slot
    ``t`` itself (the papers' environments are not one-slot-lagged reactions). The
    jammer's sensor input comes from ``sensor`` (a perfect sensor if omitted).
    Returns per-slot arrays ``channel``, ``denied``, ``hopped`` and ``effect``.
    """
    from fhew.sensor import SensorModel

    sensor = sensor or SensorModel(p_d=1.0, p_fa=0.0)
    ch = hopper.channels
    n_ep = max(1, int(n_slots) // int(episode))
    N = n_ep * int(episode)
    chan = np.empty(N, np.int64)
    den = np.empty(N, bool)
    hop = np.empty(N, bool)
    eff = np.empty(N)
    costs = effect.costs()
    k = 0
    for _ in range(n_ep):
        jammer.reset()
        if hasattr(hopper, "start_episode"):
            hopper.start_episode()
        obs = None
        prev = None
        power = np.zeros(hopper.M)
        for t in range(int(episode)):
            c = int(hopper.act(obs))
            if isinstance(jammer, _ObliviousJammer):
                jammer.t = t
                power = jammer.levels(t) * costs
            e = float(effect.effect_on(power, c))
            d = bool(e >= deny_threshold)
            chan[k], den[k], eff[k] = c, d, e
            hop[k] = prev is not None and c != prev
            prev = c
            k += 1
            obs = HopperObs(slot=t, denied=d, effect_on_self=e, last_channel=c,
                            jammed_mask=power > 1e-12)
            if not isinstance(jammer, _ObliviousJammer):
                o = sensor.observe([c], ch, rng, start_slot=t)[0]
                power = np.asarray(jammer.act(o), dtype=np.float64)
        # deliver the last slot's feedback so the learner books its final reward
        if hasattr(hopper, "end_episode"):
            hopper.end_episode(obs)
        elif hopper.learning:
            hopper.act(obs)
    return {"channel": chan, "denied": den, "hopped": hop, "effect": eff}

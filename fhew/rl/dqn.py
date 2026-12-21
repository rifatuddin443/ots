"""Learned adversaries, completed: a DQN hopper and a reactive variant that refits.

:mod:`fhew.rl.hopper` already gives the learned-adversary row a policy-gradient
hopper (linear-softmax PPO) and an online EXP3 bandit. The adversary library the
thesis claims (Section 11: "learned (DQN, PPO, including reactive variants)") also
names a value-based learner and a reactive variant of the trained policies; this
module adds both and registers all three trained hoppers as truth-side generators:

* :class:`DQNHopperAgent` -- deep Q-learning with an MLP Q-network
  (:mod:`fhew.nn`), experience replay, a periodically synced target network, a
  Huber loss and epsilon-greedy exploration over the effective channels. Its state
  is the radio's own view: a decaying map of where jamming energy landed (spectrum
  feedback) or of its own denials, its last hop, and a denial-pressure EWMA.
* :class:`ReactiveRefitHopper` -- a pretrained DQN that is deployed *frozen* and
  **refits when jammed**: it watches its own denial rate, and when that rises past a
  threshold (the jammer has caught on to its policy) it switches learning back on --
  fresh exploration and online Q-updates on what is happening now -- until the
  denial falls back below half the threshold. This is the "reactive variant": the
  evasion is a trained policy that retrains itself under pressure, not a hand rule.
* Registry generators ``rl_dqn_hopper``, ``rl_ppo_hopper`` and
  ``rl_reactive_hopper`` (lazy-registered through
  :func:`fhew.generators.get_generator_cls`). Each starts from a policy pretrained
  once per process against a scripted jammer mix (spot + barrage + static, fast),
  cached, so ``make_generator("rl_dqn_hopper", 16)`` is cheap after the first call.

Information parity is the same as for every hopper: the learner reads only the
:class:`~fhew.rl.env.HopperObs` a radio legally has (own-hop denial and, in spectrum
mode, the sensed jammed band) -- never the jammer's plan, belief or next power.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from fhew import nn
from fhew.channels import ChannelSet
from fhew.generators import Generator, register
from fhew.rl.env import HopperObs, HopperPolicy, run_engagement


def _mask_of(channels: ChannelSet) -> np.ndarray:
    m = np.zeros(channels.size, dtype=bool)
    m[channels.effective_indices()] = True
    return m


class _DQNFeatures:
    """``phi = [ hot map h (M) | onehot(last hop) (M) | denial EWMA | 1 ]``."""

    def __init__(self, M: int, memory: float = 0.6, pressure_gain: float = 0.3):
        self.M = int(M)
        self.memory = float(memory)
        self.pg = float(pressure_gain)
        self.reset()

    @property
    def dim(self) -> int:
        return 2 * self.M + 2

    def reset(self) -> None:
        self.h = np.zeros(self.M)
        self.pressure = 0.0
        self.last: Optional[int] = None

    def ingest(self, obs: HopperObs | None) -> None:
        if obs is None:
            return
        if obs.jammed_mask is not None:
            jm = np.asarray(obs.jammed_mask, dtype=np.float64)
            self.h = (1.0 - self.memory) * self.h + self.memory * jm
        else:
            self.h *= (1.0 - self.memory)
            if obs.last_channel is not None:
                self.h[obs.last_channel] += self.memory * float(obs.denied)
        self.pressure = (1.0 - self.pg) * self.pressure + self.pg * float(obs.denied)

    def phi(self) -> np.ndarray:
        v = np.zeros(self.dim, dtype=nn.DTYPE)
        v[:self.M] = self.h
        if self.last is not None:
            v[self.M + self.last] = 1.0
        v[-2] = self.pressure
        v[-1] = 1.0
        return v


@dataclass
class DQNConfig:
    """DQN hyper-parameters (defaults tuned for short engagements)."""

    hidden: int = 64
    lr: float = 1e-3
    gamma: float = 0.6               # hop rewards are near-immediate: short horizon
    batch: int = 64
    buffer: int = 20_000
    warmup: int = 256                # transitions before learning starts
    train_every: int = 2             # gradient step every k transitions
    target_sync: int = 250           # gradient steps between target-network syncs
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 6_000     # transitions over which epsilon anneals
    huber_delta: float = 1.0
    double: bool = True              # double-DQN targets
    updates_per_step: int = 1        # gradient steps per learning transition


class DQNHopperAgent(HopperPolicy):
    """Deep Q-learning anti-jam hopper (a :class:`~fhew.rl.env.HopperPolicy`).

    With ``training=True`` it learns online from every transition it experiences
    (replay + target network); with ``training=False`` it acts epsilon-greedily
    (``eps_eval``) on the frozen Q-network.
    """

    def __init__(self, channels: ChannelSet, *, cfg: DQNConfig | None = None,
                 rng: np.random.Generator | None = None, training: bool = False,
                 eps_eval: float = 0.05, label: str = "dqn_hopper", seed: int = 0):
        self.channels = channels
        self.M = channels.size
        self.cfg = cfg or DQNConfig()
        self.rng = rng or np.random.default_rng(seed)
        self.feat = _DQNFeatures(self.M)
        nrng = np.random.default_rng(seed)
        self.q = nn.MLP([self.feat.dim, self.cfg.hidden, self.cfg.hidden, self.M], nrng,
                        out_scale=0.1)
        self.q_target = nn.MLP([self.feat.dim, self.cfg.hidden, self.cfg.hidden, self.M],
                               nrng)
        self.q_target.copy_from(self.q)
        self.opt = nn.Adam(self.q.parameters(), lr=self.cfg.lr, clip_norm=10.0)
        self._mask = _mask_of(channels)
        self.training = bool(training)
        self.eps_eval = float(eps_eval)
        self.label = label
        self.buf: deque = deque(maxlen=self.cfg.buffer)
        self.n_transitions = 0
        self.n_updates = 0
        self.reset()

    # ----------------------------------------------------------------- acting
    def reset(self) -> None:
        self.feat.reset()
        self._prev: tuple[np.ndarray, int] | None = None   # (phi, action) awaiting reward
        self._prev_r: float | None = None

    @property
    def epsilon(self) -> float:
        if not self.training:
            return self.eps_eval
        c = self.cfg
        frac = min(1.0, self.n_transitions / max(1, c.eps_decay_steps))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def q_values(self, phi: np.ndarray) -> np.ndarray:
        with nn.no_grad():
            return self.q(nn.Tensor(phi[None])).data[0].astype(np.float64)

    def act(self, obs: HopperObs | None) -> int:
        self.feat.ingest(obs)
        phi = self.feat.phi()
        # complete the previous transition now that its successor state is known
        if self._prev is not None and self._prev_r is not None:
            self._push(self._prev[0], self._prev[1], self._prev_r, phi, False)
        if self.rng.random() < self.epsilon:
            a = int(self.rng.choice(np.flatnonzero(self._mask)))
        else:
            qv = np.where(self._mask, self.q_values(phi), -np.inf)
            best = np.flatnonzero(qv >= qv.max() - 1e-9)
            a = int(self.rng.choice(best))
        self._prev, self._prev_r = (phi, a), None
        self.feat.last = a
        return a

    def observe_reward(self, reward: float) -> None:
        self._prev_r = float(reward)

    def end_episode(self) -> None:
        """Flush the final transition as terminal (call after each training rollout)."""
        if self._prev is not None and self._prev_r is not None:
            self._push(self._prev[0], self._prev[1], self._prev_r,
                       np.zeros_like(self._prev[0]), True)
        self._prev, self._prev_r = None, None

    # --------------------------------------------------------------- learning
    def _push(self, s, a, r, s2, done) -> None:
        if not self.training:
            return
        self.buf.append((s, a, r, s2, done))
        self.n_transitions += 1
        if (len(self.buf) >= self.cfg.warmup
                and self.n_transitions % self.cfg.train_every == 0):
            for _ in range(self.cfg.updates_per_step):
                self.learn_step()

    def learn_step(self) -> float:
        c = self.cfg
        idx = self.rng.integers(0, len(self.buf), size=c.batch)
        S, A, R, S2, D = zip(*(self.buf[i] for i in idx))
        S, S2 = np.stack(S), np.stack(S2)
        A = np.asarray(A)
        R = np.asarray(R, dtype=nn.DTYPE)
        D = np.asarray(D, dtype=nn.DTYPE)
        with nn.no_grad():
            q2_t = self.q_target(nn.Tensor(S2)).data
            if c.double:
                q2_o = self.q(nn.Tensor(S2)).data
                q2_o = np.where(self._mask[None], q2_o, -np.inf)
                nxt = q2_t[np.arange(c.batch), q2_o.argmax(axis=1)]
            else:
                nxt = np.where(self._mask[None], q2_t, -np.inf).max(axis=1)
        target = R + c.gamma * (1.0 - D) * nxt
        self.opt.zero_grad()
        qsa = self.q(nn.Tensor(S))[np.arange(c.batch), A]
        loss = nn.huber(qsa, target, delta=c.huber_delta)
        loss.backward()
        self.opt.step()
        self.n_updates += 1
        if self.n_updates % c.target_sync == 0:
            self.q_target.copy_from(self.q)
        return float(loss.data)

    def freeze(self) -> "DQNHopperAgent":
        """An evaluation copy (same Q-network, no learning)."""
        clone = DQNHopperAgent(self.channels, cfg=self.cfg, rng=self.rng, training=False,
                               eps_eval=self.eps_eval, label=self.label)
        clone.q.copy_from(self.q)
        clone.q_target.copy_from(self.q)
        return clone


class ReactiveRefitHopper(DQNHopperAgent):
    """A frozen DQN hopper that **refits when jammed**.

    Acts greedily on its pretrained Q-network while its denial-rate EWMA stays below
    ``refit_threshold``. Once the jammer catches on and the EWMA crosses it, the
    hopper re-enters learning: epsilon jumps to ``eps_refit`` and decays again, and
    every new transition drives online double-DQN updates on a small replay of the
    *current* engagement. When the EWMA falls below half the threshold it freezes
    again. ``refits`` counts the episodes of re-learning; ``refit_slots`` the slots
    spent learning.
    """

    def __init__(self, channels: ChannelSet, *, base: DQNHopperAgent | None = None,
                 cfg: DQNConfig | None = None, refit_threshold: float = 0.2,
                 ewma: float = 0.15, eps_refit: float = 0.5, refit_lr: float = 3e-3,
                 refit_updates: int = 4,
                 rng: np.random.Generator | None = None, label: str = "reactive_dqn",
                 seed: int = 0):
        cfg = cfg or (base.cfg if base is not None else DQNConfig())
        refit_cfg = DQNConfig(**{**vars(cfg), "warmup": 16, "batch": 16, "train_every": 1,
                                 "target_sync": 40, "buffer": 600, "lr": refit_lr,
                                 "updates_per_step": int(refit_updates)})
        super().__init__(channels, cfg=refit_cfg, rng=rng, training=False, label=label,
                         seed=seed)
        self._base_state = None
        if base is not None:
            self._base_state = base.q.state_dict()
        self.refit_threshold = float(refit_threshold)
        self.ewma_w = float(ewma)
        self.eps_refit = float(eps_refit)
        self.reset()

    def reset(self) -> None:
        super().reset()
        if getattr(self, "_base_state", None) is not None:
            self.q.load_state_dict(self._base_state)       # each engagement starts frozen
            self.q_target.load_state_dict(self._base_state)
            self.opt = nn.Adam(self.q.parameters(), lr=self.cfg.lr, clip_norm=10.0)
        self.buf = deque(maxlen=self.cfg.buffer)
        self.denial = 0.0
        self.training = False
        self.refits = 0
        self.refit_slots = 0
        self._eps_t = 0

    @property
    def epsilon(self) -> float:
        if not self.training:
            return self.eps_eval
        decay = max(1, self.cfg.eps_decay_steps // 60)
        return self.eps_eval + (self.eps_refit - self.eps_eval) * np.exp(-self._eps_t / decay)

    def act(self, obs: HopperObs | None) -> int:
        if obs is not None:
            self.denial = (1.0 - self.ewma_w) * self.denial + self.ewma_w * float(obs.denied)
            if not self.training and self.denial >= self.refit_threshold:
                self.training = True             # jammed: switch learning back on
                self.refits += 1
                self._eps_t = 0
            elif self.training and self.denial < 0.5 * self.refit_threshold:
                self.training = False            # escaped: freeze again
        if self.training:
            self.refit_slots += 1
            self._eps_t += 1
        return super().act(obs)


# ------------------------------------------------------------------- training
def train_dqn_hopper(opponent_factory: Callable[[], object], channels: ChannelSet, env, *,
                     n_episodes: int = 120, cfg: DQNConfig | None = None, seed: int = 0,
                     log_every: int = 0) -> DQNHopperAgent:
    """Train a :class:`DQNHopperAgent` against a (possibly resampled) jammer."""
    rng = np.random.default_rng(seed)
    agent = DQNHopperAgent(channels, cfg=cfg, rng=rng, training=True, seed=seed)
    for ep in range(n_episodes):
        rec = run_engagement(agent, opponent_factory(), env, rng)
        agent.end_episode()
        if log_every and (ep + 1) % log_every == 0:  # pragma: no cover - console
            print(f"  [dqn] episode {ep + 1}: escape {rec.hopper_payoff():.2f} "
                  f"eps {agent.epsilon:.2f}")
    return agent


def scripted_jammer_mix(channels: ChannelSet, effect, budget: float, rng: np.random.Generator
                        ) -> Callable[[], object]:
    """A factory resampling spot / barrage / static scripted jammers (cheap opponents)."""
    from fhew.rl.env import ScriptedJammer

    def factory():
        mode = ("spot", "barrage", "static")[int(rng.integers(0, 3))]
        static = tuple(int(c) for c in rng.choice(channels.size, size=3, replace=False))
        return ScriptedJammer(channels, effect, budget, mode=mode, n_tones=3,
                              static_channels=static)
    return factory


_PRETRAINED: dict = {}


def pretrained_hopper(kind: str, n_channels: int = 16, *, seed: int = 0,
                      n_episodes: int = 120) -> HopperPolicy:
    """A hopper pretrained once per process against the scripted jammer mix.

    ``kind`` is ``"dqn"`` or ``"ppo"``. The opponents are cheap scripted jammers so
    the registry generators stay fast to build; the evaluation (``exp33``) then faces
    them with the full OTS pipeline, which they have *not* trained against.
    """
    key = (kind, n_channels, seed, n_episodes)
    if key in _PRETRAINED:
        return _PRETRAINED[key]
    from fhew.allocator import EffectModel
    from fhew.rl.env import EngagementEnv
    from fhew.sensor import SensorModel

    ch = ChannelSet.of_size(n_channels)
    effect = EffectModel(ch)
    env = EngagementEnv(ch, SensorModel(p_d=0.95, p_fa=0.01), effect, window=80)
    opp = scripted_jammer_mix(ch, effect, 3.0, np.random.default_rng(seed + 1))
    if kind == "dqn":
        agent = train_dqn_hopper(opp, ch, env, n_episodes=n_episodes, seed=seed).freeze()
    elif kind == "ppo":
        from fhew.rl.hopper import train_hopper
        agent = train_hopper(opp, ch, env, n_iters=max(1, n_episodes // 8),
                             episodes_per_iter=8, seed=seed).freeze()
    else:
        raise ValueError("kind must be 'dqn' or 'ppo'")
    _PRETRAINED[key] = agent
    return agent


# ---------------------------------------------------------------- generators
class _PolicyGenerator(Generator):
    """Shared plumbing: drive a :class:`HopperPolicy` through the Generator API."""

    def _make_policy(self) -> HopperPolicy:  # pragma: no cover - abstract
        raise NotImplementedError

    def __init__(self, n_channels: int, *, seed: int = 0):
        super().__init__(n_channels)
        self._seed = int(seed)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               seed: int | None = None):
        rng = rng or np.random.default_rng()
        if seed is None:
            seed = int(rng.integers(0, 2 ** 31 - 1))
        return cls(n_channels=n_channels, seed=seed)

    def reset(self) -> None:
        self.policy = self._make_policy()
        self.policy.reset()
        self._last: Optional[int] = None

    def next_channel(self, feedback=None) -> int:
        obs = None
        if feedback is not None:
            obs = HopperObs(slot=getattr(feedback, "slot", 0),
                            denied=bool(getattr(feedback, "denied", False)),
                            effect_on_self=float(getattr(feedback, "effect_on_self", 0.0)),
                            last_channel=self._last,
                            jammed_mask=getattr(feedback, "jammed_mask", None))
            self.policy.observe_reward(1.0 - obs.effect_on_self)
        self._last = int(self.policy.act(obs))
        return self._last

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "learned": True}


def _rerng(agent, seed: int):
    agent.rng = np.random.default_rng(seed)
    if hasattr(agent, "policy"):
        agent.policy.rng = agent.rng
    return agent


@register("rl_dqn_hopper")
class DQNHopperGenerator(_PolicyGenerator):
    """A pretrained DQN hopper (frozen, epsilon-greedy) as a registry generator."""

    def _make_policy(self):
        base = pretrained_hopper("dqn", self.n_channels)
        return _rerng(base.freeze(), self._seed)


@register("rl_ppo_hopper")
class PPOHopperGenerator(_PolicyGenerator):
    """A pretrained PPO (linear-softmax) hopper as a registry generator."""

    def _make_policy(self):
        return _rerng(pretrained_hopper("ppo", self.n_channels).freeze(), self._seed)


@register("rl_reactive_hopper")
class ReactiveHopperGenerator(_PolicyGenerator):
    """The DQN hopper that refits when jammed, as a registry generator."""

    def _make_policy(self):
        base = pretrained_hopper("dqn", self.n_channels)
        return ReactiveRefitHopper(ChannelSet.of_size(self.n_channels), base=base,
                                   rng=np.random.default_rng(self._seed), seed=self._seed)

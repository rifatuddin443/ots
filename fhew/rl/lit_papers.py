"""More published RL frequency-hopping schemes, each at its own paper's parameters.

Companion to :mod:`fhew.rl.literature`. Every class here keeps its paper's channel
count, state, action set, reward, exploration schedule, network and training budget;
each docstring quotes the paper's numbers and lists every departure. The jamming
environments are the papers' own. ``PAPERS`` at the bottom is the registry
``exp71`` runs: native channel count, home environment, training protocol and the
result the paper reports (for the reproduction table).

Schemes (truth side):

* :class:`ChengMADRQNHopper` -- Cheng, Ling, Zhu, "Deep reinforcement learning-based
  anti-jamming approach for fast frequency hopping systems", IEEE OJ-COMS 6, 2025.
* :class:`GrekhovDQNHopper` -- Grekhov, Kharchenko et al., "Deep Q-network based
  resilient drone communication: neutralizing first-order Markov jammers", arXiv
  2601.06095, 2026.
* :class:`DPactTsallisHopper` -- the Tsallis-INF learner of Chen and Zhou,
  "Model-adaptive and risk-constrained frequency hopping against predictive
  jammers" (D-PACT-AFH), arXiv 2609.06514, 2026, in their Table I environment.
* :class:`CGSPDQNHopper` -- Zhang, Wu, Hu, "Fast adaptive anti-jamming channel access
  via deep Q learning and coarse-grained spectrum prediction", IEEE TVT 75(6), 2026.
* :class:`ZhaoSarsaMigrationHopper` -- Zhao, Wang, Tang, "Design of intelligent
  frequency hopping anti continuous change jamming system based on migration
  learning", IEEE ICECE 2022.
* :class:`ZhaoRCLHopper` -- Zhao et al., "Anti-jamming in frequency-hopping
  communication systems via reinforced continual learning", IEEE VTC2025-Fall.
* :class:`DRLFHSHopper` -- Yang, Niu et al., "Frequency hopping sequences search
  algorithm based on deep reinforcement learning", IWSDA 2025 (an optimal q = 3,
  N = 16 FHS, hopped periodically).
* :class:`RadarQFHHopper` -- Ailiya, Yi, Varshney, "Adaptation of frequency hopping
  interval for radar anti-jamming based on reinforcement learning", IEEE TVT 71(12),
  2022.

Prediction / jamming side (competitors to OTS):

* :class:`DDPGPredictor` -- Tuong, Nguyen-Trong, Dao, Cho, "Predictive modeling of
  frequency hopping signals via deep reinforcement learning", ICOIN 2026.
* :class:`SurrogateDQNJammer` -- the surrogate-enhanced (black-box) RL jammer of
  Arif, Shen, Muhaidat, Sofotasios, "Outsmarting the smart: intelligent jamming
  strategies against AI-empowered anti-jamming frameworks", IEEE JSAC 44, 2026.
"""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from fhew import nn
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.rl.env import HopperObs, JammerPolicy
from fhew.rl.literature import (QNetConfig, _clean, _eps_greedy_dist, _LitHopper,
                                _ObliviousJammer, _QNet)
from fhew.sensor import Observation


def _jam_vec(obs: HopperObs | None, M: int) -> np.ndarray:
    """The jammed mask a radio senses (its own denial if it only has ACKs)."""
    v = np.zeros(M)
    if obs is None:
        return v
    if obs.jammed_mask is not None:
        return np.asarray(obs.jammed_mask, float)
    if obs.last_channel is not None:
        v[obs.last_channel] = float(obs.denied)
    return v


# ======================================================================= Cheng
class ChengJammer(_ObliviousJammer):
    """Cheng et al. Section IV-B passive jammers on ``Nc = 50`` 1-MHz channels.

    One jamming slot (5 ms) spans ``hops_per_slot = 50`` hops (5000 hop/s). All
    jamming is 5 MHz wide (5 channels). ``mode``: ``"sweep"`` -- sweeping the band at
    500 MHz/s (2.5 channels per slot); ``"dynamic"`` -- each slot randomly sweep or
    comb (three 5-MHz tones centred at 2.5, 27.5 and 37.5 MHz). The ``"statistical"``
    jammer reads the sensor, see :class:`ChengStatisticalJammer`.
    """

    def __init__(self, channels, effect, *, mode: str = "sweep", hops_per_slot: int = 50,
                 seed: int = 0):
        self.mode, self.H = mode, int(hops_per_slot)
        super().__init__(channels, effect, seed)

    def reset(self) -> None:
        super().reset()
        self._choice: dict[int, bool] = {}

    def levels(self, t: int) -> np.ndarray:
        M, k = self.M, t // self.H
        lv = np.zeros(M)
        sweep = self.mode == "sweep" or (
            self.mode == "dynamic" and self._choice.setdefault(k, bool(self._rng.random() < 0.5)))
        if sweep:
            lo = int(np.floor(2.5 * k)) % M
            lv[(lo + np.arange(5)) % M] = 1.0
        else:
            for c in (2.5, 27.5, 37.5):
                lv[int(c - 2.5):int(c + 2.5)] = 1.0
        return lv


class ChengStatisticalJammer(JammerPolicy):
    """Comb jamming at the user's three most-used frequencies of the last 25 ms."""

    label = "cheng_statistical"

    def __init__(self, channels, effect, *, hops_per_slot: int = 50, window_slots: int = 5):
        self.channels, self.M, self.effect = channels, channels.size, effect
        self.H, self.W = int(hops_per_slot), int(window_slots)
        self.reset()

    def reset(self) -> None:
        self.hist: deque = deque(maxlen=self.H * self.W)
        self.t = 0
        self._lv = np.zeros(self.M)

    def act(self, obs: Observation) -> np.ndarray:
        c = _clean(obs)
        if c is not None:
            self.hist.append(c)
        self.t += 1
        if self.t % self.H == 0:          # re-aim once per 5-ms slot
            lv = np.zeros(self.M)
            if self.hist:
                cnt = np.bincount(np.asarray(self.hist), minlength=self.M)
                for f in np.argsort(-cnt)[:3]:
                    lv[max(0, f - 2):f + 3] = 1.0
            self._lv = lv
        return self._lv * self.effect.costs()


class ChengMADRQNHopper(_LitHopper):
    """MA-DRQN available-frequency-set FFH (Cheng et al., OJ-COMS 2025), paper values.

    ``Nc = 50`` channels, AFS size ``K = 20``, 50 hops per 5-ms slot; each slot the
    multi-action Q-network picks the ``K`` highest-Q channels (epsilon-greedy:
    a random ``K``-set), the logistic chaotic sequence (``mu = 4``) hops inside the
    AFS. Reward per AFS channel: ``c`` if communication on it succeeded, ``-2c`` if it
    was jammed (eq. 8, ``c = 1``). ``gamma = 0.9``; ``eps = max(1 - 0.003 i, 0.1)``;
    Adam ``lr = 1e-4``; mini-batch 8; replay pool 3000 (training starts once full);
    target sync every 60 steps; ReLU; ``L = [50, 300, 200, 50]``.
    Departure: the 50-unit LSTM layer is replaced by a 50-unit dense layer over the
    last ``history = 4`` sensed spectra (frame stacking), keeping ``L``'s widths.
    ``last_dist``: uniform over the AFS (the chaotic map's seed is the key).
    """

    label = "cheng_madrqn"

    def __init__(self, channels: ChannelSet, *, K: int = 20, hops_per_slot: int = 50,
                 history: int = 4, seed: int = 0, **kw):
        super().__init__(channels, seed=seed, **kw)
        self.K, self.H, self.history = int(K), int(hops_per_slot), int(history)
        cfg = QNetConfig(hidden=(50, 300, 200, 50), activation="relu", lr=1e-4, gamma=0.9,
                         batch=8, buffer=3000, warmup=3000, train_every=1, target_sync=60,
                         loss="mse")
        self.qn = _QNet(self.M * self.history, self.M, cfg, seed=seed)
        self.i = 0
        self.x = float(np.random.default_rng(seed + 3).uniform(0.05, 0.95))
        self.reset()

    @property
    def eps(self) -> float:
        return max(1.0 - 0.003 * self.i, 0.1) if self.learning else 0.0

    def reset(self) -> None:
        self.hist = deque([np.zeros(self.M)] * self.history, maxlen=self.history)
        self.afs: Optional[np.ndarray] = None
        self.k = 0                                    # hop index within the episode
        self.slot_jam = np.zeros(self.M)
        self.prev_phi: Optional[np.ndarray] = None

    def start_episode(self) -> None:
        self.reset()

    def _choose(self) -> None:
        phi = np.concatenate(list(self.hist))
        if self.learning and self.prev_phi is not None and self.afs is not None:
            jammed = self.slot_jam > 0
            for a in self.afs:
                self.qn.push(self.prev_phi, int(a), -2.0 if jammed[a] else 1.0, phi)
        if self.rng.random() < self.eps:
            self.afs = self.rng.choice(self.M, size=self.K, replace=False)
        else:
            q = self.qn.values(phi)
            self.afs = np.argsort(q + 1e-9 * self.rng.random(self.M))[::-1][:self.K]
        self.prev_phi = phi
        self.slot_jam = np.zeros(self.M)
        self.i += 1

    def act(self, obs: HopperObs | None) -> int:
        if obs is not None:
            jm = _jam_vec(obs, self.M)
            self.slot_jam += jm
            if self.k % self.H == 0:
                self.hist.append(self.slot_jam / self.H)
        if self.afs is None or self.k % self.H == 0:
            self._choose()
        self.k += 1
        self.x = 4.0 * self.x * (1.0 - self.x)                 # logistic map, mu = 4
        if not 1e-9 < self.x < 1 - 1e-9:
            self.x = float(self.rng.uniform(0.05, 0.95))
        p = np.zeros(self.M)
        p[self.afs] = 1.0 / self.K
        self.last_dist = p
        return int(self.afs[min(int(self.x * self.K), self.K - 1)])


# ===================================================================== Grekhov
class GrekhovMarkovJammer(JammerPolicy):
    """Grekhov et al.'s reactive first-order Markov jammer (one channel).

    Section 3: "The jammer is reactive, first-order Markov, and switches to the
    agent's previous channel with probability 0.8"; its Block 6 ``MarkovAttacker``
    keeps ``counts[c_prev, c]`` and ``predict()`` returns the most frequent successor
    of the agent's current channel. ``mode="literal"`` (default): with probability
    0.8 it jams the channel the agent was just on, otherwise its Markov prediction.
    ``mode="predict"``: the Markov prediction with probability 0.8, else random --
    the stronger reading. JSR 0.5 or 1.2 sets the physical layer only.
    """

    label = "grekhov_markov"

    def __init__(self, channels, effect, *, p_follow: float = 0.8, mode: str = "literal",
                 seed: int = 0):
        self.channels, self.M, self.effect = channels, channels.size, effect
        self.p, self.mode = float(p_follow), mode
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.counts = np.zeros((self.M, self.M))
        self.last: Optional[int] = None

    def _predict(self) -> int:
        row = self.counts[self.last]
        if row.sum() == 0:
            return int(self.rng.integers(self.M))
        return int(self.rng.choice(np.flatnonzero(row >= row.max())))

    def act(self, obs: Observation) -> np.ndarray:
        c = _clean(obs)
        if c is not None:
            if self.last is not None:
                self.counts[self.last, c] += 1.0
            self.last = c
        power = np.zeros(self.M)
        if self.last is None:
            j = int(self.rng.integers(self.M))
        elif self.mode == "literal":
            j = self.last if self.rng.random() < self.p else self._predict()
        else:
            j = self._predict() if self.rng.random() < self.p else int(self.rng.integers(self.M))
        power[j] = self.effect.costs()[j]
        return power


class GrekhovDQNHopper(_LitHopper):
    """Vanilla DQN hopper (Grekhov et al., 2026), the paper's code blocks 3-8.

    ``N = 16``; state: one-hot of the current channel; network 16-128-128-16 ReLU;
    replay 10 000; epsilon 0.9 -> 0.05 (x0.995 per step: 0.33 at step 200, 0.05 by
    600, as their Table 1); target sync every 100 steps; reward ``-2`` if jammed else
    ``1 + 0.02 H(usage)`` (entropy of the channel-usage histogram); 1500 steps.
    Not given in the paper (assumed): Adam ``lr = 1e-3``, batch 64, ``gamma = 0.9``.
    """

    label = "grekhov_dqn"

    def __init__(self, channels: ChannelSet, *, seed: int = 0, **kw):
        super().__init__(channels, seed=seed, **kw)
        cfg = QNetConfig(hidden=(128, 128), activation="relu", lr=1e-3, gamma=0.9, batch=64,
                         buffer=10_000, warmup=64, train_every=1, target_sync=100,
                         loss="mse")
        self.qn = _QNet(self.M, self.M, cfg, seed=seed)
        self.eps = 0.9
        self.usage = np.zeros(self.M)
        self.reset()

    def reset(self) -> None:
        self.cur: Optional[int] = None
        self.prev: Optional[tuple[np.ndarray, int]] = None

    def _phi(self, c: int) -> np.ndarray:
        v = np.zeros(self.M)
        v[c] = 1.0
        return v

    def act(self, obs: HopperObs | None) -> int:
        if self.cur is None:
            self.cur = self._random_channel()
            self.usage[self.cur] += 1
            return self.cur
        phi = self._phi(self.cur)
        if obs is not None and self.learning and self.prev is not None:
            p = self.usage / self.usage.sum()
            H = float(-(p[p > 0] * np.log(p[p > 0])).sum())
            r = -2.0 if obs.denied else 1.0 + 0.02 * H
            self.qn.push(self.prev[0], self.prev[1], r, phi)
        eps = self.eps if self.learning else 0.05
        a = self._sample(_eps_greedy_dist(self.qn.values(phi), self.mask, eps))
        self.prev = (phi, a)
        self.cur = a
        self.usage[a] += 1
        if self.learning:
            self.eps = max(0.05, self.eps * 0.995)
        return a


# ====================================================================== D-PACT
class DPactJammer(JammerPolicy):
    """D-PACT-AFH Section VI attackers, attack budget ``M = 1`` of ``K = 12``.

    ``kind``: ``"random"``; ``"sweep"``; ``"folpetti"`` (a FOLPETTI-inspired
    Thompson-sampling bandit attacker rewarded by sighting the emitter on the channel
    it attacked); ``"whitebox"`` (the contextual white-box jammer: it reads the
    learner's current policy and attacks a channel drawn from it -- needs
    ``target``, the hopper).
    """

    def __init__(self, channels, effect, *, kind: str = "random", target=None, seed: int = 0):
        self.channels, self.M, self.effect = channels, channels.size, effect
        self.kind, self.target = kind, target
        self.label = f"dpact_{kind}"
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.a = np.ones(self.M)
        self.b = np.ones(self.M)
        self.j: Optional[int] = None

    def act(self, obs: Observation) -> np.ndarray:
        c = _clean(obs)
        if self.kind == "folpetti" and self.j is not None:
            hit = c == self.j
            self.a[self.j] += float(hit)
            self.b[self.j] += float(not hit)
        self.t += 1
        if self.kind == "random":
            j = int(self.rng.integers(self.M))
        elif self.kind == "sweep":
            j = self.t % self.M
        elif self.kind == "folpetti":
            j = int(np.argmax(self.rng.beta(self.a, self.b)))
        elif self.kind == "whitebox":
            p = self.target.next_policy() if self.target is not None else np.full(self.M, 1 / self.M)
            j = int(self.rng.choice(self.M, p=p))
        else:
            raise ValueError(self.kind)
        self.j = j
        power = np.zeros(self.M)
        power[j] = self.effect.costs()[j]
        return power


class DPactTsallisHopper(_LitHopper):
    """1/2-Tsallis-INF in D-PACT-AFH's Table I environment (K = 12, T = 10^4).

    The learner's loss on the chosen channel is ``1 - r`` with ``r`` eq. (4): zero
    under occupancy (probability 0.15) or outage, else capped spectral efficiency
    ``min(log2(1 + SINR), R_max) / R_max`` with ``P_tx = 1``, noise 0.05, jamming
    power 2, ``R_max = 4`` bit/s/Hz, outage threshold 3 dB and Rayleigh fading on a
    per-channel mean gain (channel quality, drawn once per seed from U(0.3, 1.7)).
    Departure: the contextual (LC-Tsallis-INF) learner is replaced by the plain
    Tsallis-INF on channels -- the contexts only reorder the channels' qualities.
    """

    label = "dpact_tsallis"

    def __init__(self, channels: ChannelSet, *, seed: int = 0, **kw):
        super().__init__(channels, seed=seed, **kw)
        self.quality = np.random.default_rng(seed + 17).uniform(0.3, 1.7, self.M)
        self.reset()

    def reset(self) -> None:
        self.L = np.zeros(self.M)
        self.t = 0
        self.a: Optional[int] = None
        self.p = np.full(self.M, 1.0 / self.M)
        self.goodput: list[float] = []

    def next_policy(self) -> np.ndarray:
        return self._weights(self.t + 1)

    def _weights(self, t: int) -> np.ndarray:
        eta = 2.0 / np.sqrt(max(1, t))
        L = self.L
        x = L.min() - 2.0 / eta
        for _ in range(60):
            w = 4.0 / (eta * (L - x)) ** 2
            f = w.sum() - 1.0
            if abs(f) < 1e-10:
                break
            df = (8.0 / (eta ** 2 * (L - x) ** 3)).sum()
            x = min(x - f / df, L.min() - 1e-9)
        return w / w.sum()

    def reward(self, a: int, jammed: bool) -> float:
        if self.rng.random() < 0.15:
            return 0.0
        h = self.quality[a] * self.rng.exponential(1.0)
        sinr = h / (0.05 + 2.0 * float(jammed) * h)
        if 10 * np.log10(max(sinr, 1e-12)) < 3.0:
            return 0.0
        return float(min(np.log2(1 + sinr), 4.0) / 4.0)

    def act(self, obs: HopperObs | None) -> int:
        if obs is not None and self.a is not None:
            r = self.reward(self.a, obs.denied)
            self.goodput.append(r)
            if self.learning:
                self.L[self.a] += (1.0 - r) / max(self.p[self.a], 1e-6)
        self.t += 1
        self.p = self._weights(self.t)
        self.a = self._sample(self.p)
        return self.a


# ======================================================================== CGSP
class CGSPJammer(_ObliviousJammer):
    """Zhang-Wu-Hu (TVT 2026) fixed-mode jammers at the hop level (M = 10, 2 MHz).

    One hop is ``T_h = 10`` ms; ``"sweep"``: 500 MHz/s across 20 MHz, i.e. 5 MHz =
    2.5 channels per hop, one 2-MHz tone; ``"comb"``: three fixed channels;
    ``"partial"``: a fixed 4-channel block.
    """

    def __init__(self, channels, effect, *, mode: str = "sweep", seed: int = 0):
        self.mode = mode
        super().__init__(channels, effect, seed)

    def levels(self, t: int) -> np.ndarray:
        lv = np.zeros(self.M)
        if self.mode == "sweep":
            lv[int(np.floor(2.5 * t)) % self.M] = 1.0
        elif self.mode == "comb":
            lv[[1, 4, 7]] = 1.0
        elif self.mode == "partial":
            lv[3:7] = 1.0
        else:
            raise ValueError(self.mode)
        return lv


class CGSPDQNHopper(_LitHopper):
    """DQN + coarse-grained spectrum prediction (Zhang, Wu, Hu, TVT 2026), Section V-A.

    ``M = 10`` channels; state: the spectrum waterfall of the last ``history`` hops
    (the paper's 200 x 200 waterfall at 1 ms covers 20 hops of 10 ms); a Q-head and a
    coarse-grained prediction head (the next hop's per-channel jamming) trained
    together at every hop; decision eq. (32): ``argmax Q / 10^(c_hat / 10)`` with
    ``c_hat`` the predicted received power in dBm (50-dBm jamming, noise floor).
    ``lr = 1e-4`` for both heads, mini-batch 64, memory ``|D_Q| = 1000``, target sync
    ``N_u = 1000``, ``gamma = 0.1``; one episode = 100 hops. Reward: 1 if the SINR met
    the 0-dB threshold, else 0. Departures: MLPs (128-64) instead of the CNN of their
    Table I; exploration (not given) epsilon-greedy 1 -> 0.05 over 30 episodes.
    ``aux=False`` is the "standard DRL-based approach" baseline of their Fig. 8.
    """

    label = "cgsp_dqn"

    def __init__(self, channels: ChannelSet, *, history: int = 20, aux: bool = True,
                 seed: int = 0, **kw):
        super().__init__(channels, seed=seed, **kw)
        self.history, self.aux = int(history), bool(aux)
        self.label = "cgsp_dqn" if aux else "waterfall_dqn"
        cfg = QNetConfig(hidden=(128, 64), activation="relu", lr=1e-4, gamma=0.1, batch=64,
                         buffer=1000, warmup=64, train_every=1, target_sync=1000,
                         loss="mse")
        dim = self.M * self.history
        self.qn = _QNet(dim, self.M, cfg, seed=seed)
        r = np.random.default_rng(seed + 5)
        self.pred = nn.MLP([dim, 128, 64, self.M], r, act=nn.relu)
        self.popt = nn.Adam(self.pred.parameters(), lr=1e-4, clip_norm=10.0)
        self.pbuf: deque = deque(maxlen=64)         # |D_C| = 64
        self.n = 0
        self.reset()

    @property
    def eps(self) -> float:
        if not self.learning:
            return 0.0
        return max(0.05, 1.0 - 0.95 * self.n / 3000.0)

    def reset(self) -> None:
        self.hist = deque([np.zeros(self.M)] * self.history, maxlen=self.history)
        self.prev: Optional[tuple[np.ndarray, int]] = None

    def _cg(self, phi) -> np.ndarray:
        with nn.no_grad():
            z = self.pred(nn.Tensor(phi[None].astype(nn.DTYPE))).data[0]
        return 1.0 / (1.0 + np.exp(-z))           # predicted jamming probability

    def act(self, obs: HopperObs | None) -> int:
        if obs is not None:
            jm = _jam_vec(obs, self.M)
            if self.learning and self.prev is not None:
                s_prev = self.prev[0]
                self.pbuf.append((s_prev, jm))
            self.hist.append(jm)
        phi = np.concatenate(list(self.hist))
        if obs is not None and self.learning and self.prev is not None:
            self.qn.push(self.prev[0], self.prev[1], 0.0 if obs.denied else 1.0, phi)
            if self.aux and len(self.pbuf) >= 16:
                idx = self.rng.integers(0, len(self.pbuf), size=min(64, len(self.pbuf)))
                X = np.stack([self.pbuf[i][0] for i in idx]).astype(nn.DTYPE)
                Y = np.stack([self.pbuf[i][1] for i in idx]).astype(nn.DTYPE)
                self.popt.zero_grad()
                out = nn.sigmoid(self.pred(nn.Tensor(X)))
                nn.mse(out, Y).backward()
                self.popt.step()
        q = self.qn.values(phi)
        if self.aux:
            c_hat_mw = 1e-3 + self._cg(phi) * 1e5        # 50 dBm jamming over the floor
            score = np.maximum(q, 1e-6) / c_hat_mw
        else:
            score = q
        a = self._sample(_eps_greedy_dist(score, self.mask, self.eps))
        self.prev = (phi, a)
        self.n += 1
        return a


# ======================================================================= Zhao
def zhao_matrices(M: int, T: int, seed: int) -> list[np.ndarray]:
    """Zhao et al. (ICECE 2022) time-frequency jamming matrices (T x M, 1 = jammed).

    Two linear sweeps (random start, +1 bin per slot) and three random periodic
    patterns (``N = 2`` bins per slot, redrawn each slot, repeating every ``T``).
    At least one bin is free in every slot, as the paper assumes.
    """
    rng = np.random.default_rng(seed)
    mats = []
    for _ in range(2):
        m0 = int(rng.integers(M))
        J = np.zeros((T, M))
        J[np.arange(T), (m0 + np.arange(T)) % M] = 1
        mats.append(J)
    for _ in range(3):
        J = np.zeros((T, M))
        for t in range(T):
            J[t, rng.choice(M, size=2, replace=False)] = 1
        mats.append(J)
    return mats


def zhao_rcl_patterns(M: int, T: int, seed: int) -> list[np.ndarray]:
    """Zhao et al. (VTC 2025) patterns: linear sweep, continuous pulse, high pressure.

    Continuous pulse: ``N = 3`` non-adjacent bins for ``T0 = 3`` slots then ``H = 3``
    other non-adjacent bins for the rest of the period. High pressure: all but two
    bins jammed, the free pair moving every slot.
    """
    rng = np.random.default_rng(seed)
    sweep = np.zeros((T, M))
    sweep[np.arange(T), np.arange(T) % M] = 1
    pulse = np.zeros((T, M))
    a = rng.choice(np.arange(0, M, 2), 3, replace=False)
    b = rng.choice(np.setdiff1d(np.arange(1, M, 2), a), 3, replace=False)
    pulse[:3, a] = 1
    pulse[3:, b] = 1
    high = np.ones((T, M))
    for t in range(T):
        high[t, rng.choice(M, 2, replace=False)] = 0
    return [sweep, pulse, high]


class MatrixJammer(_ObliviousJammer):
    """Plays a sequence of periodic jamming matrices, ``switch_every`` periods each."""

    def __init__(self, channels, effect, mats: list[np.ndarray], *, schedule: list[int],
                 switch_every: int = 20, seed: int = 0):
        self.mats, self.schedule, self.switch = mats, list(schedule), int(switch_every)
        self.T = mats[0].shape[0]
        self.clock = 0
        super().__init__(channels, effect, seed)

    def reset(self) -> None:
        super().reset()

    def current(self, t: int) -> int:
        k = (t // self.T) // self.switch
        return self.schedule[k % len(self.schedule)]

    def levels(self, t: int) -> np.ndarray:
        return self.mats[self.current(t)][t % self.T].copy()


def _period_return(J: np.ndarray, chans: np.ndarray, r_s: float, l_h: float,
                   fail: float | None = None) -> float:
    """Zhao's per-period total reward: ``(N_c - N_f) r_s - N_h l_h``."""
    T = J.shape[0]
    ok = J[np.arange(T), chans] == 0
    hops = int((chans[1:] != chans[:-1]).sum())
    return float(ok.sum() * r_s - (~ok).sum() * (fail if fail is not None else r_s) - hops * l_h)


class _PeriodicLearner(_LitHopper):
    """Shared: a tabular/DQN policy over state ``(slot in period, last channel)``."""

    def __init__(self, channels, *, T: int, r_s: float, l_h: float, r0: float, seed=0, **kw):
        super().__init__(channels, seed=seed, **kw)
        self.T, self.r_s, self.l_h, self.r0 = int(T), float(r_s), float(l_h), float(r0)
        self.reset()

    def reward(self, jammed: bool, hopped: bool) -> float:
        return (-self.r_s if jammed else self.r_s) - (self.l_h if hopped else 0.0)

    def reset(self) -> None:
        self.t = 0
        self.cur: Optional[int] = None
        self.period: list[tuple[int, bool]] = []
        self.sensed = np.zeros((self.T, self.M))
        self.trainings = 0
        self.good: list[bool] = []

    # subclasses implement: greedy(s_slot, c) -> channel ; train_on(J) ; ensure(J)
    def act(self, obs: HopperObs | None) -> int:
        if obs is not None:
            self.sensed[(self.t - 1) % self.T] = _jam_vec(obs, self.M)
            self.period.append((int(obs.last_channel), bool(obs.denied)))
            if len(self.period) == self.T:
                ch = np.array([c for c, _ in self.period])
                J = self.sensed.copy()
                r = _period_return(J, ch, self.r_s, self.l_h)
                self.good.append(r >= self.r0)
                if r < self.r0 and self.learning:
                    self.adapt(J)
                self.period = []
        if self.cur is None:
            self.cur = self._random_channel()
        else:
            self.cur = self.greedy(self.t % self.T, self.cur)
            p = np.zeros(self.M)
            p[self.cur] = 1.0
            self.last_dist = p
        self.t += 1
        return self.cur

    def _episode_q(self, J, Q, alpha, gamma, eps, iters, sarsa: bool):
        """Simulated training periods on the sensed matrix ``J`` (Alg. 1)."""
        T, M = J.shape
        for _ in range(iters):
            c = int(self.rng.integers(M))
            a = self._eps(Q[0, c], eps)
            for t in range(T):
                s = (t, c)
                r = self.reward(J[t, a] > 0, a != c)
                t2 = (t + 1) % T
                a2 = self._eps(Q[t2, a], eps)
                boot = Q[t2, a, a2] if sarsa else Q[t2, a].max()
                Q[t, c, a] += alpha * (r + gamma * boot - Q[t, c, a])
                c, a = a, a2
        return Q

    def _eps(self, q, eps) -> int:
        if self.rng.random() < eps:
            return int(self.rng.integers(self.M))
        return int(self.rng.choice(np.flatnonzero(q >= q.max() - 1e-9)))


class ZhaoSarsaMigrationHopper(_PeriodicLearner):
    """SARSA FH with migration (transfer) learning (Zhao, Wang, Tang, ICECE 2022).

    ``M = 5`` bins, period ``T = 5``; state: (next slot, last bin), action: next bin;
    reward: ``r_com = 100`` success / ``-100`` jammed, minus ``r_hop = 20`` per hop;
    SARSA with ``eps = 0.5``, ``gamma = 0.5``; quality threshold ``r0 = 400``. When a
    period's return falls below ``r0`` the radio retrains for 50 iterations *from its
    current Q-table* (the migration) on the jamming matrix it sensed in that period.
    Not given (assumed): SARSA step size 0.5. The deployed policy is greedy.
    """

    label = "zhao_sarsa_mig"

    def __init__(self, channels, *, seed: int = 0, iters: int = 50, **kw):
        self.iters = int(iters)
        super().__init__(channels, T=5, r_s=100.0, l_h=20.0, r0=400.0, seed=seed, **kw)
        self.Q = np.zeros((self.T, self.M, self.M))

    def adapt(self, J):
        self.trainings += 1
        self._episode_q(J, self.Q, 0.5, 0.5, 0.5, self.iters, sarsa=True)

    def greedy(self, slot, c):
        q = self.Q[slot, c]
        return int(self.rng.choice(np.flatnonzero(q >= q.max() - 1e-9)))


class ZhaoRCLHopper(_PeriodicLearner):
    """Memory-driven anti-jamming via reinforced continual learning (Zhao et al. 2025).

    ``M = 8`` bins, period ``T = 8``; Q-learning rate 0.8, discount 0.2;
    ``r_s = 100``, ``l_h = 20``; ``r0 = 640``. A base Q-network (64 units per hidden
    layer) learns the first jamming; each new jamming adds 96 units per hidden layer
    trained only on that task, so earlier tasks are never overwritten, and a past
    jamming that reappears is met by its stored sub-network without retraining.
    Departure: each task's added units are kept as a separate per-task value table
    over the (slot, bin) x bin MDP (64 states) -- functionally the same expansion
    (new capacity per task, old capacity frozen) at a fraction of the cost. On a
    quality drop the radio first tries every stored task (one period each on the
    sensed matrix); only if none reaches ``r0`` does it train a new one.
    """

    label = "zhao_rcl"

    def __init__(self, channels, *, seed: int = 0, iters: int = 300, **kw):
        self.iters = int(iters)
        super().__init__(channels, T=8, r_s=100.0, l_h=20.0, r0=640.0, seed=seed, **kw)
        self.tasks: list[np.ndarray] = []
        self.active: Optional[int] = None

    def _score(self, Q, J) -> float:
        T = self.T
        best = -np.inf
        for c0 in range(self.M):
            ch, c = [], c0
            for t in range(T):
                c = int(np.argmax(Q[t, c]))
                ch.append(c)
            best = max(best, _period_return(J, np.array(ch), self.r_s, self.l_h))
        return best

    def adapt(self, J):
        for k, Q in enumerate(self.tasks):
            if self._score(Q, J) >= self.r0:
                self.active = k
                return
        self.trainings += 1
        Q = np.zeros((self.T, self.M, self.M))
        self._episode_q(J, Q, 0.8, 0.2, 0.2, self.iters, sarsa=False)
        self.tasks.append(Q)
        self.active = len(self.tasks) - 1

    def greedy(self, slot, c):
        if self.active is None:
            return self._random_channel()
        q = self.tasks[self.active][slot, c]
        return int(np.argmax(q))


# ====================================================================== DRLFHS
def hamming_autocorr(seq: np.ndarray) -> int:
    """Maximum out-of-phase periodic Hamming autocorrelation ``H_a``."""
    N = len(seq)
    return max(int((seq == np.roll(seq, -k)).sum()) for k in range(1, N))


def lempel_bound(q: int, N: int) -> int:
    """Lempel-Greenberger lower bound on ``H_a`` for a q-ary length-N FHS."""
    b = N % q
    return int(np.ceil((N - b) * (N + b - q) / (q * (N - 1))))


def search_optimal_fhs(q: int = 3, N: int = 16, seed: int = 0, max_iter: int = 200_000
                       ) -> np.ndarray:
    """A q-ary length-N FHS meeting the Lempel bound (the DRLFHS search target).

    Departure: DRLFHS finds these by MCTS guided by a CNN over 2000 episodes
    (m = 900 simulations, Dirichlet 0.05, G = 50, b = 64); only its *output* -- an
    optimal FHS -- matters to an observer, so a stochastic local search is used.
    """
    rng = np.random.default_rng(seed)
    target = lempel_bound(q, N)
    best = rng.integers(q, size=N)
    h = hamming_autocorr(best)
    for _ in range(max_iter):
        if h <= target:
            break
        cand = best.copy()
        cand[rng.integers(N)] = rng.integers(q)
        hc = hamming_autocorr(cand)
        if hc <= h or rng.random() < 0.02:
            best, h = cand, hc
    return best


class DRLFHSHopper(_LitHopper):
    """Hops an optimal q = 3, length-16 FHS periodically from a keyed phase.

    ``channels`` has ``q = 3`` entries (the FHS alphabet). ``last_dist`` without the
    key: the emitter's position in the period is unknown at the start; an observer
    who knows the sequence and has locked the phase predicts it exactly, so the
    oracle view used is the sequence's symbol given the true phase (a point mass).
    """

    label = "drlfhs"

    def __init__(self, channels: ChannelSet, *, N: int = 16, seed: int = 0, **kw):
        super().__init__(channels, seed=seed, **kw)
        self.seq = search_optimal_fhs(self.M, N, seed=seed)
        self.reset()

    def reset(self) -> None:
        self.k = int(self.rng.integers(len(self.seq)))

    def act(self, obs: HopperObs | None) -> int:
        c = int(self.seq[self.k % len(self.seq)])
        self.k += 1
        p = np.zeros(self.M)
        p[c] = 1.0
        self.last_dist = p
        return c


# ======================================================================= radar
class RadarSweepJammer(JammerPolicy):
    """Ailiya et al. (TVT 2022) swept-frequency jammer with an intercept receiver.

    Each pulse it jams ``M_jam`` not-yet-visited frequencies of its random-order sweep
    over all ``L``; its intercept receiver covers ``M_int`` frequencies per pulse
    (its own random-order sweep) and detects a radar pulse there with
    ``p_d = 0.5 erfc(sqrt(-ln p_fa) - sqrt(eta + 0.5))``, ``eta = P h_RJ G_J / chi_J^2``;
    an intercepted carrier is jammed on the next pulse. Needs the radar (``target``)
    for the pulse power (the interception is physical, not a sensor detection).
    """

    label = "radar_sweep"

    def __init__(self, channels, effect, *, M_jam: int = 15, M_int: int = 15, target=None,
                 seed: int = 0):
        self.channels, self.L, self.effect = channels, channels.size, effect
        self.M_jam, self.M_int, self.target = int(M_jam), int(M_int), target
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.order = self.rng.permutation(self.L)
        self.pos = 0
        self.iorder = self.rng.permutation(self.L)
        self.ipos = 0
        self.react: Optional[int] = None
        self.intercepts = 0

    @staticmethod
    def p_detect(P: float) -> float:
        from math import erfc, log, sqrt
        eta = P * 1e-6 * 4.0 / 1e-3
        return 0.5 * erfc(sqrt(-log(1e-9)) - sqrt(eta + 0.5))

    def act(self, obs: Observation) -> np.ndarray:
        # interception of the pulse just sent (frequency known to the radar target)
        if self.target is not None and self.target.cur is not None:
            cov = self.iorder[self.ipos:self.ipos + self.M_int]
            self.ipos = (self.ipos + self.M_int) % self.L
            if self.ipos < self.M_int:
                self.iorder = self.rng.permutation(self.L)
            f = self.target.cur
            if f in cov and self.rng.random() < self.p_detect(self.target.power()):
                self.react = f
                self.intercepts += 1
            else:
                self.react = None
        if self.pos + self.M_jam > self.L:
            self.order = self.rng.permutation(self.L)
            self.pos = 0
        jam = list(self.order[self.pos:self.pos + self.M_jam])
        self.pos += self.M_jam
        if self.react is not None:
            jam.append(self.react)
        power = np.zeros(self.L)
        power[jam] = self.effect.costs()[jam]
        return power


class RadarQFHHopper(_LitHopper):
    """Q-learning adaptive FH interval for frequency-agile radar (Ailiya et al. 2022).

    Table I/II verbatim: ``L = 600`` carriers, 600 pulses per pulse train (episode),
    500 episodes, ``gamma = 0.9``, ``alpha = 0.001``, epsilon 0.1; pulse widths 50/60/80
    us with powers 5/6/8 kW; hopping cost ``c = 1``; ``w_IF = w_LPI = 0.5``. State
    ``(n_hat, tau_j)``: pulses since the last hop (0 = this pulse was jammed) and the
    pulse width; actions hop / stay (stay forbidden at ``n_hat = 0`` or
    ``n_max = L - 1``). Reward eq. (13): ``w_IF Phi + w_LPI Omega`` with ``Phi`` eq. (14)
    (normalised SNR increment if stayed and not jammed, 0 if jammed, ``-c`` if hopped)
    and ``Omega = -(tau_j)_norm`` eq. (16). A hop draws a new carrier uniformly from
    the other ``L - 1`` and a random pulse width (Section II-A).
    """

    label = "radar_qfh"

    def __init__(self, channels: ChannelSet, *, seed: int = 0, eps: float = 0.1,
                 alpha: float = 0.001, gamma: float = 0.9, **kw):
        super().__init__(channels, seed=seed, **kw)
        self.W = 3
        self.powers = np.array([5000.0, 6000.0, 8000.0])
        self.p_norm = (self.powers - self.powers.min()) / np.ptp(self.powers)
        self.t_norm = (np.array([50.0, 60.0, 80.0]) - 50.0) / 30.0
        self.eps_v, self.alpha, self.gamma = float(eps), float(alpha), float(gamma)
        self.nmax = self.M - 1
        self.Q = np.zeros((self.M, self.W, 2))            # [..., 0] = hop, [..., 1] = stay
        self.Q[0, :, 1] = -np.inf
        self.Q[self.nmax, :, 1] = -np.inf
        self.reset()

    def power(self) -> float:
        return float(self.powers[self.tau])

    def reset(self) -> None:
        self.cur: Optional[int] = None
        self.n = 1
        self.tau = int(self.rng.integers(self.W))
        self.prev: Optional[tuple[int, int, int]] = None
        self.hops = 0

    def start_episode(self) -> None:
        self.reset()

    def _choose(self) -> int:
        q = self.Q[self.n, self.tau]
        allowed = np.isfinite(q)
        if self.learning and self.rng.random() < self.eps_v:
            return int(self.rng.choice(np.flatnonzero(allowed)))
        return int(np.argmax(np.where(allowed, q, -np.inf)))

    def act(self, obs: HopperObs | None) -> int:
        if self.cur is None:
            self.cur = int(self.rng.integers(self.M))
            self._set_dist(hop=True)
            return self.cur
        jammed = bool(obs.denied) if obs is not None else False
        hopped = self.prev is not None and self.prev[2] == 0
        # state reached by the last action
        self.n = 0 if jammed else (1 if hopped else min(self.n + 1, self.nmax))
        if self.learning and self.prev is not None:
            n0, t0, a0 = self.prev
            phi = -1.0 if a0 == 0 else (0.0 if jammed else float(self.p_norm[self.tau]))
            r = 0.5 * phi + 0.5 * (-float(self.t_norm[self.tau]))
            boot = np.max(self.Q[self.n, self.tau][np.isfinite(self.Q[self.n, self.tau])])
            self.Q[n0, t0, a0] += self.alpha * (r + self.gamma * boot - self.Q[n0, t0, a0])
        a = self._choose()
        self.prev = (self.n, self.tau, a)
        if a == 0:
            others = int(self.rng.integers(self.M - 1))
            self.cur = others + (others >= self.cur)
            self.tau = int(self.rng.integers(self.W))
            self.hops += 1
            self._set_dist(hop=True)
        else:
            self._set_dist(hop=False)
        return self.cur

    def _set_dist(self, hop: bool) -> None:
        # oracle without the key: the stay/hop decision is known from (n, tau) and Q;
        # a hop lands uniformly on the other L - 1 carriers
        q = self.Q[self.n, self.tau]
        p_stay = 0.0 if not np.isfinite(q[1]) else (
            (1 - self.eps_v) * float(q[1] > q[0]) + self.eps_v / 2 if self.learning
            else float(q[1] > q[0]))
        p = np.full(self.M, (1 - p_stay) / max(1, self.M - 1))
        prev = self.cur
        p[prev] = p_stay
        self.last_dist = p / p.sum()


# ================================================================== predictors
class DDPGPredictor:
    """DDPG next-hop predictor (Tuong et al., ICOIN 2026), at the channel level.

    State: the last ``k = 8`` sub-BDW records -- for each observed dwell its
    normalised centre frequency, normalised dwell length and a sighting flag; action:
    the predicted normalised centre frequency and signalling time of the next dwell
    (sigmoid outputs). Reward: ``R = a f_r(F) + b f_r(T)``, ``f_r = M A - N B`` with
    ``A`` the overlap of the predicted and true frequency ranges (time spans),
    ``B = 1 - A``, ``M = 0.9``, ``N = 0.1``, ``a = 0.7``, ``b = 0.3``. Batch 32,
    ``gamma = 0.9``, learning rate 0.001 (Adam), target copies every ``G = 100``
    steps; Gaussian exploration noise 0.1. Departures: plain MLP actor/critic
    (64-64) instead of the residual, spectrally regularised ones; a per-slot
    predictor: the predicted dwell drives ``predict()`` -- the current channel while
    the predicted dwell lasts, the predicted centre after.
    """

    def __init__(self, M: int, *, k: int = 8, seed: int = 0):
        self.M, self.k = int(M), int(k)
        self.rng = np.random.default_rng(seed)
        r = np.random.default_rng(seed + 1)
        dim = 3 * self.k
        self.actor = nn.MLP([dim, 64, 64, 2], r, act=nn.relu)
        self.critic = nn.MLP([dim + 2, 64, 64, 1], r, act=nn.relu)
        self.actor_t = nn.MLP([dim, 64, 64, 2], r, act=nn.relu)
        self.critic_t = nn.MLP([dim + 2, 64, 64, 1], r, act=nn.relu)
        self.actor_t.copy_from(self.actor)
        self.critic_t.copy_from(self.critic)
        self.aopt = nn.Adam(self.actor.parameters(), lr=1e-3, clip_norm=5.0)
        self.copt = nn.Adam(self.critic.parameters(), lr=1e-3, clip_norm=5.0)
        self.buf: deque = deque(maxlen=20_000)
        self.steps = 0
        self.learning = True
        self.reset()

    def reset(self) -> None:
        self.records: deque = deque([(0.5, 0.0, 0.0)] * self.k, maxlen=self.k)
        self.cur: Optional[int] = None
        self.dwell = 0
        self.pending: Optional[tuple[np.ndarray, np.ndarray]] = None
        self.since = 0

    def _state(self) -> np.ndarray:
        return np.asarray(self.records, float).ravel()

    def _act(self, s: np.ndarray, noise: bool) -> np.ndarray:
        with nn.no_grad():
            z = self.actor(nn.Tensor(s[None].astype(nn.DTYPE))).data[0]
        a = 1.0 / (1.0 + np.exp(-z))
        if noise and self.learning:
            a = np.clip(a + self.rng.normal(0, 0.1, 2), 0, 1)
        return a

    def _reward(self, a: np.ndarray, c: int, d: int) -> float:
        fc = a[0] * (self.M - 1)
        A_f = max(0.0, 1.0 - abs(fc - c))
        td = a[1] * 16.0
        A_t = max(0.0, 1.0 - abs(td - d) / max(d, 1))
        fr = lambda A: 0.9 * A - 0.1 * (1.0 - A)
        return 0.7 * fr(A_f) + 0.3 * fr(A_t)

    def _learn(self) -> None:
        if len(self.buf) < 64:
            return
        idx = self.rng.integers(0, len(self.buf), size=32)
        S, A, R, S2 = (np.stack([self.buf[i][j] for i in idx]) for j in range(4))
        S, A, S2 = (x.astype(nn.DTYPE) for x in (S, A, S2))
        with nn.no_grad():
            a2 = nn.sigmoid(self.actor_t(nn.Tensor(S2))).data
            q2 = self.critic_t(nn.Tensor(np.concatenate([S2, a2], 1))).data[:, 0]
        y = R.astype(nn.DTYPE) + 0.9 * q2
        self.copt.zero_grad()
        q = self.critic(nn.Tensor(np.concatenate([S, A], 1)))
        nn.mse(q[:, 0], y).backward()
        self.copt.step()
        self.aopt.zero_grad()
        a = nn.sigmoid(self.actor(nn.Tensor(S)))
        qa = self.critic(nn.concat([nn.Tensor(S), a], axis=1))
        (-nn.tmean(qa)).backward()
        self.aopt.step()
        self.steps += 1
        if self.steps % 100 == 0:
            self.actor_t.copy_from(self.actor)
            self.critic_t.copy_from(self.critic)

    def observe(self, obs: Observation) -> None:
        c = _clean(obs)
        self.since += 1
        if c is None:
            return
        if self.cur is None:
            self.cur, self.dwell = c, 1
            return
        if c == self.cur:
            self.dwell += 1
            return
        # a hop ended the dwell: close the record, score the pending prediction
        s = self._state()
        self.records.append((self.cur / max(1, self.M - 1), min(self.dwell, 16) / 16.0, 1.0))
        s2 = self._state()
        if self.pending is not None and self.learning:
            ps, pa = self.pending
            r = self._reward(pa, c, self.dwell)
            self.buf.append((ps, pa, r, s2))
            self._learn()
        self.pending = (s2, self._act(s2, noise=True))
        self.cur, self.dwell = c, 1

    def predict(self) -> np.ndarray:
        p = np.full(self.M, 1e-3)
        if self.cur is None or self.pending is None:
            return p / p.sum()
        a = self.pending[1] if not self.learning else self._act(self.pending[0], False)
        stay_len = a[1] * 16.0
        if self.dwell < stay_len:
            p[self.cur] = 1.0
        else:
            p[int(np.clip(round(a[0] * (self.M - 1)), 0, self.M - 1))] = 1.0
        return p / p.sum()


class SurrogateDQNJammer(JammerPolicy):
    """Surrogate-enhanced black-box RL jammer (Arif et al., JSAC 2026), channel level.

    State: the last ``L = 5`` slots of the jammer's own detections and its own
    jamming actions (its surrogate of the link's hidden state, Algorithm 3); no ACK
    access: its utility is a sighting of the emitter on a channel it jammed in the
    next slot (what a black-box jammer can measure). DQN with epsilon-greedy
    (0.1), updated every slot. The paper jams one fixed channel with waveform/power
    choices; here the action is the ``n_tones`` channels to jam.
    """

    label = "surrogate_dqn"

    def __init__(self, channels, effect, *, n_tones: int = 3, L: int = 5, seed: int = 0):
        self.channels, self.M, self.effect = channels, channels.size, effect
        self.n_tones, self.Lh = int(n_tones), int(L)
        cfg = QNetConfig(hidden=(64, 64), activation="relu", lr=1e-3, gamma=0.5, batch=32,
                         warmup=64, train_every=1, target_sync=200, double=True, loss="huber")
        self.qn = _QNet(2 * self.M * self.Lh, self.M, cfg, seed=seed)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.det = deque([np.zeros(self.M)] * self.Lh, maxlen=self.Lh)
        self.jam = deque([np.zeros(self.M)] * self.Lh, maxlen=self.Lh)
        self.pending: Optional[tuple[np.ndarray, int, np.ndarray]] = None

    def act(self, obs: Observation) -> np.ndarray:
        m = obs.detection_mask().astype(float)
        s_prev = None
        if self.pending is not None:
            s_prev, a_prev, jm = self.pending
        self.det.append(m)
        s = np.concatenate([*self.det, *self.jam])
        if s_prev is not None:
            r = float((m * jm).sum() > 0)
            self.qn.push(s_prev, a_prev, r, s)
        q = self.qn.values(s)
        if self.rng.random() < 0.1:
            a = int(self.rng.integers(self.M))
        else:
            a = int(np.argmax(q + 1e-9 * self.rng.random(self.M)))
        q2 = q.copy()
        q2[a] = np.inf
        top = np.argsort(q2 + 1e-9 * self.rng.random(self.M))[::-1][:self.n_tones]
        jm = np.zeros(self.M)
        jm[top] = 1.0
        self.jam.append(jm)
        self.pending = (s, a, jm)
        return jm * self.effect.costs()


# ==================================================================== registry
@dataclass
class PaperSpec:
    """One published scheme at its paper's parameters, for the paper-protocol runs.

    ``build(channels, effect, seed) -> (hopper, home_jammer)``; the hopper is trained
    for ``train_slots`` in episodes of ``episode`` slots against its home jammer
    (the paper's budget), then deployed -- still learning -- for ``eval_slots``.
    ``repro(hopper, jammer, effect, train_out, rng)`` measures the paper's own metric;
    ``reported`` is what the paper reports for it.
    """

    name: str
    label: str
    citation: str
    M: int
    build: Callable
    train_slots: int
    episode: int
    eval_slots: int
    reported: dict
    repro: Callable
    eval_episode: Optional[int] = None

    def __post_init__(self) -> None:
        if self.eval_episode is None:
            self.eval_episode = self.episode


def _qi_build(kind: str):
    from fhew.rl.literature import QiBlockingJammer, WAHConfig, WAHDQNHopper, WAHQLHopper

    def build(ch, effect, seed):
        cfg = WAHConfig(T=9)
        if kind == "ql":
            h = WAHQLHopper(ch, cfg=cfg, seed=seed)
        else:
            net = QNetConfig(hidden=(40, 40), activation="tanh", gamma=cfg.gamma, batch=4000,
                             buffer=10_000, warmup=4000, train_every=40, target_sync=120,
                             optimizer="sgd_momentum", lr=0.01)
            h = WAHDQNHopper(ch, cfg=cfg, net=net, eps_start=0.005, eps_decay=0.99, seed=seed)
        return h, QiBlockingJammer(ch, effect, t_cycle=3, T=9, fixed=True, seed=seed)
    return build


def _qi_repro(h, jam, effect, out, rng):
    d = out["denied"].reshape(-1, 9)[-500:]
    hp = out["hopped"].reshape(-1, 9)[-500:]
    U = ((~d).sum(1) * 100 - hp.sum(1) * 10 - d.sum(1) * 100).mean()
    return {"success": float(1 - d.mean()), "U": float(U)}


def _zhang_build(ch, effect, seed):
    from fhew.rl.literature import ParamQHopper, ZhangComplexJammer
    return ParamQHopper(ch, kind="haql", seed=seed), ZhangComplexJammer(ch, effect, seed=seed)


def _zhang_repro(h, jam, effect, out, rng):
    """Table 1 protocol: runs reaching >= 99.5 % of the optimal EE in environments 1-4."""
    from fhew.rl.literature import ZhangConfig, ZhangEEModel, ZhangQSolver, zhang_waterfall
    cfg = ZhangConfig()
    seq = rng.integers(0, 60, size=(cfg.n_sequences, 4096))
    model = ZhangEEModel(cfg, 60, seq)
    res = {}
    for kind in ("haql", "sarsa", "eps_ql"):
        hits = 0
        for env in (1, 2, 3, 4):
            for r in range(5):
                phi = model.table(zhang_waterfall(env, 60, cfg.T, rng=rng),
                                  rng.exponential(1.0, cfg.T))
                s, _ = ZhangQSolver(cfg, kind).solve(phi, rng)
                hits += int(phi[s] >= 0.995 * phi.max())
        res[f"{kind}_near_opt"] = hits / 20
    return res


def _cheng_build(ch, effect, seed):
    return ChengMADRQNHopper(ch, seed=seed), ChengJammer(ch, effect, mode="sweep", seed=seed)


def _cheng_repro(h, jam, effect, out, rng):
    d = out["denied"].reshape(-1, 500).mean(1)
    return {"jam_first10": float(d[:10].mean()), "jam_last50": float(d[-50:].mean())}


def _grekhov_build(ch, effect, seed):
    return GrekhovDQNHopper(ch, seed=seed), GrekhovMarkovJammer(ch, effect, seed=seed + 1)


def _grekhov_repro(h, jam, effect, out, rng):
    s = ~out["denied"]
    cum = np.cumsum(s) / np.arange(1, len(s) + 1)
    return {f"cum{k}": float(cum[k - 1]) for k in (200, 600, 1000, 1400) if k <= len(s)}


def _dpact_build(ch, effect, seed):
    h = DPactTsallisHopper(ch, seed=seed)
    return h, DPactJammer(ch, effect, kind="whitebox", target=h, seed=seed + 1)


def _dpact_repro(h, jam, effect, out, rng):
    return {"hit_whitebox": float(out["denied"].mean()), "goodput_mbps": 4.0 * float(np.mean(h.goodput))}


def _cgsp_build(ch, effect, seed):
    return CGSPDQNHopper(ch, seed=seed), CGSPJammer(ch, effect, mode="sweep", seed=seed)


def _cgsp_repro(h, jam, effect, out, rng):
    s = 1 - out["denied"].reshape(-1, 100).mean(1)
    return {"throughput_first10": float(s[:10].mean()), "throughput_last20": float(s[-20:].mean())}


def _zhao_build(ch, effect, seed):
    mats = zhao_matrices(5, 5, seed)
    return (ZhaoSarsaMigrationHopper(ch, seed=seed),
            MatrixJammer(ch, effect, mats, schedule=list(range(5)), switch_every=20, seed=seed))


def _zhao_repro(h, jam, effect, out, rng):
    return {"good_rate": float(np.mean(h.good)), "retrainings": int(h.trainings)}


def _rcl_build(ch, effect, seed):
    mats = zhao_rcl_patterns(8, 8, seed)
    return (ZhaoRCLHopper(ch, seed=seed),
            MatrixJammer(ch, effect, mats, schedule=[0, 1, 2, 0, 1, 2], switch_every=30,
                         seed=seed))


def _rcl_repro(h, jam, effect, out, rng):
    g = np.asarray(h.good, float)
    n = len(g) // 2
    return {"good_first_pass": float(g[:n].mean()), "good_recurrence": float(g[n:].mean()),
            "trainings": int(h.trainings), "patterns": 3}


def _drlfhs_build(ch, effect, seed):
    from fhew.rl.literature import QiBlockingJammer
    return DRLFHSHopper(ch, seed=seed), QiBlockingJammer(ch, effect, t_cycle=3, T=3, barrage_frac=0.0,
                                                         seed=seed)


def _drlfhs_repro(h, jam, effect, out, rng):
    return {"H_a": hamming_autocorr(h.seq), "lempel_bound": lempel_bound(3, len(h.seq))}


def _radar_build(ch, effect, seed):
    h = RadarQFHHopper(ch, seed=seed)
    return h, RadarSweepJammer(ch, effect, M_jam=15, M_int=15, target=h, seed=seed + 1)


def _radar_repro(h, jam, effect, out, rng):
    from fhew.rl.literature import rollout
    jams, hops, inter = [], [], []
    for _ in range(20):                          # 20 more pulse trains, still learning
        h.hops = 0
        r = rollout(h, jam, effect, n_slots=600, episode=600, rng=rng)
        jams.append(r["denied"].sum())
        hops.append(h.hops)
        inter.append(jam.intercepts)
    return {"jammed_per_PT": float(np.mean(jams)), "hops_per_PT": float(np.mean(hops)),
            "intercepts_per_PT": float(np.mean(inter))}


PAPERS: dict[str, PaperSpec] = {s.name: s for s in [
    PaperSpec("wah_dqn", "WAH-DQN", "Qi et al., IEEE TVT 73(3) 2024", 120, _qi_build("dqn"),
              8000 * 9, 9, 2025, {"success": "~0.80-0.90", "U": "~440 at (120, 9, 3)"},
              _qi_repro),
    PaperSpec("wah_ql", "WAH-QL", "Qi et al., IEEE TVT 73(3) 2024", 120, _qi_build("ql"),
              8000 * 9, 9, 2025, {"success": "~0.64 at N = 120", "U": "~36 at (120, 9, 3)"},
              _qi_repro),
    PaperSpec("haql", "HAQL", "Zhang, Zhao, Zheng, China Commun. 23(2) 2026", 60, _zhang_build,
              0, 100, 2000, {"haql_near_opt": "194/200 = 0.97", "sarsa_near_opt": "0.80",
                             "eps_ql_near_opt": "0.82"}, _zhang_repro),
    PaperSpec("cheng_madrqn", "MA-DRQN", "Cheng, Ling, Zhu, IEEE OJ-COMS 6, 2025", 50,
              _cheng_build, 500 * 500, 500, 2000,
              {"SINR": "17.2 -> 21.9 dB (sweep), converged by ~100 episodes"}, _cheng_repro),
    PaperSpec("grekhov_dqn", "DQN (Grekhov)", "Grekhov et al., arXiv 2601.06095, 2026", 16,
              _grekhov_build, 1500, 1500, 2000,
              {"cum200": 0.875, "cum600": 0.93, "cum1000": 0.958, "cum1400": 0.9686},
              _grekhov_repro),
    PaperSpec("dpact_tsallis", "Tsallis-INF (D-PACT env)", "Chen & Zhou, arXiv 2609.06514, 2026",
              12, _dpact_build, 10_000, 10_000, 2000,
              {"hit_whitebox": "EXP3 0.131 / LC-Tsallis 0.172", "goodput_mbps": "2.34-3.23"},
              _dpact_repro),
    PaperSpec("cgsp_dqn", "CGSP-DQN", "Zhang, Wu, Hu, IEEE TVT 75(6) 2026", 10, _cgsp_build,
              100 * 100, 100, 2000, {"throughput_last20": "~1.00 (fixed jammers)"}, _cgsp_repro),
    PaperSpec("zhao_sarsa_mig", "SARSA + migration", "Zhao, Wang, Tang, IEEE ICECE 2022", 5,
              _zhao_build, 5 * 20 * 5 * 20, 5 * 20 * 5 * 20, 2000,
              {"good_rate": "0.943-0.957"}, _zhao_repro),
    PaperSpec("zhao_rcl", "RCL-DQN", "Zhao et al., IEEE VTC2025-Fall", 8, _rcl_build,
              8 * 30 * 6, 8 * 30 * 6, 2000,
              {"recurrence": "no retraining when a past jamming recurs"}, _rcl_repro),
    PaperSpec("drlfhs", "DRLFHS sequence", "Yang, Niu et al., IWSDA 2025", 3, _drlfhs_build,
              0, 2000, 2000, {"H_a": "optimal (meets the Lempel bound)"}, _drlfhs_repro),
    PaperSpec("radar_qfh", "QFH radar", "Ailiya, Yi, Varshney, IEEE TVT 71(12) 2022", 600,
              _radar_build, 500 * 600, 600, 3000,
              {"jammed_per_PT": "~31", "hops_per_PT": "~59.5", "intercepts_per_PT": "~12.5"},
              _radar_repro),
]}

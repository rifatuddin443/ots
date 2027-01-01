"""The Expert interface, the hypotheses, the none-of-the-above class, and the bank.

This module merges what used to be the fhew/experts/ subpackage; the public
names are unchanged, so `from fhew.experts import X` still works.
"""

from __future__ import annotations

# ---- merged from fhew/experts/base.py ----
import abc

import numpy as np

from fhew.sensor import Observation


class Expert(abc.ABC):
    """A next-hop predictor that consumes the lossy observation stream.

    ``update`` returns the slot's reduced log-likelihood increment (useful to a
    log-loss mixture); ``predict`` returns the next-hop distribution over
    channels. Subclasses add their own state (a bank posterior, a neural hidden
    state, ...), but nothing outside this interface is required of them.
    """

    #: human-readable label, used in logs and metrics
    label: str = "expert"

    @abc.abstractmethod
    def update(self, obs: Observation) -> float:
        """Consume one slot's observation; return the reduced log-likelihood."""

    @abc.abstractmethod
    def predict(self) -> np.ndarray:
        """Return the next-hop distribution ``p(c)`` over channels."""

    @abc.abstractmethod
    def reset(self) -> None:
        """Return to the pre-engagement state."""

    def forget(self, retain: float = 0.0) -> None:
        """Exponentially forget learned context after a regime switch.

        ``retain`` in ``[0, 1]`` is the fraction of accumulated evidence kept
        (0 = flush to the pre-engagement prior, 1 = no forgetting). Stateless
        experts need do nothing; online predictors shrink their count tables and
        windowed context toward the prior (paper Section 6.4). This is the hook
        the regime monitor calls so a switch flushes the *context model*, not
        only the mixture weights.
        """
        return None

# ---- merged from fhew/experts/hypothesis.py ----
import abc
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import log_softmax, logsumexp

from fhew.align import AlignedTrajectoryFilter, AlignmentModel
from fhew.channels import ChannelSet
from fhew.generators import make_generator
from fhew.generators import WeakSeedGenerator
from fhew.generators import _PRIMITIVE_TAPS, _bits_per_channel, _largest_prime_leq
from fhew.likelihood import (
    ChannelHMMFilter,
    DeterministicTrajectoryFilter,
    StepResult,
)
from fhew.recovery import (
    bits_to_channels,
    channels_to_bits,
    recover_and_predict,
    run_lfsr_from_coeffs,
)


class Hypothesis(abc.ABC):
    """A single bank hypothesis over one generator family."""

    label: str

    @abc.abstractmethod
    def step(self, log_emission: np.ndarray) -> StepResult:
        ...

    @abc.abstractmethod
    def predict_next(self) -> np.ndarray:
        ...

    @abc.abstractmethod
    def reset(self) -> None:
        ...

    def forget(self, retain: float = 0.0) -> None:
        """Exponentially forget learned context (paper Section 6.4).

        Default no-op for stateless / enumerated hypotheses (their candidate
        posterior is already recovered by Fixed-Share on the mixture side).
        Online predictors override this to shrink their context toward the
        pre-engagement prior; see :meth:`Expert.forget`.
        """
        return None

    @property
    def n_particles(self) -> int:  # pragma: no cover - overridden
        return 0

    @property
    def claim_tested(self) -> bool:
        """Has the evidence tested what sets this hypothesis apart?

        A hypothesis can fit every hop so far on ground that rivals outside the bank
        share. While this is false the bank does not declare it, however high its
        posterior (which only compares hypotheses *in* the bank).
        """
        return True


class DeterministicHypothesis(Hypothesis):
    """Marginalises over a bank of candidate deterministic trajectories."""

    def __init__(self, label: str, trajectories: np.ndarray, n_channels: int,
                 candidate_labels: list | None = None):
        self.label = label
        self.n_channels = n_channels
        self._filter = DeterministicTrajectoryFilter(trajectories, n_channels)
        self.candidate_labels = candidate_labels
        self._last_predict = self._filter.predict_current()

    def step(self, log_emission: np.ndarray) -> StepResult:
        res = self._filter.step(log_emission)
        self._last_predict = res.predict_next
        return res

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    def reset(self) -> None:
        self._filter.reset()
        self._last_predict = self._filter.predict_current()

    @property
    def n_particles(self) -> int:
        return self._filter.K

    def map_candidate(self) -> int:
        """Index of the most probable candidate (for diagnostics / recovery)."""
        return int(np.argmax(self._filter.log_w))

    def candidate_posterior(self) -> np.ndarray:
        return np.exp(self._filter.log_w)

    def map_trajectory(self) -> np.ndarray:
        """Channel trajectory of the most probable candidate."""
        return self._filter.traj[self.map_candidate()]


class AlignedDeterministicHypothesis(Hypothesis):
    """:class:`DeterministicHypothesis` that tolerates dwell jitter and unknown phase.

    Marginalises over the candidate trajectory *and* over the alignment between the
    generator's hop index and the observation slot (banded pair-HMM forward pass,
    :mod:`fhew.align`) instead of assuming hop ``k`` is seen in slot ``k``. It is a
    drop-in replacement: it consumes the same per-slot reduced log-emission and
    returns the same ``StepResult``, so the bank's MSPRT / e-process stopping and the
    Fixed-Share predictor are untouched. With a synchronous :class:`AlignmentModel`
    (no insertions/deletions, no phase) it reproduces :class:`DeterministicHypothesis`
    exactly.

    ``trajectories`` are the generator's own hop sequences and must be at least
    ``n_slots + model.extra_horizon`` long.
    """

    def __init__(self, label: str, trajectories: np.ndarray, n_channels: int,
                 model: AlignmentModel, candidate_labels: list | None = None):
        self.label = label
        self.n_channels = n_channels
        self.model = model
        self._filter = AlignedTrajectoryFilter(trajectories, n_channels, model)
        self.candidate_labels = candidate_labels
        self._last_predict = self._filter.predict_current()

    def step(self, log_emission: np.ndarray) -> StepResult:
        res = self._filter.step(log_emission)
        self._last_predict = res.predict_next
        return res

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    def reset(self) -> None:
        self._filter.reset()
        self._last_predict = self._filter.predict_current()

    @property
    def n_particles(self) -> int:
        return self._filter.K * self.model.width

    def map_candidate(self) -> int:
        return int(np.argmax(self._filter.candidate_log_posterior()))

    def candidate_posterior(self) -> np.ndarray:
        return np.exp(self._filter.candidate_log_posterior())

    def map_trajectory(self) -> np.ndarray:
        return self._filter.traj[self.map_candidate()]

    def drift_posterior(self) -> np.ndarray:
        """``P(d | o_{1:t})`` over the band: where the emitter currently sits."""
        return self._filter.drift_posterior()

    def map_drift(self) -> int:
        return self._filter.map_drift()


class MarkovHypothesis(Hypothesis):
    """First-order Markov hypothesis with an online-fitted transition matrix.

    Under information parity the transition cannot be handed over; it is learned
    prequentially from clean (single-detection) slots with Laplace smoothing. The
    likelihood each slot uses the transition fitted from *earlier* slots only
    (one-step-ahead), so it is an honest predictive score.
    """

    def __init__(self, label: str, channels: ChannelSet, alpha: float = 1.0):
        self.label = label
        self.channels = channels
        self.M = channels.size
        self.alpha = float(alpha)
        self.reset()

    def reset(self) -> None:
        self.counts = np.full((self.M, self.M), self.alpha, dtype=np.float64)
        self.prior = self.channels.uniform()
        self._last_clean = None
        self._last_predict = self.channels.uniform()

    def forget(self, retain: float = 0.0) -> None:
        retain = float(np.clip(retain, 0.0, 1.0))
        # shrink the fitted transition evidence back toward the Laplace prior
        self.counts = self.alpha + retain * (self.counts - self.alpha)
        self.prior = self.channels.uniform()
        self._last_clean = None
        self._last_predict = self.channels.uniform()

    def _transition(self) -> np.ndarray:
        return self.counts / self.counts.sum(axis=1, keepdims=True)

    def step(self, log_emission: np.ndarray) -> StepResult:
        m = float(np.max(log_emission))
        e = np.exp(log_emission - m)
        weighted = self.prior * e
        total = float(weighted.sum())
        if total <= 0.0:
            loglik = m + float(np.log(np.finfo(float).tiny))
            post = self.prior
        else:
            loglik = m + float(np.log(total))
            post = weighted / total
        T = self._transition()
        predict_next = T.T @ post
        self.prior = predict_next
        self._last_predict = predict_next
        return StepResult(loglik=loglik, predict_next=predict_next)

    def observe_clean(self, channel: int | None) -> None:
        """Feed a clean single-detection channel to the online transition fit.

        Called by the bank after :meth:`step` so the fit never uses the current
        slot to score itself.
        """
        if channel is not None and self._last_clean is not None:
            self.counts[self._last_clean, channel] += 1.0
        if channel is not None:
            self._last_clean = channel

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    @property
    def n_particles(self) -> int:
        return self.M


# ======================================================================
# Additional experts completing the thesis bank (Section 5 expert table).
# Each is self-contained and plugs into the same forward-filter interface;
# the registry/dispatch at the bottom wires them into build_hypothesis.
# ======================================================================


class BarrageHypothesis(Hypothesis):
    """Prior-weighted barrage floor (the zero-hop expert, paper Section 5).

    Assumes no structure: every slot it predicts the reconnaissance-weighted
    barrage distribution over the effective channel set. It is the floor the
    system falls back to when nothing is predictable; as an explicit expert it
    lets the bank report "spread over the channel plan" as an outcome.
    """

    def __init__(self, label: str, channels: ChannelSet, floor: str = "barrage"):
        self.label = label
        self.channels = channels
        self._floor = channels.barrage_floor() if floor == "barrage" else channels.uniform()
        self.reset()

    def reset(self) -> None:
        self._last_predict = self._floor.copy()

    def step(self, log_emission: np.ndarray) -> StepResult:
        m = float(np.max(log_emission))
        e = np.exp(log_emission - m)
        tot = float((self._floor * e).sum())
        loglik = m + float(np.log(tot)) if tot > 0 else m + float(np.log(np.finfo(float).tiny))
        return StepResult(loglik=loglik, predict_next=self._floor.copy())

    def predict_next(self) -> np.ndarray:
        return self._floor.copy()

    @property
    def n_particles(self) -> int:
        return self.channels.size


class _PredictorHypothesis(Hypothesis):
    """Base for online predictor experts that learn from the clean hop stream.

    Shares the prequential pattern: ``step`` scores the current slot with a
    one-step-ahead predictive formed from *earlier* clean channels, then
    ``observe_clean`` ingests the slot's clean channel and refreshes the
    prediction for the next slot. Gap-robust because it reads only clean
    single-detection slots. Subclasses implement the model hooks.
    """

    def __init__(self, label: str, channels: ChannelSet):
        self.label = label
        self.channels = channels
        self.M = channels.size
        self.reset()

    def reset(self) -> None:
        self._reset_model()
        self.prior = self.channels.uniform()
        self._last_predict = self.channels.uniform()

    def step(self, log_emission: np.ndarray) -> StepResult:
        m = float(np.max(log_emission))
        e = np.exp(log_emission - m)
        tot = float((self.prior * e).sum())
        loglik = m + float(np.log(tot)) if tot > 0 else m + float(np.log(np.finfo(float).tiny))
        self._last_predict = self.prior.copy()
        return StepResult(loglik=loglik, predict_next=self.prior.copy())

    def observe_clean(self, channel: int | None) -> None:
        if channel is not None:
            self._ingest(int(channel))
        # self.prior now holds P(s_{t+1} | clean_{1:t}); surface it as the
        # next-hop (step() could only offer the current-slot prediction, since it
        # runs before this slot's clean channel is known).
        self.prior = self._predict_next_dist()
        self._last_predict = self.prior.copy()

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    def forget(self, retain: float = 0.0) -> None:
        """Flush/window the learned context after a regime switch.

        Delegates the model-specific shrink to :meth:`_forget_model`, then
        rolls the predictive back to the prior. ``retain=0`` is a hard flush
        (the context model's stale patterns are the gap flagged in Section 6.4);
        ``retain`` in ``(0,1)`` is exponential forgetting.
        """
        retain = float(np.clip(retain, 0.0, 1.0))
        self._forget_model(retain)
        self.prior = self.channels.uniform()
        self._last_predict = self.channels.uniform()

    @property
    def n_particles(self) -> int:
        return self.M

    # ---- subclass hooks ----
    def _reset_model(self) -> None:  # pragma: no cover - overridden
        ...

    def _forget_model(self, retain: float) -> None:
        """Shrink learned state toward the prior. Default: a hard reset when
        flushing, otherwise leave the model (subclasses do proper decay)."""
        if retain <= 0.0:
            self._reset_model()

    def _ingest(self, channel: int) -> None:  # pragma: no cover - overridden
        ...

    def _predict_next_dist(self) -> np.ndarray:  # pragma: no cover - overridden
        return self.channels.uniform()


class ContextMixingHypothesis(_PredictorHypothesis):
    """Zero-shot, gap-robust in-context predictor (variable-order Markov mixture).

    A training-free universal predictor (PPM / context-mixing style): count
    models of orders ``0..max_order`` each predict the next channel from their
    context, and the mixture weights them by recent predictive log-loss
    (exponential weights). It adapts in-context across the whole adversary
    library with no per-sequence training, standing in for the journal's
    training-free universal expert without a deep-learning dependency. This is the
    expert that lets the system **predict a generator it has no dedicated expert
    for**: a variable-order rule (e.g. ``c_t = c_{t-1} + c_{t-2}``) is recovered
    in-context even though no bank hypothesis targets it.

    **Gap-robustness.** A context is only ever formed from a *contiguous run of
    clean single-detection slots* ending at the slot before the one being
    predicted. A missed hop or a false-alarm slot (which cannot be trusted as a
    channel) breaks the run, so the predictor never learns or predicts from a
    context that straddles a gap -- it falls back to lower orders until a clean
    run rebuilds. This keeps the order-``k`` tables uncorrupted under a lossy
    sensor, which is what makes it usable for exact deterministic rules through
    missed detections.
    """

    def __init__(self, label: str, channels: ChannelSet, max_order: int = 3,
                 eta: float = 0.5, laplace: float = 0.5):
        self.max_order = int(max_order)
        self.eta = float(eta)
        self.laplace = float(laplace)
        super().__init__(label, channels)

    def _reset_model(self) -> None:
        K = self.max_order
        self.weights = np.full(K + 1, 1.0 / (K + 1))
        self.tables = [dict() for _ in range(K + 1)]
        # the current contiguous run of clean channels (most recent last); a gap
        # or false-alarm slot clears it so no context ever straddles a gap.
        self.run: list[int] = []

    def _ctx(self, order: int) -> tuple | None:
        """Context for ``order`` from the contiguous clean run, or None if short."""
        if order == 0:
            return ()
        if len(self.run) >= order:
            return tuple(self.run[-order:])
        return None

    def _order_pred(self, order: int) -> np.ndarray:
        key = self._ctx(order)
        counts = self.tables[order].get(key) if key is not None else None
        if counts is None:
            return self.channels.uniform()
        sm = counts + self.laplace
        return sm / sm.sum()

    def observe_clean(self, channel: int | None) -> None:
        if channel is None:
            # a missed or false-alarm slot: the next channel cannot be predicted
            # from a contiguous context, so break the run.
            self.run = []
        else:
            self._ingest(int(channel))
            self.run.append(int(channel))
            if len(self.run) > self.max_order:
                self.run.pop(0)
        self.prior = self._predict_next_dist()
        self._last_predict = self.prior.copy()

    def _ingest(self, channel: int) -> None:
        # `self.run` holds the contiguous clean channels immediately *before* this
        # slot, so every (context -> channel) pair recorded here is genuine.
        preds = [self._order_pred(o) for o in range(self.max_order + 1)]
        losses = np.array([-math.log(max(float(p[channel]), 1e-12)) for p in preds])
        self.weights = self.weights * np.exp(-self.eta * losses)
        self.weights /= self.weights.sum()
        for o in range(self.max_order + 1):
            key = self._ctx(o)
            if key is None:
                continue
            tab = self.tables[o]
            if key not in tab:
                tab[key] = np.zeros(self.M)
            tab[key][channel] += 1.0

    def _predict_next_dist(self) -> np.ndarray:
        mix = np.zeros(self.M)
        for o in range(self.max_order + 1):
            mix += self.weights[o] * self._order_pred(o)
        s = mix.sum()
        return mix / s if s > 0 else self.channels.uniform()

    def _forget_model(self, retain: float) -> None:
        # Exponential forgetting of the context tables + a context-window flush.
        # This is the specific fix for Section 6.4: the universal predictor's
        # tables are full of the *old* generator's patterns right after a switch,
        # so they must be shrunk (not just the mixture weights reset) or the
        # predictor keeps mispredicting until they flush out on their own.
        if retain <= 0.0:
            self._reset_model()
            return
        for tab in self.tables:
            for key in list(tab.keys()):
                tab[key] *= retain
        K = self.max_order
        self.weights = np.full(K + 1, 1.0 / (K + 1))
        self.run = []                    # window: drop the stale contiguous context

    def map_order(self) -> int:
        return int(np.argmax(self.weights))


class NeuralPredictorHypothesis(_PredictorHypothesis):
    """Pretrained zero-shot neural next-hop expert (GRU / Transformer / Mamba-2).

    The trained counterpart of :class:`ContextMixingHypothesis`: a small sequence
    network (:mod:`fhew.neural`) pretrained once across the adversary library, with
    the sensor's ``P_d`` / ``P_fa`` randomised during pretraining so the same weights
    serve every operating point. It enters the Fixed-Share mixture through the
    ordinary hypothesis interface -- the mixture is untouched -- so adding it can
    cost at most the mixture's ``log N`` regret over the best expert, and it earns
    weight only on the slots where it actually predicts better.

    Unlike the counting experts it reads the **whole** lossy observation, not the
    clean-channel subsequence: ``step`` recovers the slot's detection mask from the
    reduced emission vector (exact: the sensor-aware emission is two-valued) and the
    network's carried state advances once per slot in :meth:`observe_clean`. It is
    information-parity safe for the same reason every expert is -- it consumes only
    the emission the bank already computes; the true channel and the generator label
    were pretraining targets and are never seen at run time.
    """

    def __init__(self, label: str, channels: ChannelSet, *, net=None,
                 arch: str = "mamba2", floor: float = 0.01, pretrain: dict | None = None):
        if net is None:
            from fhew.neural import pretrained
            net = pretrained(arch, channels.size, **dict(pretrain or {}))
        if net.M != channels.size:
            raise ValueError(f"network was built for M={net.M}, channel set has "
                             f"{channels.size}")
        self.net = net
        self.floor = float(floor)
        super().__init__(label, channels)

    def _reset_model(self) -> None:
        self.state = self.net.init_state()
        self._feat = None

    def step(self, log_emission: np.ndarray) -> StepResult:
        from fhew.neural import mask_from_log_emission, slot_features
        self._feat = slot_features(mask_from_log_emission(log_emission))
        return super().step(log_emission)

    def observe_clean(self, channel: int | None) -> None:
        # The channel argument is ignored: the network already read this slot's
        # full detection mask in step(). This hook is just "the slot has ended".
        if self._feat is not None:
            self.state, logits = self.net.step(self.state, self._feat)
            self._feat = None
            z = logits - logits.max()
            p = np.exp(z)
            p /= p.sum()
            p = (1.0 - self.floor) * p + self.floor * self.channels.uniform()
            self.prior = p
            self._last_predict = p.copy()

    def _forget_model(self, retain: float) -> None:
        self.state = (self.net.scale_state(self.state, retain)
                      if retain > 0.0 else self.net.init_state())
        if self.state is None:
            self.state = self.net.init_state()
        self._feat = None


class PhaseSpacePredictorHypothesis(_PredictorHypothesis):
    """Short-horizon forecaster for unknown chaotic dynamics (paper Section 5).

    Takens-style delay embedding + nearest-neighbour prediction: it embeds the
    clean channel stream into ``dim``-dimensional delay vectors, finds the
    ``k`` past states nearest the current one, and predicts their successors. It
    needs no knowledge of the map family; it fails (error reaches uniform) when
    the dynamics are not low-dimensional.
    """

    def __init__(self, label: str, channels: ChannelSet, dim: int = 3, k: int = 8):
        self.dim = int(dim)
        self.k = int(k)
        super().__init__(label, channels)

    def _reset_model(self) -> None:
        self.hist: list[int] = []

    def _forget_model(self, retain: float) -> None:
        # Window the delay-embedding history: keep only the most recent fraction
        # so neighbours come from the new regime's trajectory, not the old one.
        if retain <= 0.0:
            self.hist = []
        else:
            keep = int(round(retain * len(self.hist)))
            self.hist = self.hist[-keep:] if keep > 0 else []

    def _ingest(self, channel: int) -> None:
        self.hist.append(channel)

    def _predict_next_dist(self) -> np.ndarray:
        h = self.hist
        n = len(h)
        d = self.dim
        if n < d + 1:
            return self.channels.uniform()
        query = np.asarray(h[-d:], dtype=np.float64)
        past = np.asarray(h, dtype=np.float64)
        # delay vectors end at indices i in [d-1, n-2]; successor is h[i+1]
        idx = np.arange(d - 1, n - 1)
        vecs = np.stack([past[i - d + 1:i + 1] for i in idx])
        dists = np.sum((vecs - query) ** 2, axis=1)
        order = np.argsort(dists)[: self.k]
        counts = np.full(self.M, 0.1)
        for j in order:
            counts[h[idx[j] + 1]] += 1.0
        return counts / counts.sum()


class LocalContinuityPredictorHypothesis(_PredictorHypothesis):
    """Smooth-trajectory forecaster for continuous chaotic FH (Lorenz, sweeps).

    When the channel stream is a quantised sample of a *continuous* state (a
    Lorenz/Rossler flow, a reflected sweep), adjacent channels are close and the
    short-term trajectory is locally smooth. This expert unwraps the last ``win``
    channels to a monotone-friendly line (each step taken as its minimal circular
    representative), least-squares fits a line, extrapolates one step, and places
    a Gaussian over the circular distance to the predicted channel. The Gaussian
    width grows with the fit residual, so on an erratic/random stream (large
    residual) it relaxes to near-uniform and Fixed-Share downweights it -- it
    only helps where the dynamics are genuinely smooth. This is what lifts Lorenz
    next-hop prediction above the generic context / delay-embedding experts
    (which need more data than one short engagement provides).
    """

    def __init__(self, label: str, channels: ChannelSet, win: int = 6,
                 min_sigma: float = 0.7):
        self.win = int(win)
        self.min_sigma = float(min_sigma)
        super().__init__(label, channels)

    def _reset_model(self) -> None:
        self.hist: list[int] = []

    def _forget_model(self, retain: float) -> None:
        if retain <= 0.0:
            self.hist = []
        else:
            keep = int(round(retain * len(self.hist)))
            self.hist = self.hist[-keep:] if keep > 0 else []

    def _ingest(self, channel: int) -> None:
        self.hist.append(channel)

    def _predict_next_dist(self) -> np.ndarray:
        M = self.M
        h = self.hist
        n = len(h)
        if n < 3:
            return self.channels.uniform()
        w = min(self.win, n)
        seg = h[-w:]
        # unwrap: accumulate minimal circular step so a smooth line stays straight
        y = [float(seg[0])]
        for i in range(1, w):
            step = ((seg[i] - seg[i - 1] + M // 2) % M) - M // 2
            y.append(y[-1] + step)
        y = np.asarray(y)
        x = np.arange(w, dtype=np.float64)
        # least-squares line y = a x + b
        a, b = np.polyfit(x, y, 1)
        resid = float(np.sqrt(np.mean((y - (a * x + b)) ** 2)))
        pred = a * w + b
        center = pred % M
        sigma = max(self.min_sigma, resid)
        # Gaussian over circular distance to the extrapolated channel
        ch = np.arange(M)
        dist = np.minimum((ch - center) % M, (center - ch) % M)
        dens = np.exp(-0.5 * (dist / sigma) ** 2)
        dens = dens / dens.sum()
        # blend toward uniform when the fit is poor (erratic dynamics)
        trust = float(np.exp(-0.5 * (resid / (0.25 * M)) ** 2))
        uni = self.channels.uniform()
        out = trust * dens + (1.0 - trust) * uni
        return out / out.sum()


class WideGapSetPredictorHypothesis(_PredictorHypothesis):
    """Gap-aware predictor for wide-gap FHS (RSR / narrow-sense WGFHS).

    A wide-gap sequence keeps the circular distance between adjacent hops at or
    above a minimum gap ``d+1``, so from the current channel only the subset at
    circular distance ``>= d+1`` can occur next. This expert estimates ``d`` from
    the smallest circular gap seen so far and predicts (near-)uniform over that
    valid subset. Because a wide-gap stream is random *within* the subset (RSR
    draws uniformly subject to the gap), the exact next channel is capped near
    ``1/|valid set|`` -- this expert reaches that ceiling AND makes the prediction
    *set* cover the true hop, which is what the conformal/barrage jam plan needs
    (the gap turns an "unpredictable" source into a size-``|valid|`` set that is
    denied in full). It relaxes to uniform when no wide gap is present.
    """

    def __init__(self, label: str, channels: ChannelSet, margin: int = 0):
        self.margin = int(margin)
        super().__init__(label, channels)

    def _reset_model(self) -> None:
        self.hist: list[int] = []
        self.min_gap_seen = None

    def _forget_model(self, retain: float) -> None:
        if retain <= 0.0:
            self.hist = []
            self.min_gap_seen = None
        else:
            keep = int(round(retain * len(self.hist)))
            self.hist = self.hist[-keep:] if keep > 0 else []
            self.min_gap_seen = None

    def _circ(self, a: int, b: int) -> int:
        diff = abs(a - b) % self.M
        return min(diff, self.M - diff)

    def _ingest(self, channel: int) -> None:
        if self.hist:
            g = self._circ(channel, self.hist[-1])
            if g > 0:
                self.min_gap_seen = g if self.min_gap_seen is None else min(self.min_gap_seen, g)
        self.hist.append(int(channel))

    def _predict_next_dist(self) -> np.ndarray:
        M = self.M
        if not self.hist or self.min_gap_seen is None or len(self.hist) < 4:
            return self.channels.uniform()
        gap = max(1, self.min_gap_seen - self.margin)
        if gap <= 1:                       # no meaningful wide gap -> uniform
            return self.channels.uniform()
        prev = self.hist[-1]
        ch = np.arange(M)
        dist = np.minimum((ch - prev) % M, (prev - ch) % M)
        valid = (dist >= gap).astype(np.float64)
        if valid.sum() == 0:
            return self.channels.uniform()
        p = valid + 0.02                   # small floor keeps it a proper density
        return p / p.sum()


class BehaviourHypothesis(_PredictorHypothesis):
    """Reduced reactive-behaviour predictor (stand-in for the journal TD-MPC2).

    A recency-weighted first-order model: transition counts decay each step, so
    the prediction tracks a drifting or reactive policy rather than a stationary
    one. In the passive conference setting there are no own-actions to condition
    on, so this is intentionally a reduced stand-in for the journal's model-based
    behaviour expert; it degrades to uniform as a policy adapts away from its
    recent statistics.
    """

    def __init__(self, label: str, channels: ChannelSet, decay: float = 0.9,
                 laplace: float = 0.2):
        self.decay = float(decay)
        self.laplace = float(laplace)
        super().__init__(label, channels)

    def _reset_model(self) -> None:
        self.counts = np.full((self.M, self.M), self.laplace)
        self.last = None

    def _forget_model(self, retain: float) -> None:
        if retain <= 0.0:
            self._reset_model()
        else:
            self.counts = self.laplace + retain * (self.counts - self.laplace)
            self.last = None

    def _ingest(self, channel: int) -> None:
        if self.last is not None:
            self.counts *= self.decay
            self.counts[self.last, channel] += 1.0
        self.last = channel

    def _predict_next_dist(self) -> np.ndarray:
        if self.last is None:
            return self.channels.uniform()
        row = self.counts[self.last]
        return row / row.sum()


class RecurrenceHypothesis(Hypothesis):
    """Zero-shot learner of modular linear recurrences (a universal predictor).

    Tests every rule ``c_t = a1 c_{t-1} + a2 c_{t-2} + b (mod M)`` at once, with
    no knowledge of any particular generator: it covers additive lagged
    generators, full-state LCGs and any other affine order-<=2 recurrence over
    the channel set. Each rule carries its own belief of the last two channels:
    a clean (single-detection) slot re-syncs it, any other slot advances it on
    the rule's own prediction, so missed hops are bridged and a ghost corrupts
    at most a couple of slots before the next clean ones heal it. Rules are
    scored through the sensor-aware emission like the enumeration experts. The
    context-mixing learner must have seen a context before it can predict; this
    one pins such a rule down in a handful of hops.

    For ``M > 32`` the multipliers are restricted to small magnitudes
    (``|a| <= 8``) to keep the candidate set tractable.
    """

    def __init__(self, label: str, channels: ChannelSet):
        self.label = label
        self.channels = channels
        self.M = M = channels.size
        vals = np.arange(M) if M <= 32 else np.array(sorted(set(range(9)) | {M - k for k in range(1, 9)}))
        a1, a2, b = np.meshgrid(vals, vals, np.arange(M), indexing="ij")
        self._a1, self._a2, self._b = a1.ravel(), a2.ravel(), b.ravel()
        self.K = self._a1.size
        self.reset()

    def reset(self) -> None:
        self._p1 = self._p2 = None          # each rule's belief of c_{t-1}, c_{t-2}
        self._cur = None                    # each rule's prediction for the current slot
        self._recent: list[int | None] = []
        self.log_w = np.full(self.K, -np.log(self.K))
        self._last_predict = self.channels.uniform()

    def forget(self, retain: float = 0.0) -> None:
        self.reset()

    def _roll(self) -> np.ndarray:
        return (self._a1 * self._p1 + self._a2 * self._p2 + self._b) % self.M

    def step(self, log_emission: np.ndarray) -> StepResult:
        if self._p1 is None:
            self._cur = None
            loglik = float(logsumexp(log_emission) - np.log(self.M))
            return StepResult(loglik=loglik, predict_next=self.channels.uniform())
        self._cur = self._roll()
        a = self.log_w + log_emission[self._cur]
        loglik = float(logsumexp(a))
        self.log_w = a - loglik
        return StepResult(loglik=loglik, predict_next=self._last_predict)

    def observe_clean(self, channel: int | None) -> None:
        if self._p1 is None:
            # start once two consecutive clean channels give every rule its state
            self._recent = (self._recent + [channel])[-2:]
            if len(self._recent) == 2 and None not in self._recent:
                self._p2 = np.full(self.K, self._recent[0], dtype=np.int64)
                self._p1 = np.full(self.K, self._recent[1], dtype=np.int64)
        else:
            new = np.full(self.K, channel, dtype=np.int64) if channel is not None else self._cur
            self._p2, self._p1 = self._p1, new
        if self._p1 is None:
            self._last_predict = self.channels.uniform()
        else:
            dist = np.bincount(self._roll(), weights=np.exp(self.log_w), minlength=self.M) + 1e-9
            self._last_predict = dist / dist.sum()

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    @property
    def n_particles(self) -> int:
        return self.K


def _gf_solve(A: list, b: list, p: int):
    """Solve ``A x = b (mod prime p)`` by Gaussian elimination; None if singular."""
    n = len(A)
    Mx = [[v % p for v in row] + [bb % p] for row, bb in zip(A, b)]
    for col in range(n):
        piv = next((r for r in range(col, n) if Mx[r][col] % p), None)
        if piv is None:
            return None
        Mx[col], Mx[piv] = Mx[piv], Mx[col]
        inv = pow(Mx[col][col], -1, p)
        Mx[col] = [(x * inv) % p for x in Mx[col]]
        for r in range(n):
            if r != col and Mx[r][col] % p:
                f = Mx[r][col]
                Mx[r] = [(Mx[r][i] - f * Mx[col][i]) % p for i in range(n + 1)]
    return [Mx[i][n] % p for i in range(n)]


class PAryLinearRecurrenceHypothesis(Hypothesis):
    """Zero-shot recovery of a modular *p-ary* linear recurrence (GF(p) analogue of
    Berlekamp-Massey).

    Fits ``c_t = sum_i a_i c_{t-i} + b (mod p)`` from a run of consecutive clean
    symbols and, once the rule is confirmed on held-out symbols, predicts the next
    channel exactly. This is the p-ary twin of the GF(2) Berlekamp-Massey expert:
    it locks the Lempel-Greenberger p-ary m-sequence (and any other affine
    recurrence over GF(p)) that the binary / float predictors cannot. The field
    order ``p`` defaults to the largest prime ``<= M`` (the recce prior); a symbol
    outside ``[0, p)`` breaks the current run, so a non-matching family never locks
    and the expert stays uniform. Gap-robust: once locked it rolls the recurrence
    forward across missed hops and re-syncs on each clean symbol.
    """

    def __init__(self, label: str, channels: ChannelSet, prime: int | None = None,
                 max_order: int = 3, verify: int = 3, fail_tol: int = 3):
        self.label = label
        self.channels = channels
        self.M = channels.size
        self.p = int(prime) if prime else _largest_prime_leq(self.M)
        self.max_order = int(max_order)
        self.verify = int(verify)
        self.fail_tol = int(fail_tol)
        self.reset()

    def reset(self) -> None:
        self._run: list[int] = []          # consecutive clean symbols < p (for fitting)
        self._coeffs = None                # [a_1..a_k, b] once locked
        self._order = 0
        self._state: list[int] = []        # last k observed/predicted symbols (rolls each slot)
        self._misses = 0
        self._pred = self.channels.uniform()
        self._last_predict = self.channels.uniform()

    def forget(self, retain: float = 0.0) -> None:
        self.reset()

    def _fit(self) -> bool:
        run = self._run
        for k in range(1, self.max_order + 1):
            if len(run) < k + 1 + self.verify:
                continue
            rows = [[run[t - 1 - i] for i in range(k)] + [1] for t in range(k, len(run))]
            rhs = [run[t] for t in range(k, len(run))]
            for start in range(0, len(rows) - k):
                cand = _gf_solve(rows[start:start + k + 1], rhs[start:start + k + 1], self.p)
                if cand is None:
                    continue
                if all(sum(cand[i] * rows[t][i] for i in range(k + 1)) % self.p == rhs[t]
                       for t in range(len(rows))):
                    self._coeffs, self._order, self._state = cand, k, run[-k:]
                    return True
        return False

    def _roll_one(self, state: list[int]) -> int:
        k, a = self._order, self._coeffs
        return (sum(a[i] * state[-1 - i] for i in range(k)) + a[k]) % self.p

    def _dist_from_state(self) -> np.ndarray:
        if self._coeffs is None or len(self._state) < self._order:
            return self.channels.uniform()
        nxt = self._roll_one(self._state)
        d = np.full(self.M, 1e-9)
        if 0 <= nxt < self.M:
            d[nxt] += 1.0
        return d / d.sum()

    def step(self, log_emission: np.ndarray) -> StepResult:
        loglik = float(logsumexp(np.log(self._pred + 1e-12) + log_emission))
        return StepResult(loglik=loglik, predict_next=self._last_predict)

    def observe_clean(self, channel: int | None) -> None:
        if self._coeffs is None:
            if channel is not None and 0 <= channel < self.p:
                self._run.append(int(channel))
                cap = 4 * (self.max_order + 1) + self.verify
                if len(self._run) > cap:
                    self._run = self._run[-cap:]
                self._fit()
            else:
                self._run = []                      # gap / out-of-field breaks the run
        else:
            if channel is not None and 0 <= channel < self.M:
                expected = self._roll_one(self._state) if len(self._state) >= self._order else None
                self._state = (self._state + [int(channel)])[-self._order:]
                if expected is not None and expected != channel:
                    self._misses += 1
                    if self._misses > self.fail_tol:   # stale lock / regime switch
                        self.reset()
                        if 0 <= channel < self.p:
                            self._run = [int(channel)]
                else:
                    self._misses = 0
            elif len(self._state) >= self._order:       # gap: roll on our own prediction
                self._state = (self._state + [self._roll_one(self._state)])[-self._order:]
        self._pred = self._dist_from_state()
        self._last_predict = self._pred.copy()

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    @property
    def n_particles(self) -> int:
        return 1


class WithoutReplacementHypothesis(Hypothesis):
    """Predict a without-replacement (per-frame permutation) hopper.

    Tracks the channels already used since the last frame reset and predicts the
    next hop as uniform over the *unused* ones -- the structure a keyed per-frame
    shuffle (e.g. ``permutation_frame``) leaks even behind a perfect cipher: the
    last hop of a length-``F`` frame is certain and the penultimate a coin flip.
    The frame length ``F`` is learned from the first repeat (default: a full
    ``M``-channel frame). A with-replacement source repeats channels constantly,
    which keeps resetting the used-set and leaves the expert near uniform, so it
    never hurts a source it does not match.
    """

    def __init__(self, label: str, channels: ChannelSet, eps: float = 0.02):
        self.label = label
        self.channels = channels
        self.M = channels.size
        self.eps = float(eps)
        self.reset()

    def reset(self) -> None:
        self._used: set[int] = set()
        self._frame_len: int | None = None
        self._pred = self.channels.uniform()
        self._last_predict = self.channels.uniform()

    def forget(self, retain: float = 0.0) -> None:
        self.reset()

    def _dist(self) -> np.ndarray:
        unused = [c for c in range(self.M) if c not in self._used]
        if not unused or len(unused) == self.M:
            return self.channels.uniform()
        d = np.full(self.M, self.eps / self.M)
        w = (1.0 - self.eps) / len(unused)
        for c in unused:
            d[c] += w
        return d / d.sum()

    def step(self, log_emission: np.ndarray) -> StepResult:
        loglik = float(logsumexp(np.log(self._pred + 1e-12) + log_emission))
        return StepResult(loglik=loglik, predict_next=self._last_predict)

    def observe_clean(self, channel: int | None) -> None:
        if channel is not None and 0 <= channel < self.M:
            c = int(channel)
            if c in self._used:                      # repeat -> frame boundary
                if self._frame_len is None and len(self._used) >= 2:
                    self._frame_len = len(self._used)
                self._used = {c}
            else:
                self._used.add(c)
                if len(self._used) >= (self._frame_len or self.M):
                    self._used = set()               # frame complete -> fresh next frame
        self._pred = self._dist()
        self._last_predict = self._pred.copy()

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    @property
    def n_particles(self) -> int:
        return 1


class SubbandHypothesis(Hypothesis):
    """Two-level (sub-band) predictor: a band model, uniform within the band.

    Models the slow sub-band sequence with a first-order Markov chain over the
    ``n_bands`` bands (Laplace-smoothed, learned prequentially from clean hops) and
    spreads each band's probability uniformly over its ``band_size`` channels. It
    captures the predictable *band* of a two-level hopper (``subband_hop``) even
    when the within-band channel is random: the band set covers the true hop with
    high probability while the exact channel stays at the within-band floor. On a
    source with no band structure the chain flattens and the expert ~uniform.
    """

    def __init__(self, label: str, channels: ChannelSet, n_bands: int = 4,
                 alpha: float = 0.5):
        self.label = label
        self.channels = channels
        self.M = channels.size
        nb = int(n_bands)
        while nb > 1 and self.M % nb != 0:
            nb -= 1
        self.n_bands = nb
        self.bs = self.M // nb
        self.alpha = float(alpha)
        self.reset()

    def reset(self) -> None:
        self._T = np.full((self.n_bands, self.n_bands), self.alpha)
        self._last_band: int | None = None
        self._pred = self.channels.uniform()
        self._last_predict = self.channels.uniform()

    def forget(self, retain: float = 0.0) -> None:
        if retain <= 0.0:
            self.reset()
        else:
            self._T = self.alpha + retain * (self._T - self.alpha)
            self._last_band = None

    def _band_dist(self) -> np.ndarray:
        if self._last_band is None:
            return np.full(self.n_bands, 1.0 / self.n_bands)
        row = self._T[self._last_band]
        return row / row.sum()

    def _dist(self) -> np.ndarray:
        bd = self._band_dist()
        d = np.empty(self.M)
        for b in range(self.n_bands):
            d[b * self.bs:(b + 1) * self.bs] = bd[b] / self.bs
        return d

    def step(self, log_emission: np.ndarray) -> StepResult:
        loglik = float(logsumexp(np.log(self._pred + 1e-12) + log_emission))
        return StepResult(loglik=loglik, predict_next=self._last_predict)

    def observe_clean(self, channel: int | None) -> None:
        if channel is not None and 0 <= channel < self.M:
            b = int(channel) // self.bs
            if self._last_band is not None:
                self._T[self._last_band, b] += 1.0
            self._last_band = b
        self._pred = self._dist()
        self._last_predict = self._pred.copy()

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    @property
    def n_particles(self) -> int:
        return self.n_bands


class MixtureHMMHypothesis(Hypothesis):
    """A posterior over candidate channel-transition models (used by chaos ID).

    Holds one :class:`ChannelHMMFilter` per candidate transition matrix and a
    posterior over candidates, updated by each candidate's one-step likelihood.
    The marginal is the hypothesis likelihood; the winning candidate names the
    recovered parameter.
    """

    def __init__(self, label: str, channels: ChannelSet, transitions: list,
                 cand_labels: list | None = None):
        self.label = label
        self.channels = channels
        self.M = channels.size
        self._T = [np.asarray(T, dtype=np.float64) for T in transitions]
        if not self._T:
            raise ValueError(f"MixtureHMMHypothesis '{label}' needs >=1 transition")
        self.cand_labels = cand_labels
        self.reset()

    def reset(self) -> None:
        self._filters = [ChannelHMMFilter(T) for T in self._T]
        self.log_w = np.full(len(self._T), -np.log(len(self._T)))
        self._last_predict = self.channels.uniform()

    def forget(self, retain: float = 0.0) -> None:
        # Flatten the candidate posterior toward uniform and restart the HMM
        # filters so a post-switch map lands fresh on the new regime.
        retain = float(np.clip(retain, 0.0, 1.0))
        for f in self._filters:
            f.reset()
        n = len(self._T)
        self.log_w = retain * self.log_w + (1.0 - retain) * np.full(n, -np.log(n))
        self.log_w -= logsumexp(self.log_w)
        self._last_predict = self.channels.uniform()

    def step(self, log_emission: np.ndarray) -> StepResult:
        lls = np.empty(len(self._filters))
        preds = np.empty((len(self._filters), self.M))
        for i, f in enumerate(self._filters):
            r = f.step(log_emission)
            lls[i] = r.loglik
            preds[i] = r.predict_next
        a = self.log_w + lls
        mix = float(logsumexp(a))
        self.log_w = a - mix
        w = np.exp(self.log_w)
        predict_next = w @ preds
        s = predict_next.sum()
        predict_next = predict_next / s if s > 0 else self.channels.uniform()
        self._last_predict = predict_next
        return StepResult(loglik=mix, predict_next=predict_next)

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    def map_candidate(self):
        i = int(np.argmax(self.log_w))
        return self.cand_labels[i] if self.cand_labels else i

    @property
    def n_particles(self) -> int:
        return len(self._T) * self.M


def _induced_transition(family: str, kw: dict, M: int, n_sim: int = 6000,
                        starts=(0.1, 0.4, 0.7), alpha: float = 1.0) -> np.ndarray:
    """Estimate the quantised symbolic-dynamics transition matrix of a chaotic map.

    Simulates the map (over several initial conditions) and bins consecutive
    channels. Deterministic given ``(family, kw, M)``.
    """
    counts = np.full((M, M), alpha, dtype=np.float64)
    for x0 in starts:
        if family == "henon":
            g = make_generator(family, M, x0=float(x0) - 0.4, y0=0.0, **kw)
        else:
            g = make_generator(family, M, x0=float(x0), **kw)
        seq = g.sequence(n_sim)
        flat = np.ravel_multi_index((seq[:-1], seq[1:]), (M, M))
        np.add.at(counts.reshape(-1), flat, 1.0)
    return counts / counts.sum(axis=1, keepdims=True)


_DEFAULT_CHAOS_GRID = {
    "logistic": [3.6, 3.7, 3.8, 3.9, 3.95, 4.0],
    "tent": [1.9, 1.95, 1.99, 2.0],
    "henon": [(1.4, 0.3), (1.2, 0.3), (1.3, 0.3)],
}


def _build_chaos_id(spec: "HypothesisSpec", channels: ChannelSet) -> MixtureHMMHypothesis:
    grid = spec.grid or _DEFAULT_CHAOS_GRID
    n_sim = int(spec.options.get("n_sim", 6000))
    transitions, labels = [], []
    for family, params in grid.items():
        for p in params:
            if family == "logistic":
                kw = {"r": float(p)}
            elif family == "tent":
                kw = {"mu": float(p)}
            elif family == "henon":
                a, b = p if isinstance(p, (list, tuple)) else (1.4, 0.3)
                kw = {"a": float(a), "b": float(b)}
            else:
                continue
            transitions.append(_induced_transition(family, kw, channels.size, n_sim=n_sim))
            labels.append((family, p))
    return MixtureHMMHypothesis(spec.label, channels, transitions, labels)


def _longest_clean_run(clean: dict):
    """Return ``(start_slot, [channels])`` for the longest run of consecutive
    clean slots, or ``None`` if empty."""
    if not clean:
        return None
    slots = sorted(clean)
    best_start, best = slots[0], [clean[slots[0]]]
    cur_start, cur = slots[0], [clean[slots[0]]]
    for prev, s in zip(slots, slots[1:]):
        if s == prev + 1:
            cur.append(clean[s])
        else:
            if len(cur) > len(best):
                best_start, best = cur_start, cur
            cur_start, cur = s, [clean[s]]
    if len(cur) > len(best):
        best_start, best = cur_start, cur
    return best_start, best


class AlgebraicLFSRHypothesis(Hypothesis):
    """Plain Berlekamp-Massey expert: collapse an LFSR from clean *consecutive*
    outputs (paper Section 5).

    Unlike the gap-robust state-filtered variant (the enumeration
    :class:`DeterministicHypothesis`), this needs a run of consecutive clean
    slots of length about ``2L`` to recover the recurrence; any missed detection
    inside the run breaks it. Once recovered it rolls the register forward across
    gaps and predicts deterministically. This realises the brittle "Berlekamp-
    Massey" row distinct from "State-filtered BM".
    """

    def __init__(self, label: str, channels: ChannelSet, max_length: int = 9,
                 min_run: int | None = None):
        self.label = label
        self.channels = channels
        self.M = channels.size
        self.b = _bits_per_channel(self.M)
        self.max_length = int(max_length)
        self.min_run = int(min_run) if min_run else (2 * self.max_length + 4)
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self._clean = {}
        self._recovered = False
        self._coeffs = None
        self._L = None
        self._s = None
        self._bits = None
        self._last_predict = self.channels.uniform()

    def step(self, log_emission: np.ndarray) -> StepResult:
        if self._recovered:
            ch = self._channel_at(self.t)                 # current slot: for loglik
            loglik = float(log_emission[ch])
            nxt = self._channel_at(self.t + 1)            # next slot: for the predictive
            pred = np.zeros(self.M)
            pred[nxt] = 1.0
        else:
            pred = self.channels.uniform()
            m = float(np.max(log_emission))
            e = np.exp(log_emission - m)
            loglik = m + float(np.log(float((pred * e).sum())))
        self._last_predict = pred
        self.t += 1
        return StepResult(loglik=loglik, predict_next=pred)

    def observe_clean(self, channel: int | None) -> None:
        if channel is not None:
            self._clean[self.t - 1] = int(channel)
            if not self._recovered:
                self._try_recover()
        self._sync_predict()

    def _sync_predict(self) -> None:
        """Report the predictive the next ``step`` will actually score with.

        Recovery happens inside ``observe_clean``, after this slot's ``step`` already
        reported a uniform next-hop; without this sync the expert would score the next
        slot with the recovered point mass while the mixture still read uniform from it
        -- a one-slot mismatch between the likelihood an expert is weighted by and the
        prediction it reports (the consistency Theorem 2 in docs/theory.md requires).
        """
        if self._recovered:
            pred = np.zeros(self.M)
            pred[self._channel_at(self.t)] = 1.0
            self._last_predict = pred
        else:
            self._last_predict = self.channels.uniform()

    def _try_recover(self) -> None:
        run = _longest_clean_run(self._clean)
        if run is None or len(run[1]) < self.min_run:
            return
        s, chans = run
        res = recover_and_predict(chans, b=self.b, horizon=1, max_length=self.max_length)
        if not res.recovered:
            return
        self._coeffs = res.coeffs
        self._L = res.length
        self._s = s
        self._bits = list(int(x) for x in channels_to_bits(np.asarray(chans), self.b))
        self._recovered = True

    def _channel_at(self, slot: int) -> int:
        need = (slot - self._s + 1) * self.b
        while len(self._bits) < need:
            self._bits.append(run_lfsr_from_coeffs(self._bits, self._coeffs, self._L))
        off = (slot - self._s) * self.b
        v = 0
        for k in range(self.b):
            v = (v << 1) | int(self._bits[off + k])
        return v

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    @property
    def n_particles(self) -> int:
        return 1


def recover_lcg_full(outputs, m: int):
    """Recover ``(a, c)`` of a full-state LCG from consecutive outputs mod ``m``.

    Uses ``a = (x2 - x1)(x1 - x0)^{-1} mod m`` over a usable triple, then
    verifies against the whole run. Returns ``None`` if no consistent parameters
    are found (the "lattice reduction finds nothing" failure of Section 5).
    """
    xs = [int(v) for v in outputs]
    n = len(xs)
    if n < 4:
        return None
    for i in range(n - 2):
        d0 = (xs[i + 1] - xs[i]) % m
        d1 = (xs[i + 2] - xs[i + 1]) % m
        if math.gcd(d0, m) != 1:
            continue
        a = (d1 * pow(d0, -1, m)) % m
        c = (xs[i + 1] - a * xs[i]) % m
        if all((a * xs[j] + c) % m == xs[j + 1] for j in range(n - 1)):
            return a, c
    return None


class LCGCryptanalysisHypothesis(Hypothesis):
    """Algebraic LCG cryptanalysis expert (paper Section 5).

    Targets a full-state LCG (``lcg_full``) whose channel is the state itself.
    From a few consecutive clean outputs it recovers the multiplier and increment
    algebraically (modulus = M known), then predicts the future deterministically
    from the last known state -- robust to gaps once recovered. Distinct from the
    seed-search LCG hypothesis, which attacks the high-bit-truncated generator.

    A constant step (multiplier 1) needs care. Until it has crossed a band edge it is a
    straight run, which a sweep that turns round at the edge fits just as well, so
    :attr:`claim_tested` holds the claim back until a clean hop has confirmed the
    wrap-around. A DJI Mavic Pro hops in exactly such a reflected sweep (exp47).
    """

    def __init__(self, label: str, channels: ChannelSet, min_run: int = 6):
        # min_run >= 6 keeps the chance of a spurious consistent (a,c) on a
        # non-LCG run negligible (~ M**-(min_run-3)), so this expert almost never
        # makes a false algebraic claim.
        self.label = label
        self.channels = channels
        self.M = channels.size
        self.min_run = int(min_run)
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self._clean = {}
        self._recovered = False
        self._a = None
        self._c = None
        self._last_known_slot = None
        self._last_known_state = None
        self._stride = None                # the run's step as a plain integer (a = 1)
        self._wrapped = False              # a clean hop has confirmed a wrap-around
        self._contradicted = False         # a clean hop has disagreed since the last anchor
        self._last_predict = self.channels.uniform()

    @property
    def claim_tested(self) -> bool:
        return self._a != 1 or self._wrapped

    def step(self, log_emission: np.ndarray) -> StepResult:
        if self._recovered and self._last_known_slot is not None:
            state = self._last_known_state
            for _ in range(self.t - self._last_known_slot):
                state = (self._a * state + self._c) % self.M   # state at current slot t
            loglik = float(log_emission[state])
            nxt = (self._a * state + self._c) % self.M         # state at slot t+1
            pred = np.zeros(self.M)
            pred[nxt] = 1.0
        else:
            pred = self.channels.uniform()
            m = float(np.max(log_emission))
            e = np.exp(log_emission - m)
            loglik = m + float(np.log(float((pred * e).sum())))
        self._last_predict = pred
        self.t += 1
        return StepResult(loglik=loglik, predict_next=pred)

    def observe_clean(self, channel: int | None) -> None:
        if channel is None:
            return
        slot = self.t - 1
        self._clean[slot] = int(channel)
        if not self._recovered:
            self._last_known_slot = slot
            self._last_known_state = int(channel)
            run = _longest_clean_run(self._clean)
            if run is not None and len(run[1]) >= self.min_run:
                # Drop leading outputs that do not fit: a run that starts just
                # before the generator came on air (another emitter's last hop)
                # must not block recovery for good.
                for k in range(len(run[1]) - self.min_run + 1):
                    res = recover_lcg_full(run[1][k:], self.M)
                    if res is not None:
                        self._a, self._c = res
                        self._recovered = True
                        steps = np.diff(run[1][k:])
                        self._stride = int(steps[0])
                        self._wrapped = bool(np.any(steps != steps[0]))
                        break
        elif self._last_known_slot is not None:
            # Already recovered: only re-anchor when the clean channel agrees with
            # the recurrence. A lone false-alarm detection would otherwise corrupt
            # the anchor; keep rolling from the last trusted state instead.
            predicted = self._last_known_state
            for _ in range(slot - self._last_known_slot):
                predicted = (self._a * predicted + self._c) % self.M
            if int(channel) == predicted:
                straight = self._last_known_state + self._stride * (slot - self._last_known_slot)
                # agreement regained after a contradiction may be another path crossing
                # this one, so it confirms nothing about how it got here
                self._wrapped |= straight != int(channel) and not self._contradicted
                self._contradicted = False
                self._last_known_slot = slot
                self._last_known_state = int(channel)
            else:
                self._contradicted = True

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    @property
    def n_particles(self) -> int:
        return 1


# ------------------------------------------------- structured-sequence experts
#
# Three experts that close the gaps in the sequence-type coverage table:
#
# * RuleSearchHypothesis -- Bayesian program search over a library of rule
#   families (affine / polynomial / bilinear / bitwise recurrences
#   and lag-P table rules). Covers arithmetic progressions, polynomial
#   sequences, linear and nonlinear recurrences, periodic lookup tables and the
#   hybrids built from them, in close to the minimum number of hops.
# * SeedBeamHypothesis -- a pruned seed search over a *full* keyspace, so a
#   weak-seed PRNG or a truncated LCG is still cracked when its secret is far
#   outside the narrow recce range the enumeration experts cover.
# * AdaptiveBMHypothesis -- Berlekamp-Massey that fires as soon as the clean run
#   is long enough for the linear complexity it finds, so LFSRs (and any
#   GF(2)-linear generator) up to length 32 are predicted, not just 5-7.


def _coef_set(M: int, full_upto: int) -> np.ndarray:
    """Every multiplier when ``M`` is small, else a small set of likely ones."""
    if M <= full_upto:
        return np.arange(M, dtype=np.int32)
    return np.unique(np.array([0, 1, 2, 3, M - 1, M - 2, M - 3], dtype=np.int32) % M)


def _grid(**axes) -> dict[str, np.ndarray]:
    """Cartesian product of parameter axes, flattened to aligned 1-D arrays."""
    names = list(axes)
    mesh = np.meshgrid(*[np.asarray(axes[n], dtype=np.int32) for n in names], indexing="ij")
    return {n: m.ravel() for n, m in zip(names, mesh)}


def _known(*cs: np.ndarray) -> np.ndarray:
    # channels are non-negative and "unknown" is -1, so the OR is negative iff
    # any input is unknown
    acc = cs[0]
    for c in cs[1:]:
        acc = acc | c
    return acc >= 0


@dataclass
class RuleFamily:
    """A vectorised family of hop rules ``c_t = f_theta(c_{t-1}, .., c_{t-W})``.

    ``params`` holds aligned 1-D parameter arrays (one entry per rule) and
    ``fn(get, params, M)`` returns every rule's next channel, or ``-1`` where a
    channel it reads is still unknown; ``get(j)`` gives ``c_{t-j}`` per rule
    (``j`` may be an array, for per-rule lags). ``width`` is the deepest lag read.
    """

    name: str
    width: int
    params: dict
    fn: object

    @property
    def K(self) -> int:
        return int(next(iter(self.params.values())).size)


def _f_affine1(get, p, M):
    c1 = get(1)
    return np.where(c1 >= 0, (p["a"] * c1 + p["b"]) % M, -1)


def _f_affine3(get, p, M):
    c1, c2, c3 = get(1), get(2), get(3)
    out = (p["a1"] * c1 + p["a2"] * c2 + p["a3"] * c3 + p["b"]) % M
    return np.where(_known(c1, c2, c3), out, -1)


def _f_poly(get, p, M):
    # c_t = sum_i w_i c_{t-i}: the finite-difference rule of a degree-d polynomial
    out = np.zeros(p["deg"].size, dtype=np.int32)
    ok = np.ones(p["deg"].size, dtype=bool)
    for i in range(1, _POLY_MAX_DEG + 2):
        w = p[f"w{i}"]
        ci = get(i)
        use = w != 0
        ok &= ~use | (ci >= 0)
        out = out + w * ci
    return np.where(ok, out % M, -1)


def _f_lag(get, p, M):
    c = get(p["lag"])
    return np.where(c >= 0, (p["a"] * c + p["b"]) % M, -1)


def _f_bilinear2(get, p, M):
    c1, c2 = get(1), get(2)
    out = (p["a"] * c1 * c2 + p["b"] * c1 + p["e"] * c2 + p["d"]) % M
    return np.where(_known(c1, c2), out, -1)


def _f_xor2(get, p, M):
    c1, c2 = get(1), get(2)
    return np.where(_known(c1, c2), (c1 ^ c2 ^ p["k"]) % M, -1)


def _f_rotxor1(get, p, M):
    c1 = get(1)
    nb = M.bit_length() - 1
    r = p["r"]
    rot = ((c1 << r) | (c1 >> ((nb - r) % nb))) & (M - 1)
    return np.where(c1 >= 0, rot ^ p["k"], -1)


def _ghost_probability(log_emission: np.ndarray) -> float:
    """``P(the single detection of a clean slot is a false alarm)``, from its emission.

    A reduced emission holds two values, ``P_d / P_fa`` on the detected channel and
    ``(1 - P_d) / (1 - P_fa)`` elsewhere, and those two give back ``P_d`` and ``P_fa``. An
    emission of another form (no false alarms possible) counts as certain.
    """
    hit, miss = np.exp(float(np.max(log_emission))), np.exp(float(np.min(log_emission)))
    p_fa = (1.0 - miss) / (hit - miss) if hit > miss else 1.0
    p_d = hit * p_fa
    if not (0.0 < p_fa < 1.0 and 0.0 < p_d <= 1.0):
        return 1e-9
    n = log_emission.size - 1
    good, ghost = p_d * (1.0 - p_fa), (1.0 - p_d) * n * p_fa
    return float(np.clip(ghost / (good + ghost), 1e-9, 0.5))


def _f_step_mod(get, p, M):
    # x -> x + s mod m on channels o .. o+m-1; with ``skip`` residue 0 is never used and is
    # stepped over, as in a hop set that is the non-zero residues of a prime
    c1 = get(1)
    x = c1 - p["o"]
    y = (x + p["s"]) % p["m"]
    y = np.where((p["skip"] == 1) & (y == 0), p["s"], y)
    return np.where((c1 >= 0) & (x >= p["skip"]) & (x < p["m"]), y + p["o"], -1)


def _step_mod_grid(M: int) -> dict[str, np.ndarray]:
    """Every constant step on a block of ``m`` channels inside ``0 .. M-1``.

    ``m`` runs from half the channel set (at most 24 short of it, to bound the search) up;
    with ``skip`` the unused residue may lie just outside the set, so ``m = M + 1`` is
    possible. ``m = M`` without a skip is left to the affine and polynomial families.
    """
    rows = []
    for skip in (0, 1):
        for m in range(max(4, M // 2, M - 24), M + 1 + skip):
            if m == M and not skip:
                continue
            o, st = np.meshgrid(np.arange(-skip, M - m + 1), np.arange(1, m), indexing="ij")
            rows.append(np.stack([st.ravel(), np.full(st.size, m), o.ravel(),
                                  np.full(st.size, skip)]))
    s, m, o, skip = np.concatenate(rows, axis=1).astype(np.int32)
    return {"s": s, "m": m, "o": o, "skip": skip}


_POLY_MAX_DEG = 5


def default_rule_library(M: int, max_lag: int = 64, heavy: bool = True,
                         any_modulus: bool = False) -> list[RuleFamily]:
    """The rule families searched by :class:`RuleSearchHypothesis`.

    There is deliberately no order-2 affine and no quadratic order-1 family: those are
    the exact rules of the held-out ``lagged_fib`` and ``quadratic_cg`` generators, so
    carrying them made "a generator no expert was built for" a lookup (exp59). The
    heavy library still contains the order-2 affine rules as the ``a3 = 0`` members of
    ``affine3`` and the ``a = 0`` members of ``bilinear2``; the light one does not.

    Sized for ``M = 16`` at roughly 130k rules; for larger ``M`` the
    multipliers of the higher-order families shrink to a small likely set so
    the search stays tractable. ``heavy=False`` drops the two 65k-rule
    families (order-3 affine, order-2 bilinear) for callers that run many
    copies at once, such as the switch tracker's segments (~850 rules).

    Every family above works modulo ``M``, the size of the channel set. ``any_modulus``
    adds constant-step rules whose modulus is unknown, for when ``M`` is only an upper bound
    on the emitter's own channel count (or one short of it).
    """
    fams = [
        RuleFamily("affine1", 1, _grid(a=_coef_set(M, 256), b=np.arange(M)), _f_affine1),
    ]
    if heavy:
        fams += [
            RuleFamily("affine3", 3, _grid(a1=_coef_set(M, 16), a2=_coef_set(M, 16),
                                           a3=_coef_set(M, 16), b=np.arange(M)), _f_affine3),
            RuleFamily("bilinear2", 2, _grid(a=_coef_set(M, 16), b=_coef_set(M, 16),
                                             e=_coef_set(M, 16), d=np.arange(M)), _f_bilinear2),
        ]
    fams += [
        RuleFamily("lag", int(max_lag),
                   _grid(lag=np.arange(1, int(max_lag) + 1), a=np.ones(1),
                         b=np.arange(M)), _f_lag),
    ]
    # finite-difference rules for polynomials of degree 0.._POLY_MAX_DEG
    deg = np.arange(_POLY_MAX_DEG + 1)
    poly = {"deg": deg}
    for i in range(1, _POLY_MAX_DEG + 2):
        poly[f"w{i}"] = np.array([((-1) ** (i + 1)) * math.comb(d + 1, i) if i <= d + 1 else 0
                                  for d in deg], dtype=np.int32)
    fams.append(RuleFamily("poly", _POLY_MAX_DEG + 1, poly, _f_poly))
    if M & (M - 1) == 0 and M >= 4:          # bitwise rules need a power-of-two M
        nb = M.bit_length() - 1
        fams.append(RuleFamily("xor2", 2, {"k": np.arange(M, dtype=np.int32)}, _f_xor2))
        fams.append(RuleFamily("rotxor1", 1, _grid(r=np.arange(nb), k=np.arange(M)), _f_rotxor1))
    if any_modulus and M >= 5:
        fams.append(RuleFamily("step_mod", 1, _step_mod_grid(M), _f_step_mod))
    return fams


class RuleSearchHypothesis(Hypothesis):
    """Zero-shot Bayesian program search over hop rules (fastest structured lock).

    Every rule of every family in the library (:func:`default_rule_library`) is
    run in parallel. Each rule keeps its own short history of channels: a clean
    slot writes the observed channel, any other slot writes the rule's own
    prediction, so gaps are bridged exactly as in :class:`RecurrenceHypothesis`.
    A rule that still needs an unseen channel (a lag-32 table rule after 10
    hops) predicts uniformly instead of guessing, so it loses nothing while it
    waits. Rules are scored through the sensor-aware emission and weighted by a
    prior that gives every *family* the same mass (an Occam prior: a family
    with 16 rules is not drowned by one with 65k), so the posterior is the
    Bayes-optimal next-hop forecast for the library. That makes it lock in
    close to the information-theoretic minimum (channels observed before every
    later prediction is right, perfect sensor): three for an arithmetic
    progression (two steps tell ``c + d`` apart from ``a c + b``), about
    ``d + 3`` for a degree-``d`` polynomial, ``P + 1`` for a period-``P``
    table.

    **Re-sync.** When a rule and a clean channel disagree, either the detection is
    a ghost (probability ``eps``, read off the emission) or the rule's history is
    wrong. Each rule carries the log-odds that its history is right: a hit adds
    ``log((1 - eps) M)``, a miss adds ``log eps``, capped at ``-log jump`` because an
    emitter can always jump. The history is overwritten only when the odds turn
    against it. So one certain detection is enough to follow a jump, a clean
    sensor needs two, and under heavy loss, where a third of clean slots are
    ghosts, a rule that has been hitting keeps its state through four or five.

    **Pruning and restart.** A rule is dropped when it is more than ``prune`` nats
    behind the best *and* its own predictions have cost it ``refute`` nats against
    guessing. Being behind is not enough: a rule that is still waiting for the
    channels it reads has made no mistake, and a nearly right rule can be far
    ahead before a lag-37 rule gets its first turn. After a few clean hops only
    the consistent rules are still evaluated. When the emitter changes rule (a
    hybrid or re-keyed hopper) the survivors stop predicting the clean channels;
    ``restart_after`` surprises with no confident hit in between (more when ghosts
    are common), after the search had locked, re-open the whole library seeded
    from the channels since the first surprise, so the new rule is found in a few
    hops. A lone surprise (a random jump, a ghost) followed by a hit does not.
    """

    def __init__(self, label: str, channels: ChannelSet, max_lag: int = 64,
                 prune: float = 18.0, families: list[RuleFamily] | None = None,
                 heavy: bool = True, any_modulus: bool = False,
                 restart_after: int = 2, surprise_p: float = 1e-3,
                 refute: float = 12.0, jump: float = 3e-3):
        self.label = label
        self.channels = channels
        self.M = channels.size
        self.prune = float(prune)
        self.refute = float(refute)
        self._odds_cap = float(-np.log(jump))
        self.restart_after = int(restart_after)
        self.surprise_p = float(surprise_p)
        self.families = (families if families is not None
                         else default_rule_library(self.M, max_lag, heavy=heavy,
                                                   any_modulus=any_modulus))
        F = len(self.families)
        self._log_prior = [-np.log(F) - np.log(f.K) for f in self.families]
        self._width = max(f.width for f in self.families)
        self.K = sum(f.K for f in self.families)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.t = 0
        self._obs: list[int] = []          # observed clean channel per slot, -1 if none
        self._streak = 0                   # surprises since the last confident hit
        self._streak_start = 0             # slot of the first surprise in that run
        self._hits = 0                     # confident hits since the last restart
        self._eps = 1e-9                   # P(a clean detection is a ghost)
        self.restarts = 0
        self._restart()

    def forget(self, retain: float = 0.0) -> None:
        # an external regime alarm: the old channels belong to the old rule
        if retain < 1.0:
            self._restart(since=self.t)

    def _restart(self, since: int = 0, carry: bool = False) -> None:
        """Re-open every rule, seeding its history from the channels seen since ``since``.

        Only post-switch channels are used: a lag rule that reached back across
        the switch would be refuted by the *old* rule's channels and pruned
        before its own period came round. With ``carry`` the current survivors
        are kept alongside the fresh library, with their own histories and half
        the mass: if the surprises were sensor noise (a ghost, a jump) the old
        lock simply carries on, and if the emitter really switched the data
        refutes it within a hop or two.
        """
        old = (self._params, self._hist, self._lw, self._odds, self._own) if carry else None
        self._params, self._hist, self._lw, self._odds, self._own = [], [], [], [], []
        recent = self._obs[since:][-self._width:]
        for f, lp in zip(self.families, self._log_prior):
            h = np.full((f.K, f.width), -1, dtype=np.int32)
            for j in range(1, min(f.width, len(recent)) + 1):
                h[:, (self.t - j) % f.width] = recent[-j]
            self._params.append(dict(f.params))
            self._hist.append(h)
            self._lw.append(np.full(f.K, lp))
            self._odds.append(np.full(f.K, self._fresh_odds(), dtype=np.float32))
            self._own.append(np.zeros(f.K, dtype=np.float32))
        if old is not None:
            self._normalise()
            z_old = float(logsumexp([logsumexp(lw) for lw in old[2] if lw.size]))
            for i, (p, h, lw, odds, own) in enumerate(zip(*old)):
                self._lw[i] += np.log(0.5)
                if not lw.size:
                    continue
                self._params[i] = {k: np.concatenate([v, p[k]]) for k, v in self._params[i].items()}
                self._hist[i] = np.concatenate([self._hist[i], h])
                self._odds[i] = np.concatenate([self._odds[i], odds])
                self._own[i] = np.concatenate([self._own[i], own])
                self._lw[i] = np.concatenate([self._lw[i], lw - z_old + np.log(0.5)])
        self._normalise()
        self._cur = self._predict_all()
        self._last_predict = self._mix()

    def _fresh_odds(self) -> float:
        """Log-odds that a history just read off one clean detection is right."""
        return min(float(np.log1p(-self._eps) - np.log(self._eps)), self._odds_cap)

    def _normalise(self) -> float:
        z = float(logsumexp([logsumexp(lw) for lw in self._lw if lw.size]))
        for lw in self._lw:
            lw -= z
        return z

    def _predict_all(self) -> list[np.ndarray]:
        out = []
        t = self.t
        for f, p, h in zip(self.families, self._params, self._hist):
            W = f.width
            rows = np.arange(h.shape[0])

            def get(j, h=h, rows=rows, W=W):
                if np.isscalar(j):
                    return h[:, (t - int(j)) % W]
                return h[rows, (t - j) % W]

            out.append(f.fn(get, p, self.M) if h.shape[0] else np.empty(0, dtype=np.int32))
        return out

    def _mix(self) -> np.ndarray:
        dist = np.full(self.M, 1e-12)
        for cur, lw in zip(self._cur, self._lw):
            if not cur.size:
                continue
            w = np.exp(lw)
            known = cur >= 0
            dist += np.bincount(cur[known], weights=w[known], minlength=self.M)
            dist += float(w[~known].sum()) / self.M
        return dist / dist.sum()

    # ------------------------------------------------------------- hypothesis
    def step(self, log_emission: np.ndarray) -> StepResult:
        # A deterministic rule's likelihood is one of only M + 1 values (the
        # emission of the channel it names, or the uniform average while it is
        # still waiting), so index a short table: -1 (unknown) picks the tail.
        unknown_ll = float(logsumexp(log_emission) - np.log(self.M))
        ll_ext = np.append(log_emission, unknown_ll)
        self._eps = _ghost_probability(log_emission)
        for cur, lw, own in zip(self._cur, self._lw, self._own):
            ll = ll_ext[cur]
            lw += ll
            own += ll - unknown_ll
        loglik = self._normalise()
        best = max(float(lw.max()) for lw in self._lw if lw.size)
        for i, lw in enumerate(self._lw):
            keep = (lw >= best - self.prune) | (self._own[i] > -self.refute)
            if not keep.all():
                self._params[i] = {k: v[keep] for k, v in self._params[i].items()}
                self._hist[i] = self._hist[i][keep]
                self._odds[i] = self._odds[i][keep]
                self._own[i] = self._own[i][keep]
                self._lw[i] = lw[keep]
                self._cur[i] = self._cur[i][keep]
        return StepResult(loglik=loglik, predict_next=self._last_predict)

    def observe_clean(self, channel: int | None) -> None:
        self._obs.append(-1 if channel is None else int(channel))
        if channel is not None:
            p = float(self._last_predict[int(channel)])
            if p < self.surprise_p:
                if self._streak == 0:
                    self._streak_start = self.t
                self._streak += 1
            elif p >= 0.5:
                self._streak = 0
                self._hits += 1
        log_eps = float(np.log(self._eps))
        for f, h, cur, odds in zip(self.families, self._hist, self._cur, self._odds):
            if channel is None:
                h[:, self.t % f.width] = cur
                continue
            waiting = cur < 0
            hit = cur == channel
            odds += np.where(hit, np.log1p(-self._eps) + np.log(self.M), log_eps)
            sync = waiting | (~hit & (odds < 0.0))
            odds[sync] = self._fresh_odds()
            np.minimum(odds, self._odds_cap, out=odds)
            h[:, self.t % f.width] = np.where(sync, channel, cur)
        self.t += 1
        # Restart only once the search had locked (a run of surprises while it
        # is still learning just means it has not found the rule yet), with a
        # long surprise run as the fallback so it can never stay stuck. Ghosts
        # surprise too: ask for as many in a row as it takes to rule them out.
        ghosts = int(np.ceil(self._odds_cap / -log_eps))
        if self._streak >= max(self.restart_after, ghosts) and (
                self._hits >= 2 or self._streak >= max(4, ghosts)):
            self._streak = self._hits = 0
            self.restarts += 1
            self._restart(since=self._streak_start, carry=True)
            return
        self._cur = self._predict_all()
        self._last_predict = self._mix()

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    @property
    def n_particles(self) -> int:
        return int(sum(lw.size for lw in self._lw))

    def family_posterior(self) -> dict[str, float]:
        """Posterior mass per rule family (diagnostic: *which kind* of rule)."""
        return {f.name: float(np.exp(lw).sum()) for f, lw in zip(self.families, self._lw)}

    def map_rule(self) -> tuple[str, dict]:
        """The single most probable surviving rule, as ``(family, params)``."""
        i = max((k for k in range(len(self._lw)) if self._lw[k].size),
                key=lambda k: float(self._lw[k].max()))
        j = int(np.argmax(self._lw[i]))
        return self.families[i].name, {n: int(v[j]) for n, v in self._params[i].items()}


class SweepHypothesis(Hypothesis):
    """Exact filter for an emitter that moves a constant step every hop.

    The step may wrap around the band (``c + s mod M``) or be reflected at its edges
    (up, then down again), as real hopping links do. The hidden state is the pair
    (step, position); a reflected sweep is a wrapped one on a loop of ``2 M`` positions
    folded onto the band. There are only ``3 M^2`` states, so the posterior over all of
    them is computed exactly. That has three consequences a search over rules lacks:

    * every slot counts through its emission, including empty slots and slots with
      several detections, so the lock needs no clean slots;
    * a ghost cannot corrupt the state, because no single state is ever committed to;
    * with probability ``hazard`` per slot the step and position are redrawn, so a new
      step is picked up within a few hops.
    """

    def __init__(self, label: str, channels: ChannelSet, hazard: float = 2e-3):
        self.label = label
        self.channels = channels
        self.M = M = channels.size
        self.hazard = float(hazard)
        self._loops = []
        for size, steps in ((M, np.arange(M)), (2 * M, np.arange(1, M))):
            x = np.arange(size)
            source = (x[None, :] - steps[:, None]) % size       # where each state came from
            channel = np.minimum(x, 2 * M - 1 - x)              # identity on the plain loop
            self._loops.append((source, channel))
        self.reset()

    def reset(self) -> None:
        # both kinds of loop equally likely, uniform within each
        self._prior = [np.full(src.shape, 0.5 / src.size) for src, _ in self._loops]
        self._pred = [p.copy() for p in self._prior]            # P(state now | past)
        self._last_predict = self._mix()

    def forget(self, retain: float = 0.0) -> None:
        self._pred = [retain * p + (1.0 - retain) * q for p, q in zip(self._pred, self._prior)]
        self._last_predict = self._mix()

    def _mix(self) -> np.ndarray:
        p = np.zeros(self.M)
        for (_, channel), pred in zip(self._loops, self._pred):
            p += np.bincount(channel, weights=pred.sum(axis=0), minlength=self.M)
        return p / p.sum()

    def step(self, log_emission: np.ndarray) -> StepResult:
        top = float(np.max(log_emission))
        e = np.exp(log_emission - top)
        joint = [pred * e[channel] for (_, channel), pred in zip(self._loops, self._pred)]
        total = max(sum(float(j.sum()) for j in joint), 1e-300)
        h = self.hazard
        self._pred = [(1.0 - h) * np.take_along_axis(j, src, axis=1) / total + h * q
                      for (src, _), j, q in zip(self._loops, joint, self._prior)]
        self._last_predict = self._mix()
        return StepResult(loglik=top + float(np.log(total)), predict_next=self._last_predict)

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    @property
    def n_particles(self) -> int:
        return int(sum(p.size for p in self._pred))


class CycleHypothesis(Hypothesis):
    """Exact filter for a hop table of unknown contents that repeats with unknown period.

    For every period up to ``max_period`` and every position in it, this keeps the full
    posterior over the channel in that table entry. A slot updates the entry it falls on
    through its emission, so misses, ghosts and several detections all count for what they
    are worth, and an entry that a ghost filled in wrongly is outvoted a cycle later. Each
    entry is redrawn with probability ``hazard`` per visit, which lets a changed table be
    relearned. Periods are weighted by how well they have predicted; one that has not come
    round yet predicts uniformly and so loses nothing while it waits.
    """

    def __init__(self, label: str, channels: ChannelSet, max_period: int = 128,
                 hazard: float = 0.02):
        self.label = label
        self.channels = channels
        self.M = channels.size
        self.max_period = int(max_period)
        self.hazard = float(hazard)
        self._period = np.arange(1, self.max_period + 1)
        self._row = np.arange(self.max_period)
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self._table = np.full((self.max_period, self.max_period, self.M), 1.0 / self.M,
                              dtype=np.float32)                 # [period, position, channel]
        self._logw = np.full(self.max_period, -np.log(self.max_period))
        self._last_predict = self.channels.uniform()

    def forget(self, retain: float = 0.0) -> None:
        if retain < 1.0:
            self._table = retain * self._table + (1.0 - retain) / self.M
            self._logw = np.full(self.max_period, -np.log(self.max_period))
            self._last_predict = self._mix()

    def _mix(self) -> np.ndarray:
        p = np.exp(self._logw) @ self._table[self._row, self.t % self._period]
        return p / p.sum()

    def step(self, log_emission: np.ndarray) -> StepResult:
        top = float(np.max(log_emission))
        e = np.exp(log_emission - top)
        at = self.t % self._period
        q = self._table[self._row, at]
        joint = q * e
        lik = np.maximum(joint.sum(axis=1), 1e-300)
        self._table[self._row, at] = ((1.0 - self.hazard) * joint / lik[:, None]
                                      + self.hazard / self.M)
        logw = self._logw + np.log(lik)
        loglik = float(logsumexp(logw))
        self._logw = logw - loglik
        self.t += 1
        self._last_predict = self._mix()
        return StepResult(loglik=top + loglik, predict_next=self._last_predict)

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    def period(self) -> int:
        """The most probable period."""
        return int(self._period[np.argmax(self._logw)])

    @property
    def n_particles(self) -> int:
        return self.max_period


def _splitmix64_vec(x: np.ndarray) -> np.ndarray:
    """Vectorised :func:`fhew.generators._splitmix64` over ``uint64`` arrays."""
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        z = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


class SeedBeamHypothesis(Hypothesis):
    """Pruned seed search over a whole keyspace (weak-seed PRNG or truncated LCG).

    The enumeration experts precompute a trajectory per candidate secret, which
    caps them at a few thousand seeds. This expert instead keeps the live
    candidates as arrays, scores each through the sensor-aware emission, and
    drops any whose log-weight falls more than ``prune`` nats behind the best.
    A clean slot leaves about ``1/M`` of the candidates, so even ``2**18`` seeds
    collapse to one in about ``log_M(keyspace)`` clean hops -- the minimum the
    information allows -- while a lone false alarm costs the true seed only a
    few nats, far inside the pruning margin.

    ``family="weak_seed"`` attacks :class:`~fhew.generators.WeakSeedGenerator`
    with seeds in ``[0, keyspace)``; ``family="lcg"`` attacks the default
    :class:`~fhew.generators.LCGGenerator` over *every* seed of its modulus.
    """

    def __init__(self, label: str, channels: ChannelSet, family: str = "weak_seed",
                 keyspace: int = 2 ** 18, prune: float = 25.0):
        if family not in ("weak_seed", "lcg"):
            raise ValueError(f"unknown seed-beam family '{family}'")
        self.label = label
        self.channels = channels
        self.M = channels.size
        self.family = family
        self.prune = float(prune)
        if family == "lcg":
            from fhew.generators import LCGGenerator
            g = LCGGenerator.create(self.M, np.random.default_rng(0), seed=0)
            self._m, self._a, self._c, self._shift = g.m, g.a, g.c, g.shift
            keyspace = g.m
        self.keyspace = int(keyspace)
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self._state = np.arange(self.keyspace, dtype=np.uint64 if self.family == "weak_seed" else np.int64)
        self.log_w = np.full(self.keyspace, -np.log(self.keyspace))
        self._next = self._channels_at(0, self._state)     # every candidate's channel this slot
        self._last_predict = self.channels.uniform()

    def _channels_at(self, t: int, state: np.ndarray) -> np.ndarray:
        if self.family == "weak_seed":
            v = _splitmix64_vec((state << np.uint64(20)) ^ np.uint64(t))
            return (v % np.uint64(self.M)).astype(np.int64)
        nxt = (self._a * state + self._c) % self._m
        return (nxt >> self._shift) % self.M

    def step(self, log_emission: np.ndarray) -> StepResult:
        a = self.log_w + log_emission[self._next]
        loglik = float(logsumexp(a))
        a -= loglik
        keep = a >= a.max() - self.prune
        if not keep.all():
            self._state, a = self._state[keep], a[keep]
        self.log_w = a - logsumexp(a)
        if self.family == "lcg":
            self._state = (self._a * self._state + self._c) % self._m
        self.t += 1
        self._next = self._channels_at(self.t, self._state)
        dist = np.bincount(self._next, weights=np.exp(self.log_w), minlength=self.M) + 1e-12
        self._last_predict = dist / dist.sum()
        return StepResult(loglik=loglik, predict_next=self._last_predict)

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    @property
    def n_particles(self) -> int:
        return int(self.log_w.size)


class AdaptiveBMHypothesis(AlgebraicLFSRHypothesis):
    """Berlekamp-Massey that adapts its window to the linear complexity it finds.

    The plain BM expert waits for a fixed ``2 * max_length + 4`` clean slots.
    This one tries recovery on the current clean run from ``min_run`` slots on
    (using at most the last ``~(8/3) * max_length`` bits), so a length-``L``
    register is predicted after about ``(8/3) L / b`` clean hops -- 11 hops for
    ``L = 16`` at 16 channels -- and a long register is still covered. A
    recovered recurrence that two clean slots contradict is dropped and the
    search restarts, so a spurious fit on random data cannot stick.
    """

    def __init__(self, label: str, channels: ChannelSet, max_length: int = 32,
                 min_run: int = 8):
        super().__init__(label, channels, max_length=max_length, min_run=min_run)
        self.max_window = math.ceil(8 * self.max_length / (3 * self.b)) + 2

    def reset(self) -> None:
        super().reset()
        self._run: list[int] = []
        self._misses = 0

    def observe_clean(self, channel: int | None) -> None:
        self._observe_clean(channel)
        self._sync_predict()

    def _observe_clean(self, channel: int | None) -> None:
        slot = self.t - 1
        if channel is None:
            self._run = []
            return
        ch = int(channel)
        if self._recovered:
            if self._channel_at(slot) == ch:
                self._misses = 0
                return
            self._misses += 1
            if self._misses < 2:
                return
            self._recovered, self._misses, self._run = False, 0, []
        self._run.append(ch)
        if len(self._run) < self.min_run:
            return
        window = self._run[-self.max_window:]
        res = recover_and_predict(window, b=self.b, horizon=1, max_length=self.max_length)
        if res.recovered:
            self._coeffs, self._L = res.coeffs, res.length
            self._s = slot - len(window) + 1
            self._bits = [int(x) for x in channels_to_bits(np.asarray(window), self.b)]
            self._recovered = True


# ----------------------------------------------------------------- spec / build
@dataclass
class HypothesisSpec:
    """Declarative description of a bank hypothesis (config-driven, Section 12)."""

    label: str
    family: str
    kind: str = "deterministic"           # deterministic | markov | uniform
    grid: dict = field(default_factory=dict)
    max_particles: int = 8192
    options: dict = field(default_factory=dict)


def _lfsr_trajectories(channels, horizon, grid, max_particles):
    M = channels.size
    b = _bits_per_channel(M)
    lengths = grid.get("length", [7])
    out = []
    labels = []
    for L in lengths:
        taps_list = grid.get("taps", {}).get(L, [_PRIMITIVE_TAPS[L]]) if isinstance(
            grid.get("taps"), dict) else [_PRIMITIVE_TAPS[L]]
        for taps in taps_list:
            for state in range(1, 1 << L):
                g = make_generator("lfsr", M, length=L, taps=taps, state=state)
                out.append(g.sequence(horizon))
                labels.append(("lfsr", L, taps, state))
                if len(out) >= max_particles:
                    return np.asarray(out, dtype=np.int64), labels
    return np.asarray(out, dtype=np.int64), labels


def _weak_seed_trajectories(channels, horizon, grid, max_particles):
    M = channels.size
    keyspace = int(grid.get("keyspace", 256))
    keyspace = min(keyspace, max_particles)
    t = np.arange(horizon)
    traj = np.empty((keyspace, horizon), dtype=np.int64)
    for s in range(keyspace):
        traj[s] = [WeakSeedGenerator.channel_for(s, int(tt), M) for tt in t]
    labels = [("weak_seed", s) for s in range(keyspace)]
    return traj, labels


def _lcg_trajectories(channels, horizon, grid, max_particles):
    M = channels.size
    modulus = int(grid.get("modulus", 2 ** 16))
    seed_max = int(grid.get("seed_max", min(modulus, max_particles)))
    seed_max = min(seed_max, max_particles)
    out = []
    labels = []
    for seed in range(seed_max):
        g = make_generator("lcg", M, modulus=modulus, seed=seed)
        out.append(g.sequence(horizon))
        labels.append(("lcg", seed))
    return np.asarray(out, dtype=np.int64), labels


def _generic_grid_trajectories(family, channels, horizon, grid, max_particles):
    """Cartesian-product enumeration for any registered deterministic family."""
    import itertools

    M = channels.size
    keys = list(grid.keys())
    value_lists = [grid[k] if isinstance(grid[k], (list, tuple)) else [grid[k]] for k in keys]
    out = []
    labels = []
    for combo in itertools.product(*value_lists):
        params = dict(zip(keys, combo))
        g = make_generator(family, M, **params)
        out.append(g.sequence(horizon))
        labels.append((family, combo))
        if len(out) >= max_particles:
            break
    return np.asarray(out, dtype=np.int64), labels


def _filtered_lfsr_trajectories(channels, horizon, grid, max_particles):
    """Correlation-attack expert: enumerate register states of a *known* filtered
    LFSR family and score each through the sensor-aware filter.

    This is the Bayesian-optimal analogue of a correlation attack on a
    nonlinearly-filtered LFSR: the recce supplies the filter family
    ``(length, taps, filter_taps)`` and we marginalise over the register state,
    recovering it under gaps where plain Berlekamp-Massey fails.
    """
    M = channels.size
    lengths = grid.get("length", [9])
    ft_list = grid.get("filter_taps") or [tuple(range(7))]
    ft_list = [tuple(ft) for ft in ft_list]
    out, labels = [], []
    for L in lengths:
        taps = grid.get("taps", {}).get(L, _PRIMITIVE_TAPS[L]) if isinstance(
            grid.get("taps"), dict) else _PRIMITIVE_TAPS[L]
        for ft in ft_list:
            for state in range(1, 1 << L):
                g = make_generator("filtered_lfsr", M, length=L, taps=taps,
                                   state=state, filter_taps=ft)
                out.append(g.sequence(horizon))
                labels.append(("filtered_lfsr", L, ft, state))
                if len(out) >= max_particles:
                    return np.asarray(out, dtype=np.int64), labels
    return np.asarray(out, dtype=np.int64), labels


_TRAJ_BUILDERS = {
    "lfsr": _lfsr_trajectories,
    "weak_seed": _weak_seed_trajectories,
    "lcg": _lcg_trajectories,
    "filtered_lfsr": _filtered_lfsr_trajectories,
}


def _enumerate_trajectories(spec: HypothesisSpec, channels: ChannelSet, horizon: int):
    """Candidate hop sequences of a deterministic family, as a ``(K, horizon)`` array."""
    builder = _TRAJ_BUILDERS.get(spec.family)
    if builder is not None:
        traj, labels = builder(channels, horizon, spec.grid, spec.max_particles)
    else:
        traj, labels = _generic_grid_trajectories(
            spec.family, channels, horizon, spec.grid, spec.max_particles)
    if traj.size == 0:
        raise ValueError(f"hypothesis '{spec.label}' built zero candidates")
    return traj, labels


def build_hypothesis(spec: HypothesisSpec, channels: ChannelSet, horizon: int,
                     rng: np.random.Generator | None = None) -> Hypothesis:
    """Instantiate a hypothesis from its spec and the recce ranges."""
    if spec.kind == "uniform":
        return H0Hypothesis(channels, mode="uniform",
                            floor=spec.options.get("floor", "uniform"), label=spec.label)
    if spec.kind == "markov":
        return MarkovHypothesis(spec.label, channels, alpha=spec.options.get("alpha", 1.0))
    if spec.kind == "barrage":
        return BarrageHypothesis(spec.label, channels,
                                 floor=spec.options.get("floor", "barrage"))
    if spec.kind == "context_mixing":
        return ContextMixingHypothesis(spec.label, channels,
                                       max_order=spec.options.get("max_order", 3),
                                       eta=spec.options.get("eta", 0.5))
    if spec.kind == "neural":
        return NeuralPredictorHypothesis(spec.label, channels,
                                         net=spec.options.get("net"),
                                         arch=spec.options.get("arch", "mamba2"),
                                         floor=spec.options.get("floor", 0.01),
                                         pretrain=spec.options.get("pretrain"))
    if spec.kind == "phase_space":
        return PhaseSpacePredictorHypothesis(spec.label, channels,
                                             dim=spec.options.get("dim", 3),
                                             k=spec.options.get("k", 8))
    if spec.kind == "local_continuity":
        return LocalContinuityPredictorHypothesis(spec.label, channels,
                                                  win=spec.options.get("win", 6),
                                                  min_sigma=spec.options.get("min_sigma", 0.7))
    if spec.kind == "widegap_set":
        return WideGapSetPredictorHypothesis(spec.label, channels,
                                             margin=spec.options.get("margin", 0))
    if spec.kind == "recurrence":
        return RecurrenceHypothesis(spec.label, channels)
    if spec.kind == "pary_bm":
        return PAryLinearRecurrenceHypothesis(
            spec.label, channels, prime=spec.options.get("prime"),
            max_order=spec.options.get("max_order", 3),
            verify=spec.options.get("verify", 3))
    if spec.kind == "without_replacement":
        return WithoutReplacementHypothesis(spec.label, channels,
                                            eps=spec.options.get("eps", 0.02))
    if spec.kind == "subband":
        return SubbandHypothesis(spec.label, channels,
                                 n_bands=spec.options.get("n_bands", 4),
                                 alpha=spec.options.get("alpha", 0.5))
    if spec.kind == "rule_search":
        return RuleSearchHypothesis(spec.label, channels,
                                    max_lag=spec.options.get("max_lag", 64),
                                    prune=spec.options.get("prune", 18.0),
                                    heavy=spec.options.get("heavy", True),
                                    jump=spec.options.get("jump", 3e-3),
                                    any_modulus=spec.options.get("any_modulus", False))
    if spec.kind == "sweep":
        return SweepHypothesis(spec.label, channels, hazard=spec.options.get("hazard", 2e-3))
    if spec.kind == "cycle":
        return CycleHypothesis(spec.label, channels,
                               max_period=spec.options.get("max_period", 128),
                               hazard=spec.options.get("hazard", 0.02))
    if spec.kind == "seed_beam":
        return SeedBeamHypothesis(spec.label, channels,
                                  family=spec.options.get("family", "weak_seed"),
                                  keyspace=spec.options.get("keyspace", 2 ** 18),
                                  prune=spec.options.get("prune", 25.0))
    if spec.kind == "bm_adaptive":
        return AdaptiveBMHypothesis(spec.label, channels,
                                    max_length=spec.options.get("max_length", 32),
                                    min_run=spec.options.get("min_run", 8))
    if spec.kind == "behaviour":
        return BehaviourHypothesis(spec.label, channels,
                                   decay=spec.options.get("decay", 0.9))
    if spec.kind == "chaos_id":
        return _build_chaos_id(spec, channels)
    if spec.kind == "bm":
        return AlgebraicLFSRHypothesis(spec.label, channels,
                                       max_length=spec.options.get("max_length", 9))
    if spec.kind == "lcg_crypto":
        return LCGCryptanalysisHypothesis(spec.label, channels,
                                          min_run=spec.options.get("min_run", 6))
    if spec.kind == "deterministic":
        traj, labels = _enumerate_trajectories(spec, channels, horizon)
        return DeterministicHypothesis(spec.label, traj, channels.size, labels)
    if spec.kind == "aligned_deterministic":
        opts = spec.options
        model = (AlignmentModel.from_dict(opts["alignment"]) if "alignment" in opts
                 else AlignmentModel.from_rates(opts.get("p_ins", 0.0), opts.get("p_del", 0.0),
                                                band=opts.get("band", 6),
                                                phase_max=opts.get("phase_max", 0)))
        # the trajectories are indexed by *hop*, so they run model.extra_horizon past the slots
        traj, labels = _enumerate_trajectories(spec, channels, horizon + model.extra_horizon)
        return AlignedDeterministicHypothesis(spec.label, traj, channels.size, model, labels)
    raise ValueError(f"unknown hypothesis kind '{spec.kind}'")

# ---- merged from fhew/experts/h0.py ----
import numpy as np

from fhew.channels import ChannelSet
from fhew.likelihood import ChannelHMMFilter, StepResult


class _OccupancyFloor:
    """Order-0 learned floor: a fitted channel-occupancy (unigram) model.

    This is the "fitted low-order Markov" option the paper allows for H_0
    (Section 4.5). Unlike a flat uniform, it captures a biased channel occupancy,
    so an emitter with weak generic structure (e.g. a nonlinear-filtered LFSR)
    is absorbed by H_0 instead of being handed to the order-1 Markov *family*,
    which otherwise over-declares. It stays strictly weaker than the order-1
    Markov hypothesis, so a genuinely Markov emitter is still won by that family.
    """

    def __init__(self, channels: ChannelSet, alpha: float = 1.0):
        self.channels = channels
        self.M = channels.size
        self.alpha = float(alpha)
        self.reset()

    def reset(self) -> None:
        self.counts = np.full(self.M, self.alpha, dtype=np.float64)
        self._dist = self.counts / self.counts.sum()
        self.last_predict = self._dist.copy()

    def step(self, log_emission: np.ndarray) -> StepResult:
        m = float(np.max(log_emission))
        e = np.exp(log_emission - m)
        total = float((self._dist * e).sum())
        loglik = m + float(np.log(total)) if total > 0 else m + float(np.log(np.finfo(float).tiny))
        self.last_predict = self._dist.copy()
        return StepResult(loglik=loglik, predict_next=self._dist.copy())

    def observe_clean(self, channel: int | None) -> None:
        if channel is not None:
            self.counts[channel] += 1.0
            self._dist = self.counts / self.counts.sum()

    def forget(self, retain: float = 0.0) -> None:
        retain = float(np.clip(retain, 0.0, 1.0))
        self.counts = self.alpha + retain * (self.counts - self.alpha)
        self._dist = self.counts / self.counts.sum()
        self.last_predict = self._dist.copy()


class H0Hypothesis(Hypothesis):
    """None-of-the-above class (pluggable likelihood, paper Section 4.5 / 5).

    ``mode``:
        * ``'uniform'``  -- flat (or recce barrage-floor) channel distribution;
        * ``'occupancy'`` -- fitted order-0 (unigram) floor (default; absorbs
          weak generic structure so the Markov *family* does not over-declare);
        * ``'markov'``   -- fitted order-1 Markov floor.
    ``floor='barrage'`` uses the channel plan's effective set for the uniform
    case instead of a flat uniform.
    """

    def __init__(self, channels: ChannelSet, mode: str = "occupancy",
                 floor: str = "uniform", label: str = "H0", alpha: float = 1.0):
        self.label = label
        self.channels = channels
        self.mode = mode
        self.floor_kind = floor
        self._floor = channels.barrage_floor() if floor == "barrage" else channels.uniform()
        self._markov = None
        self._occ = None
        self._filter = None
        if mode == "markov":
            self._markov = MarkovHypothesis(label, channels, alpha=alpha)
        elif mode == "occupancy":
            self._occ = _OccupancyFloor(channels, alpha=alpha)
        else:
            T = np.tile(self._floor, (channels.size, 1))
            self._filter = ChannelHMMFilter(T, init=self._floor)
        self._last_predict = self._floor.copy()

    def _backend(self):
        return self._markov or self._occ or self._filter

    def step(self, log_emission: np.ndarray) -> StepResult:
        res = self._backend().step(log_emission)
        self._last_predict = res.predict_next
        return res

    def observe_clean(self, channel: int | None) -> None:
        backend = self._backend()
        observe = getattr(backend, "observe_clean", None)
        if observe is not None:
            observe(channel)

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    def reset(self) -> None:
        self._backend().reset()
        self._last_predict = self._floor.copy()

    def forget(self, retain: float = 0.0) -> None:
        backend = self._backend()
        forget = getattr(backend, "forget", None)
        if forget is not None:
            forget(retain)
        self._last_predict = self._floor.copy()

    @property
    def n_particles(self) -> int:
        return self.channels.size

# ---- merged from fhew/experts/bank.py ----
from dataclasses import dataclass

import numpy as np
from scipy.special import log_softmax, logsumexp

from fhew.channels import ChannelSet
from fhew.likelihood import EmissionModel, SensorAwareEmission
from fhew.sensor import Observation, SensorModel
from fhew.stopping import MSPRT, StoppingRule

H0_INDEX = 0
UNKNOWN_LABEL = "unknown"


@dataclass
class BankOutput:
    """Everything the system emits at a slot (paper Section 8)."""

    slot: int
    posterior: np.ndarray          # pi_t over {0..K}, index 0 = H_0
    labels: list[str]              # labels aligned with posterior; labels[0] = 'H0'
    next_hop: np.ndarray           # posterior-weighted next-channel distribution
    kappa: float                   # predictability score 1 - H(next_hop)/log M
    declared: bool                 # has the stop rule fired?
    declared_index: int | None     # argmax at declaration (0 => unknown)
    declared_label: str | None     # 'unknown' when H_0 wins
    tau_stop: int | None           # slot of declaration
    stop_score: float              # the stopping statistic this slot
    refuted_at: int | None = None  # slot at which later hops refuted the declaration

    @property
    def top_index(self) -> int:
        return int(np.argmax(self.posterior))

    @property
    def top_label(self) -> str:
        return self.labels[self.top_index]


class HypothesisBank(Expert):
    """Posterior over ``{H_0, H_1, .., H_K}`` with MSPRT / e-process stopping."""

    label = "bank"

    def __init__(
        self,
        channels: ChannelSet,
        h0: H0Hypothesis,
        hypotheses: list[Hypothesis],
        *,
        emission: EmissionModel | None = None,
        sensor: SensorModel | None = None,
        stopping: StoppingRule | None = None,
        prior: np.ndarray | None = None,
        h0_floor: float = 0.1,
        min_clean: int = 0,
        null_margin: float = 0.0,
        floor_families: frozenset[str] | set[str] | None = None,
    ):
        if emission is None:
            if sensor is None:
                raise ValueError("pass either an emission model or a sensor")
            emission = SensorAwareEmission(sensor)
        self.channels = channels
        self.emission = emission
        self.stopping = stopping or MSPRT(delta=0.05)
        # Abstention gate against overfitting (none-of-the-above, paper Section 4.5).
        # The MSPRT posterior only *ranks* the hypotheses in the bank, so on a keyed
        # hopper the bank has no expert for, the least-bad flexible family (chaos,
        # Markov) still crosses 1 - delta although it beats the H_0 floor only by the
        # slim margin a continuous-parameter model gets by overfitting a finite random
        # sample (~0.08 nats per clean hop on real Bluetooth, vs ~1.3 for a genuine
        # chaotic source). ``null_margin`` is the minimum average per-clean-hop
        # log-likelihood ratio a *soft* (non-exact) winner must hold over H_0 before it
        # may be declared; an exact deterministic claim is governed by refutation
        # (:meth:`_check_claim`) instead and is never gated here. 0 disables the gate,
        # which is the default so simulated-identification results are unchanged.
        self.null_margin = float(null_margin)
        # Families that are part of the none-of-the-above floor, not declarable answers.
        # The flexible universal predictors (``markov``, ``chaos``) fit the incidental
        # low-order structure a real keyed hopper leaves (a PRNG's short-period low bits,
        # Bluetooth AFH's same-channel repeats) and would be named as the generator,
        # although that structure is not their generative signature. Listing them here
        # keeps them in the posterior -- so they still out-rank a specific family on data
        # they explain -- but bars them from being *declared*: the bank then names a family
        # only when an exact-recovery expert genuinely matches, and abstains otherwise.
        # Empty by default, so simulated-identification results are unchanged.
        self.floor_families = frozenset(floor_families or ())
        # Minimum-evidence gate: never declare before this many clean detections. A
        # deterministic family with K candidates matches n clean hops of a foreign
        # emitter by chance with probability ~K / M^n, and at large M a single chance
        # match of two hops already carries a likelihood ratio of ~M^2 / K against a
        # competitor that has not yet learned its law (exp36). 0 disables the gate.
        self.min_clean = int(min_clean)
        # Ordered hypothesis list: H_0 first.
        self._hyps: list[Hypothesis] = [h0] + list(hypotheses)
        self.labels = [h.label for h in self._hyps]
        self.labels[H0_INDEX] = h0.label  # typically 'H0'
        self.n = len(self._hyps)
        self._log_prior0 = self._make_prior(prior, h0_floor)
        self.reset()

    # ------------------------------------------------------------------ priors
    def _make_prior(self, prior: np.ndarray | None, h0_floor: float) -> np.ndarray:
        if prior is None:
            p = np.full(self.n, 1.0 / self.n)
        else:
            p = np.asarray(prior, dtype=np.float64)
            if p.shape[0] != self.n:
                raise ValueError("prior length must match number of hypotheses")
            p = p / p.sum()
        # Floor on H_0 so the unknown class is never ruled out at the start.
        if p[H0_INDEX] < h0_floor:
            p[H0_INDEX] = h0_floor
            p = p / p.sum()
        return np.log(p)

    # ------------------------------------------------------------------ Expert
    def reset(self) -> None:
        for h in self._hyps:
            h.reset()
        self.log_prior = self._log_prior0.copy()
        self.cum_loglik = np.zeros(self.n, dtype=np.float64)
        self.t = 0
        self.declared = False
        self.declared_index: int | None = None
        self.tau_stop: int | None = None
        self.refuted_at: int | None = None
        self._broken = np.zeros(len(self._EXCEPTION_RATES))
        self._stop_score = float("nan")
        self._n_clean = 0
        self._next_hops = np.tile(self.channels.uniform(), (self.n, 1))

    def forget(self, retain: float = 0.0) -> None:
        """Re-flatten the bank after a regime alarm (paper Section 6.4).

        Shrinks the cumulative evidence toward zero (so the posterior relaxes
        back to the prior and a previously-losing generator can win again) and
        forgets each sub-hypothesis's online-fitted context. Stopping state is
        left untouched; the regime controller decides whether to re-open it.
        """
        retain = float(np.clip(retain, 0.0, 1.0))
        self.cum_loglik *= retain
        for h in self._hyps:
            h.forget(retain)
        self._next_hops = np.tile(self.channels.uniform(), (self.n, 1))

    def update(self, obs: Observation) -> float:
        log_e = self.emission.log_emission(obs)
        prev_logpost = self.log_prior + self.cum_loglik  # unnormalised log-posterior
        clean = self._clean_channel(obs)
        if self.declared and self.refuted_at is None and clean is not None:
            self._check_claim(clean, log_e)
        for k, h in enumerate(self._hyps):
            res = h.step(log_e)
            self.cum_loglik[k] += res.loglik
            # Feed online-fitted hypotheses (Markov / learned H_0) *after* scoring.
            observe_clean = getattr(h, "observe_clean", None)
            if observe_clean is not None:
                observe_clean(clean)
            # Read the next-hop AFTER observe_clean: the online predictor experts
            # can only form the genuine P(s_{t+1} | o_{1:t}) once they have ingested
            # this slot's clean channel. Deterministic/Markov/H_0 set predict_next
            # in step() and observe_clean leaves it untouched, so this is correct
            # and uniform across every expert.
            self._next_hops[k] = h.predict_next()
        self.t += 1
        # Bank's one-step mixture predictive log-likelihood (for a log-loss mixer).
        new_logpost = self.log_prior + self.cum_loglik
        bank_loglik = float(logsumexp(new_logpost) - logsumexp(prev_logpost))
        self._n_clean += int(clean is not None)
        if not self.declared and self._n_clean >= self.min_clean:
            decision = self.stopping.decide(self.log_prior, self.cum_loglik)
            self._stop_score = decision.score
            if decision.stop and self._hyps[decision.k_star].claim_tested \
                    and self._passes_null_margin(decision.k_star) \
                    and self.labels[decision.k_star] not in self.floor_families:
                self.declared = True
                self.declared_index = decision.k_star
                self.tau_stop = self.t
        elif self.declared and self.refuted_at is None:
            exception_rate_evidence = logsumexp(self._broken) - np.log(self._broken.size)
            if (self.posterior()[self.declared_index] < 0.5
                    or exception_rate_evidence > -np.log(self._REFUTE_ERROR)):
                self.refuted_at = self.t
        return bank_loglik

    def _passes_null_margin(self, k_star: int) -> bool:
        """Does a *soft* winner beat the H_0 floor by the required per-hop margin?

        H_0 itself and an exact deterministic claim (its forecast names one channel)
        are never gated: the former is the abstention target, the latter is governed
        by :meth:`_check_claim`. For any other winner the average per-clean-hop
        log-likelihood ratio over H_0 must reach :attr:`null_margin`.
        """
        if self.null_margin <= 0.0 or k_star == H0_INDEX:
            return True
        if float(self._next_hops[k_star].max()) >= 0.99:          # exact claim
            return True
        edge = float(self.cum_loglik[k_star] - self.cum_loglik[H0_INDEX])
        return edge / max(self._n_clean, 1) >= self.null_margin

    #: a true exact claim is refuted with at most this probability, however long we listen
    _REFUTE_ERROR = 0.01
    #: alternatives to "exact": a rule that holds except for this share of hops
    _EXCEPTION_RATES = np.array([0.03, 0.1, 0.25, 0.5])

    def _check_claim(self, clean: int, log_e: np.ndarray) -> None:
        """Hold an exact claim to its own promise, whatever the rest of the bank says.

        The posterior only ranks the hypotheses in the bank, so a rule that is wrong one
        hop in ten still wins if nothing else comes closer. But a deterministic family
        names the next channel outright, and then a clean slot disagrees only if it is a
        ghost. ``_broken`` holds, for each exception rate, the log-likelihood ratio of "the
        rule has exceptions at this rate" to "the rule is exact". Their average is a
        non-negative martingale with mean 1 if the claim is true, so by Ville's inequality
        it ever exceeds ``1 / _REFUTE_ERROR`` with probability at most ``_REFUTE_ERROR``.
        """
        forecast = self._next_hops[self.declared_index]
        if forecast.max() < 0.99:                       # not an exact claim (Markov, chaos)
            return
        exact = 1.0 - _ghost_probability(log_e)
        loose = (1.0 - self._EXCEPTION_RATES) * exact
        if clean == int(np.argmax(forecast)):
            self._broken += np.log(loose / exact)
        else:
            self._broken += np.log((1.0 - loose) / (1.0 - exact))

    @property
    def claim_stands(self) -> bool:
        """A family is declared and the hops since have not refuted it.

        ``declared`` and ``tau_stop`` record the *first* declaration and never change, as
        the stopping-rule guarantees are about that moment. A system that keeps listening
        should act on this instead. It turns false when the declared family is no longer
        more likely than the rest of the bank together, or, for a family that names the
        next channel outright, when it breaks that promise more often than ghosts explain.
        """
        return self.declared and self.refuted_at is None

    def predict(self) -> np.ndarray:
        """Posterior-weighted next-hop distribution (paper Section 8)."""
        post = self.posterior()
        p_hat = post @ self._next_hops
        s = p_hat.sum()
        return p_hat / s if s > 0 else self.channels.uniform()

    @property
    def hypotheses(self) -> list[Hypothesis]:
        """The bank's hypotheses aligned with :attr:`labels` (index 0 = H_0)."""
        return list(self._hyps)

    # --------------------------------------------------------------- posterior
    def posterior(self) -> np.ndarray:
        return np.exp(log_softmax(self.log_prior + self.cum_loglik))

    def log_posterior(self) -> np.ndarray:
        return log_softmax(self.log_prior + self.cum_loglik)

    def predictability(self) -> float:
        """kappa = 1 - H(p_hat)/log M, in [0, 1] (paper Section 4.7)."""
        p = self.predict()
        nz = p[p > 0]
        H = float(-(nz * np.log(nz)).sum())
        return float(1.0 - H / np.log(self.channels.size))

    # ------------------------------------------------------------------ output
    def output(self) -> BankOutput:
        post = self.posterior()
        declared_label = None
        if self.declared and self.declared_index is not None:
            declared_label = (UNKNOWN_LABEL if self.declared_index == H0_INDEX
                              else self.labels[self.declared_index])
        return BankOutput(
            slot=self.t,
            posterior=post,
            labels=list(self.labels),
            next_hop=self.predict(),
            kappa=self.predictability(),
            declared=self.declared,
            declared_index=self.declared_index,
            declared_label=declared_label,
            tau_stop=self.tau_stop,
            stop_score=self._stop_score,
            refuted_at=self.refuted_at,
        )

    def declared_identity(self) -> str | None:
        if not self.declared:
            return None
        return (UNKNOWN_LABEL if self.declared_index == H0_INDEX
                else self.labels[self.declared_index])

    @staticmethod
    def _clean_channel(obs: Observation) -> int | None:
        if len(obs.detections) == 1:
            return obs.detections[0].channel
        return None

# ---- the Fixed-Share expert mixture: the next-channel predictor (thesis §4.2) ----


class FixedShareMixture(Expert):
    r"""Weights every expert by its *recent* next-channel predictive skill.

    This is the thesis Section 4.2 combiner, and the object the system uses to
    **predict the next channel**. It differs from :class:`HypothesisBank` in what
    it optimises: the bank accumulates likelihood to *identify* a generator and
    can only predict well once an in-bank hypothesis wins; the mixture instead
    tracks whichever expert is predicting best *right now*, so it keeps producing
    a sharp next-hop distribution even when no identification expert matches ---
    the universal (context-mixing) expert then carries the prediction.

    Weights update multiplicatively on each expert's per-slot sensor-aware
    predictive log-likelihood ``\ell_t(i)`` (information-parity safe: it is the
    log-likelihood of the *observation*, never the hidden channel), followed by a
    Fixed-Share floor so a newly-relevant expert recovers in a logarithmic number
    of steps after a regime switch:

        w_{t+1}(i) \propto w_t(i) \exp(\eta\,\ell_t(i)),
        w_{t+1} \leftarrow (1-\alpha)\,w_{t+1} + \alpha/N.

    The per-slot additive constant that the reduced emission drops is identical
    across experts, so it cancels in the weight normalisation; the mixture is
    therefore invariant to it.

    With ``share_on_silence=False`` the share step is applied only on slots that
    carry a detection. A slot with nothing detected says little about which
    expert is right when ``P_d`` is low, yet the share step still bleeds a
    fraction ``alpha`` of a locked expert's weight to the others; over a long
    silence that flattens the weights (exp52). The default keeps the original
    every-slot share.
    """

    label = "mixture"

    def __init__(
        self,
        channels: ChannelSet,
        experts: list[Hypothesis],
        *,
        emission: EmissionModel | None = None,
        sensor: SensorModel | None = None,
        eta: float = 1.0,
        alpha: float = 0.02,
        labels: list[str] | None = None,
        share_on_silence: bool = True,
    ):
        if not experts:
            raise ValueError("FixedShareMixture needs at least one expert")
        if emission is None:
            if sensor is None:
                raise ValueError("pass either an emission model or a sensor")
            emission = SensorAwareEmission(sensor)
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha (share floor) must be in [0, 1)")
        if eta <= 0.0:
            raise ValueError("eta must be positive")
        self.channels = channels
        self.M = channels.size
        self.emission = emission
        self.experts = list(experts)
        self.n = len(self.experts)
        self.eta = float(eta)
        self.alpha = float(alpha)
        self.share_on_silence = bool(share_on_silence)
        self.labels = list(labels) if labels is not None else [
            getattr(h, "label", f"expert{i}") for i, h in enumerate(self.experts)
        ]
        self.reset()

    # ------------------------------------------------------------------ Expert
    def reset(self) -> None:
        for h in self.experts:
            h.reset()
        self.log_w = np.full(self.n, -np.log(self.n))
        self.t = 0
        self._next_hops = np.tile(self.channels.uniform(), (self.n, 1))
        self._last_predict = self.channels.uniform()

    def update(self, obs: Observation) -> float:
        log_e = self.emission.log_emission(obs)
        clean = self._clean_channel(obs)
        # Score every expert by the forecast it *reported* for this slot (the one the
        # mixture's own prediction was built from): ll_k = log sum_s p_k(s) e_t(s).
        # This is the prequential score Fixed-Share's regret bound is stated for
        # (docs/theory.md, Theorem 2), and it holds for any expert -- including ones
        # that update internal state in observe_clean and so score a slot with a
        # predictive they never reported.
        m = float(np.max(log_e))
        lls = np.log(np.maximum(self._next_hops @ np.exp(log_e - m), 1e-300)) + m
        for k, h in enumerate(self.experts):
            h.step(log_e)
            observe_clean = getattr(h, "observe_clean", None)
            if observe_clean is not None:
                observe_clean(clean)
            # read the next-hop AFTER observe_clean so online predictors surface
            # the genuine P(s_{t+1} | o_{1:t}) (same convention as HypothesisBank).
            self._next_hops[k] = h.predict_next()
        # mixture predictive log-likelihood for this slot (before the weight step)
        mix_loglik = float(logsumexp(self.log_w + lls))
        # Fixed-Share weight update (multiplicative weights + share floor).
        a = self.log_w + self.eta * lls
        a -= logsumexp(a)
        w = np.exp(a)
        if self.share_on_silence or obs.detections:
            w = (1.0 - self.alpha) * w + self.alpha / self.n
        with np.errstate(divide="ignore"):       # alpha = 0 can leave an expert at exactly 0
            self.log_w = np.log(w)
        self.t += 1
        self._last_predict = self._mix_next_hop()
        return mix_loglik

    def _mix_next_hop(self) -> np.ndarray:
        w = np.exp(self.log_w)
        p = w @ self._next_hops
        s = p.sum()
        return p / s if s > 0 else self.channels.uniform()

    def predict(self) -> np.ndarray:
        """The posterior-over-experts weighted next-channel distribution."""
        return self._last_predict.copy()

    # ------------------------------------------------------------- prediction API
    def predict_topk(self, k: int = 1) -> list[int]:
        """The ``k`` most probable next channels, most likely first."""
        p = self.predict()
        return [int(c) for c in np.argsort(p)[::-1][:k]]

    def predict_argmax(self) -> int:
        return int(np.argmax(self.predict()))

    def weights(self) -> np.ndarray:
        return np.exp(self.log_w)

    def dominant_label(self) -> str:
        """Label of the expert currently carrying the most weight (diagnostic)."""
        return self.labels[int(np.argmax(self.log_w))]

    def predictability(self) -> float:
        """kappa = 1 - H(predict)/log M, in [0, 1]: how sharp the prediction is."""
        p = self.predict()
        nz = p[p > 0]
        H = float(-(nz * np.log(nz)).sum())
        return float(1.0 - H / np.log(self.M))

    def forget(self, retain: float = 0.0) -> None:
        """Flush the mixture after a regime alarm (thesis Section 6.4).

        Re-flattens the expert weights toward uniform and forgets each expert's
        learned context (every expert implements ``forget``). The share floor
        alone lets a dead expert recover, but the universal predictor's context
        tables are still full of the *old* generator's patterns; forgetting them
        is what makes the re-point fast rather than drawn out.
        """
        retain = float(np.clip(retain, 0.0, 1.0))
        for h in self.experts:
            h.forget(retain)
        uniform = np.full(self.n, -np.log(self.n))
        # an expert at exactly zero weight (alpha = 0) must not turn 0 * -inf into nan
        kept = np.where(np.isfinite(self.log_w), self.log_w, -1e300)
        self.log_w = uniform if retain == 0.0 else retain * kept + (1.0 - retain) * uniform
        self.log_w -= logsumexp(self.log_w)
        self._next_hops = np.tile(self.channels.uniform(), (self.n, 1))
        self._last_predict = self.channels.uniform()

    @staticmethod
    def _clean_channel(obs: Observation) -> int | None:
        if len(obs.detections) == 1:
            return obs.detections[0].channel
        return None

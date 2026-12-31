"""Alignment-marginalised likelihood: a banded pair-HMM forward pass.

The slot-synchronous pipeline assumes observation slot ``j`` shows generator hop
``j``. Real emitters have dwell-time jitter and an unknown start phase, so hop
``i`` and slot ``j`` drift apart: a hop that spans two samples is seen twice (an
*insertion*, a duplicate slot) and a hop that falls between two samples is never
seen (a *deletion*, every later hop shifts by one). This module replaces the rigid
per-slot product with a sum over alignments.

The lattice
-----------
Each cell is ``(k, d)``: candidate trajectory ``k`` and *drift* ``d`` = (hop index
explaining slot ``j``) - ``j``. A slot-synchronous model is the single column
``d = 0``. Between consecutive slots the drift moves by a *shift*

    shift = (hop-index increment) - 1  in {..., -1, 0, +1, +2, ...}

``0`` is a match, ``-1`` an insertion (the slot repeats the previous hop) and
``+1`` a deletion (one hop was skipped). Drift is confined to the band
``|d| <= band``: the lattice has ``(2*band + 1)`` columns per candidate, so cost
is ``O(K * T * band**2)`` instead of the ``O(K * T^2)`` of a full alignment.

This is the pair-HMM / edit-distance forward algorithm used in correlation
attacks on clock-controlled shift registers and in sequence alignment; the only
adaptation is the emission, which is the M-ary detection channel already in
:mod:`fhew.sensor`: a cell scores slot ``j`` with
``SensorModel.emission_loglikelihood(obs)[trajectory[k, j + d]]``.

Everything stays in log space. The filter keeps the joint posterior over
``(k, d)`` normalised after every slot and returns the same reduced one-step
log-likelihood as :class:`fhew.likelihood.DeterministicTrajectoryFilter`, so the
MSPRT / e-process stopping rule, the Fixed-Share predictor and the bank consume it
unchanged. With a point-mass phase prior at ``d = 0`` and no insertions or
deletions the two filters coincide exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

from fhew.likelihood import ForwardFilter, StepResult

_NEG_INF = -np.inf


@dataclass(frozen=True)
class AlignmentModel:
    """The transition law of the alignment lattice (the dwell-jitter model).

    Parameters
    ----------
    kernel:
        ``{shift: probability}`` for the drift step between consecutive slots.
        ``0`` match, ``-1`` insertion, ``+1`` deletion, ``+2`` a double skip, ...
        Probabilities are normalised to sum to one.
    band:
        Half-width ``W`` of the drift band; the lattice holds ``|d| <= W``.
        Probability that would leave the band is renormalised onto the in-band
        moves, so the lattice never has a cell outside the band.
    phase_max:
        Unknown start phase: the hop index explaining the *first* slot is uniform
        on ``{0, .., phase_max}`` (the observer joined mid-stream).
    """

    kernel: tuple = ((0, 1.0),)
    band: int = 6
    phase_max: int = 0

    def __post_init__(self) -> None:
        items = dict(self.kernel)
        if self.band < 0:
            raise ValueError("band must be >= 0")
        if self.phase_max < 0 or self.phase_max > self.band:
            raise ValueError("phase_max must be in [0, band]")
        if any(p < 0 for p in items.values()) or sum(items.values()) <= 0:
            raise ValueError("kernel probabilities must be >= 0 and sum to > 0")
        if any(abs(s) > 2 * self.band for s, p in items.items() if p > 0):
            raise ValueError("kernel shift larger than the band can ever use")
        z = float(sum(items.values()))
        norm = tuple(sorted((int(s), float(p) / z) for s, p in items.items() if p > 0))
        object.__setattr__(self, "kernel", norm)

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_rates(cls, p_ins: float = 0.0, p_del: float = 0.0, *, band: int = 6,
                   phase_max: int = 0) -> "AlignmentModel":
        """One-step model: insertion with ``p_ins``, deletion with ``p_del``."""
        if p_ins < 0 or p_del < 0 or p_ins + p_del > 1.0:
            raise ValueError("need p_ins, p_del >= 0 and p_ins + p_del <= 1")
        return cls(kernel=((-1, p_ins), (0, 1.0 - p_ins - p_del), (1, p_del)),
                   band=band, phase_max=phase_max)

    @classmethod
    def synchronous(cls) -> "AlignmentModel":
        """The degenerate model: a single column ``d = 0`` (slot-synchronous)."""
        return cls(kernel=((0, 1.0),), band=0, phase_max=0)

    # --------------------------------------------------------------- lattice
    @property
    def grid(self) -> np.ndarray:
        """Drift values ``-band .. +band`` indexing the lattice columns."""
        return np.arange(-self.band, self.band + 1, dtype=np.int64)

    @property
    def width(self) -> int:
        return 2 * self.band + 1

    def transition(self) -> np.ndarray:
        """Row-stochastic ``(D, D)`` matrix ``T[d, d']`` over the banded drift grid."""
        D = self.width
        T = np.zeros((D, D))
        for s, p in self.kernel:
            for i in range(D):
                j = i + s
                if 0 <= j < D:
                    T[i, j] += p
        rows = T.sum(axis=1, keepdims=True)
        stuck = rows[:, 0] <= 0.0
        T[stuck, :] = 0.0
        T[stuck, np.nonzero(stuck)[0]] = 1.0     # no admissible move: hold the drift
        rows = T.sum(axis=1, keepdims=True)
        return T / rows

    def phase_prior(self) -> np.ndarray:
        """Prior over the drift at the first slot (uniform on ``0..phase_max``)."""
        p = np.zeros(self.width)
        p[self.band:self.band + self.phase_max + 1] = 1.0
        return p / p.sum()

    @property
    def p_ins(self) -> float:
        return float(sum(p for s, p in self.kernel if s < 0))

    @property
    def p_del(self) -> float:
        return float(sum(p for s, p in self.kernel if s > 0))

    @property
    def extra_horizon(self) -> int:
        """Hop indices a trajectory needs beyond the slot count (``t + d <= t + band``)."""
        return self.band + 1

    def as_dict(self) -> dict:
        return {"kernel": [[s, p] for s, p in self.kernel], "band": self.band,
                "phase_max": self.phase_max}

    @classmethod
    def from_dict(cls, d: dict) -> "AlignmentModel":
        return cls(kernel=tuple((int(s), float(p)) for s, p in d["kernel"]),
                   band=int(d["band"]), phase_max=int(d.get("phase_max", 0)))


def _log_matmul(log_post: np.ndarray, T: np.ndarray) -> np.ndarray:
    """``log(exp(log_post) @ T)`` row-wise, stable (row-max shift, then BLAS)."""
    m = np.max(log_post, axis=1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return np.log(np.exp(log_post - m) @ T) + m


class AlignedTrajectoryFilter(ForwardFilter):
    """Banded forward filter over ``(candidate, drift)`` cells.

    The drop-in counterpart of :class:`fhew.likelihood.DeterministicTrajectoryFilter`
    for jittered emitters. ``trajectories`` is a ``(K, horizon)`` int array of the
    generator's *own* hop sequences (indexed by hop, not by slot); it must be at
    least ``n_slots + model.extra_horizon`` long for the slots to be scored.
    A cell whose hop index falls outside ``[0, horizon)`` scores the neutral
    emission ``logsumexp(e) - log M`` (no information), the same convention the
    synchronous filter uses once its horizon is exhausted.
    """

    def __init__(self, trajectories: np.ndarray, n_channels: int, model: AlignmentModel,
                 log_w0: np.ndarray | None = None):
        self.traj = np.ascontiguousarray(trajectories, dtype=np.int64)
        if self.traj.ndim != 2:
            raise ValueError("trajectories must be a (K, horizon) array")
        self.K, self.horizon = self.traj.shape
        self.n_channels = int(n_channels)
        self.model = model
        self._grid = model.grid
        self._T = model.transition()
        self._log_phase = np.where(model.phase_prior() > 0,
                                   np.log(np.maximum(model.phase_prior(), 1e-300)), _NEG_INF)
        if log_w0 is None:
            log_w0 = np.full(self.K, -np.log(self.K))
        self._log_w0 = log_w0 - logsumexp(log_w0)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.t = 0
        # log P(k, d_t | o_{1:t-1}): the predictive over the *current* slot's cell
        self.log_pred = self._log_w0[:, None] + self._log_phase[None, :]
        # log P(k, d_t | o_{1:t}): the filtered posterior after the last slot
        self.log_post = self.log_pred.copy()

    def _cell_channels(self, t: int) -> np.ndarray:
        """``(K, D)`` channel each cell predicts for slot ``t`` (``-1`` = off the end)."""
        idx = t + self._grid
        valid = (idx >= 0) & (idx < self.horizon)
        chans = self.traj[:, np.clip(idx, 0, self.horizon - 1)]
        return np.where(valid[None, :], chans, -1)

    def _channel_dist(self, t: int, log_p: np.ndarray) -> np.ndarray:
        chans = self._cell_channels(t)
        w = np.exp(log_p)
        known = chans >= 0
        dist = np.bincount(chans[known], weights=w[known], minlength=self.n_channels)
        dist = dist.astype(np.float64)
        missing = float(w[~known].sum())            # mass whose hop is off the horizon
        if missing > 0.0:
            dist += missing / self.n_channels
        s = dist.sum()
        return dist / s if s > 0 else np.full(self.n_channels, 1.0 / self.n_channels)

    # ----------------------------------------------------------------- filter
    def predict_current(self) -> np.ndarray:
        return self._channel_dist(self.t, self.log_pred)

    def step(self, log_emission: np.ndarray) -> StepResult:
        chans = self._cell_channels(self.t)
        neutral = float(logsumexp(log_emission) - np.log(self.n_channels))
        cell_ll = np.where(chans >= 0, log_emission[np.maximum(chans, 0)], neutral)
        a = self.log_pred + cell_ll
        loglik = float(logsumexp(a))                 # log_pred is normalised to 1
        self.log_post = a - loglik
        self.t += 1
        self.log_pred = _log_matmul(self.log_post, self._T)
        return StepResult(loglik=loglik,
                          predict_next=self._channel_dist(self.t, self.log_pred))

    # ------------------------------------------------------------ diagnostics
    def candidate_log_posterior(self) -> np.ndarray:
        """``log P(k | o_{1:t})``: the alignment-marginalised candidate posterior."""
        return logsumexp(self.log_post, axis=1)

    def drift_posterior(self) -> np.ndarray:
        """``P(d_t | o_{1:t})`` over the band: where the emitter currently sits."""
        return np.exp(logsumexp(self.log_post, axis=0))

    def map_drift(self) -> int:
        return int(self._grid[int(np.argmax(self.drift_posterior()))])


def aligned_loglik(trajectories: np.ndarray, log_emissions: np.ndarray, model: AlignmentModel,
                   n_channels: int | None = None) -> float:
    """Total reduced log-likelihood of a ``(T, M)`` emission matrix under the lattice.

    A batch convenience over :class:`AlignedTrajectoryFilter` (uniform candidate prior):
    ``sum_t log P(o_t | o_{1:t-1})`` marginalised over candidate and alignment.
    """
    log_emissions = np.asarray(log_emissions, dtype=np.float64)
    M = int(n_channels or log_emissions.shape[1])
    filt = AlignedTrajectoryFilter(trajectories, M, model)
    return float(sum(filt.step(e).loglik for e in log_emissions))

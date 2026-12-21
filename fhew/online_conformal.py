"""Online conformal calibrators for next-channel sets, and batch CRC for the
allocation knob -- the baselines the architecture spec names next to ACI / CDT.

:mod:`fhew.conformal` ships one calibrator: Adaptive Conformal Inference (ACI,
Gibbs & Candès 2021) with a single step size ``gamma``. Its long-run coverage
bound holds for *any* sequence, but ``gamma`` trades reaction speed after a
regime switch against set-size jitter, and nothing picks it for you. The spec
asks for the strongly adaptive alternatives and the exchangeable baselines, so
the comparison in ``experiments/exp41_online_conformal.py`` can show where each
one wins. This module provides them behind one interface:

``ACICalibrator``
    the in-repo ACI rule, re-expressed in the shared interface (one ``gamma``);
``DtACICalibrator``
    Dynamically-tuned ACI (Gibbs & Candès, *JMLR* 2024): ``K`` ACI experts with a
    geometric grid of step sizes, mixed by exponential weights on the pinball loss
    of the score quantile, with fixed-share mixing ``sigma``;
``SAOCPCalibrator``
    a *strongly adaptive* online conformal rule in the spirit of SAOCP (Bhatnagar
    et al., ICML 2023): scale-free OGD experts on the set threshold, started on a
    geometric covering of time (expert born at step ``t`` lives
    ``g * 2^{nu(t)}`` steps, ``nu`` = trailing zeros of ``t``), aggregated by a
    sleeping-experts exponential-weights meta-learner. **Simplification:** SAOCP
    uses a coin-betting meta-algorithm (CBCE); we use the simpler
    Follow-the-Leading-History-style exponential weights with a ``1/t`` entry
    prior, so the strongly-adaptive regret constant differs from the paper's;
``SplitConformalCalibrator``
    split conformal: freeze the empirical ``(1-alpha)(1+1/n)`` score quantile of
    the first ``n_cal`` clean labels (valid under exchangeability only);
``PlugInCalibrator``
    no calibration at all: trust the predictor's own probabilities and take the
    APS set at level ``1 - alpha`` (shows how miscalibrated the raw posterior is).

and, for the allocation knob ``lambda`` of :func:`fhew.allocator.greedy_knapsack`,
:func:`crc_lambda` -- batch conformal risk control (Angelopoulos et al., ICLR
2024): ``lambda_hat = inf{lambda : n/(n+1) R_n(lambda) + B/(n+1) <= alpha}`` on a
calibration window, then frozen -- the exchangeable counterpart of the online CDT
controller.

Score and set conventions (shared with :func:`fhew.conformal.aps_set`)
---------------------------------------------------------------------
For a predictive distribution ``p`` and a label ``y``, the APS score is the mass
ranked strictly before ``y`` (``0`` for the top channel). The set at threshold
``q`` is ``aps_set(p, q)`` for ``q < 1`` and the whole channel set for ``q >= 1``;
``y`` is in it iff ``score(p, y) < q`` or ``y`` is the top channel. Every
calibrator here moves ``q`` (ACI's ``alpha_t`` is ``1 - q``). All of them update
only on a clean *observed* label (erasure feedback, information parity): the
hidden truth is never shown to them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from fhew.conformal import aps_set


# ------------------------------------------------------------------ primitives
def _normalise(p) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    s = p.sum()
    return np.full(p.size, 1.0 / p.size) if s <= 0 else p / s


def aps_score(p, y: int) -> float:
    """Mass ranked strictly before ``y`` (same tie-break as :func:`aps_set`)."""
    p = _normalise(p)
    order = np.argsort(p)[::-1]
    r = int(np.flatnonzero(order == int(y))[0])
    return 0.0 if r == 0 else float(np.cumsum(p[order])[r - 1])


def set_at(p, q: float, *, min_size: int = 1) -> list[int]:
    """The APS set at threshold ``q`` (whole channel set once ``q >= 1``)."""
    p = np.asarray(p, dtype=np.float64)
    if q >= 1.0:
        return [int(c) for c in np.argsort(_normalise(p))[::-1]]
    return aps_set(p, max(float(q), 0.0), min_size=min_size)


def pinball(q: float, s: float, alpha: float) -> float:
    """Pinball loss of threshold ``q`` at quantile level ``1 - alpha`` for score ``s``.

    Its subgradient in ``q`` is ``alpha`` on a covered label and ``alpha - 1`` on a
    miss, i.e. ``alpha - err``: one OGD step on it is exactly the ACI update.
    """
    u = s - q
    return (1.0 - alpha) * u if u >= 0 else -alpha * u


# --------------------------------------------------------------- calibrators
class SetCalibrator:
    """Shared interface: ``prediction_set(p)`` then ``update(p, label)``.

    ``update`` must be called with the *same* ``p`` the set was formed from, and
    only when a clean observed label exists. It returns whether that label was
    in the set (the miss indicator's complement).
    """

    name = "base"

    def __init__(self, alpha: float = 0.1, *, min_size: int = 1):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.min_size = int(min_size)
        self.n_updates = 0
        self.n_miss = 0

    def threshold(self) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def prediction_set(self, p) -> list[int]:
        return set_at(p, self.threshold(), min_size=self.min_size)

    def _covered(self, p, y: int, q: float) -> bool:
        return int(y) in set_at(p, q, min_size=self.min_size)

    def update(self, p, label: int) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError

    def _book(self, covered: bool) -> None:
        self.n_updates += 1
        self.n_miss += int(not covered)

    def reset(self) -> None:
        self.n_updates = 0
        self.n_miss = 0


class PlugInCalibrator(SetCalibrator):
    """No calibration: the APS set at the nominal level ``1 - alpha``."""

    name = "plug-in (no calibration)"

    def threshold(self) -> float:
        return 1.0 - self.alpha

    def update(self, p, label: int) -> bool:
        cov = self._covered(p, label, self.threshold())
        self._book(cov)
        return cov


class ACICalibrator(SetCalibrator):
    """Adaptive Conformal Inference with a single step size (as :mod:`fhew.conformal`).

    ``q_{t+1} = max(q_t + gamma (err_t - alpha), 0)`` -- the clip at ``0`` only ever
    *raises* ``q``, so Proposition 1's bound ``mean err <= alpha + (q_{n+1} - q_1) /
    (gamma n)`` still holds.
    """

    name = "ACI"

    def __init__(self, alpha: float = 0.1, gamma: float = 0.02, **kw):
        super().__init__(alpha, **kw)
        self.gamma = float(gamma)
        self.q = 1.0 - self.alpha

    def threshold(self) -> float:
        return self.q

    def update(self, p, label: int) -> bool:
        cov = self._covered(p, label, self.q)
        self._book(cov)
        self.q = max(self.q + self.gamma * ((0.0 if cov else 1.0) - self.alpha), 0.0)
        return cov

    def reset(self) -> None:
        super().reset()
        self.q = 1.0 - self.alpha


class DtACICalibrator(SetCalibrator):
    """Dynamically-tuned ACI (Gibbs & Candès 2024, Algorithm 1).

    ``K`` ACI experts with step sizes ``gammas`` run in parallel on the miscoverage
    level ``theta^i``; the output level is their weight-average (the paper's
    deterministic variant; its theory is for random selection with the same
    weights). Weights take an exponential-weights step on the pinball loss
    ``l(beta_t, theta^i)`` with ``beta_t = 1 - score(label)`` -- the largest level
    that would still have covered the label -- then a fixed-share mix ``sigma``.
    Defaults follow the paper: ``gammas = 0.001 * 2^k`` (``k = 0..7``),
    ``sigma = 1 / (2 I)`` and ``eta = sqrt(3 / I) sqrt((log(K I) + 2) /
    ((1-alpha)^2 alpha^3))`` for a local interval ``I``.
    """

    name = "DtACI"

    def __init__(self, alpha: float = 0.1, gammas=None, *, interval: int = 100,
                 sigma: float | None = None, eta: float | None = None, **kw):
        super().__init__(alpha, **kw)
        self.gammas = np.asarray(gammas if gammas is not None
                                 else [0.001 * 2 ** k for k in range(8)], dtype=np.float64)
        K, I = self.gammas.size, int(interval)
        a = self.alpha
        self.sigma = float(1.0 / (2 * I) if sigma is None else sigma)
        self.eta = float(math.sqrt(3.0 / I) * math.sqrt((math.log(K * I) + 2)
                                                         / ((1 - a) ** 2 * a ** 3))
                         if eta is None else eta)
        self.reset()

    def reset(self) -> None:
        super().reset()
        K = self.gammas.size
        self.theta = np.full(K, self.alpha)     # per-expert miscoverage level
        self.w = np.ones(K) / K

    def threshold(self) -> float:
        return float(1.0 - np.dot(self.w, self.theta))

    def update(self, p, label: int) -> bool:
        a = self.alpha
        cov = self._covered(p, label, self.threshold())
        self._book(cov)
        beta = 1.0 - aps_score(p, label)
        # pinball loss of each expert's level against beta (alpha-quantile in level space)
        u = beta - self.theta
        loss = np.where(u >= 0, a * u, (a - 1.0) * u)
        w = self.w * np.exp(-self.eta * (loss - loss.min()))
        w = w / w.sum()
        self.w = (1.0 - self.sigma) * w + self.sigma / w.size
        # each expert's own ACI step, on its own set's coverage
        err = np.array([0.0 if self._covered(p, label, 1.0 - th) else 1.0
                        for th in self.theta])
        self.theta = np.minimum(self.theta + self.gammas * (a - err), 1.0)
        return cov


class SAOCPCalibrator(SetCalibrator):
    """Strongly adaptive online conformal (SAOCP-style, simplified meta-learner).

    Experts are scale-free OGD learners on the threshold ``q`` (pinball subgradient
    ``alpha - err``, step ``D / sqrt(sum of squared subgradients)``), one born at
    every update ``t`` with lifetime ``g * 2^{nu(t)}`` and initialised at the current
    aggregate threshold. The meta-learner keeps exponential weights over the
    *active* experts; a newborn enters with weight ``1/t`` of the mass (FLH
    prior). See the module docstring for how this differs from SAOCP's CBCE.
    """

    name = "SAOCP-style"

    def __init__(self, alpha: float = 0.1, *, g: int = 8, D: float = 1.0,
                 eta_meta: float = 8.0, **kw):
        super().__init__(alpha, **kw)
        self.g = int(g)
        self.D = float(D)
        self.eta_meta = float(eta_meta)
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.t = 0
        # each expert: [q, sum_grad_sq, weight, expires_at]
        self.experts: list[list[float]] = []
        self.q_out = 1.0 - self.alpha

    @staticmethod
    def _nu(t: int) -> int:
        return (t & -t).bit_length() - 1

    def _spawn(self) -> None:
        self.t += 1
        t = self.t
        life = self.g * (2 ** self._nu(t))
        self.experts = [e for e in self.experts if e[3] > t]
        prior = 1.0 / t
        total = sum(e[2] for e in self.experts)
        if total > 0:
            for e in self.experts:
                e[2] *= (1.0 - prior) / total
        self.experts.append([self.q_out, 0.0, prior if self.experts else 1.0, t + life])

    def threshold(self) -> float:
        if not self.experts:
            return self.q_out
        w = np.array([e[2] for e in self.experts])
        q = np.array([e[0] for e in self.experts])
        return float(np.dot(w, q) / w.sum())

    def update(self, p, label: int) -> bool:
        if not self.experts:
            self._spawn()
        a = self.alpha
        q_used = self.threshold()
        cov = self._covered(p, label, q_used)
        self._book(cov)
        s = aps_score(p, label)
        losses = []
        for e in self.experts:
            c = self._covered(p, label, e[0])
            losses.append(pinball(e[0], s, a))
            grad = a - (0.0 if c else 1.0)
            e[1] += grad * grad
            e[0] = float(np.clip(e[0] - self.D * grad / math.sqrt(e[1]), 0.0, 1.0 + self.D))
        lo = min(losses)
        for e, l in zip(self.experts, losses):
            e[2] *= math.exp(-self.eta_meta * (l - lo))
        tot = sum(e[2] for e in self.experts)
        for e in self.experts:
            e[2] /= tot
        self.q_out = self.threshold()
        self._spawn()                      # the next step's newborn starts here
        return cov


class SplitConformalCalibrator(SetCalibrator):
    """Split conformal: freeze the score quantile of the first ``n_cal`` labels.

    Until ``n_cal`` clean labels have arrived the set is the plug-in APS set at
    ``1 - alpha``; then ``q`` is fixed just above the ``ceil((n+1)(1-alpha))``-th
    smallest calibration score (the whole set if that exceeds ``n``). Valid only if
    the calibration and test scores are exchangeable -- which a regime switch breaks.
    """

    name = "split CP"

    def __init__(self, alpha: float = 0.1, *, n_cal: int = 50, **kw):
        super().__init__(alpha, **kw)
        self.n_cal = int(n_cal)
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.scores: list[float] = []
        self.q: float | None = None

    def threshold(self) -> float:
        return 1.0 - self.alpha if self.q is None else self.q

    def update(self, p, label: int) -> bool:
        cov = self._covered(p, label, self.threshold())
        self._book(cov)
        if self.q is None:
            # the top channel scores 0 but is covered at any q; use -1 so it never
            # forces a positive threshold
            order = np.argsort(_normalise(p))[::-1]
            self.scores.append(-1.0 if int(order[0]) == int(label) else aps_score(p, label))
            if len(self.scores) >= self.n_cal:
                n = len(self.scores)
                k = int(math.ceil((n + 1) * (1.0 - self.alpha)))
                if k > n:
                    self.q = 1.0
                else:
                    self.q = float(np.sort(self.scores)[k - 1]) + 1e-9
        return cov


CALIBRATORS = {
    "plug-in": PlugInCalibrator,
    "split CP": SplitConformalCalibrator,
    "ACI": ACICalibrator,
    "DtACI": DtACICalibrator,
    "SAOCP-style": SAOCPCalibrator,
}


# ------------------------------------------------------------------ evaluation
@dataclass
class OnlineSetScore:
    n_slots: int
    coverage: float                 # vs the hidden truth (scoring only)
    observed_coverage: float        # vs the clean observed label (what the node sees)
    worst_window_coverage: float    # min coverage over sliding windows
    mean_set_size: float
    n_updates: int
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"n_slots": self.n_slots, "coverage": self.coverage,
                "observed_coverage": self.observed_coverage,
                "worst_window_coverage": self.worst_window_coverage,
                "mean_set_size": self.mean_set_size, "n_updates": self.n_updates}


def worst_window(x, w: int) -> float:
    """Minimum mean of ``x`` over all length-``w`` windows (the whole series if shorter)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("nan")
    if x.size <= w:
        return float(x.mean())
    c = np.concatenate([[0.0], np.cumsum(x)])
    return float(np.min((c[w:] - c[:-w]) / w))


def predictive_trace(predictor, true_channels, observations, *, reset: bool = True):
    """Run ``predictor`` once over an episode; return the per-slot next-hop inputs.

    Returns ``(ps, clean_next, true_next)``: ``ps[t]`` is the predictive distribution
    for slot ``t+1`` formed after ingesting ``observations[t]``; ``clean_next[t]`` is
    slot ``t+1``'s single detected channel (``-1`` if it was not clean) -- the only
    label a calibrator may see; ``true_next[t]`` is the hidden truth, for scoring.
    The predictor never depends on a calibrator, so every calibrator can be scored
    on the same trace.
    """
    true = np.asarray(true_channels, dtype=np.int64)
    if reset:
        predictor.reset()
    ps, clean, tru = [], [], []
    T = len(observations)
    for t, o in enumerate(observations):
        predictor.observe(o)
        if t >= T - 1:
            break
        ps.append(np.asarray(predictor.predict_next(), dtype=np.float64))
        nxt = observations[t + 1]
        clean.append(nxt.detections[0].channel if len(nxt.detections) == 1 else -1)
        tru.append(int(true[t + 1]))
    return np.asarray(ps), np.asarray(clean, dtype=np.int64), np.asarray(tru, dtype=np.int64)


def score_trace(cal: SetCalibrator, ps, clean_next, true_next, *, warmup: int = 5,
                window: int = 50, reset: bool = True) -> OnlineSetScore:
    """Form ``cal``'s set on every slot of a :func:`predictive_trace` and score it.

    The calibrator updates only on clean slots, on the *observed* label; coverage
    (overall and worst sliding ``window``) is scored against the hidden truth.
    """
    if reset:
        cal.reset()
    cov, ocov, size, covered = [], [], [], []
    for t, p in enumerate(ps):
        S = cal.prediction_set(p)
        hit = int(int(true_next[t]) in S)
        covered.append(hit)
        if t >= warmup:
            cov.append(hit)
            size.append(len(S))
            if clean_next[t] >= 0:
                ocov.append(int(int(clean_next[t]) in S))
        if clean_next[t] >= 0:
            cal.update(p, int(clean_next[t]))
    nan = float("nan")
    return OnlineSetScore(
        n_slots=len(cov),
        coverage=float(np.mean(cov)) if cov else nan,
        observed_coverage=float(np.mean(ocov)) if ocov else nan,
        worst_window_coverage=worst_window(cov, window),
        mean_set_size=float(np.mean(size)) if size else nan,
        n_updates=cal.n_updates,
        extra={"covered": covered})


def run_calibrator(cal: SetCalibrator, predictor, true_channels, observations, *,
                   warmup: int = 5, window: int = 50, reset: bool = True) -> OnlineSetScore:
    """Drive ``predictor`` over one episode and score ``cal``'s sets (see :func:`score_trace`)."""
    ps, clean, tru = predictive_trace(predictor, true_channels, observations, reset=reset)
    return score_trace(cal, ps, clean, tru, warmup=warmup, window=window, reset=reset)


# ------------------------------------------------------------ batch CRC on lambda
def crc_lambda(losses: np.ndarray, lam_grid, alpha: float, *, B: float = 1.0
               ) -> tuple[float, bool]:
    """Batch conformal risk control on a calibration window.

    ``losses[i, j]`` is calibration slot ``i``'s loss at ``lam_grid[j]`` (non-increasing
    in ``lambda``, bounded by ``B``). Returns ``(lambda_hat, feasible)`` with
    ``lambda_hat = min{lambda : n/(n+1) mean_i losses[i, lambda] + B/(n+1) <= alpha}``,
    or the largest grid value and ``feasible = False`` when no grid point qualifies.
    Under exchangeability of calibration and test slots ``E[L_test(lambda_hat)] <=
    alpha`` (Angelopoulos et al.); a regime switch voids that.
    """
    losses = np.asarray(losses, dtype=np.float64)
    lam_grid = np.asarray(lam_grid, dtype=np.float64)
    n = losses.shape[0]
    if n == 0:
        return float(lam_grid[-1]), False
    risk = n / (n + 1) * losses.mean(axis=0) + B / (n + 1)
    ok = np.flatnonzero(risk <= alpha)
    if ok.size == 0:
        return float(lam_grid[-1]), False
    return float(lam_grid[ok[0]]), True

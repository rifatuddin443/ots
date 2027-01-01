"""Model-based information-theoretic lower bounds (converses).

The earlier ``exp21`` "converse" estimated the per-slot evidence rate ``D`` from
the *bank's own* posterior log-odds drift and then asserted ``E[tau] >=
log-odds / D``. Because ``D`` was measured from the very test whose cost it
bounds, the inequality held essentially by Wald's identity — it was an efficiency
tautology, not a converse. This module replaces it with bounds computed from the
*generator and sensor models alone*, independent of any particular identifier, so
"the measured cost is within a constant of optimal" becomes a real statement.

Two bounds are provided.

1. Hops-to-identify (sequential-test converse). For two simple hypotheses with
   type-I and type-II error at most ``delta``, any sequential test obeys

       E[tau]  >=  kl(delta, 1 - delta) / D ,

   where ``kl`` is the binary KL divergence (``kl(d,1-d) = (1-2d) log((1-d)/d)``,
   so the ``(1-2 delta)`` factor the old code dropped is restored) and ``D`` is
   the per-slot KL rate between the two observation laws. For a Markov(1) source
   with transition matrix ``P`` against the nearest alternative ``Q``, observed
   through a sensor that detects the true channel with probability ``P_d`` and
   (at ``P_fa = 0``) nothing else, the observation is a sequence of detections
   separated by *observed* gaps of ``g`` slots (``g ~ Geometric(P_d)``), and a
   detection ``g`` slots after the last one is a draw from the ``g``-step kernel
   ``P^g``. The exact per-slot KL rate of that observation process is therefore

       D  =  P_d * sum_{g>=1} P_d (1-P_d)^(g-1) * KL*(P^g || Q^g) ,
       KL*(A||B) = sum_c pi(c) KL(A(.|c) || B(.|c)),

   with ``pi`` the stationary law of ``P`` (see :func:`observation_kl_rate`).
   Because ``D`` is the rate of the very observations the test sees, ``kl(delta,
   1-delta) / D`` lower-bounds ``E[tau]`` for any test, including the real
   (state-hidden) sensor-aware one. The shortcut ``P_d * KL*(P||Q)``
   (:func:`detection_thinned_rate`) equals ``D`` only for memoryless sources; with
   memory it is not a bound (it is smaller than ``D`` on sticky chains, larger on
   fast-mixing ones), so it must not be used as one.

2. Set-size predictability (Fano / list-decoding converse). A next-channel
   prediction set with miscoverage at most ``alpha`` is a size-``|S|`` list
   decoder of the next channel from the observation history ``Y``. Fano for list
   decoding gives, over ``M`` channels,

       H(X | Y)  <=  h(alpha) + alpha * log M + (1 - alpha) * log |S| ,

   hence a floor on the (log) set size,

       log |S|  >=  ( H(X|Y) - h(alpha) - alpha * log M ) / (1 - alpha) ,

   and by Jensen the same floor on ``log E|S|``. For a keyed CSPRNG ``X`` is
   uniform and independent of ``Y``, so ``H(X|Y) = log M`` exactly and the floor
   is tight-ish; a predictable source has smaller ``H(X|Y)`` and a lower floor.

All logs are natural (nats) unless ``base`` is given. These functions are pure
NumPy and are unit-tested in ``tests/test_converse.py``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "stationary_distribution",
    "markov_kl_rate",
    "detection_thinned_rate",
    "observation_kl_rate",
    "binary_kl",
    "hops_lower_bound",
    "binary_entropy",
    "set_size_log_lower_bound",
    "set_size_lower_bound",
    "hmm_forward_loglik",
]


# --------------------------------------------------------------------- Markov
def stationary_distribution(P: np.ndarray, *, tol: float = 1e-12,
                            max_iter: int = 100000) -> np.ndarray:
    """Stationary distribution ``pi`` of a row-stochastic transition matrix ``P``.

    Solved as the left eigenvector for eigenvalue 1; falls back to power
    iteration (on the lazy chain ``(P + I) / 2``, which has the same stationary law
    and is aperiodic even when ``P`` is periodic) if the eigen-solve is
    ill-conditioned. Returns a probability vector of length ``M``.
    """
    P = np.asarray(P, dtype=np.float64)
    M = P.shape[0]
    if P.shape != (M, M):
        raise ValueError("P must be square")
    vals, vecs = np.linalg.eig(P.T)
    k = int(np.argmin(np.abs(vals - 1.0)))
    pi = np.real(vecs[:, k])
    total = pi.sum()
    # An eigenvector has an arbitrary sign and scale, so normalise *before* testing
    # for negative entries; testing first rejects every valid vector that came out
    # with an overall negative sign.
    ok = abs(total) > 1e-12
    if ok:
        pi = pi / total
        ok = not np.any(pi < -1e-9)
    if not ok:
        lazy = 0.5 * (P + np.eye(M))
        pi = np.full(M, 1.0 / M)
        for _ in range(max_iter):
            nxt = pi @ lazy
            if np.max(np.abs(nxt - pi)) < tol:
                pi = nxt
                break
            pi = nxt
    pi = np.clip(pi, 0.0, None)
    s = pi.sum()
    return pi / s if s > 0 else np.full(M, 1.0 / M)


def markov_kl_rate(P: np.ndarray, Q: np.ndarray, *, pi: np.ndarray | None = None) -> float:
    """``KL*(P||Q) = sum_c pi(c) sum_x P(c,x) log(P(c,x)/Q(c,x))`` in nats.

    ``pi`` defaults to the stationary law of ``P`` (the measure the true process
    spends its time in). Rows are renormalised defensively; a zero in ``Q`` where
    ``P`` is positive yields ``+inf`` (the hypotheses are then perfectly
    separable, as it should).
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    if P.shape != Q.shape:
        raise ValueError("P and Q must have the same shape")
    P = P / P.sum(axis=1, keepdims=True)
    Q = Q / Q.sum(axis=1, keepdims=True)
    if pi is None:
        pi = stationary_distribution(P)
    rate = 0.0
    for c in range(P.shape[0]):
        row_p, row_q = P[c], Q[c]
        mask = row_p > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = row_p[mask] * (np.log(row_p[mask]) - np.log(row_q[mask]))
        rate += float(pi[c]) * float(np.sum(terms))
    return rate


def detection_thinned_rate(kl_star: float, p_d: float) -> float:
    """``P_d * KL*``: the per-slot rate of a detection channel on a MEMORYLESS source.

    A missed hop carries no evidence, so when the hops are independent the source KL
    rate is simply thinned by detection. For a source with memory this is **not** the
    observation KL rate and **not** a bound on it: a detection after a miss still
    links to the last detection through ``P^g``. Use :func:`observation_kl_rate`.
    """
    return float(p_d) * float(kl_star)


def observation_kl_rate(P: np.ndarray, Q: np.ndarray, p_d: float, *,
                        pi: np.ndarray | None = None, tail: float = 1e-13,
                        max_gap: int = 100000) -> float:
    """Exact per-slot KL rate (nats) of the ``P_fa = 0`` detection channel, ``P`` vs ``Q``.

    Each slot the true channel is reported with probability ``p_d`` and nothing is
    reported otherwise (the empty slots are observed, so the gap ``g`` between two
    detections is known and has the same law under both hypotheses). Given the gap,
    the new detection is a draw from the ``g``-step kernel, so

        D = p_d * sum_{g>=1} p_d (1-p_d)^(g-1) * KL*(P^g || Q^g),

    where ``KL*(A||B) = sum_c pi(c) KL(A(.|c) || B(.|c))`` and ``pi`` is the stationary
    law of ``P`` (detections are not biased towards any state). ``p_d = 1`` gives
    :func:`markov_kl_rate`; for a memoryless source it gives ``p_d * KL*``. The gap
    series is summed until the remaining geometric mass is below ``tail``; that
    remainder is credited at the last gap's KL (``KL*(P^g||Q^g)`` converges as ``g``
    grows) rather than dropped.
    """
    if not 0.0 <= p_d <= 1.0:
        raise ValueError("p_d must lie in [0, 1]")
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    if P.shape != Q.shape:
        raise ValueError("P and Q must have the same shape")
    if p_d == 0.0:
        return 0.0
    P = P / P.sum(axis=1, keepdims=True)
    Q = Q / Q.sum(axis=1, keepdims=True)
    if pi is None:
        pi = stationary_distribution(P)
    Pg, Qg = P, Q
    weight, mass, per_detection, k = p_d, 0.0, 0.0, 0.0
    for _ in range(max_gap):
        k = markov_kl_rate(Pg, Qg, pi=pi)
        if not np.isfinite(k):        # a gap after which the hypotheses are exactly separable
            return float("inf")
        per_detection += weight * k
        mass += weight
        if 1.0 - mass < tail:
            break
        weight *= 1.0 - p_d
        Pg, Qg = Pg @ P, Qg @ Q
    per_detection += max(1.0 - mass, 0.0) * k
    return float(p_d * per_detection)


# ----------------------------------------------------------------- binary KL
def binary_kl(a: float, b: float) -> float:
    """Binary KL divergence ``kl(a || b)`` in nats, with ``kl(d,1-d) =
    (1-2d) log((1-d)/d)``."""
    a = float(np.clip(a, 1e-15, 1 - 1e-15))
    b = float(np.clip(b, 1e-15, 1 - 1e-15))
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def hops_lower_bound(delta: float, D: float) -> float:
    """Sequential-test lower bound on E[tau]: ``kl(delta, 1-delta) / D`` (nats).

    ``D`` is the per-slot observation KL rate (e.g. :func:`observation_kl_rate`).
    Returns ``+inf`` for a non-positive rate (indistinguishable hypotheses).
    """
    if not (D and D > 0):
        return float("inf")
    return binary_kl(delta, 1.0 - delta) / float(D)


# ------------------------------------------------------------- set-size / Fano
def binary_entropy(alpha: float, *, base: float | None = None) -> float:
    """Binary entropy ``h(alpha)``; nats by default, or in the given ``base``."""
    a = float(np.clip(alpha, 1e-15, 1 - 1e-15))
    h = -a * np.log(a) - (1 - a) * np.log(1 - a)
    return h / np.log(base) if base else h


def set_size_log_lower_bound(cond_entropy: float, alpha: float, M: int, *,
                             base: float | None = None) -> float:
    """Fano list-decoding floor on ``log|S|`` for a conformal set at miscoverage
    ``alpha`` predicting one of ``M`` channels.

    ``cond_entropy`` is ``H(X|Y)`` in the same ``base`` (nats if ``base`` is
    None). Returns ``max(0, (H(X|Y) - h(alpha) - alpha log M) / (1 - alpha))`` in
    that base. A valid lower bound on both ``E[log|S|]`` and ``log E|S|``.
    """
    log = (lambda z: np.log(z) / np.log(base)) if base else np.log
    num = cond_entropy - binary_entropy(alpha, base=base) - alpha * log(M)
    val = num / (1.0 - alpha)
    return float(max(0.0, val))


def set_size_lower_bound(cond_entropy: float, alpha: float, M: int, *,
                         base: float | None = None) -> float:
    """Floor on the set size ``|S|`` itself (``base ** log-floor``)."""
    lo = set_size_log_lower_bound(cond_entropy, alpha, M, base=base)
    b = base if base else np.e
    return float(b ** lo)


# --------------------------------------------- measured side (real HMM test)
def hmm_forward_loglik(T: np.ndarray, detect_channels, M: int, p_d: float,
                       p_fa: float, *, b0: np.ndarray | None = None) -> np.ndarray:
    """Cumulative marginal log-likelihood of an observation stream under a
    Markov(1) hypothesis ``T`` observed through the (``P_d``, ``P_fa``) sensor.

    ``detect_channels[t]`` is the iterable of channels detected at slot ``t`` (a
    slot-synchronous detection set). Runs the standard HMM forward filter over the
    hidden current channel and returns the cumulative log-likelihood after each
    slot (length == number of slots). Use the difference of two such streams
    (``T = P`` vs ``T = Q``) as the exact sensor-aware log-likelihood ratio for
    the real (state-hidden) sequential test.
    """
    T = np.asarray(T, dtype=np.float64)
    T = T / T.sum(axis=1, keepdims=True)
    b = np.full(M, 1.0 / M) if b0 is None else np.asarray(b0, dtype=np.float64).copy()
    cum = 0.0
    out = []
    for det in detect_channels:
        det = set(int(c) for c in det)
        # emission e(x) = P(detection set | true channel x)
        e = np.empty(M)
        base_fa = np.prod([p_fa if y in det else (1.0 - p_fa) for y in range(M)]) \
            if p_fa > 0 else (0.0 if len(det - set()) else 1.0)
        if p_fa > 0:
            for x in range(M):
                # correct channel x contributes P_d/P_fa (detected) or (1-P_d)/(1-P_fa)
                if x in det:
                    e[x] = base_fa * (p_d / p_fa)
                else:
                    e[x] = base_fa * ((1.0 - p_d) / (1.0 - p_fa))
        else:
            # P_fa = 0: a non-empty detection set must equal {x}; empty = a miss
            if len(det) == 0:
                e[:] = (1.0 - p_d)
            elif len(det) == 1:
                x0 = next(iter(det))
                e[:] = 0.0
                e[x0] = p_d
            else:
                e[:] = 1e-300            # impossible under P_fa=0; guard
        pred = b @ T
        joint = pred * e
        s = float(joint.sum())
        if s <= 0:
            s = 1e-300
            b = pred
        else:
            b = joint / s
        cum += np.log(s)
        out.append(cum)
    return np.asarray(out, dtype=np.float64)

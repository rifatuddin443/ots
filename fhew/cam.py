r"""CaM -- censoring-as-measurement, and what self-blanking leaves observable.

A jammer cannot hear the channels it is transmitting on. With the conformal jam plan
``S_t`` funded, the next hop ``c`` is *covered* exactly when it lands in ``S_t``, and
under binary self-blanking that is exactly when its detection is removed: the
clean-label feedback ACI needs is censored *precisely on success* (missing not at
random, with the propensity a function of the unobserved label itself). Calibrating
on the clean labels that survive reads every hit as a miss; calibrating only on
silent look-through slots is unbiased but throws the jammed slots away.

CaM treats every slot -- jammed or not -- as a noisy *measurement* of the coverage
event through the known sensor. Write ``D_j in {0, 1}`` for a detection on channel
``j`` and ``(d_j, f_j)`` for the per-channel detection / false-alarm probabilities in
force this slot (binary blanking: ``d_j = f_j = 0`` on transmit channels; the
self-interference model of :mod:`fhew.selfint`: anything in between). Then
``E[D_j | c] = f_j + Delta_j 1[c = j]`` with ``Delta_j = d_j - f_j``, so for any
target ``phi(c)`` (here the miss bit ``phi(c) = 1[c not in S]``)

    phi_hat = K + sum_j w_j (D_j - f_j),     w_j = (phi(j) - K) / Delta_j

satisfies ``E[phi_hat | c] = phi(c)`` *for every* ``c`` -- whatever the emitter does,
including reacting to the jam (:func:`unbiased_weights`). The sensor noise is fresh
each slot, so ``phi_hat - phi`` is a martingale difference and ACI driven by
``phi_hat`` keeps its telescoping guarantee on the *full* stream (Theorem CaM in
``docs/theory.md``; :func:`cam_confidence_sequence` makes it anytime-valid).

**Observability (Proposition O).** Let ``Z = {j : Delta_j = 0}`` (channels that are
gated or fully desensitised). The observation law is the same for every hop in
``Z``, so *no* estimator can tell them apart: ``phi`` is unbiasedly estimable iff it
is constant on ``Z``. The miss bit is (``Z`` sits inside the funded set), so coverage
survives binary blanking; the CDT knob's effect-forgone ``1 - g(x_c)`` is generally
not (it differs across funded channels), which is one reason partial desensitisation
-- leaving ``Delta_j > 0`` on transmit channels -- buys information.

**Lower bound (Theorem B).** For any unbiased estimator ``h`` and any hop ``c``, the
Hammersley-Chapman-Robbins bound over mixtures ``Q`` of the opposite-class hops gives
``Var_c(h) >= 1 / min_Q chi^2(Q || P_c)`` (:func:`hcr_lower_bound`). Under binary
blanking with ``A = M - |S|`` uncovered channels it has the closed form
``A f(1-f) / Delta^2`` on hit slots and ``d(1-d) / Delta^2`` on miss slots
(:func:`binary_blanking_bounds`); CaM attains the first *exactly* and is within a
factor 2 of the worst case. Both diverge as ``Delta -> 0``. :func:`fisher_coverage_rate`
gives the matching Cramér-Rao / LAM floor for *any* (possibly biased) estimator of
the coverage rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

SEP_TOL = 1e-9


# ===================================================================== estimator
@dataclass
class CaMEstimate:
    """One slot's CaM measurement and the quantities its guarantees need."""

    value: float          # phi_hat
    lo: float             # min possible phi_hat this slot (over detection patterns)
    hi: float             # max possible phi_hat
    var_sup: float        # sup_c Var(phi_hat | c)
    mean_sup: float       # sup_c E[phi_hat | c] (= max phi under the believed sensor)
    identifiable: bool


def _q(d: np.ndarray, f: np.ndarray, c: int) -> np.ndarray:
    q = f.copy()
    q[int(c)] = d[int(c)]
    return q


def unbiased_weights(phi: np.ndarray, d: np.ndarray, f: np.ndarray, *,
                     criterion: str = "minimax") -> tuple[float, np.ndarray] | None:
    """``(K, w)`` of the minimum-variance *linear* unbiased estimator of ``phi(c)``.

    Unbiasedness for every ``c`` forces ``w_j = (phi_j - K)/Delta_j`` off the
    zero-separation set ``Z`` and ``K = phi`` on ``Z`` (``w_j = 0`` there: those
    channels carry no information). If ``phi`` is not constant on ``Z`` there is no
    unbiased estimator at all (Proposition O) and ``None`` is returned. When ``Z`` is
    empty ``K`` is free and chosen to minimise ``sup_c Var`` (``"minimax"``) by a
    ternary search over the hull of ``phi`` (the objective is convex in ``K``).
    """
    phi = np.asarray(phi, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    delta = d - f
    Z = np.abs(delta) <= SEP_TOL
    obs = ~Z
    if Z.any():
        vals = phi[Z]
        if np.ptp(vals) > 1e-12:
            return None
        K = float(vals[0])
        w = np.zeros_like(phi)
        w[obs] = (phi[obs] - K) / delta[obs]
        return K, w
    if criterion != "minimax":
        raise ValueError("criterion must be 'minimax'")
    lo, hi = float(phi.min()), float(phi.max())
    if hi - lo < 1e-12:
        return lo, np.zeros_like(phi)

    def objective(K: float) -> float:
        w = (phi - K) / delta
        return float(variance_by_hop(w, d, f).max())

    for _ in range(80):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if objective(m1) <= objective(m2):
            hi = m2
        else:
            lo = m1
    K = 0.5 * (lo + hi)
    return K, (phi - K) / delta


def variance_by_hop(w: np.ndarray, d: np.ndarray, f: np.ndarray) -> np.ndarray:
    """``Var(phi_hat | c)`` for every hop ``c`` (vector over ``c``)."""
    vf = f * (1.0 - f)
    vd = d * (1.0 - d)
    base = float(np.sum(w * w * vf))
    return base + w * w * (vd - vf)


def mean_by_hop(K: float, w: np.ndarray, d: np.ndarray, f: np.ndarray,
                d_true: np.ndarray | None = None, f_true: np.ndarray | None = None
                ) -> np.ndarray:
    """``E[phi_hat | c]`` for every hop ``c`` when the *true* sensor is ``(d_true, f_true)``
    (default: the believed one, giving back ``phi`` exactly)."""
    dt = d if d_true is None else np.asarray(d_true, dtype=np.float64)
    ft = f if f_true is None else np.asarray(f_true, dtype=np.float64)
    base = K + float(np.sum(w * (ft - f)))
    return base + w * (dt - ft)


def cam_estimate(detected: np.ndarray, phi: np.ndarray, d: np.ndarray, f: np.ndarray
                 ) -> CaMEstimate:
    """The CaM measurement of ``phi(c)`` from one slot's detection mask."""
    detected = np.asarray(detected, dtype=bool)
    res = unbiased_weights(phi, d, f)
    if res is None:
        return CaMEstimate(float("nan"), float("nan"), float("nan"), float("inf"),
                           float("nan"), False)
    K, w = res
    D = detected.astype(np.float64)
    val = K + float(np.sum(w * (D - f)))
    lo = K + float(np.sum(np.minimum(-w * f, w * (1.0 - f))))
    hi = K + float(np.sum(np.maximum(-w * f, w * (1.0 - f))))
    var = variance_by_hop(w, d, f)
    return CaMEstimate(val, lo, hi, float(var.max()), float(np.max(phi)), True)


def miss_target(S: Sequence[int] | None, M: int) -> np.ndarray:
    """``phi(c) = 1[c not in S]`` (the miss bit); an empty / ``None`` set misses all."""
    phi = np.ones(M, dtype=np.float64)
    if S:
        phi[list(S)] = 0.0
    return phi


def identifiable(phi: np.ndarray, d: np.ndarray, f: np.ndarray) -> bool:
    """Proposition O: ``phi`` is unbiasedly estimable iff constant on ``{Delta = 0}``."""
    return unbiased_weights(phi, d, f) is not None


# ============================================================== lower bounds (B)
def _pair_factor(qa: float, qb: float, p: float) -> float:
    """``E_{Bern(p)}[r_a r_b]`` with ``r_x = Bern(q_x)/Bern(p)`` likelihood ratios."""
    out = 0.0
    for pa, pb, pp in ((qa, qb, p), (1 - qa, 1 - qb, 1 - p)):
        if pp <= 0.0:
            if pa > 0.0 and pb > 0.0:
                return math.inf
            continue
        out += pa * pb / pp
    return out


def chi2_gram(d: np.ndarray, f: np.ndarray, c: int, alts: Sequence[int]) -> np.ndarray:
    """``G_ab = E_{P_c}[L_a L_b]`` for hops ``a, b`` in ``alts`` (product-Bernoulli model).

    Only channels ``a``, ``b`` and ``c`` differ between the hypotheses, so each entry
    is a product of at most three per-channel factors.
    """
    d = np.asarray(d, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    alts = list(alts)
    n = len(alts)
    G = np.ones((n, n), dtype=np.float64)
    p = _q(d, f, c)
    for i, a in enumerate(alts):
        qa = _q(d, f, a)
        for k in range(i, n):
            b = alts[k]
            qb = _q(d, f, b)
            val = 1.0
            for j in {a, b, c}:
                val *= _pair_factor(qa[j], qb[j], p[j])
                if math.isinf(val):
                    break
            G[i, k] = G[k, i] = val
    return G


def _min_quadratic_simplex(G: np.ndarray, iters: int = 400) -> float:
    """``min_{pi in simplex} pi^T G pi`` (Frank-Wolfe with exact line search)."""
    n = G.shape[0]
    finite = np.isfinite(np.diag(G))
    if not finite.any():
        return math.inf
    idx = np.flatnonzero(finite)
    H = G[np.ix_(idx, idx)]
    H = np.where(np.isfinite(H), H, 1e300)
    m = len(idx)
    pi = np.full(m, 1.0 / m)
    for _ in range(iters):
        g = 2.0 * H @ pi
        s = np.zeros(m)
        s[int(np.argmin(g))] = 1.0
        dvec = s - pi
        a = float(dvec @ H @ dvec)
        b = float(pi @ H @ dvec)
        if a <= 1e-18:
            break
        step = float(np.clip(-b / a, 0.0, 1.0))
        if step < 1e-12:
            break
        pi = pi + step * dvec
    return float(pi @ H @ pi)


def hcr_lower_bound(phi: np.ndarray, d: np.ndarray, f: np.ndarray, c: int) -> float:
    r"""Hammersley-Chapman-Robbins floor on ``Var_c(h)`` for any unbiased ``h`` of a
    *binary* target ``phi``: ``1 / min_Q chi^2(Q || P_c)`` over mixtures ``Q`` of the
    hops with the opposite value of ``phi``. ``inf`` when ``phi`` is not identifiable
    at ``c`` (an opposite-class hop has the same law); ``0`` when the classes are
    perfectly separable."""
    phi = np.asarray(phi, dtype=np.float64)
    alts = [int(a) for a in np.flatnonzero(np.abs(phi - phi[int(c)]) > 0.5)]
    if not alts:
        return 0.0
    G = chi2_gram(d, f, c, alts)
    chi2 = _min_quadratic_simplex(G) - 1.0
    if chi2 <= 1e-15:
        return math.inf
    return float(1.0 / chi2)


def minimax_unbiased_variance(phi: np.ndarray, d: np.ndarray, f: np.ndarray) -> float:
    """``max_c`` of :func:`hcr_lower_bound`: the floor on any unbiased estimator's
    worst-case variance this slot."""
    return float(max(hcr_lower_bound(phi, d, f, c) for c in range(len(phi))))


def binary_blanking_bounds(M: int, n_set: int, p_d: float, p_fa: float) -> dict:
    """Closed forms under binary blanking with a fully funded set of size ``n_set``.

    Returns the HCR floors and CaM's variances on hit slots (hop in the set) and miss
    slots, with ``A = M - n_set`` uncovered (observable) channels::

        floor_hit  = A f(1-f) / Delta^2   = CaM_hit           (CaM is exactly optimal)
        floor_miss = d(1-d) / Delta^2
        CaM_miss   = floor_miss + (A-1) f(1-f) / Delta^2      (<= 2 x worst floor)
    """
    A = M - n_set
    Dl = p_d - p_fa
    vf, vd = p_fa * (1 - p_fa), p_d * (1 - p_d)
    floor_hit = A * vf / Dl ** 2
    floor_miss = vd / Dl ** 2
    cam_hit = floor_hit
    cam_miss = (vd + (A - 1) * vf) / Dl ** 2
    return {"A": A, "delta": Dl, "floor_hit": floor_hit, "floor_miss": floor_miss,
            "cam_hit": cam_hit, "cam_miss": cam_miss,
            "floor_sup": max(floor_hit, floor_miss), "cam_sup": max(cam_hit, cam_miss),
            "ratio_sup": max(cam_hit, cam_miss) / max(floor_hit, floor_miss),
            "hit_var_lower": vd > vf}


def _binom_pmf(n: int, p: float) -> np.ndarray:
    k = np.arange(n + 1)
    logc = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                     for i in k])
    with np.errstate(divide="ignore"):
        lp = logc + k * np.log(max(p, 1e-300)) + (n - k) * np.log(max(1 - p, 1e-300))
    return np.exp(lp)


def fisher_coverage_rate(M: int, n_set: int, p_d: float, p_fa: float, rate: float
                         ) -> dict:
    """Per-slot Fisher information about the coverage rate ``p`` under binary blanking.

    Model: the hop is in the (fully funded, blanked) set with probability ``p``,
    uniform inside it, else uniform over the ``A = M - n_set`` uncovered channels. The
    count ``N`` of detections on the uncovered channels is sufficient:
    ``N | hit ~ Bin(A, f)``, ``N | miss ~ Bern(d) + Bin(A-1, f)``. Returns ``I(p)``,
    the Cramér-Rao / LAM floor ``1 / I(p)`` on ``T x`` the variance of *any* regular
    estimator of ``p``, and CaM's per-slot variance ``p V_hit + (1-p) V_miss + p(1-p)``
    for comparison.
    """
    A = M - n_set
    P_in = _binom_pmf(A, p_fa)
    tail = _binom_pmf(A - 1, p_fa)
    P_out = (1 - p_d) * np.append(tail, 0.0) + p_d * np.append(0.0, tail)
    mix = rate * P_in + (1 - rate) * P_out
    m = mix > 0
    I = float(np.sum((P_in[m] - P_out[m]) ** 2 / mix[m]))
    b = binary_blanking_bounds(M, n_set, p_d, p_fa)
    cam = rate * b["cam_hit"] + (1 - rate) * b["cam_miss"] + rate * (1 - rate)
    return {"fisher": I, "crlb": 1.0 / I if I > 0 else math.inf, "cam_var": cam,
            "efficiency": (1.0 / I) / cam if I > 0 else 0.0}


# =========================================================== confidence sequence
def bennett_psi(lam: np.ndarray, b: float) -> np.ndarray:
    """``(e^{lam b} - 1 - lam b) / b^2`` (the Bennett mgf exponent per unit variance)."""
    lam = np.asarray(lam, dtype=np.float64)
    if b <= 1e-12:
        return 0.5 * lam * lam
    x = np.minimum(lam * b, 700.0)
    return (np.expm1(x) - x) / (b * b)


DEFAULT_LAMBDAS = np.geomspace(1e-3, 3.0, 40)


class CaMConfidenceSequence:
    r"""Anytime-valid upper confidence sequence on the realised full-stream miss rate.

    Each slot supplies a (possibly bias-corrected) CaM measurement ``u_s`` with
    ``E[u_s | past, c_s] >= e_s`` (the true miss bit), a predictable bound ``v_s`` on
    its conditional variance and ``b_s`` on ``mu_s - u_s`` (``mu_s`` its conditional
    mean). For every ``lambda >= 0`` the process
    ``exp(lambda sum (mu_s - u_s) - sum v_s psi(lambda, b_s))`` is a non-negative
    supermartingale (Bennett), so a finite mixture over ``lambda`` is too, and by
    Ville's inequality, with probability ``>= 1 - delta``, **for all t**::

        (1/t) sum_{s<=t} e_s  <=  (1/t) [ sum u_s + min_k (log(1/(w_k delta))
                                                     + sum_s v_s psi(lambda_k, b_s)) / lambda_k ].
    """

    def __init__(self, delta: float = 0.05, lambdas: np.ndarray = DEFAULT_LAMBDAS):
        self.delta = float(delta)
        self.lambdas = np.asarray(lambdas, dtype=np.float64)
        self.logw = np.full(self.lambdas.size, -math.log(self.lambdas.size))
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.sum_u = 0.0
        self.Psi = np.zeros(self.lambdas.size)

    def update(self, u: float, v: float, b: float) -> float:
        self.t += 1
        self.sum_u += float(u)
        self.Psi += float(v) * bennett_psi(self.lambdas, max(float(b), 0.0))
        return self.upper()

    def margin(self) -> float:
        return float(np.min((-self.logw + math.log(1.0 / self.delta) + self.Psi)
                            / self.lambdas))

    def upper(self) -> float:
        if self.t == 0:
            return 1.0
        return float(min(1.0, (self.sum_u + self.margin()) / self.t))


def _knapsack_max(a: np.ndarray, R: float) -> float:
    """``max { sum x_s : x in [0,1]^n, sum a_s x_s <= R }`` (fractional knapsack).

    Items with ``a_s <= 0`` are free (they loosen the constraint); the rest are taken
    cheapest-first. Returns ``0`` if even the best point violates the constraint
    (which cannot happen on the event the confidence sequence controls).
    """
    a = np.sort(np.asarray(a, dtype=np.float64))
    if a.size == 0:
        return 0.0
    cs = np.cumsum(a)
    ok = np.nonzero(cs <= R + 1e-12)[0]
    if ok.size == 0:
        return 0.0
    n = int(ok[-1]) + 1            # cs is minimal at the last non-positive item, then rises
    if n >= a.size:
        return float(a.size)
    nxt = a[n]
    frac = (R - cs[n - 1]) / nxt if nxt > 0 else 0.0
    return float(n + min(max(frac, 0.0), 1.0))


class RealisedVarianceCS(CaMConfidenceSequence):
    r"""Theorem 11 (ii'): the confidence sequence with the *realised* predictable variance.

    Given ``G_s`` (which contains the hop ``c_s``) the measurement's conditional
    variance is ``v_hit,s`` on a covered slot and ``v_miss,s`` on a missed one, so
    ``E[X_s^2 | G_s] <= v_hit,s + e_s dv_s`` with ``dv_s = v_miss,s - v_hit,s`` -- a
    ``G_s``-measurable bound that depends on the unobserved miss bit ``e_s``. Bennett
    and Ville still apply (the bound only has to be predictable, not observed), and
    on the ``1 - delta`` event, for every ``lambda_k`` and every ``t``,

        sum_s e_s (lambda_k - psi_ks dv_s)  <=  lambda_k sum_s u_s + sum_s psi_ks v_hit,s
                                                + log(1 / (w_k delta)).

    The bound on the running miss count is the largest ``sum e_s`` any ``e in [0,1]^t``
    can have under these constraints; each constraint alone is a fractional knapsack
    (:func:`_knapsack_max`) and the minimum over ``k`` is reported. Because
    ``e_s dv_s <= max(dv_s, 0)``, this is never larger than the worst-case bound of
    Theorem 11 (ii), and it is smaller by roughly the factor ``v_hit / v_miss`` under
    the variance term when the jam mostly succeeds.
    """

    def reset(self) -> None:
        super().reset()
        self.Psi_hit = np.zeros(self.lambdas.size)
        self._psi: list[np.ndarray] = []
        self._dv: list[float] = []

    def update(self, u: float, v: float, b: float, *, v_hit: float | None = None,
               v_miss: float | None = None) -> float:
        if v_hit is None or v_miss is None or not (np.isfinite(v_hit)
                                                   and np.isfinite(v_miss)):
            v_hit = v_miss = float(v)       # no class split: fall back to worst case
        v_hit, v_miss = float(v_hit), float(v_miss)
        psi = bennett_psi(self.lambdas, max(float(b), 0.0))
        self.t += 1
        self.sum_u += float(u)
        self.Psi += max(v_hit, v_miss) * psi
        self.Psi_hit += v_hit * psi
        self._psi.append(psi)
        self._dv.append(v_miss - v_hit)
        return self.upper()

    def upper(self) -> float:
        if self.t == 0:
            return 1.0
        P = np.array(self._psi)            # t x K
        dv = np.array(self._dv)
        R = (self.lambdas * self.sum_u + self.Psi_hit - self.logw
             + math.log(1.0 / self.delta))
        best = min(_knapsack_max(self.lambdas[k] - P[:, k] * dv, float(R[k]))
                   for k in range(self.lambdas.size))
        return float(min(1.0, best / self.t))

    def upper_worst_case(self) -> float:
        return CaMConfidenceSequence.upper(self)


# =================================================================== the calibrator
#: ``(p_d, p_fa) -> SelfInterferenceModel`` (or anything with ``channel_state(power)``)
SensorFamily = Callable[[float, float], object]


def binary_family(p_d: float, p_fa: float):
    from fhew.selfint import SelfInterferenceModel
    return SelfInterferenceModel.binary(p_d, p_fa)


class CaMCalibrator:
    r"""Turn each slot into a CaM measurement of the miss bit, optionally robustified.

    ``family(p_d, p_fa)`` builds the believed per-channel sensor for a scalar operating
    point (binary blanking by default; any memoryless :class:`fhew.selfint.SelfInterferenceModel`
    works -- its per-channel ``(d_j, f_j)`` are affine in ``(P_d, P_fa)``).
    ``theta0`` is the nominal operating point the estimator uses.

    With ``box = ((pd_lo, pd_hi), (pfa_lo, pfa_hi))`` the true sensor is only known to
    lie in the box. Because ``E[phi_hat | c]`` is affine in the true per-channel
    parameters, its extremes over the box sit at the four corners; :meth:`measure`
    returns the bias bound ``beta_t = max_{corners, c} (phi(c) - E[phi_hat | c])^+`` and
    ``u_t = phi_hat + beta_t`` satisfies ``E[u_t | c] >= phi(c)`` for every sensor in the
    box. Variances use the exact per-channel interval maximum of ``q(1-q)``.
    """

    def __init__(self, M: int, theta0: tuple[float, float], *,
                 family: SensorFamily = binary_family, box=None, delta: float = 0.05,
                 design: str = "corner", realised_cs: bool = True):
        if design not in ("corner", "nominal"):
            raise ValueError("design must be 'corner' or 'nominal'")
        self.M = int(M)
        self.theta0 = (float(theta0[0]), float(theta0[1]))
        self.family = family
        self.box = box
        self.design = design
        self.nominal = family(*self.theta0)
        self.corners = ([family(a, b) for a in box[0] for b in box[1]]
                        if box is not None else [])
        self.cs = CaMConfidenceSequence(delta)
        # Theorem 11 (ii') runs alongside the worst-case sequence of Theorem 11 (ii)
        self.cs_real = RealisedVarianceCS(delta) if realised_cs else None

    def reset(self) -> None:
        self.cs.reset()
        if self.cs_real is not None:
            self.cs_real.reset()
        for m in [self.nominal] + self.corners:
            if hasattr(m, "reset"):
                m.reset()

    def believed_state(self, power: np.ndarray):
        return self.nominal.channel_state(power)

    def _design(self, phi: np.ndarray, power: np.ndarray):
        """Weights and centring vector of the estimator for this slot.

        ``nominal``: the unbiased estimator at ``theta0``. ``corner`` (with a box): the
        estimator built at the box's least-favourable point -- per-channel smallest
        separation ``Delta_lo`` -- centred at ``f_lo`` where the weight is positive and
        ``f_hi`` where it is negative, so its mean errs *upward* (it over-counts misses
        by at most ``Delta_hi / Delta_lo`` on miss slots instead of adding a constant).
        ``beta_t = 0`` for this design holds under binary blanking; under
        self-interference ``measure`` still computes and adds a positive ``beta_t``.
        """
        st = self.nominal.channel_state(power)
        if not self.corners or self.design == "nominal":
            res = unbiased_weights(phi, st.d, st.f)
            if res is None:
                return None
            K, w = res
            return K, w, st.f, st
        cs = [m.channel_state(power) for m in self.corners]
        f_lo = np.min([c.f for c in cs], axis=0)
        f_hi = np.max([c.f for c in cs], axis=0)
        sep_lo = np.min([c.d - c.f for c in cs], axis=0)
        res = unbiased_weights(phi, f_lo + sep_lo, f_lo)
        if res is None:
            return None
        K, w = res
        centre = np.where(w >= 0.0, f_lo, f_hi)
        return K, w, centre, st

    def measure(self, detected: np.ndarray, power: np.ndarray, S: Sequence[int] | None
                ) -> dict:
        """CaM measurement for one slot: ``e_hat``, the robust ``u``, ``v``, ``b``."""
        phi = miss_target(S, self.M)
        des = self._design(phi, power)
        if des is None:
            return {"ok": False}
        K, w, centre, st = des
        D = np.asarray(detected, dtype=np.float64)
        e_hat = K + float(np.sum(w * (D - centre)))
        lo = K + float(np.sum(np.minimum(-w * centre, w * (1.0 - centre))))
        vby = variance_by_hop(w, st.d, st.f)
        in_set = phi < 0.5
        v_hit = float(vby[in_set].max()) if in_set.any() else float("nan")
        v_miss = float(vby[~in_set].max()) if (~in_set).any() else float("nan")
        if not self.corners:
            var = float(vby.max())
            mean_sup = float(phi.max())
            beta = 0.0
        else:
            # E[e_hat | c] is affine in the true per-channel (d, f), hence in (P_d, P_fa):
            # its extremes over the box are at the corners (exact, not a grid)
            means, ds, fs = [], [], []
            for m in self.corners:
                ct = m.channel_state(power)
                means.append(mean_by_hop(K, w, st.d, centre, ct.d, ct.f))
                ds.append(ct.d)
                fs.append(ct.f)
            means = np.array(means)
            beta = float(max(0.0, np.max(phi[None, :] - means)))
            mean_sup = float(means.max())
            ds, fs = np.array(ds), np.array(fs)
            vf = _interval_qvar(fs.min(0), fs.max(0))
            vd = _interval_qvar(ds.min(0), ds.max(0))
            vrob = np.sum(w * w * vf) + w * w * (vd - vf)
            var = float(vrob.max())
            v_hit = float(vrob[in_set].max()) if in_set.any() else float("nan")
            v_miss = float(vrob[~in_set].max()) if (~in_set).any() else float("nan")
        u = e_hat + beta
        # X = E[u | c] - u <= (mean_sup + beta) - (lo + beta): Bennett's range bound
        b = max(mean_sup - lo, 0.0)
        return {"ok": True, "e_hat": e_hat, "u": u, "beta": beta, "v": var, "b": b,
                "lo": lo, "v_hit": v_hit, "v_miss": v_miss}

    def book(self, m: dict) -> float:
        """Feed one measurement to the anytime confidence sequence; returns the bound."""
        if not m.get("ok"):
            if self.cs_real is not None:
                m["bound_real"] = self.cs_real.upper()
            return self.cs.upper()
        if self.cs_real is not None:
            # a class with no hop in it cannot occur, so its variance does not count
            vh = m["v_hit"] if np.isfinite(m["v_hit"]) else m["v_miss"]
            vm = m["v_miss"] if np.isfinite(m["v_miss"]) else m["v_hit"]
            m["bound_real"] = self.cs_real.update(m["u"], m["v"], m["b"], v_hit=vh,
                                                  v_miss=vm)
        return self.cs.update(m["u"], m["v"], m["b"])


def _interval_qvar(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """``max_{q in [lo, hi]} q (1 - q)`` elementwise."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    inside = (lo <= 0.5) & (hi >= 0.5)
    edge = np.maximum(lo * (1 - lo), hi * (1 - hi))
    return np.where(inside, 0.25, edge)

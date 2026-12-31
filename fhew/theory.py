"""Computable counterparts of the theoretical results (``docs/theory.md``).

Each proposition in the theory note has a function here that evaluates its bound,
so the experiments can check -- episode by episode -- that the inequality the paper
states is the one the code satisfies:

* **Proposition 1 (conformal -> denial transfer).** :func:`aci_miss_bound`,
  :func:`clean_label_noise`, and :func:`denial_lower_bound` for the deterministic
  clean-sub-stream guarantee; :func:`full_stream_miss_bound` for its transfer to the
  full stream under non-adversarial erasures.
* **Theorem 2 (Fixed-Share regret on the erasure stream).** :func:`erasure_constants`
  (the smoothing ``delta`` and multi-detection penalty ``Lambda``),
  :func:`fixed_share_penalty`, :func:`smoothed_clean_loss` and
  :func:`best_comparator_rhs` (the right-hand side minimised over comparator expert
  paths by dynamic programming -- the tightest instance of the bound).
* **Theorem 3 (predictability-boundary converse).** :func:`uniform_denial_ceiling`:
  the best expected denial any plan can achieve when the next channel is uniform and
  independent of the past -- which a keyed CSPRNG is, up to the PRF advantage.
* **Proposition 4 (identification converse).** :func:`kl_bernoulli`,
  :func:`markov_vs_uniform_kl_cap` and :func:`identification_lower_bound`.
* **Proposition 5 (learning-rule identifiability).** :func:`hedge_identifiable`,
  :func:`hedge_fisher_information`.
* **Proposition 6 (inverse-game utility recovery).** See :mod:`fhew.inverse_game`.
* **Proposition 7 (CDT risk control with saturation).** :func:`cdt_trace` replays the
  clipped decision-calibration update and evaluates the bound, including the
  saturation term that is non-zero exactly when the loss target is infeasible;
  :func:`cdt_safe_band` gives the band whose safety removes it.
"""

from __future__ import annotations

import math

import numpy as np


# ------------------------------------------------------------- Proposition 1
def aci_miss_bound(alpha: float, gamma: float, alpha1: float, n: int) -> float:
    """Upper bound on the clean-sub-stream miss rate after ``n`` ACI calibration steps.

    ``(1/n) sum err_t <= alpha + (alpha_1 + gamma) / (gamma n)`` for every sequence,
    for ACI clipped only from above (``alpha_t in [-gamma, 1]``).
    """
    if n <= 0:
        return 1.0
    return float(alpha + (alpha1 + gamma) / (gamma * n))


def clean_label_noise(p_d: float, p_fa: float, M: int) -> float:
    """``epsilon = P(the single detection is a false alarm | the slot is clean)``.

    A slot is clean when exactly one channel is detected. That happens either when the
    true hop is detected and nothing else fires, or when the true hop is missed and
    exactly one of the other ``M - 1`` channels false-alarms.
    """
    good = p_d * (1.0 - p_fa) ** (M - 1)
    bad = (1.0 - p_d) * (M - 1) * p_fa * (1.0 - p_fa) ** (M - 2)
    return float(bad / (good + bad)) if good + bad > 0 else 0.0


def aci_debiased_miss_bound(alpha: float, gamma: float, alpha1: float, n: int,
                            eps: float, M: int, *, delta: float = 0.05) -> float:
    """Remark 1: true-label clean-stream miss-rate bound for label-noise-debiased ACI.

    With ``e_hat`` the unbiased miss estimate (``fhew.conformal.debiased_miss``,
    ``e_hat in [-eps/d, 1/d]``, ``d = 1 - eps M/(M-1)``), ``alpha_t in [-gamma/d, 1]`` and
    ``(1/n) sum e_hat <= alpha + (alpha_1 + gamma/d)/(gamma n)`` deterministically; the
    true misses differ from ``e_hat`` by a martingale with increments in an interval of
    width ``(1 + eps)/d``, so with probability ``1 - delta`` (Azuma-Hoeffding)
    ``(1/n) sum e <= alpha + (alpha_1 + gamma/d)/(gamma n) + ((1+eps)/d) sqrt(log(1/delta)/(2n))``.
    """
    if n <= 0:
        return 1.0
    d = 1.0 - eps * M / (M - 1)
    if d <= 0:
        return 1.0
    return float(alpha + (alpha1 + gamma / d) / (gamma * n)
                 + (1.0 + eps) / d * math.sqrt(math.log(1.0 / delta) / (2.0 * n)))


def clean_probability(p_d: float, p_fa: float, M: int) -> float:
    """``pi = P(slot is clean)`` under the detection-level sensor."""
    return float(p_d * (1 - p_fa) ** (M - 1)
                 + (1 - p_d) * (M - 1) * p_fa * (1 - p_fa) ** (M - 2))


def denial_lower_bound(alpha: float, gamma: float, alpha1: float, n_clean: int, *,
                       mislabel_frac: float = 0.0, infeasible_frac: float = 0.0) -> float:
    """Proposition 1: clean-sub-stream denial rate lower bound (deterministic).

    ``1 - [alpha + (alpha_1+gamma)/(gamma n)] - (mislabelled clean slots)/n
    - (infeasible slots)/n``.
    """
    return float(1.0 - aci_miss_bound(alpha, gamma, alpha1, n_clean)
                 - mislabel_frac - infeasible_frac)


def full_stream_miss_bound(alpha: float, gamma: float, alpha1: float, T: int, pi: float
                           ) -> float:
    """Corollary 1: expected full-stream miss rate when erasures are non-adversarial.

    If ``P(clean_{t+1} | past, S_t, c_{t+1}) = pi`` (missing completely at random),
    ``E[(1/T) sum miss_t] <= alpha + (alpha_1 + gamma) / (gamma pi T)``.
    """
    return float(alpha + (alpha1 + gamma) / (gamma * pi * T))


def stationary_full_miss(alpha: float, pi_covered: float, pi_uncovered: float) -> float:
    """Full-stream miss rate implied by clean-stream miss ``alpha`` when the chance of a
    clean slot depends on coverage (the erasure caveat, stationary approximation).

    ``alpha pi_1 / (alpha pi_1 + (1-alpha) pi_0)`` with ``pi_1`` / ``pi_0`` the clean
    probabilities of covered / uncovered hops: ``<= alpha`` iff ``pi_0 >= pi_1``.
    """
    num = alpha * pi_covered
    den = alpha * pi_covered + (1 - alpha) * pi_uncovered
    return float(num / den) if den > 0 else 1.0


# ------------------------------------------------------------- Theorem 2
def erasure_constants(p_d: float, p_fa: float) -> tuple[float, float]:
    """``(delta, Lambda)`` for the erasure-stream regret bound.

    On a clean slot detecting ``c`` the observation log-likelihood of a predictive
    ``p`` is ``log(r_u + (r_d - r_u) p(c)) = log(r_d - r_u) + log(p(c) + delta)`` with
    ``r_d = P_d / P_fa``, ``r_u = (1-P_d)/(1-P_fa)``, so
    ``delta = (1-P_d) P_fa / (P_d - P_fa)``. On a multi-detection slot two predictives'
    log-likelihoods differ by at most ``Lambda = log(r_d / r_u)``.
    """
    if p_fa <= 0.0:
        return 0.0, float("inf")           # no false alarms: no multi-detection slots
    if p_d >= 1.0:
        return 0.0, float("inf")
    r_d, r_u = p_d / p_fa, (1 - p_d) / (1 - p_fa)
    return float((1 - p_d) * p_fa / (p_d - p_fa)), float(math.log(r_d / r_u))


def fixed_share_penalty(N: int, alpha: float, T: int, k: int, eta: float = 1.0) -> float:
    """``(1/eta)[ln N + k ln(N/alpha) + (T-1-k) ln(1/(1-alpha))]``: the Fixed-Share
    prior cost of a comparator path with ``k`` switches over ``T`` slots."""
    return float((math.log(N) + k * math.log(N / alpha)
                  + (T - 1 - k) * math.log(1.0 / (1.0 - alpha))) / eta)


def smoothed_clean_loss(p_next: np.ndarray, channel: int, delta: float) -> float:
    """``-log(p(c) + delta)``, the per-clean-slot loss the theorem controls."""
    return float(-math.log(float(p_next[int(channel)]) + delta))


def best_comparator_rhs(expert_losses: np.ndarray, *, N: int, alpha: float, eta: float,
                        T: int, multi_penalty: float) -> tuple[float, int]:
    """Minimise the Theorem-2 right-hand side over every comparator expert path.

    ``expert_losses`` is ``(T, N)``: each expert's smoothed loss on clean slots and 0 on
    every other slot. The bound holds for every path ``i_1..i_T``; the tightest is the
    path minimising ``sum_t loss[t, i_t] + (1/eta)(k ln(N/alpha) - k ln(1/(1-alpha)))``
    (plus the path-independent ``(1/eta)(ln N + (T-1) ln(1/(1-alpha)))``), found by a
    Viterbi recursion. Returns ``(rhs, k*)``.
    """
    L = np.asarray(expert_losses, dtype=np.float64)
    sw = (math.log(N / alpha) - math.log(1.0 / (1.0 - alpha))) / eta   # per-switch cost
    cost = L[0].copy()
    ks = np.zeros(N, dtype=np.int64)
    for t in range(1, L.shape[0]):
        j = int(np.argmin(cost))
        stay, move = cost, cost[j] + sw
        take_move = move < stay
        ks = np.where(take_move, ks[j] + 1, ks)
        cost = np.where(take_move, move, stay) + L[t]
    i = int(np.argmin(cost))
    base = (math.log(N) + (T - 1) * math.log(1.0 / (1.0 - alpha))) / eta
    return float(cost[i] + base + multi_penalty), int(ks[i])


# ------------------------------------------------------------- Theorem 3
def uniform_denial_ceiling(effect, budget: float, *, max_tones: int | None = None,
                           grid: int = 240) -> float:
    """``max_{x : sum x <= B} (1/M_eff) sum_i g(x_i)``: the best expected denial against
    a next channel that is uniform on the effective set and independent of the past.

    Computed exactly (on a fine power grid) by :func:`fhew.allocator.exact_dp` with the
    uniform predictive, which is also the plan the system plays at ``kappa = 0``.
    """
    from fhew.allocator import exact_dp, expected_effect

    p = effect.channels.barrage_floor()
    x = exact_dp(p, effect, budget, max_tones=max_tones, grid=grid)
    return expected_effect(p, x, effect)


def uniform_denied_fraction_ceiling(effect, budget: float, deny_threshold: float = 0.5
                                    ) -> float:
    """Theorem 3 for the *denied-fraction* metric (``g`` replaced by ``1[g >= thr]``).

    A channel counts as denied once its power reaches the threshold power
    ``x_i = tau (1 + ln(thr/(1-thr)) / s) / gain_i``; against a uniform next channel the
    best plan funds the cheapest channels at exactly that power, so the ceiling is
    ``(# channels affordable) / M_eff``.
    """
    thr = float(deny_threshold)
    x = effect.tau * (1.0 + math.log(thr / (1.0 - thr)) / effect.sharpness) / effect.gain
    eff = effect.channels.effective_indices()
    xs = np.sort(x[eff])
    k = int(np.searchsorted(np.cumsum(xs), float(budget) + 1e-12, side="right"))
    return float(k / len(eff))


# ------------------------------------------------------------- Proposition 4
def kl_bernoulli(p: float, q: float) -> float:
    p = min(max(p, 1e-15), 1 - 1e-15)
    q = min(max(q, 1e-15), 1 - 1e-15)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def sensor_dobrushin(p_d: float, p_fa: float) -> float:
    """Dobrushin coefficient ``eta_TV = P_d - P_fa`` of the detection-level sensor
    channel ``c -> D`` (Proposition 4, Lemma)."""
    return float(max(p_d - p_fa, 0.0))


def markov_vs_uniform_kl_cap(T: np.ndarray, p_d: float, p_fa: float = 0.0) -> float:
    """``D_max = (P_d - P_fa) max_s KL(T_s || uniform)``: a bound on the conditional
    per-slot KL between the observation laws of a Markov hopper (transition ``T``) and a
    uniform i.i.d. hopper through the sensor (strong data processing with the sensor's
    Dobrushin coefficient; Proposition 4, Lemma)."""
    T = np.asarray(T, dtype=np.float64)
    M = T.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(T > 0, T * np.log(T), 0.0), axis=1)
    return float(sensor_dobrushin(p_d, p_fa) * (math.log(M) - ent.min()))


def identification_lower_bound(delta: float, d_max: float) -> float:
    """``E_P[tau] >= kl(1-delta, delta) / D_max`` for any delta-correct identifier."""
    return float(kl_bernoulli(1.0 - delta, delta) / d_max) if d_max > 0 else float("inf")


# ------------------------------------------------------------- Proposition 7
def cdt_trace(losses, *, alpha: float, eta: float, lam1: float,
              lam_min: float = 0.0, lam_max: float = 1.0) -> dict:
    """Replay the clipped CDT update on a loss sequence and evaluate Proposition 7.

    ``lambda_{t+1} = clip(lambda_t + eta (L_t - alpha), [lam_min, lam_max])``. The
    telescoped identity is

        mean(L) - alpha = (lambda_{n+1} - lambda_1)/(eta n) + (top - bottom)/(eta n),

    with ``top`` / ``bottom`` the total overshoot removed by the clip at ``lam_max`` /
    ``lam_min``; dropping the non-positive pieces gives the bound
    ``mean(L) <= alpha + (lam_max - lambda_1)/(eta n) + top/(eta n)``. ``top/(eta n)``
    is the *saturation term*: zero under a safe band, and at most the mean of
    ``(L_t - alpha)`` over the saturated steps otherwise.
    """
    L = np.clip(np.asarray(losses, dtype=np.float64), 0.0, 1.0)
    n = L.size
    if n == 0 or eta <= 0:
        return {"n": int(n)}
    lam = float(np.clip(lam1, lam_min, lam_max))
    top = bottom = 0.0
    sat, sat_excess = 0, 0.0
    for x in L:
        raw = lam + eta * (x - alpha)
        if raw > lam_max:
            top += raw - lam_max
            sat += 1
            sat_excess += max(x - alpha, 0.0)
        elif raw < lam_min:
            bottom += lam_min - raw
        lam = min(max(raw, lam_min), lam_max)
    mean = float(L.mean())
    sat_term = top / (eta * n)
    bound = alpha + (lam_max - float(np.clip(lam1, lam_min, lam_max))) / (eta * n) + sat_term
    return {"n": int(n), "mean_loss": mean, "bound": float(bound),
            "classical_bound": float(bound - sat_term), "saturation_term": float(sat_term),
            "saturation_cap": float(sat_excess / n), "frac_saturated": sat / n,
            "identity_residual": float(mean - alpha - (lam - float(np.clip(lam1, lam_min,
                                       lam_max))) / (eta * n) - (top - bottom) / (eta * n)),
            "holds": bool(mean <= bound + 1e-12), "lam_final": float(lam)}


def cdt_safe_band(alpha: float, eta: float, lam_max: float = 1.0) -> float:
    """Lower edge of the safe band of Proposition 7(b): if the loss is ``<= alpha`` for
    every ``lambda >= lam_max - eta (1 - alpha)``, the clip at ``lam_max`` never binds."""
    return float(lam_max - eta * (1.0 - alpha))


def hedge_identifiable(excitation: float, eps: float = 1e-9) -> bool:
    """Proposition 5 (persistent excitation): a full-information Hedge learner's rate is
    locally identifiable iff the jamming is persistently exciting, measured by the mean
    per-slot loss spread (:func:`fhew.learners.persistent_excitation`) being ``> 0``.

    Hedge updates ``logw -= eta * loss_t``; two rates ``eta, eta'`` give the *same* weight
    path (hence the same hop law) for every slot iff ``loss_t`` is constant across arms
    every slot, i.e. the excitation is zero. So the Fisher information of ``eta`` is zero
    when excitation is zero and positive otherwise -- identifiability is exactly
    persistent excitation. (Gain-based EXP3 is different: its importance-weighted update
    ``logw[a] += eta * r/p[a]`` moves the weights even under constant reward, so it
    self-excites and is identifiable without jamming.)
    """
    return float(excitation) > eps


def hedge_fisher_information(losses: np.ndarray, p0: np.ndarray, eta: float) -> float:
    """Fisher information of Hedge's rate ``eta`` from a loss sequence (one engagement).

    For Hedge the next-hop law is ``p_t = softmax(-eta * L_t)`` with ``L_t`` the cumulative
    loss vector; ``d/deta log p_t(a) = -(L_t(a) - E_{p_t}[L_t])``. The per-slot Fisher
    information is ``Var_{p_t}(L_t)``, and it is zero exactly when the accumulated losses
    are flat across arms -- the no-excitation case. ``losses`` is ``(T, M)`` per-slot loss
    vectors; ``p0`` the start distribution (uniform).
    """
    L = np.asarray(losses, dtype=np.float64)
    cum = np.zeros(L.shape[1])
    info = 0.0
    for t in range(L.shape[0]):
        z = -eta * cum
        z -= z.max()
        p = np.exp(z) * (p0 > 0)
        p = p / p.sum()
        info += float((p * cum * cum).sum() - (p * cum).sum() ** 2)   # Var_p(cum loss)
        cum = cum + L[t]
    return info / max(L.shape[0], 1)



# ------------------------------------------------- Theorem T (tone-spend converse)
def binary_entropy(x: float) -> float:
    """``h_b(x)`` in nats."""
    x = float(x)
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return float(-x * math.log(x) - (1 - x) * math.log(1 - x))


def list_fano_entropy_cap(eps: float, k: int, M: int) -> float:
    """Lemma T: any law on ``M`` symbols putting mass ``1 - eps`` on a set of size ``k``
    has entropy ``<= h_b(eps) + (1-eps) log k + eps log(M-k)`` (nats)."""
    out = binary_entropy(eps) + (1 - eps) * math.log(max(k, 1))
    if M - k > 0:
        out += eps * math.log(M - k)
    return float(out)


def tone_spend_lower_bound(h_bar: float, miss: float, M: int) -> float:
    """Theorem T: floor on the long-run *average* set size (tones) of ANY jammer.

    If the emitter's next hop has conditional entropy ``>= h_t`` nats given everything
    up to slot ``t`` (both sides' pasts and the jammer's own randomisation), with
    running average ``h_bar``, and the jammer's long-run average miss (non-denial)
    probability is ``miss <= 1/2``, then its average set size satisfies::

        (1/T) sum E|S_t|  >=  exp(h_bar - h_b(miss) - miss log M).

    (Per slot: Lemma T gives ``log|S_t| >= H_t - h_b(eps_t) - eps_t log M``; average,
    apply Jensen to the concave ``h_b`` and then AM-GM.) Clipped below at 1.
    """
    if not 0.0 <= miss <= 0.5:
        raise ValueError("the converse is stated for an average miss rate in [0, 1/2]")
    return float(max(1.0, math.exp(h_bar - binary_entropy(miss) - miss * math.log(M))))


def uniform_support_oracle_size(L: int, miss: float) -> float:
    """Achiever for Theorem T: against a hopper uniform on a known support of size ``L``
    (``h = log L``), the randomised oracle set has average size ``(1 - miss) L`` --
    within a factor ``(1 - miss) e^{h_b(miss)} M^{miss}`` of the floor."""
    return float(max(1.0, (1.0 - miss) * L))


def tone_spend_gap(L: int, miss: float, M: int) -> float:
    """Oracle size / converse floor for the uniform-support hopper."""
    return uniform_support_oracle_size(L, miss) / tone_spend_lower_bound(math.log(L), miss, M)


# ------------------------------------------------------- Theorem CaM (deterministic)
def cam_aci_estimate_bound(alpha: float, gamma: float, alpha1: float, T: int,
                           e_hat_max: float) -> float:
    """Theorem CaM, part (i): ``(1/T) sum e_hat_t <= alpha + (alpha_1 + gamma (e_hat_max -
    alpha)^+) / (gamma T)`` deterministically for ACI driven by CaM measurements, where
    ``e_hat_max`` bounds ``e_hat`` (the ACI level can undershoot 0 by at most
    ``gamma (e_hat_max - alpha)``; a whole-band set measures ``e_hat = 0`` exactly)."""
    if T <= 0:
        return math.inf
    return float(alpha + (alpha1 + gamma * max(e_hat_max - alpha, 0.0)) / (gamma * T))

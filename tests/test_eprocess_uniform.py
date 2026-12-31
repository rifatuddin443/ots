"""The universal-inference e-value controls type-I error uniformly over the
competitor's parameter, where a single-/wrong-competitor denominator need not.

Clean Gaussian stand-in for the FH likelihood machinery: a wrong hypothesis
``k`` has mean ``mu_k``; the competitor family is a grid of means ``Theta``; data
are drawn under a true competitor mean ``mu_star in Theta``. The cumulative
log-likelihood of a mean ``m`` is ``-0.5 sum (x_t - m)^2`` up to a constant that
cancels in every ratio. We check Ville's bound
``P(exists t: E_t(k) >= 1/beta) <= beta``.
"""

import numpy as np
import pytest

from fhew.stopping import universal_inference_log_evalue


def _loglik_path(x, m):
    # cumulative -0.5 sum (x - m)^2 (shared constant cancels in ratios)
    return np.cumsum(-0.5 * (x - m) ** 2)


def _sup_log_e_universal(x, mu_k, theta):
    lk = _loglik_path(x, mu_k)
    comp = np.stack([_loglik_path(x, m) for m in theta], axis=0)   # (|theta|, T)
    log_e = lk - comp.max(axis=0)
    return float(np.max(log_e))


def _sup_log_e_single(x, mu_k, mu_denom):
    log_e = _loglik_path(x, mu_k) - _loglik_path(x, mu_denom)
    return float(np.max(log_e))


def test_universal_evalue_controls_type_I_uniformly():
    rng = np.random.default_rng(0)
    beta, T, trials = 0.1, 60, 4000
    thr = np.log(1.0 / beta)
    mu_k = 0.0
    theta = [0.3, 0.6, 1.0]           # competitor family
    # worst case over the true competitor mean
    worst = 0.0
    for mu_star in theta:
        exceed = 0
        for _ in range(trials):
            x = rng.normal(mu_star, 1.0, size=T)
            if _sup_log_e_universal(x, mu_k, theta) >= thr:
                exceed += 1
        worst = max(worst, exceed / trials)
    # Ville: must not exceed beta (allow a small Monte-Carlo margin)
    assert worst <= beta + 0.03


def test_universal_denominator_dominates_marginal():
    # sup_theta p_theta >= mean_theta p_theta, so the universal e-value is <= the
    # family-marginal e-value on every path: it is the conservative choice whose
    # validity holds uniformly over the competitor parameter (no 1/rho loss).
    rng = np.random.default_rng(1)
    theta = [0.3, 0.6, 1.0]
    for _ in range(200):
        x = rng.normal(0.7, 1.0, size=40)
        lk = _loglik_path(x, 0.0)
        comp = np.stack([_loglik_path(x, m) for m in theta], axis=0)
        log_sup = (lk - comp.max(axis=0))                      # universal
        log_marg = lk - (np.logaddexp.reduce(comp, axis=0) - np.log(len(theta)))  # marginal
        assert np.all(log_sup <= log_marg + 1e-9)


def test_universal_evalue_api():
    # empty competitor set -> +inf (no rival to beat)
    assert universal_inference_log_evalue(1.0, np.array([])) == float("inf")
    # denominator is the max competitor particle
    assert universal_inference_log_evalue(2.0, np.array([0.5, 1.5, -3.0])) == pytest.approx(0.5)

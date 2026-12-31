"""Unit tests for the model-based converse bounds (fhew/converse.py)."""

import numpy as np
import pytest

from fhew import converse as cv


def _markov(M, rng, concentration=0.4):
    """A random row-stochastic matrix, peaky enough to be identifiable."""
    T = rng.dirichlet(np.full(M, concentration), size=M)
    return T


def test_stationary_is_invariant():
    rng = np.random.default_rng(0)
    T = _markov(8, rng)
    pi = cv.stationary_distribution(T)
    assert pi.shape == (8,)
    assert pytest.approx(1.0, abs=1e-9) == pi.sum()
    assert np.allclose(pi @ T, pi, atol=1e-8)


def test_kl_rate_zero_on_self_and_positive_otherwise():
    rng = np.random.default_rng(1)
    P = _markov(6, rng)
    Q = _markov(6, rng)
    assert cv.markov_kl_rate(P, P) == pytest.approx(0.0, abs=1e-12)
    assert cv.markov_kl_rate(P, Q) > 0.0


def test_binary_kl_matches_closed_form():
    # kl(d, 1-d) == (1 - 2d) log((1-d)/d)
    for d in (0.2, 0.1, 0.05, 0.01):
        lhs = cv.binary_kl(d, 1 - d)
        rhs = (1 - 2 * d) * np.log((1 - d) / d)
        assert lhs == pytest.approx(rhs, rel=1e-9)


def test_hops_bound_scales_like_inv_pd():
    # D = P_d * KL*  =>  bound ∝ 1/P_d
    kl_star = 0.5
    b_high = cv.hops_lower_bound(0.05, cv.detection_thinned_rate(kl_star, 0.9))
    b_low = cv.hops_lower_bound(0.05, cv.detection_thinned_rate(kl_star, 0.45))
    assert b_low == pytest.approx(2.0 * b_high, rel=1e-9)


def test_set_size_floor_for_csprng_is_tight_region():
    # Uniform, independent next channel: H(X|Y) = log M exactly.
    M, alpha = 16, 0.1
    floor_bits = cv.set_size_log_lower_bound(np.log2(M), alpha, M, base=2)
    # (4 - h2(0.1) - 0.4)/0.9 ≈ 3.48 bits  => |S| ≳ 11
    assert 3.0 < floor_bits < 4.0
    size = cv.set_size_lower_bound(np.log2(M), alpha, M, base=2)
    assert 10.0 < size <= M


def test_set_size_floor_lower_for_predictable_source():
    M, alpha = 16, 0.1
    hi = cv.set_size_log_lower_bound(np.log2(M), alpha, M, base=2)       # unpredictable
    lo = cv.set_size_log_lower_bound(1.0, alpha, M, base=2)              # 1 bit of entropy
    assert lo < hi


def test_forward_llr_separates_hypotheses():
    # Data from P; the cumulative LLR log L_P - log L_Q should trend positive.
    rng = np.random.default_rng(7)
    M, pd = 6, 0.9
    P = _markov(M, rng, concentration=0.3)
    Q = _markov(M, rng, concentration=0.3)
    c = int(rng.integers(M))
    dets = []
    for _ in range(400):
        c = int(rng.choice(M, p=P[c]))
        dets.append([c] if rng.random() < pd else [])   # P_fa = 0
    lp = cv.hmm_forward_loglik(P, dets, M, pd, 0.0)
    lq = cv.hmm_forward_loglik(Q, dets, M, pd, 0.0)
    assert (lp[-1] - lq[-1]) > 0.0


def test_model_based_converse_experiment_is_a_lower_bound():
    from experiments import exp67_model_converse as E
    r = E.compute(n_seeds=120, window=600, eps=0.5, delta_grid=(0.1, 0.05, 0.01),
                  p_d_grid=(1.0, 0.8, 0.6), eps_grid=(0.6, 0.4))
    assert r["efficiency"]["min"] >= 0.95
    assert r["efficiency"]["mean"] >= 1.0

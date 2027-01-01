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


def _periodic_chain():
    # 0 -> {1, 2} -> 3 -> 0: period 3, stationary law (1/3, 1/6, 1/6, 1/3).
    T = np.zeros((4, 4))
    T[0, 1] = T[0, 2] = 0.5
    T[1, 3] = T[2, 3] = 1.0
    T[3, 0] = 1.0
    return T, np.array([1 / 3, 1 / 6, 1 / 6, 1 / 3])


def test_stationary_on_periodic_chain():
    T, want = _periodic_chain()
    assert np.allclose(cv.stationary_distribution(T), want, atol=1e-9)


def test_stationary_accepts_an_eigenvector_with_negative_sign(monkeypatch):
    # An eigenvector's overall sign is arbitrary. Rejecting the valid all-negative vector
    # sends a periodic chain to a power iteration that never converges.
    T, want = _periodic_chain()
    real_eig = np.linalg.eig
    monkeypatch.setattr(np.linalg, "eig", lambda a: (lambda w, v: (w, -v))(*real_eig(a)))
    assert np.allclose(cv.stationary_distribution(T), want, atol=1e-9)


def test_stationary_fallback_converges_on_periodic_chain(monkeypatch):
    # Force the power-iteration fallback: it must still find pi when the chain is periodic.
    T, want = _periodic_chain()
    monkeypatch.setattr(np.linalg, "eig", lambda a: (np.ones(4), np.zeros((4, 4))))
    assert np.allclose(cv.stationary_distribution(T), want, atol=1e-9)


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
    # For a memoryless source D = P_d * KL*  =>  bound ∝ 1/P_d
    kl_star = 0.5
    b_high = cv.hops_lower_bound(0.05, cv.detection_thinned_rate(kl_star, 0.9))
    b_low = cv.hops_lower_bound(0.05, cv.detection_thinned_rate(kl_star, 0.45))
    assert b_low == pytest.approx(2.0 * b_high, rel=1e-9)


def _sticky(M, eps):
    U = np.full((M, M), 1.0 / M)
    I = np.eye(M)
    return (1 - eps) * I + eps * U, (1 - 2 * eps) * I + 2 * eps * U


def test_observation_rate_reduces_to_the_known_cases():
    rng = np.random.default_rng(3)
    P, Q = _markov(6, rng), _markov(6, rng)
    assert cv.observation_kl_rate(P, Q, 1.0) == pytest.approx(cv.markov_kl_rate(P, Q), rel=1e-12)
    assert cv.observation_kl_rate(P, Q, 0.0) == 0.0
    with pytest.raises(ValueError):
        cv.observation_kl_rate(P, Q, 1.2)
    # memoryless source (every row the same): thinning by P_d is exact
    mu, nu = rng.dirichlet(np.ones(6)), rng.dirichlet(np.ones(6))
    Pi, Qi = np.tile(mu, (6, 1)), np.tile(nu, (6, 1))
    for pd in (0.9, 0.5, 0.2):
        assert cv.observation_kl_rate(Pi, Qi, pd) == pytest.approx(
            cv.detection_thinned_rate(cv.markov_kl_rate(Pi, Qi), pd), rel=1e-9)


def test_observation_rate_matches_the_forward_filter_on_a_sticky_chain():
    # For a source with memory the rate is NOT P_d * KL*: after a miss the next detection
    # still links to the last one through P^g. Compare with the measured HMM-LLR drift.
    M, pd = 8, 0.5
    P, Q = _sticky(M, 0.05)
    exact = cv.observation_kl_rate(P, Q, pd)
    shortcut = cv.detection_thinned_rate(cv.markov_kl_rate(P, Q), pd)
    drifts = []
    for seed in range(6):
        r = np.random.default_rng(seed)
        c, dets = int(r.integers(M)), []
        for _ in range(8000):
            c = int(r.choice(M, p=P[c]))
            dets.append([c] if r.random() < pd else [])
        llr = cv.hmm_forward_loglik(P, dets, M, pd, 0.0)[-1] - cv.hmm_forward_loglik(Q, dets, M, pd, 0.0)[-1]
        drifts.append(llr / 8000)
    measured = float(np.mean(drifts))
    assert measured == pytest.approx(exact, rel=0.1)
    assert measured > 1.5 * shortcut          # P_d * KL* is no lower bound on the real rate here


def test_hops_bound_from_the_exact_rate_is_not_exactly_inv_pd_with_memory():
    P, Q = _sticky(8, 0.05)
    b_hi = cv.hops_lower_bound(0.05, cv.observation_kl_rate(P, Q, 0.9))
    b_lo = cv.hops_lower_bound(0.05, cv.observation_kl_rate(P, Q, 0.45))
    assert b_lo > b_hi                         # fewer detections, more hops
    assert b_lo < 1.5 * b_hi                   # but far from the 2x a memoryless source would give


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

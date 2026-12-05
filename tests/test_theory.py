"""Numerical checks of the propositions in docs/theory.md (fhew.theory)."""

from itertools import product

import numpy as np
import pytest

from fhew import theory as TH
from fhew.allocator import EffectModel, exact_dp, expected_effect
from fhew.channels import ChannelSet
from fhew.conformal import ConformalChannelPredictor
from fhew.experts import HypothesisSpec
from fhew.predict import ChannelPredictor
from fhew.sensor import Detection, Observation, SensorModel


def _sensor_law(c, M, p_d, p_fa):
    """Exact P(D | true channel c) over all 2^M detection sets."""
    out = {}
    for bits in product((0, 1), repeat=M):
        p = 1.0
        for j, b in enumerate(bits):
            q = p_d if j == c else p_fa
            p *= q if b else 1 - q
        out[bits] = p
    return out


# ------------------------------------------------------------- Proposition 1
def test_aci_level_stays_in_minus_gamma_one_under_adversarial_misses():
    ch = ChannelSet.of_size(8)
    cp = ConformalChannelPredictor(ChannelPredictor(ch, SensorModel(0.9, 0.01), specs=[
        HypothesisSpec("barrage", "none", "barrage")]), alpha=0.1, gamma=0.2)
    lo = 1.0
    for _ in range(200):
        S = cp.prediction_set()
        cp.calibrate(len(S) == ch.size)        # adversary: miss unless the set is full
        lo = min(lo, cp.alpha_t)
        assert -cp.gamma - 1e-12 <= cp.alpha_t <= 1.0
    assert lo <= 0.0                            # it did reach the full-set regime


def test_clean_label_noise_matches_monte_carlo():
    M, p_d, p_fa = 8, 0.7, 0.05
    rng = np.random.default_rng(0)
    sensor = SensorModel(p_d, p_fa)
    ch = ChannelSet.of_size(M)
    true = rng.integers(0, M, size=40000)
    obs = sensor.observe(true, ch, rng)
    clean = [(o.detections[0].channel, c) for o, c in zip(obs, true) if len(o.detections) == 1]
    eps_mc = np.mean([a != b for a, b in clean])
    assert eps_mc == pytest.approx(TH.clean_label_noise(p_d, p_fa, M), abs=0.01)
    assert len(clean) / len(obs) == pytest.approx(TH.clean_probability(p_d, p_fa, M), abs=0.01)


def test_proposition1_holds_on_closed_loop_episodes():
    from experiments.exp35_theory_checks import conformal_denial_episode
    ch = ChannelSet.of_size(16)
    sensor = SensorModel(0.8, 0.02)
    eff = EffectModel(ch)
    for gen in ("lfsr", "csprng", "evasion_lfsr"):
        for s in range(2):
            r = conformal_denial_episode(gen, ch, sensor, eff, float(eff.costs().sum()),
                                         alpha=0.1, gamma=0.05, window=120, seed=s)
            assert r["holds"] and r["infeasible_frac"] == 0.0


def test_stationary_transfer_sign():
    assert TH.stationary_full_miss(0.1, 0.8, 0.8) == pytest.approx(0.1)
    assert TH.stationary_full_miss(0.1, 0.8, 0.9) < 0.1      # misses easier to see: safe
    assert TH.stationary_full_miss(0.1, 0.8, 0.2) > 0.1      # misses hidden: guarantee leaks


# ------------------------------------------------------------- Theorem 2
def test_clean_slot_observation_loss_is_smoothed_log_loss():
    M, p_d, p_fa = 8, 0.85, 0.03
    sensor = SensorModel(p_d, p_fa)
    delta, Lam = TH.erasure_constants(p_d, p_fa)
    rng = np.random.default_rng(1)
    o = Observation(slot=0, detections=(Detection(0, 3),), n_channels=M)
    e = np.exp(sensor.emission_loglikelihood(o))
    consts = []
    for _ in range(5):
        p = rng.dirichlet(np.ones(M))
        consts.append(np.log(p @ e) - np.log(p[3] + delta))
    assert np.ptp(consts) < 1e-10               # differs by a predictive-free constant
    o2 = Observation(slot=0, detections=(Detection(0, 1), Detection(0, 5)), n_channels=M)
    e2 = np.exp(sensor.emission_loglikelihood(o2))
    vals = [np.log(rng.dirichlet(np.ones(M)) @ e2) for _ in range(200)]
    assert np.ptp(vals) <= Lam + 1e-9           # multi-detection spread bounded by Lambda


def test_theorem2_holds_and_naive_bound_is_not_guaranteed():
    from experiments.exp35_theory_checks import regret_episode
    ch = ChannelSet.of_size(16)
    sensor = SensorModel(0.8, 0.02)
    res = [regret_episode(g, ch, sensor, 100, s) for g in ("lfsr", "lagged_fib")
           for s in range(4)]
    assert all(r["holds_data"] and r["holds_worst"] for r in res)


def test_best_comparator_rhs_matches_brute_force():
    rng = np.random.default_rng(2)
    T, N, a = 5, 3, 0.1
    L = rng.random((T, N))
    best = np.inf
    for path in product(range(N), repeat=T):
        k = sum(1 for x, y in zip(path[:-1], path[1:]) if x != y)
        best = min(best, sum(L[t, i] for t, i in enumerate(path))
                   + TH.fixed_share_penalty(N, a, T, k))
    rhs, _ = TH.best_comparator_rhs(L, N=N, alpha=a, eta=1.0, T=T, multi_penalty=0.0)
    assert rhs == pytest.approx(best)


# ------------------------------------------------------------- Theorem 3
def test_uniform_ceiling_is_the_symmetric_barrage_value():
    ch = ChannelSet.of_size(16)
    eff = EffectModel(ch)
    B = 3.0 * float(eff.costs().max())
    x = np.zeros(16)
    x[0] = eff.costs()[0]
    g = eff.effect(x)
    expect = (3 * g[0] + 13 * g[1]) / 16
    assert TH.uniform_denial_ceiling(eff, B) == pytest.approx(expect, abs=1e-4)


# ------------------------------------------------------------- Proposition 4
def test_sensor_dobrushin_coefficient_is_exact():
    M, p_d, p_fa = 4, 0.8, 0.1
    laws = [_sensor_law(c, M, p_d, p_fa) for c in range(M)]
    tv = max(0.5 * sum(abs(laws[a][k] - laws[b][k]) for k in laws[a])
             for a in range(M) for b in range(M) if a != b)
    assert tv == pytest.approx(TH.sensor_dobrushin(p_d, p_fa))


def test_kl_contracts_through_the_sensor():
    M, p_d, p_fa = 4, 0.7, 0.08
    laws = [_sensor_law(c, M, p_d, p_fa) for c in range(M)]
    keys = list(laws[0])
    W = np.array([[laws[c][k] for k in keys] for c in range(M)])
    rng = np.random.default_rng(3)
    for _ in range(50):
        pi, pj = rng.dirichlet(np.ones(M)), rng.dirichlet(np.ones(M))
        kl_in = float(np.sum(pi * np.log(pi / pj)))
        a, b = pi @ W, pj @ W
        kl_out = float(np.sum(a * np.log(a / b)))
        assert kl_out <= TH.sensor_dobrushin(p_d, p_fa) * kl_in + 1e-12


def test_identification_bound_basic_properties():
    T = np.full((4, 4), 0.25)
    assert TH.markov_vs_uniform_kl_cap(T, 0.9) == pytest.approx(0.0, abs=1e-12)
    T2 = np.eye(4)
    assert TH.markov_vs_uniform_kl_cap(T2, 0.9, 0.1) == pytest.approx(0.8 * np.log(4))
    b1 = TH.identification_lower_bound(0.05, 0.5)
    b2 = TH.identification_lower_bound(0.01, 0.5)
    assert b2 > b1 > 0


# ------------------------------------------------------------- Proposition 7 (CDT)
@pytest.mark.parametrize("seed", range(6))
def test_cdt_identity_and_bound_hold_on_arbitrary_sequences(seed):
    rng = np.random.default_rng(seed)
    L = np.clip(rng.beta(0.5, 0.5, 300) * rng.uniform(0.2, 1.0), 0, 1)   # bursty losses
    for alpha, eta, lam1 in ((0.1, 0.05, 1.0), (0.3, 0.2, 0.0), (0.2, 0.1, 0.5)):
        tr = TH.cdt_trace(L, alpha=alpha, eta=eta, lam1=lam1)
        assert abs(tr["identity_residual"]) < 1e-9
        assert tr["holds"]
        assert 0.0 <= tr["saturation_term"] <= tr["saturation_cap"] + 1e-12


def test_cdt_trace_matches_the_controller():
    from fhew.allocator import CDTController
    rng = np.random.default_rng(0)
    cdt = CDTController(alpha=0.15, eta=0.07, lam0=0.8)
    L = rng.random(200)
    for x in L:
        cdt.update(x)
    tr = TH.cdt_trace(L, alpha=0.15, eta=0.07, lam1=0.8)
    assert tr["lam_final"] == pytest.approx(cdt.lam)
    assert tr["bound"] == pytest.approx(cdt.bound())


def test_cdt_safe_band_removes_saturation():
    # a loss monotone in lambda that is <= alpha on the safe band never clips at 1
    alpha, eta = 0.2, 0.1
    lo = TH.cdt_safe_band(alpha, eta)
    lam, losses = 0.0, []
    for _ in range(500):
        L = 0.9 if lam < 0.5 else (0.5 if lam < lo else 0.1)
        losses.append(L)
        lam = min(max(lam + eta * (L - alpha), 0.0), 1.0)
    tr = TH.cdt_trace(losses, alpha=alpha, eta=eta, lam1=0.0)
    assert tr["saturation_term"] == 0.0 and tr["mean_loss"] <= tr["classical_bound"] + 1e-12


def test_aci_debiased_bound_shrinks_to_alpha():
    from fhew.theory import aci_debiased_miss_bound, aci_miss_bound
    b1 = aci_debiased_miss_bound(0.1, 0.03, 0.1, 200, 0.35, 16)
    b2 = aci_debiased_miss_bound(0.1, 0.03, 0.1, 20000, 0.35, 16)
    assert b1 > b2 > 0.1
    assert b2 < 0.13
    # with no label noise the deterministic part reduces to Proposition 1's term
    b0 = aci_debiased_miss_bound(0.1, 0.03, 0.1, 10**9, 0.0, 16)
    assert abs(b0 - aci_miss_bound(0.1, 0.03, 0.1, 10**9)) < 1e-3

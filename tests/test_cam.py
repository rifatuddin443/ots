"""CaM, the observability floor, self-interference, robust risk control, tone spend."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fhew.allocator import EffectModel
from fhew.cam import (
    CaMCalibrator,
    CaMConfidenceSequence,
    bennett_psi,
    binary_blanking_bounds,
    cam_estimate,
    fisher_coverage_rate,
    hcr_lower_bound,
    identifiable,
    mean_by_hop,
    miss_target,
    unbiased_weights,
    variance_by_hop,
)
from fhew.channels import ChannelSet
from fhew.duel import OTSJammer, blank_jammed, run_duel
from fhew.evasion import NO_EVASION_CFG, AdaptiveEvasionGenerator
from fhew.selfint import SelfInterferenceModel, SensorFamily
from fhew.sensor import Observation, SensorModel
from fhew.theory import (
    binary_entropy,
    cam_aci_estimate_bound,
    list_fano_entropy_cap,
    tone_spend_lower_bound,
    uniform_support_oracle_size,
)

M = 16


def _blanked(S, pd=0.8, pfa=0.02, m=M):
    d = np.full(m, pd)
    f = np.full(m, pfa)
    d[list(S)] = 0.0
    f[list(S)] = 0.0
    return d, f


# ------------------------------------------------------------------ estimator
def test_cam_is_exactly_unbiased_for_every_hop():
    S = [0, 3, 7]
    d, f = _blanked(S)
    phi = miss_target(S, M)
    K, w = unbiased_weights(phi, d, f)
    assert np.allclose(mean_by_hop(K, w, d, f), phi)
    # partial desensitisation: no zero-separation channel, K is free
    d2 = np.full(M, 0.8)
    f2 = np.full(M, 0.02)
    d2[S] = 0.3
    K2, w2 = unbiased_weights(phi, d2, f2)
    assert np.allclose(mean_by_hop(K2, w2, d2, f2), phi)


def test_cam_monte_carlo_unbiased_and_variance():
    rng = np.random.default_rng(0)
    S = [1, 2]
    d, f = _blanked(S, 0.7, 0.03)
    phi = miss_target(S, M)
    K, w = unbiased_weights(phi, d, f)
    for c in (1, 9):
        q = f.copy()
        q[c] = d[c]
        D = rng.random((60_000, M)) < q
        est = K + ((D - f) * w).sum(1)
        assert est.mean() == pytest.approx(phi[c], abs=0.02)
        assert est.var() == pytest.approx(variance_by_hop(w, d, f)[c], rel=0.05)


def test_identifiability_needs_phi_constant_on_zero_separation_set():
    S = [0, 1, 2]
    d, f = _blanked(S)
    assert identifiable(miss_target(S, M), d, f)
    phi = miss_target(S, M)
    phi[0] = 0.5                       # differs across blanked channels
    assert not identifiable(phi, d, f)
    assert unbiased_weights(phi, d, f) is None
    assert not cam_estimate(np.zeros(M, bool), phi, d, f).identifiable


def test_whole_band_set_measures_zero_exactly():
    S = list(range(M))
    d, f = _blanked(S)
    est = cam_estimate(np.zeros(M, bool), miss_target(S, M), d, f)
    assert est.value == 0.0 and est.var_sup == 0.0


# ------------------------------------------------------------------ lower bound
def test_binary_blanking_closed_forms_match_numeric_hcr():
    S = [0, 1, 2, 3]
    pd, pfa = 0.8, 0.02
    d, f = _blanked(S, pd, pfa)
    phi = miss_target(S, M)
    b = binary_blanking_bounds(M, len(S), pd, pfa)
    assert hcr_lower_bound(phi, d, f, 0) == pytest.approx(b["floor_hit"], rel=1e-6)
    assert hcr_lower_bound(phi, d, f, 10) == pytest.approx(b["floor_miss"], rel=1e-6)
    K, w = unbiased_weights(phi, d, f)
    v = variance_by_hop(w, d, f)
    assert v[0] == pytest.approx(b["cam_hit"])          # CaM attains the floor on hits
    assert v[10] == pytest.approx(b["cam_miss"])
    assert b["ratio_sup"] <= 2.0 + 1e-12


def test_any_unbiased_estimator_respects_hcr_floor_random_sensors():
    rng = np.random.default_rng(1)
    for _ in range(20):
        m = 8
        S = sorted(rng.choice(m, size=int(rng.integers(1, m)), replace=False).tolist())
        f = rng.uniform(0.005, 0.1, m)
        d = f + rng.uniform(0.05, 0.85, m) * (1 - f)
        phi = miss_target(S, m)
        K, w = unbiased_weights(phi, d, f)
        v = variance_by_hop(w, d, f)
        for c in range(m):
            assert v[c] >= hcr_lower_bound(phi, d, f, c) * (1 - 1e-6)


def test_floor_diverges_as_separation_vanishes():
    small = binary_blanking_bounds(M, 4, 0.03, 0.02)["floor_sup"]
    large = binary_blanking_bounds(M, 4, 0.9, 0.02)["floor_sup"]
    assert small > 1000 * large


def test_fisher_efficiency_at_most_one():
    for r in (0.1, 0.5, 0.9):
        out = fisher_coverage_rate(M, 4, 0.8, 0.02, r)
        assert 0.0 < out["efficiency"] <= 1.0 + 1e-9


# ------------------------------------------------------------- self-interference
def test_binary_model_matches_blank_jammed():
    pd, pfa = 0.8, 0.02
    power = np.zeros(M)
    power[[2, 5]] = 1.3
    st = SelfInterferenceModel.binary(pd, pfa).channel_state(power)
    assert np.all(st.d[[2, 5]] == 0) and np.all(st.f[[2, 5]] == 0)
    assert np.all(st.gated[[2, 5]]) and st.gated.sum() == 2
    obs = SensorModel(pd, pfa).observe([5], ChannelSet.of_size(M), np.random.default_rng(0))[0]
    o = blank_jammed(obs, power)
    d, f = o.channel_params(pd, pfa)
    assert np.allclose(d, st.d) and np.allclose(f, st.f)


def test_selfint_desensitisation_monotone_in_power_and_isolation():
    m = SelfInterferenceModel(0.8, 0.02, isolation_db=10.0)
    p_lo, p_hi = np.zeros(M), np.zeros(M)
    p_lo[4], p_hi[4] = 0.2, 2.0
    sep_lo = m.channel_state(p_lo).separation[4]
    sep_hi = m.channel_state(p_hi).separation[4]
    assert 0 <= sep_hi < sep_lo <= 0.78
    m2 = SelfInterferenceModel(0.8, 0.02, isolation_db=30.0)
    assert m2.channel_state(p_hi).separation[4] > sep_hi
    assert m.channel_state(np.zeros(M)).separation == pytest.approx(np.full(M, 0.78))
    gt = SelfInterferenceModel(0.8, 0.02, isolation_db=30.0, gate_tx=True)
    assert gt.channel_state(p_hi).gated[4]


def test_per_channel_emission_reduces_to_scalar():
    sensor = SensorModel(0.8, 0.02)
    ch = ChannelSet.of_size(M)
    o = sensor.observe([3], ch, np.random.default_rng(2))[0]
    o2 = Observation(slot=o.slot, detections=o.detections, n_channels=M,
                     channel_pd=(0.8,) * M, channel_pfa=(0.02,) * M)
    assert np.allclose(sensor.emission_loglikelihood(o), sensor.emission_loglikelihood(o2),
                       atol=1e-6)


def test_sensor_family_is_affine_so_corners_bound_the_mean():
    fam = SensorFamily(SelfInterferenceModel(0.8, 0.02, isolation_db=12.0, fa_rise=0.03))
    power = np.zeros(M)
    power[[1, 2]] = 1.3
    cal = CaMCalibrator(M, (0.8, 0.02), family=fam, box=((0.7, 0.9), (0.015, 0.025)))
    S = [1, 2, 6]
    phi = miss_target(S, M)
    K, w, centre, st = cal._design(phi, power)
    beta = cal.measure(np.zeros(M, bool), power, S)["beta"]
    rng = np.random.default_rng(3)
    for _ in range(30):   # u = e_hat + beta over-estimates phi for every interior sensor
        pd, pfa = rng.uniform(0.7, 0.9), rng.uniform(0.015, 0.025)
        ct = fam(pd, pfa).channel_state(power)
        mean = mean_by_hop(K, w, st.d, centre, ct.d, ct.f)
        assert np.all(mean + beta >= phi - 1e-9)
    # binary blanking: the corner design alone is conservative (beta = 0)
    bcal = CaMCalibrator(M, (0.8, 0.02), box=((0.7, 0.9), (0.015, 0.025)))
    assert bcal.measure(np.zeros(M, bool), power, S)["beta"] == 0.0


# ----------------------------------------------------------- confidence sequence
def test_bennett_psi_small_lambda_is_gaussian():
    lam = np.array([1e-4])
    assert bennett_psi(lam, 2.0)[0] == pytest.approx(0.5e-8, rel=1e-3)


def test_confidence_sequence_is_anytime_valid_on_simulated_cam():
    rng = np.random.default_rng(4)
    S = [0, 1, 2, 3]
    d, f = _blanked(S)
    phi = miss_target(S, M)
    K, w = unbiased_weights(phi, d, f)
    v = float(variance_by_hop(w, d, f).max())
    lo = K + float(np.sum(np.minimum(-w * f, w * (1 - f))))
    viol = 0
    n_runs, T = 200, 300
    for _ in range(n_runs):
        cs = CaMConfidenceSequence(0.05)
        miss_sum = 0.0
        broke = False
        for t in range(T):
            c = int(rng.integers(4)) if rng.random() < 0.85 else int(rng.integers(4, M))
            q = f.copy()
            q[c] = d[c]
            D = rng.random(M) < q
            e_hat = K + float(np.sum(w * (D - f)))
            miss_sum += phi[c]
            if miss_sum / (t + 1) > cs.update(e_hat, v, 1.0 - lo) + 1e-12:
                broke = True
        viol += broke
    assert viol / n_runs <= 0.05


def test_cam_aci_deterministic_bound_on_replay():
    rng = np.random.default_rng(5)
    alpha, gamma, T = 0.1, 0.03, 2000
    a = alpha
    vals = []
    for _ in range(T):
        e_hat = 0.0 if a <= 0 else float(rng.choice([-0.4, 0.2, 1.6]))
        vals.append(e_hat)
        a = min(a + gamma * (alpha - e_hat), 1.0)
    assert np.mean(vals) <= cam_aci_estimate_bound(alpha, gamma, alpha, T, 1.6) + 1e-12


# --------------------------------------------------------------- tone spend
def test_list_fano_lemma_on_random_laws():
    rng = np.random.default_rng(6)
    for _ in range(200):
        m = int(rng.integers(2, 40))
        p = rng.dirichlet(np.full(m, rng.uniform(0.1, 3)))
        k = int(rng.integers(1, m + 1))
        S = np.argsort(p)[::-1][:k] if rng.random() < 0.5 else rng.choice(m, k, replace=False)
        eps = 1.0 - float(p[S].sum())
        H = float(-(p[p > 0] * np.log(p[p > 0])).sum())
        assert H <= list_fano_entropy_cap(eps, k, m) + 1e-9


def test_tone_spend_floor_below_oracle_and_constant_gap():
    for L in (1, 2, 4, 8, 16, 32):
        floor = tone_spend_lower_bound(math.log(L), 0.1, 64)
        assert floor <= uniform_support_oracle_size(L, 0.1) + 1e-9
    gap = (1 - 0.1) * math.exp(binary_entropy(0.1)) * 64 ** 0.1
    assert uniform_support_oracle_size(16, 0.1) / tone_spend_lower_bound(math.log(16), 0.1, 64) \
        == pytest.approx(gap)
    with pytest.raises(ValueError):
        tone_spend_lower_bound(1.0, 0.6, 64)


# ------------------------------------------------------------- closed loop
@pytest.mark.parametrize("si,lt", [(SelfInterferenceModel.binary(0.8, 0.02), None),
                                   (SelfInterferenceModel.binary(0.8, 0.02), 5),
                                   (SelfInterferenceModel(0.8, 0.02, isolation_db=15.0), None)])
def test_run_duel_cam_smoke(si, lt):
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(0.8, 0.02)
    eff = EffectModel(ch)
    fam = None if si.is_binary else SensorFamily(si)
    cam = (CaMCalibrator(M, (0.8, 0.02)) if fam is None
           else CaMCalibrator(M, (0.8, 0.02), family=fam))
    jam = OTSJammer(ch, sensor, eff, budget=M * float(eff.costs().max()), plan="conformal",
                    cam=cam, horizon=128)
    rng = np.random.default_rng(7)
    em = AdaptiveEvasionGenerator.from_family("csprng", ch, rng, config=NO_EVASION_CFG)
    res = run_duel(em, jam, sensor, ch, rng, window=120, look_through=lt,
                   calibrate_on="cam", self_interference=si)
    booked = [r for r in res.slots if np.isfinite(r.e_hat)]
    assert len(booked) > 100
    assert all(np.isfinite(r.cam_bound) for r in booked)
    cov = np.mean([r.covered for r in res.slots[20:]])
    assert 0.7 < cov <= 1.0


def test_cam_requires_conformal_aci():
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(0.8, 0.02)
    jam = OTSJammer(ch, sensor, EffectModel(ch), plan="knapsack",
                    cam=CaMCalibrator(M, (0.8, 0.02)))
    rng = np.random.default_rng(8)
    em = AdaptiveEvasionGenerator.from_family("csprng", ch, rng, config=NO_EVASION_CFG)
    with pytest.raises(ValueError):
        run_duel(em, jam, sensor, ch, rng, window=10, calibrate_on="cam",
                 self_interference=SelfInterferenceModel.binary(0.8, 0.02))


# ------------------------------------------- Theorem 11 (ii'): realised variance
def test_knapsack_max_fractional():
    from fhew.cam import _knapsack_max
    assert _knapsack_max(np.array([-1.0, 2.0, 3.0]), 1.5) == pytest.approx(2 + 0.5 / 3)
    assert _knapsack_max(np.array([1.0, 1.0]), 5.0) == 2.0
    assert _knapsack_max(np.array([2.0]), -1.0) == 0.0


def test_realised_cs_never_looser_and_valid():
    from fhew.cam import RealisedVarianceCS
    k, d, f = 4, 0.8, 0.02
    A, D = M - k, d - f
    vh = A * f * (1 - f) / D ** 2
    vm = vh + (d - f) * (1 - d - f) / D ** 2
    b = 1 + A * f / D
    rng = np.random.default_rng(3)
    viol = 0
    for _ in range(60):
        cs, cr = CaMConfidenceSequence(0.05), RealisedVarianceCS(0.05)
        misses = []
        for t in range(300):
            miss = rng.random() < 0.1
            Dm = rng.random(A) < f
            if miss:
                Dm[0] = rng.random() < d
            e = float(np.sum((Dm - f) / D))
            cs.update(e, vm, b)
            cr.update(e, vm, b, v_hit=vh, v_miss=vm)
            misses.append(miss)
            assert cr.upper() <= cs.upper() + 1e-9
        viol += np.mean(misses) > cr.upper()
        assert cr.upper_worst_case() == pytest.approx(cs.upper())
    assert viol <= 6          # delta = 0.05 anytime; a loose check on 60 runs


# ----------------------------------------------------- reweighting baselines (A2)
def test_reweighting_is_biased_upward_under_blanking():
    """IPW / DR with a MAR propensity read every blanked hit as missing data and
    over-count misses; CaM does not (the A2 baselines)."""
    from fhew.cam import binary_family
    from fhew.reweight import ReweightCalibrator
    rng = np.random.default_rng(0)
    S = [0, 1, 2, 3]
    power = np.zeros(M)
    power[S] = 1.0
    d, f = _blanked(S)
    cals = {m: ReweightCalibrator(M, m, (0.8, 0.02), family=binary_family)
            for m in ("ipw", "dr", "ipw_sensor")}
    cam = CaMCalibrator(M, (0.8, 0.02))
    est = {m: [] for m in list(cals) + ["cam"]}
    truth = []
    for _ in range(6000):
        c = int(rng.integers(0, M)) if rng.random() < 0.2 else int(rng.integers(0, 4))
        q = f.copy()
        q[c] = d[c]
        det = rng.random(M) < q
        truth.append(float(c not in S))
        for m, cal in cals.items():
            est[m].append(cal.measure(det, power, S)["e_hat"])
        est["cam"].append(cam.measure(det, power, S)["e_hat"])
    p = np.mean(truth)
    assert abs(np.mean(est["cam"]) - p) < 0.03
    for m in ("ipw", "dr", "ipw_sensor"):
        assert np.mean(est[m]) > p + 0.03, m

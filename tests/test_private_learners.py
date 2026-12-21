"""Differentially private hoppers: the mechanism, its accounting, and the jammer's attack on it."""

import numpy as np
import pytest

from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.learners import (JamLog, LearnerEmitter, LearnerHypothesis, ReactiveSpotJammer,
                           make_learner)
from fhew.private_learners import (PrivateHedgeGaussianHypothesis, PrivateHedgeLearner,
                                   PrivateLearnerHypothesis, build_private_identification_bank,
                                   evasion_check, group_epsilon, hedge_sampling_epsilon,
                                   kl_bound, noise_scale, parse_label, private_label,
                                   private_learner_specs, run_private_engagement, tv_bound)
from fhew.sensor import Detection, Observation, SensorModel

M = 16
CH = ChannelSet.of_size(M)
EFFECT = EffectModel(CH)
MASK = np.zeros(M, dtype=bool)
MASK[CH.effective_indices()] = True


def _obs(channel):
    dets = () if channel is None else (Detection(0, channel),)
    return Observation(slot=0, detections=dets, n_channels=M)


@pytest.mark.parametrize("rule,reward,sign", [("dp_hedge", 0.0, -1), ("dp_exp3ix", 0.0, -1),
                                              ("dp_exp3", 1.0, +1)])   # EXP3 learns from gains
def test_private_learner_is_a_valid_distribution_and_reacts(rule, reward, sign):
    lm = make_learner(rule, M, MASK, eps=5.0)          # the registry imports the module lazily
    p = lm.predict()
    assert np.isclose(p.sum(), 1.0) and (p >= 0).all() and p.shape == (M,)
    before = lm.predict()[5]
    jm = np.zeros(M, dtype=bool)
    jm[5] = reward == 0.0
    for _ in range(40):
        lm.update(5, reward=reward, jammed_mask=jm)
    q = lm.predict()
    assert np.isclose(q.sum(), 1.0) and (q >= 0).all()
    assert sign * (q[5] - before) > 0                  # still learns through the noise


@pytest.mark.parametrize("rule,kw", [("hedge", {"eta": 0.3}), ("exp3", {"eta": 0.1, "gamma": 0.07}),
                                     ("exp3ix", {"eta": 0.1})])
def test_eps_inf_reduces_to_the_base_learner(rule, kw):
    base = make_learner(rule, M, MASK, **kw)
    priv = make_learner(f"dp_{rule}", M, MASK, eps=None, **kw)
    rng = np.random.default_rng(3)
    for _ in range(60):
        c = int(rng.integers(0, M))
        jm = rng.random(M) < 0.2
        r = float(not jm[c])
        base.update(c, reward=r, jammed_mask=jm)
        priv.update(c, reward=r, jammed_mask=jm)
    assert np.allclose(base.predict(), priv.predict(), atol=1e-12)


def test_input_perturbation_is_eps_dp_in_one_loss_entry():
    """Monte Carlo over the hopper's noise: every channel's probability under neighbouring
    loss vectors (one entry flipped) stays within ``e^eps`` -- the Laplace mechanism plus
    post-processing."""
    eps, n = 0.5, 4000
    rng = np.random.default_rng(0)
    hist = [rng.random(M) < 0.2 for _ in range(10)]
    d0 = np.zeros(M, dtype=bool)
    d1 = d0.copy()
    d1[4] = True
    law = {0: np.zeros(M), 1: np.zeros(M)}
    for s in range(n):
        for key, d in ((0, d0), (1, d1)):
            lm = PrivateHedgeLearner(M, MASK, eta=0.5, eps=eps, noise_seed=s)
            for h in hist:
                lm.update(0, 0.0, jammed_mask=h)
            lm.update(0, 0.0, jammed_mask=d)
            law[key] += lm.predict() / n
    ratio = np.maximum(law[0] / law[1], law[1] / law[0])
    assert ratio.max() <= np.exp(eps)
    assert law[1][4] < law[0][4]                       # the probe is still felt, just bounded


def test_accounting_helpers():
    assert noise_scale(None) == 0.0 and noise_scale(float("inf")) == 0.0
    assert noise_scale(0.5) == pytest.approx(2.0) and noise_scale(2.0, 3.0) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        noise_scale(0.0)
    assert group_epsilon(0.5, 3) == pytest.approx(1.5)
    assert kl_bound(1.0, 2) == pytest.approx(2.0)
    assert tv_bound(1.0) == pytest.approx(np.tanh(0.5)) and tv_bound(50.0) <= 1.0
    e = [hedge_sampling_epsilon(eta, 200) for eta in (0.02, 0.05, 0.15)]
    assert e[0] < e[1] < e[2]
    assert e[2] <= 200 * 2 * 0.15 + 1e-9               # never worse than basic composition
    assert hedge_sampling_epsilon(0.02, 200) < 200 * 2 * 0.02   # advanced composition wins


def test_evasion_is_capped_and_privacy_makes_the_hopper_sticky():
    inf = evasion_check(0.15, None, t0=200, n_paths=6000, seed=1)
    assert inf["bound"] is None
    prev = inf["stickiness"]
    for eps in (3.0, 1.0, 0.3):
        r = evasion_check(0.15, eps, t0=200, n_paths=6000, seed=1)
        assert r["ratio"] <= r["bound"]                # Proposition 8 (c)
        assert r["stickiness"] > prev                  # more privacy -> stickier hopper
        prev = r["stickiness"]
    assert prev > 0.6 and inf["stickiness"] < 0.2


@pytest.mark.parametrize("rule", ["hedge", "exp3", "exp3ix"])
def test_particle_hypothesis_at_eps_inf_is_the_exact_replay(rule):
    jl = JamLog()
    params = {"eta": 0.15} if rule == "hedge" else {"eta": 0.1}
    ref = LearnerHypothesis("ref", CH, rule=rule, params=params, jam_log=jl, effect=EFFECT)
    hyp = PrivateLearnerHypothesis("p", CH, rule=rule, params={**params, "eps": None},
                                   jam_log=jl, effect=EFFECT, n_particles=1)
    ref.reset()
    hyp.reset()
    sensor = SensorModel(0.9, 0.01)
    rng = np.random.default_rng(5)
    for t in range(80):
        power = np.zeros(M)
        power[rng.choice(M, 3, replace=False)] = EFFECT.costs()[0]
        jl.record(power)
        c = None if rng.random() < 0.15 else int(rng.integers(0, M))   # include gaps
        log_e = sensor.emission_loglikelihood(_obs(c))
        for h in (ref, hyp):
            h.step(log_e)
            h.observe_clean(c)
        assert np.allclose(ref.predict_next(), hyp.predict_next(), atol=1e-12)


def test_gaussian_hypothesis_at_eps_inf_is_the_exact_hedge_replay():
    jl = JamLog()
    eta, floor = 0.2, 0.005
    hyp = PrivateHedgeGaussianHypothesis("g", CH, params={"eta": eta, "eps": None}, jam_log=jl,
                                         effect=EFFECT, floor=floor)
    hyp.reset()
    hedge = make_learner("hedge", M, MASK, eta=eta)
    u = MASK / MASK.sum()
    sensor = SensorModel(1.0, 0.0)
    rng = np.random.default_rng(2)
    for t in range(60):
        power = np.zeros(M)
        power[rng.choice(M, 3, replace=False)] = 1.3
        jl.record(power)
        c = int(rng.integers(0, M))
        hyp.step(sensor.emission_loglikelihood(_obs(c)))
        hyp.observe_clean(c)
        hedge.update(c, 0.0, jammed_mask=power > 1e-12)
        want = (1 - floor) * hedge.predict() + floor * u
        assert np.allclose(hyp.predict_next(), want, atol=1e-12)


def test_eta_hides_behind_eps_without_excitation():
    """Proposition 8 (b): with no jamming the law depends on (eta, eps) only through
    eta / eps -- exactly, under the hypotheses' common random numbers."""
    jl = JamLog()
    ridge = private_learner_specs(CH, jl, EFFECT, grid=[("hedge", 0.05, 0.5), ("hedge", 0.15, 1.5),
                                                        ("hedge", 0.45, 4.5), ("hedge", 0.15, 0.5)])
    hyps = [h for _, h in ridge]
    for h in hyps:
        h.reset()
    sensor = SensorModel(0.95, 0.01)
    rng = np.random.default_rng(0)
    off = 0.0
    for t in range(120):
        jl.record(np.zeros(M))
        c = int(rng.integers(0, M))
        log_e = sensor.emission_loglikelihood(_obs(c))
        for h in hyps:
            h.step(log_e)
            h.observe_clean(c)
        p = [h.predict_next() for h in hyps]
        assert np.allclose(p[0], p[1], atol=1e-10) and np.allclose(p[2], p[1], atol=1e-10)
        off = max(off, float(np.abs(p[3] - p[1]).max()))
    assert off > 1e-3                                  # a different eta/eps is distinguishable


def test_labels_round_trip():
    lab = private_label("hedge", 0.15, 3.0)
    assert lab == "dp_hedge(eta=0.15,eps=3)"
    d = parse_label(lab)
    assert d["family"] == "dp_hedge" and d["base"] == "hedge" and d["private"]
    assert d["eta"] == 0.15 and d["eps"] == 3.0
    assert parse_label("hedge(eta=0.15)")["base"] == "hedge"
    assert parse_label(None)["family"] == "unknown"


def test_privacy_aware_bank_identifies_a_private_hedge_hopper():
    sensor = SensorModel(0.95, 0.01)
    hits = 0
    for s in range(3):
        jl = JamLog()
        bank, _, labels = build_private_identification_bank(CH, 200, sensor, jl, EFFECT)
        assert any(lb.startswith("dp_hedge(") for lb in labels)
        em = LearnerEmitter(M, rule="dp_hedge", params={"eta": 0.15, "eps": 1.0,
                                                        "noise_seed": 900 + s},
                            seed=100 + s, effect=EFFECT)
        r = run_private_engagement(em, ReactiveSpotJammer(CH, EFFECT, 9.0, n_tones=3), bank, jl,
                                   sensor, CH, EFFECT, np.random.default_rng(s), window=200)
        for v in (r.success_rate, r.jammer_denial, r.interference_hits, r.top3_hit):
            assert 0.0 <= v <= 1.0
        hits += int(parse_label(r.top_label)["base"] == "hedge")
    assert hits >= 2                                   # privacy does not hide the rule

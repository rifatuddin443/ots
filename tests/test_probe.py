"""Active probing: the adaptivity test, information gain and the probe-or-not policies."""

import numpy as np
import pytest

from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.evasion import NO_EVASION_CFG, AdaptiveEvasionGenerator, EvasionConfig
from fhew.experts import HypothesisSpec
from fhew.predict import ChannelPredictor
from fhew.probe import (
    ActiveProber,
    AdaptivityTest,
    AlwaysProbePolicy,
    BanditProbePolicy,
    InfoGainProbePolicy,
    NeverProbePolicy,
    ProbeConfig,
    expected_info_gain,
    run_probe_engagement,
    set_width,
)
from fhew.sensor import SensorModel

M = 16
CH = ChannelSet.of_size(M)
SENSOR = SensorModel(p_d=0.95, p_fa=0.005)
SPECS = [HypothesisSpec("lfsr", "lfsr", "deterministic", grid={"length": [5, 6, 7]}),
         HypothesisSpec("context_mixing", "markov", "context_mixing"),
         HypothesisSpec("barrage", "none", "barrage")]


def _engage(policy, truth, seed, window=100):
    rng = np.random.default_rng(seed)
    cfg = NO_EVASION_CFG if truth == "open_loop" else EvasionConfig()
    em = AdaptiveEvasionGenerator.from_family("lfsr", CH, rng, base_params={"length": 7},
                                              config=cfg)
    pred = ChannelPredictor(CH, SENSOR, specs=SPECS)
    prober = ActiveProber(CH, EffectModel(CH), policy)
    return run_probe_engagement(em, pred, prober, SENSOR, CH, rng, window=window,
                                truth=truth)


def test_misses_after_probes_raise_the_adaptive_posterior():
    t = AdaptivityTest()
    for _ in range(30):
        t.observe_control(0.9, True)             # the predictor is ~97% right normally
    assert t.posterior_adaptive() == pytest.approx(0.5)
    t.update(0.9, matched=False)
    t.update(0.9, matched=False)
    assert t.decision() == "adaptive"
    t2 = AdaptivityTest()
    for _ in range(30):
        t2.observe_control(0.9, True)
    for _ in range(4):
        t2.update(0.9, matched=True)
    # a weak reaction (rho = 0.3 is in the prior) takes ~5 clean matches to rule out
    assert t2.decision() is None and t2.posterior_adaptive() < 0.1
    for _ in range(2):
        t2.update(0.9, matched=True)
    assert t2.decision() == "open_loop"


def test_information_gain_shape():
    t = AdaptivityTest()
    for _ in range(40):
        t.observe_control(0.9, True)             # confident predictor (high-kappa bin)
    for _ in range(40):
        t.observe_control(0.05, False)           # unpredictable regime (low-kappa bin)
    hi, lo = expected_info_gain(t, 0.9), expected_info_gain(t, 0.05)
    assert hi > 0.1 and lo < 0.03 and hi > 5 * lo
    t.log_w = np.log(np.r_[1.0, np.full(len(t.cfg.rho_grid), 1e-12)])   # certain: open
    assert expected_info_gain(t, 0.9) < 1e-6


def test_set_width():
    assert set_width(np.r_[1.0, np.zeros(15)]) == 1
    assert set_width(np.full(16, 1 / 16)) == 15


def test_passive_observation_cannot_decide():
    for truth in ("open_loop", "adaptive"):
        r = _engage(NeverProbePolicy(), truth, seed=0, window=80)
        assert r.decision is None and r.posterior_final == pytest.approx(0.5)
        assert r.n_probe_slots == 0


@pytest.mark.parametrize("truth", ["open_loop", "adaptive"])
def test_probing_identifies_the_control_loop(truth):
    results = [_engage(AlwaysProbePolicy(), truth, seed=s) for s in range(4)]
    assert sum(r.correct for r in results) >= 3
    assert all(r.decision != ("adaptive" if truth == "open_loop" else "open_loop")
               for r in results)


def test_info_gain_policy_spends_fewer_probes_than_always():
    a = _engage(AlwaysProbePolicy(), "adaptive", seed=2)
    b = _engage(InfoGainProbePolicy(), "adaptive", seed=2)
    assert b.n_probe_slots <= a.n_probe_slots


def test_bandit_learns_and_persists_across_resets():
    pol = BanditProbePolicy(rng=np.random.default_rng(0))
    for s in range(6):
        _engage(pol, "adaptive" if s % 2 else "open_loop", seed=10 + s, window=60)
    assert pol.count.sum() > 0
    vt = pol.value_table()
    assert vt.shape == (4,) and np.isfinite(vt).all()
    pol.reset()                                    # per-engagement reset keeps learning
    assert pol.count.sum() > 0
    pol.forget()
    assert pol.count.sum() == 0

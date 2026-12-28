"""The e-SR switch detector, the detect-then-restart baseline and the trimmed rule library."""

from __future__ import annotations

import numpy as np
import pytest

from fhew import ChannelSet, SensorModel
from fhew.experts import HypothesisSpec, default_rule_library
from fhew.generators import make_generator
from fhew.predict import ChannelPredictor
from fhew.regime import RestartingPredictor, SREDetector, make_detector
from fhew.tracker import ExpertLibrary, SwitchTracker, tracker_bank_specs, universal_specs

M = 16
CH = ChannelSet.of_size(M)


def _predictor(sensor, alpha=1e-4):
    specs = tracker_bank_specs(M) + universal_specs() + [HypothesisSpec("barrage", "none", "barrage")]
    return ChannelPredictor(CH, sensor, specs=specs, horizon=202, alpha=alpha)


def _switch_stream(sensor, seed=1, first="lfsr", second="weak_seed", at=100, T=160):
    rng = np.random.default_rng(seed)
    kw = {"lfsr": {"length": 7}, "weak_seed": {"keyspace": 256}}
    seq = np.r_[make_generator(first, M, rng=rng, **kw.get(first, {})).sequence(at),
                make_generator(second, M, rng=rng, **kw.get(second, {})).sequence(T - at)]
    return seq, sensor.observe(seq, CH, rng)


@pytest.mark.parametrize("sharp", [0.2, 0.9])
def test_e_sr_keeps_its_stated_arl_when_the_forecast_is_right(sharp):
    rng = np.random.default_rng(0)
    p = np.r_[sharp, np.full(M - 1, (1 - sharp) / (M - 1))]
    log_e = np.log(1 / M / p)
    det, alarms, n = make_detector("e_sr", arl=100), 0, 40_000
    for c in rng.choice(M, size=n, p=p):
        alarms += det.update(log_e[c])
    assert n / max(alarms, 1) >= 100


def test_e_sr_alarms_quickly_once_the_forecast_fails():
    det = SREDetector(arl=1000)
    assert not any(det.update(np.log(1 / M / 0.95)) for _ in range(200))
    # the channel the model called near-impossible, three hops running
    assert any(det.update(np.log(1 / M / 0.003)) for _ in range(3))


def test_e_sr_rejects_a_bad_arl():
    with pytest.raises(ValueError):
        SREDetector(arl=0.5)
    with pytest.raises(ValueError):
        SwitchTracker(CH, SensorModel(1.0, 0.0), horizon=10, specs=[], detector="nope")


def test_restarting_predictor_dates_the_switch_and_relocks():
    sensor = SensorModel(1.0, 0.0)
    seq, obs = _switch_stream(sensor)
    rp = RestartingPredictor(_predictor(sensor), SREDetector(arl=1000))
    hits = []
    for c, o in zip(seq, obs):
        hits.append(rp.predict_top1() == c)
        rp.observe(o)
    assert len(rp.switches) == 1
    declared, start = rp.switches[0]
    assert 100 <= declared <= 110 and abs(start - 100) <= 1
    # the counter-anchored weak-seed expert only locks if replay starts at the right slot
    assert np.mean(hits[112:]) >= 0.95


def test_restart_replays_only_the_new_regime():
    sensor = SensorModel(1.0, 0.0)
    _, obs = _switch_stream(sensor)
    rp, fresh = RestartingPredictor(_predictor(sensor)), _predictor(sensor)
    for t, o in enumerate(obs):
        rp.observe(o)
        if t == 104:
            rp.restart(100)
    for o in obs[100:]:
        fresh.observe(o)
    assert np.allclose(rp.predict_next(), fresh.predict_next())


def test_tracker_e_sr_declares_the_switch_without_changing_the_forecast():
    sensor = SensorModel(0.95, 0.01)
    lib = ExpertLibrary.build(CH, 162)
    _, obs = _switch_stream(sensor, seed=3)
    a = SwitchTracker(CH, sensor, library=lib)
    b = SwitchTracker(CH, sensor, library=lib, detector="e_sr", arl=1000)
    for o in obs:
        a.observe(o)
        b.observe(o)
        assert np.allclose(a.predict_next(), b.predict_next())
    for tr in (a, b):
        assert len(tr.switches) == 1
        assert 100 <= tr.switches[0][0] <= 112 and abs(tr.switches[0][1] - 100) <= 2


def test_rule_library_has_no_held_out_rule_family():
    for heavy in (True, False):
        names = {f.name for f in default_rule_library(M, heavy=heavy)}
        assert not names & {"affine2", "quad1"}
    # the light library (the tracker's) holds no family containing them either
    light = {f.name for f in default_rule_library(M, max_lag=32, heavy=False)}
    assert light == {"affine1", "lag", "poly", "xor2", "rotxor1"}

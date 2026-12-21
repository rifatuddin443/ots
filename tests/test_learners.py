"""Learning-rule identification: replayable learners, the bank hypothesis, identifiability."""

import numpy as np
import pytest

from fhew import theory as TH
from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.generators import make_generator
from fhew.learners import (JamLog, LearnerEmitter, LearnerHypothesis, ReactiveSpotJammer,
                           build_identification_bank, make_learner, persistent_excitation,
                           run_learner_identification)
from fhew.sensor import SensorModel

M = 16
CH = ChannelSet.of_size(M)
EFFECT = EffectModel(CH)
MASK = np.zeros(M, dtype=bool)
MASK[CH.effective_indices()] = True


@pytest.mark.parametrize("rule", ["exp3", "exp3ix", "qlearn", "hedge", "follower_avoid"])
def test_learner_is_a_valid_distribution_and_reacts(rule):
    lm = make_learner(rule, M, MASK)
    p = lm.predict()
    assert np.isclose(p.sum(), 1.0) and (p >= 0).all() and p.shape == (M,)
    before = lm.predict().copy()
    jm = np.zeros(M, dtype=bool)
    jm[5] = True
    for _ in range(20):
        lm.update(5, reward=0.0, jammed_mask=jm)       # channel 5 always jammed
    after = lm.predict()
    assert after[5] <= before[5] + 1e-9                # mass moves off the jammed channel


def test_jam_log_timing_and_replay_is_deterministic():
    jl = JamLog()
    for t in range(5):
        jl.record(np.full(M, float(t)))
    assert jl.power_at(2)[0] == 2.0 and jl.power_at(99) is None
    h1 = LearnerHypothesis("h", CH, rule="exp3", params={"eta": 0.1}, jam_log=jl, effect=EFFECT)
    h2 = LearnerHypothesis("h", CH, rule="exp3", params={"eta": 0.1}, jam_log=jl, effect=EFFECT)
    sensor = SensorModel(1.0, 0.0)
    for c in [3, 7, 1, 7, 3]:                           # same inputs -> identical replay
        log_e = sensor.emission_loglikelihood(_obs(c))
        h1.step(log_e)
        h1.observe_clean(c)
        h2.step(log_e)
        h2.observe_clean(c)
    assert np.allclose(h1.predict_next(), h2.predict_next())


def _obs(channel):
    from fhew.sensor import Detection, Observation
    return Observation(slot=0, detections=(Detection(0, channel),), n_channels=M)


def test_bank_identifies_a_hedge_learner_rule():
    sensor = SensorModel(0.95, 0.01)
    correct = 0
    for s in range(6):
        jl = JamLog()
        jam = ReactiveSpotJammer(CH, EFFECT, 9.0, n_tones=3)
        em = LearnerEmitter(M, rule="hedge", params={"eta": 0.15}, seed=100 + s, effect=EFFECT)
        bank, _, learner_labels = build_identification_bank(CH, 200, sensor, jl, EFFECT)
        r = run_learner_identification(em, jam, bank, jl, sensor, CH, EFFECT,
                                       np.random.default_rng(s), window=200)
        correct += int(r.top_label.startswith("hedge("))
    assert correct >= 5                                # Hedge is cleanly identifiable


def test_oblivious_generators_are_not_called_learners():
    sensor = SensorModel(0.95, 0.01)
    for gen, kw, want in (("lfsr", {"length": 7}, "lfsr"), ("markov", {"alpha": 0.2}, "markov"),
                          ("csprng", {}, "unknown")):
        tops = []
        for s in range(6):
            jl = JamLog()
            jam = ReactiveSpotJammer(CH, EFFECT, 9.0, n_tones=3)
            em = make_generator(gen, M, rng=np.random.default_rng(100 + s), **kw)
            bank, _, learner_labels = build_identification_bank(CH, 200, sensor, jl, EFFECT)
            r = run_learner_identification(em, jam, bank, jl, sensor, CH, EFFECT,
                                           np.random.default_rng(s), window=200)
            tops.append(r.top_label)
        learner = set(learner_labels)
        assert sum(t in learner for t in tops) == 0    # never a spurious learner label
        if want != "unknown":
            assert sum(t == want for t in tops) >= 5


def test_persistent_excitation_zero_without_jamming():
    jl = JamLog()
    for _ in range(30):
        jl.record(np.zeros(M))
    assert persistent_excitation(jl, CH, EFFECT) == pytest.approx(0.0)
    jl2 = JamLog()
    for _ in range(30):
        p = np.zeros(M)
        p[np.random.default_rng(0).integers(0, M)] = EFFECT.costs()[0]
        jl2.record(p)
    assert persistent_excitation(jl2, CH, EFFECT) > 0.1


def test_hedge_fisher_information_is_zero_iff_unexcited():
    p0 = np.ones(M) / M
    flat = np.full((40, M), 0.4)                        # same loss on every arm
    assert TH.hedge_fisher_information(flat, p0, 0.15) == pytest.approx(0.0, abs=1e-9)
    assert not TH.hedge_identifiable(0.0)
    rng = np.random.default_rng(1)
    exc = np.zeros((40, M))
    for t in range(40):
        exc[t, rng.integers(0, M, 3)] = 1.0
    assert TH.hedge_fisher_information(exc, p0, 0.15) > 0.5
    assert TH.hedge_identifiable(0.9)


def test_learner_emitter_registry_and_feedback():
    g = make_generator("learner_exp3", M, rng=np.random.default_rng(0), eta=0.2)
    seq = g.sequence(20)
    assert seq.min() >= 0 and seq.max() < M
    from fhew.evasion import JammingFeedback
    g.reset()
    c = g.next_channel(None)
    jm = np.zeros(M, dtype=bool)
    jm[c] = True
    c2 = g.next_channel(JammingFeedback(slot=0, effect_on_self=1.0, denied=True, jammed_mask=jm))
    assert 0 <= c2 < M

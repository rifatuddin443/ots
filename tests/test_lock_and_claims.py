"""Finding a hop rule, keeping it, and not claiming more than was tested.

Each test pins one of the failures that recorded drones exposed (exp44), on hoppers with
other parameters than theirs.
"""

import numpy as np
import pytest

from experiments.exp45_recorded_like_hoppers import draw_hops, reflect
from fhew.channels import ChannelSet
from fhew.config import build_bank, prediction_expert_specs
from fhew.experts import (
    CycleHypothesis,
    LCGCryptanalysisHypothesis,
    RuleSearchHypothesis,
    SweepHypothesis,
    _ghost_probability,
)
from fhew.sensor import Detection, Observation, SensorModel
from fhew.theory import clean_label_noise
from fhew.tracker import SwitchTracker, tracker_bank_specs

M = 29
CH = ChannelSet.of_size(M)
CLEAN = SensorModel(p_d=0.99, p_fa=0.001)
CONTESTED = SensorModel(p_d=0.6, p_fa=0.8 / M)


def slot(t, *channels):
    return Observation(slot=t, n_channels=M,
                       detections=tuple(Detection(slot=t, channel=int(c)) for c in channels))


def clean_stream(seq):
    return [slot(t, c) for t, c in enumerate(seq)]


def drive(h, seq, observations, sensor):
    """Hits of the next-hop guess, slot by slot."""
    hits = []
    for t, o in enumerate(observations):
        h.step(sensor.emission_loglikelihood(o))
        if hasattr(h, "observe_clean"):
            h.observe_clean(o.detections[0].channel if len(o.detections) == 1 else None)
        if t + 1 < len(seq):
            hits.append(int(np.argmax(h.predict_next())) == seq[t + 1])
    return np.array(hits)


# ---------------------------------------------------------------- the exact filters
@pytest.mark.parametrize("step", [3, 7])
def test_sweep_filter_follows_wrapped_and_reflected_steps(step):
    wrapped = (5 + step * np.arange(80)) % M
    for seq in (wrapped, reflect(5 + step * np.arange(80), M)):
        hits = drive(SweepHypothesis("sweep", CH), seq, clean_stream(seq), CLEAN)
        assert hits[10:].all()                    # through every band edge


def test_sweep_filter_picks_up_a_new_step_within_a_few_hops():
    seq = reflect(np.r_[3 * np.arange(60), 3 * 59 + 7 * np.arange(1, 41)], M)
    hits = drive(SweepHypothesis("sweep", CH), seq, clean_stream(seq), CLEAN)
    assert hits[10:58].all() and hits[66:].all()


def test_filters_hold_their_lock_when_a_third_of_clean_slots_are_ghosts():
    rng = np.random.default_rng(0)
    sweep = reflect(4 * np.arange(300), M)
    table = np.resize(rng.integers(0, M, 23), 300)
    for h, seq in ((SweepHypothesis("sweep", CH), sweep), (CycleHypothesis("cycle", CH), table)):
        hits = drive(h, seq, CONTESTED.observe(seq, CH, rng), CONTESTED)
        assert hits[200:].mean() > 0.95


def test_cycle_filter_finds_the_period_and_outvotes_a_ghost():
    table = np.random.default_rng(1).permutation(M)[:23]
    seq = np.resize(table, 100)
    obs = clean_stream(seq)
    obs[5] = slot(5, (table[5] + 1) % M)          # the first pass records a ghost
    h = CycleHypothesis("cycle", CH)
    hits = drive(h, seq, obs, SensorModel(p_d=0.9, p_fa=0.01))
    assert h.period() == 23
    assert not hits[4 + 23]                       # wrong one cycle later, as it must be
    assert hits[5 + 23:].all()                    # and never again


@pytest.mark.parametrize("make", [SweepHypothesis, CycleHypothesis])
def test_filters_stay_near_uniform_on_random_hops_and_reset(make):
    seq = np.random.default_rng(2).integers(0, M, 200)
    h = make("h", CH)
    first = drive(h, seq, clean_stream(seq), CLEAN)
    assert first.mean() < 0.12
    h.reset()
    np.testing.assert_allclose(h.predict_next(), 1.0 / M, rtol=0.05)
    np.testing.assert_array_equal(drive(h, seq, clean_stream(seq), CLEAN), first)
    h.forget()
    np.testing.assert_allclose(h.predict_next(), 1.0 / M, rtol=0.05)


def test_filters_are_in_the_default_predictor():
    assert {"sweep", "cycle"} <= {s.label for s in prediction_expert_specs(M)}
    assert not {"sweep", "cycle"} & {s.label for s in prediction_expert_specs(M, structured=False)}


# ------------------------------------------------------------------- the rule search
def test_a_rule_that_waits_is_not_dropped_for_being_behind():
    """A step with exceptions: "+11" is nearly right long before "as 27 hops ago" can speak."""
    period = 27
    cycle = (11 * np.arange(period)) % M
    cycle[[4, 9, 15, 22]] = (cycle[[4, 9, 15, 22]] + 3) % M
    seq = np.resize(cycle, 4 * period)
    h = RuleSearchHypothesis("rs", CH)
    hits = drive(h, seq, clean_stream(seq), CLEAN)
    assert hits[2 * period:].all()
    assert h.map_rule() == ("lag", {"lag": period, "a": 1, "b": 0})


def test_a_proven_rule_keeps_its_state_through_ghosts():
    seq = (3 + 8 * np.arange(60)) % M
    obs = clean_stream(seq)
    for t in (50, 51):
        obs[t] = slot(t, (seq[t] + 5) % M)        # two ghosts in a row
    hits = drive(RuleSearchHypothesis("rs", CH), seq, obs, CONTESTED)
    assert hits[20:].all()


def test_a_real_jump_is_still_followed():
    seq = np.r_[(3 + 8 * np.arange(40)) % M, (20 + 8 * np.arange(40)) % M]
    hits = drive(RuleSearchHypothesis("rs", CH), seq, clean_stream(seq), CLEAN)
    assert hits[10:38].all() and hits[45:].all()


@pytest.mark.parametrize("p_d,p_fa", [(0.6, 0.03), (0.95, 0.004), (0.8, 0.02)])
def test_ghost_probability_is_read_off_the_emission(p_d, p_fa):
    e = SensorModel(p_d=p_d, p_fa=p_fa).emission_loglikelihood(slot(0, 4))
    assert _ghost_probability(e) == pytest.approx(clean_label_noise(p_d, p_fa, M), rel=1e-6)
    certain = SensorModel(p_d=p_d, p_fa=0.0).emission_loglikelihood(slot(0, 4))
    assert _ghost_probability(certain) == 1e-9


# ------------------------------------------------------------------------ the claims
def bank_on(seq, sensor=CLEAN):
    bank = build_bank(CH, len(seq) + 8, sensor, tracker_bank_specs(M), min_clean=3)
    slots = {"declared": None}
    for t, o in enumerate(clean_stream(seq)):
        bank.update(o)
        if bank.declared and slots["declared"] is None:
            slots["declared"] = t
    return bank, slots["declared"]


def test_a_straight_run_is_not_yet_an_lcg():
    h = LCGCryptanalysisHypothesis("lcg_full", CH)
    seq = (0 + 2 * np.arange(20)) % M             # 0, 2, .., 28, then wraps to 1
    tested = []
    for o in clean_stream(seq):
        h.step(CLEAN.emission_loglikelihood(o))
        h.observe_clean(o.detections[0].channel)
        tested.append(h.claim_tested if h._recovered else None)
    assert tested[5] is False and tested[14] is False and tested[15] is True


def test_bank_waits_for_the_wrap_and_never_claims_a_reflected_sweep():
    bank, at = bank_on((0 + 2 * np.arange(40)) % M)
    assert bank.declared_identity() == "lcg_full" and at >= 15 and bank.claim_stands
    for step in (2, 3, 5):
        bank, _ = bank_on(reflect(step * np.arange(120), M))
        assert bank.declared_identity() in (None, "unknown", "markov")


def test_an_ordinary_lcg_is_declared_as_early_as_before():
    x, seq = 5, []
    for _ in range(30):
        seq.append(x)
        x = (11 * x + 4) % M
    bank, at = bank_on(seq)
    assert bank.declared_identity() == "lcg_full" and at < 12


def test_a_refuted_claim_no_longer_stands():
    x, seq = 5, []
    for _ in range(14):
        seq.append(x)
        x = (11 * x + 4) % M
    seq += np.random.default_rng(3).integers(0, M, 30).tolist()
    bank, at = bank_on(seq)
    assert bank.declared and bank.declared_identity() == "lcg_full" and at < 14   # the record
    assert not bank.claim_stands and 14 < bank.refuted_at < 25                     # the news
    assert bank.output().refuted_at == bank.refuted_at
    bank.reset()
    assert bank.refuted_at is None and not bank.claim_stands


def test_an_exact_claim_is_held_to_its_promise():
    """A step with one exception in ten: no rival in the bank fits better, yet it is false."""
    rng = np.random.default_rng(4)
    seq = (2 + 6 * np.arange(200)) % M
    odd = rng.random(200) < 0.1
    odd[:14] = False
    bank, _ = bank_on(np.where(odd, rng.integers(0, M, 200), seq))
    assert bank.declared_identity() == "lcg_full" and not bank.claim_stands


def test_a_true_claim_survives_heavy_loss():
    refuted = declared = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        seq = (2 + 6 * np.arange(300)) % M
        bank = build_bank(CH, 310, CLEAN, tracker_bank_specs(M), min_clean=3)
        for o in clean_stream(seq[:20]):
            bank.update(o)
        noisy = SensorModel(p_d=0.6, p_fa=0.8 / M)
        bank.emission = type(bank.emission)(noisy)
        for o in noisy.observe(seq[20:], CH, rng, start_slot=20):
            bank.update(o)
        declared += bank.declared_identity() == "lcg_full"
        refuted += not bank.claim_stands
    assert declared == 12 and refuted == 0


def test_agreement_regained_by_chance_does_not_confirm_a_wrap():
    """Two reflections can put a sweep back on the path a wrapped step would have taken."""
    m, step, start = 57, 8, 43
    ch = ChannelSet.of_size(m)
    seq = reflect(start + step * np.arange(30), m)
    lcg = (start + step * np.arange(30)) % m
    h = LCGCryptanalysisHypothesis("lcg_full", ch)
    h._recovered, h._a, h._c, h._stride = True, 1, step, step
    h._last_known_slot, h._last_known_state = -1, start - step
    for c in seq:
        h.step(np.zeros(m))
        h.observe_clean(int(c))
    assert np.sum(seq[3:] == lcg[3:]) > 3 and not h.claim_tested


def test_switch_tracker_does_not_lock_on_an_untested_claim():
    seq = reflect(3 * np.arange(60), M)
    tracker = SwitchTracker(CH, CLEAN, horizon=70)
    locked = [s.ident.label for s in map(tracker.observe, clean_stream(seq)) if s.ident.locked]
    assert "lcg_full" not in locked


def test_exp45_draws_what_it_says():
    rng = np.random.default_rng(0)
    for kind in ("step", "sweep", "sweep_change", "table", "ble", "random"):
        for _ in range(5):
            m, seq = draw_hops(kind, 240, rng)
            assert 20 <= m < 60 and seq.shape == (240,) and 0 <= seq.min() and seq.max() < m
    m, seq = draw_hops("table", 240, rng)
    assert any(np.array_equal(seq[p:], seq[:-p]) for p in range(20, 65))
    np.testing.assert_array_equal(reflect(np.arange(8), 3), [0, 1, 2, 2, 1, 0, 0, 1])

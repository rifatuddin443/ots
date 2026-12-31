"""Tests for the alignment-marginalised likelihood (timing-jitter tolerance).

Sections:
  1. jitter model + episode generator (the clean path is the default, unchanged)
  2. zero jitter: the aligned likelihood equals the slot-synchronous one
  3. recovery of a known generator under a fixed insertion / deletion pattern
  4. the band bound
  5. drop-in use: the bank, MSPRT and the Fixed-Share mixture are untouched
"""

import numpy as np
import pytest

from fhew import ChannelSet, SensorModel
from fhew.align import (
    AlignedTrajectoryFilter,
    AlignmentModel,
    aligned_loglik,
)
from fhew.config import aligned_specs, build_bank, default_bank_specs
from fhew.experts import (
    AlignedDeterministicHypothesis,
    DeterministicHypothesis,
    FixedShareMixture,
    HypothesisSpec,
    BarrageHypothesis,
    build_hypothesis,
)
from fhew.generators import make_generator
from fhew.likelihood import DeterministicTrajectoryFilter, SensorAwareEmission
from fhew.sim import JitterModel, make_episode, run_bank

M, T = 16, 100
CH = ChannelSet.of_size(M)
SENSOR = SensorModel(p_d=0.95, p_fa=0.01)
EMIT = SensorAwareEmission(SENSOR)

#: a fixed insertion / deletion pattern: duplicate slots at 10 and 25, dropped hops at
#: 40, 60, 80 and 95 -- the drift goes 0 -> -1 -> -2 -> -1 -> 0 -> 1 -> 2
DUP_SLOTS = (10, 25)
SKIP_SLOTS = (40, 60, 80, 95)


def pattern_hop_index(n=T, dups=DUP_SLOTS, skips=SKIP_SLOTS) -> np.ndarray:
    steps = np.ones(n - 1, dtype=np.int64)
    steps[[s - 1 for s in dups]] = 0          # slot s repeats the previous hop
    steps[[s - 1 for s in skips]] = 2         # slot s jumps over one hop
    return np.concatenate([[0], np.cumsum(steps)])


def lcg_candidates(seed_max=256, horizon=T + 16):
    spec = HypothesisSpec("lcg", "lcg", "deterministic", grid={"seed_max": seed_max})
    return spec


def episode_lcg(seed, hop_index=None, jitter=None, sensor=SENSOR, rng_seed=5):
    rng = np.random.default_rng(rng_seed)
    return make_episode("lcg", CH, sensor, T, rng, gen_params={"seed": seed},
                        seed=rng_seed, jitter=jitter, hop_index=hop_index)


# ============================================================ 1. jitter model
def test_clean_jitter_is_the_default_path_draw_for_draw():
    a = episode_lcg(37)
    b = episode_lcg(37, jitter=JitterModel(sigma=0.0))
    assert a.hop_index is None and b.hop_index is None
    assert np.array_equal(a.true_channels, b.true_channels)
    assert [o.detections for o in a.observations] == [o.detections for o in b.observations]


def test_jittered_episode_is_the_generator_read_through_the_alignment():
    ep = episode_lcg(37, jitter=JitterModel(sigma=0.3, phase_max=2))
    assert np.array_equal(ep.true_channels, ep.generator_channels[ep.hop_index])
    steps = np.diff(ep.hop_index)
    assert steps.min() >= 0 and steps.max() >= 1       # duplicates and skips both occur
    assert (steps == 0).any() and (steps >= 2).any()
    assert 0 <= ep.hop_index[0] <= 3
    assert np.array_equal(ep.drift, ep.hop_index - np.arange(T))


def test_explicit_hop_index_imposes_the_pattern():
    hop = pattern_hop_index()
    ep = episode_lcg(37, hop_index=hop)
    assert np.array_equal(ep.hop_index, hop)
    assert ep.drift[-1] == len(SKIP_SLOTS) - len(DUP_SLOTS)
    with pytest.raises(ValueError):
        episode_lcg(37, hop_index=hop[:-1])             # wrong length


def test_jitter_strength_knob_is_monotone():
    rates = []
    for sigma in (0.05, 0.15, 0.3, 0.45):
        idx = JitterModel(sigma=sigma).hop_indices(20000, np.random.default_rng(0))
        steps = np.diff(idx)
        rates.append(float(np.mean(steps != 1)))
    assert rates == sorted(rates) and rates[0] < 0.1 < rates[-1]


def test_nominal_alignment_matches_the_induced_rates():
    nom = JitterModel(sigma=0.2).nominal_alignment(band=6)
    assert sum(p for _, p in nom.kernel) == pytest.approx(1.0)
    assert nom.p_ins == pytest.approx(nom.p_del, abs=0.02)
    assert 0.03 < nom.p_ins < 0.15
    assert JitterModel(sigma=0.0).nominal_alignment().kernel == ((0, 1.0),)


# ================================================ 2. zero jitter == synchronous
def sync_and_aligned(model, trajs):
    horizon = trajs.shape[1]
    return (DeterministicTrajectoryFilter(trajs, M),
            AlignedTrajectoryFilter(trajs, M, model),
            horizon)


@pytest.mark.parametrize("band", [0, 3, 6])
def test_zero_jitter_filter_equals_the_synchronous_filter(band):
    trajs = np.array([make_generator("lfsr", M, length=7, state=s).sequence(T + 8)
                      for s in range(1, 128)])
    sync, aligned, _ = sync_and_aligned(AlignmentModel.from_rates(0.0, 0.0, band=band), trajs)
    ep = episode_lcg(37)
    for o in ep.observations:
        e = EMIT.log_emission(o)
        a, b = sync.step(e), aligned.step(e)
        assert b.loglik == pytest.approx(a.loglik, abs=1e-9)
        assert np.allclose(b.predict_next, a.predict_next, atol=1e-9)


def test_zero_jitter_hypothesis_equals_the_deterministic_hypothesis():
    spec = lcg_candidates(64)
    det = build_hypothesis(spec, CH, T + 8)
    ali = build_hypothesis(HypothesisSpec(
        "lcg", "lcg", "aligned_deterministic", grid={"seed_max": 64},
        options={"p_ins": 0.0, "p_del": 0.0, "band": 4}), CH, T)
    assert isinstance(det, DeterministicHypothesis)
    assert isinstance(ali, AlignedDeterministicHypothesis)
    ep = episode_lcg(21)
    total_d = total_a = 0.0
    for o in ep.observations:
        e = EMIT.log_emission(o)
        total_d += det.step(e).loglik
        total_a += ali.step(e).loglik
    assert total_a == pytest.approx(total_d, abs=1e-8)
    assert ali.map_candidate() == det.map_candidate()


def test_zero_jitter_bank_equals_the_synchronous_bank():
    ch = ChannelSet.of_size(M)
    specs = default_bank_specs(M, lcg_seed_max=256)
    zero = AlignmentModel.from_rates(0.0, 0.0, band=4)
    sync_bank = build_bank(ch, T, SENSOR, specs)
    ali_bank = build_bank(ch, T, SENSOR, aligned_specs(specs, zero))
    ep = episode_lcg(11)
    r1, r2 = run_bank(sync_bank, ep), run_bank(ali_bank, ep)
    assert (r1.decision_label, r1.tau_stop) == (r2.decision_label, r2.tau_stop)
    assert np.allclose(sync_bank.cum_loglik, ali_bank.cum_loglik, atol=1e-8)


# ================================ 3. recovers a known generator under a fixed pattern
def test_recovers_the_generator_under_a_fixed_insertion_deletion_pattern():
    true_seed = 37
    sensor = SensorModel(p_d=0.98, p_fa=0.005)
    emit = SensorAwareEmission(sensor)
    ep = episode_lcg(true_seed, hop_index=pattern_hop_index(), sensor=sensor)
    spec_grid = {"seed_max": 256}
    sync = build_hypothesis(HypothesisSpec("lcg", "lcg", "deterministic", grid=spec_grid),
                            CH, T + 16)
    ali = build_hypothesis(HypothesisSpec(
        "lcg", "lcg", "aligned_deterministic", grid=spec_grid,
        options={"p_ins": 0.05, "p_del": 0.05, "band": 5}), CH, T)
    ll_sync = ll_ali = 0.0
    for o in ep.observations:
        e = emit.log_emission(o)
        ll_sync += sync.step(e).loglik
        ll_ali += ali.step(e).loglik
    # the right seed, and where the emitter ended up relative to the slot clock
    assert ali.candidate_labels[ali.map_candidate()] == ("lcg", true_seed)
    assert ali.map_drift() == int(ep.drift[-1]) == 2
    assert ali.candidate_posterior()[ali.map_candidate()] > 0.9
    # the rigid slot-by-slot product loses the generator; the alignment sum keeps it
    assert ll_ali - ll_sync > 30.0


def test_filter_tracks_the_drift_through_the_pattern():
    sensor = SensorModel(p_d=0.98, p_fa=0.005)
    emit = SensorAwareEmission(sensor)
    ep = episode_lcg(37, hop_index=pattern_hop_index(), sensor=sensor)
    trajs = np.array([make_generator("lcg", M, seed=s).sequence(T + 16) for s in range(256)])
    filt = AlignedTrajectoryFilter(trajs, M, AlignmentModel.from_rates(0.05, 0.05, band=5))
    hits = []
    for t, o in enumerate(ep.observations):
        filt.step(emit.log_emission(o))
        if t >= 20:                                       # after the first slip is resolved
            hits.append(filt.map_drift() == int(ep.drift[t]))
    assert np.mean(hits) > 0.85


# ============================================================== 4. the band bound
def test_lattice_never_holds_a_cell_outside_the_band():
    W = 3
    model = AlignmentModel.from_rates(0.1, 0.1, band=W)
    trajs = np.array([make_generator("lcg", M, seed=s).sequence(T + 16) for s in range(8)])
    filt = AlignedTrajectoryFilter(trajs, M, model)
    assert model.width == 2 * W + 1 and tuple(model.grid) == tuple(range(-W, W + 1))
    ep = episode_lcg(3, hop_index=pattern_hop_index(dups=(), skips=(20, 30, 40, 50, 60, 70)))
    for o in ep.observations:
        filt.step(EMIT.log_emission(o))
        assert filt.log_post.shape == (8, 2 * W + 1)
        assert filt.log_pred.shape == (8, 2 * W + 1)
        # probability is renormalised onto the band, never lost off it
        assert np.exp(filt.log_pred).sum() == pytest.approx(1.0, abs=1e-9)
    assert abs(filt.map_drift()) <= W


def test_transition_matrix_is_row_stochastic_and_banded():
    model = AlignmentModel(kernel=((-1, 0.1), (0, 0.7), (1, 0.15), (2, 0.05)), band=3)
    T_ = model.transition()
    assert T_.shape == (7, 7)
    assert np.allclose(T_.sum(axis=1), 1.0)
    for i in range(7):                                   # only moves of -1..+2 columns
        nonzero = np.nonzero(T_[i])[0]
        assert nonzero.min() >= max(0, i - 1) and nonzero.max() <= min(6, i + 2)
    assert T_[6, 6] > T_[3, 3]                           # top edge: the lost moves fold back


def test_a_drift_beyond_the_band_cannot_be_followed():
    # the true trajectory only, drifting +5: a band of 2 cannot explain the late slots
    sensor = SensorModel(p_d=0.98, p_fa=0.005)
    emit = SensorAwareEmission(sensor)
    hop = pattern_hop_index(dups=(), skips=(5, 10, 15, 20, 25))
    ep = episode_lcg(9, hop_index=hop, sensor=sensor)
    assert ep.drift.max() == 5
    traj = make_generator("lcg", M, seed=9).sequence(T + 16)[None, :]
    loge = np.array([emit.log_emission(o) for o in ep.observations])
    narrow = aligned_loglik(traj, loge, AlignmentModel.from_rates(0.05, 0.05, band=2), M)
    wide = aligned_loglik(traj, loge, AlignmentModel.from_rates(0.05, 0.05, band=8), M)
    assert wide - narrow > 20.0


def test_cost_is_linear_in_the_band():
    trajs = np.zeros((10, T + 16), dtype=np.int64)
    for band in (2, 4, 8):
        h = AlignedDeterministicHypothesis(
            "x", trajs, M, AlignmentModel.from_rates(0.05, 0.05, band=band))
        assert h.n_particles == 10 * (2 * band + 1)


def test_model_validation():
    with pytest.raises(ValueError):
        AlignmentModel.from_rates(0.7, 0.5)               # p_ins + p_del > 1
    with pytest.raises(ValueError):
        AlignmentModel(kernel=((0, 1.0),), band=2, phase_max=3)   # phase outside the band
    with pytest.raises(ValueError):
        AlignmentModel(kernel=((0, 0.0),))


# ================================================================ 5. drop-in use
def test_aligned_specs_only_swap_the_enumeration_experts():
    specs = default_bank_specs(M, lcg_seed_max=64)
    out = aligned_specs(specs, AlignmentModel.from_rates(0.05, 0.05, band=4))
    kinds = {s.label: s.kind for s in out}
    assert kinds == {"lfsr": "aligned_deterministic", "weak_seed": "aligned_deterministic",
                     "lcg": "aligned_deterministic", "markov": "markov"}
    assert [s.kind for s in specs].count("deterministic") == 3      # the input is not mutated


def test_aligned_bank_identifies_under_jitter_end_to_end():
    jm = JitterModel(sigma=0.2)
    specs = default_bank_specs(M, lcg_seed_max=256)
    bank = build_bank(CH, T, SENSOR, aligned_specs(specs, jm.nominal_alignment(band=6)))
    correct = 0
    for seed in range(6):
        rng = np.random.default_rng(100 + seed)
        ep = make_episode("lcg", CH, SENSOR, T, rng, gen_params={"seed": 5 + 37 * seed},
                          seed=seed, jitter=jm).set_target({"lfsr", "weak_seed", "lcg", "markov",
                                                           "unknown"})
        correct += run_bank(bank, ep).correct
    assert correct >= 5


def test_aligned_expert_plugs_into_the_fixed_share_mixture_unchanged():
    ali = build_hypothesis(HypothesisSpec(
        "lcg", "lcg", "aligned_deterministic", grid={"seed_max": 128},
        options={"p_ins": 0.05, "p_del": 0.05, "band": 4}), CH, T)
    mix = FixedShareMixture(CH, [ali, BarrageHypothesis("barrage", CH)], sensor=SENSOR)
    ep = episode_lcg(40, hop_index=pattern_hop_index(), sensor=SensorModel(0.98, 0.005))
    hits = []
    for t, o in enumerate(ep.observations[:-1]):
        mix.update(o)
        p = mix.predict()
        assert p.sum() == pytest.approx(1.0, abs=1e-9) and (p >= 0).all()
        hits.append(int(np.argmax(p)) == int(ep.true_channels[t + 1]))
    assert np.mean(hits[40:]) > 0.5 > 1.0 / M              # carries the prediction past the slips
    assert mix.dominant_label() == "lcg"

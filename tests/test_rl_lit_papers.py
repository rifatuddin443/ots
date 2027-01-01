"""Tests for the paper-parameterised RL schemes in :mod:`fhew.rl.lit_papers`."""

from __future__ import annotations

import numpy as np
import pytest

from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.rl import lit_papers as P
from fhew.rl.env import HopperPolicy
from fhew.rl.literature import rollout
from fhew.sensor import Detection, Observation


def _env(M):
    ch = ChannelSet.of_size(M)
    return ch, EffectModel(ch)


def _obs(t, c, M):
    return Observation(slot=t, detections=(Detection(slot=t, channel=c),), n_channels=M)


def test_registry_specs_are_the_papers_channel_counts():
    want = {"wah_dqn": 120, "wah_ql": 120, "haql": 60, "cheng_madrqn": 50, "grekhov_dqn": 16,
            "dpact_tsallis": 12, "cgsp_dqn": 10, "zhao_sarsa_mig": 5, "zhao_rcl": 8,
            "drlfhs": 3, "radar_qfh": 600}
    assert {k: s.M for k, s in P.PAPERS.items()} == want
    for s in P.PAPERS.values():
        ch, ef = _env(s.M)
        h, j = s.build(ch, ef, 0)
        assert isinstance(h, HopperPolicy) and s.citation and s.reported


def test_cheng_sweep_moves_2p5_channels_per_slot_and_5_wide():
    ch, ef = _env(50)
    j = P.ChengJammer(ch, ef, mode="sweep")
    lv0, lv1 = j.levels(0), j.levels(50)
    assert lv0.sum() == 5 and lv1.sum() == 5
    assert np.flatnonzero(lv1)[0] == 2


def test_cheng_hopper_stays_inside_its_afs_for_a_slot():
    ch, ef = _env(50)
    h = P.ChengMADRQNHopper(ch, seed=0)
    out = rollout(h, P.ChengJammer(ch, ef), ef, n_slots=500, episode=500,
                  rng=np.random.default_rng(0))
    blocks = out["channel"].reshape(10, 50)
    assert all(len(set(b.tolist())) <= 20 for b in blocks) and len(h.afs) == 20


def test_grekhov_jammer_literal_reading_follows_the_previous_channel():
    ch, ef = _env(16)
    j = P.GrekhovMarkovJammer(ch, ef, p_follow=1.0, seed=0)
    j.act(_obs(0, 3, 16))
    assert np.flatnonzero(j.act(_obs(1, 7, 16))).tolist() == [7]


def test_grekhov_dqn_beats_the_markov_jammer_in_the_paper_budget():
    ch, ef = _env(16)
    h = P.GrekhovDQNHopper(ch, seed=0)
    r = rollout(h, P.GrekhovMarkovJammer(ch, ef, seed=1), ef, n_slots=1500, episode=1500,
                rng=np.random.default_rng(0))
    assert 1 - r["denied"].mean() > 0.85           # paper: 0.97 cumulative by 1400


def test_dpact_random_jammer_hits_one_in_twelve():
    ch, ef = _env(12)
    h = P.DPactTsallisHopper(ch, seed=0)
    r = rollout(h, P.DPactJammer(ch, ef, kind="random", seed=1), ef, n_slots=6000,
                episode=6000, rng=np.random.default_rng(0))
    assert abs(r["denied"].mean() - 1 / 12) < 0.015
    assert np.isclose(h.next_policy().sum(), 1.0)


def test_zhao_period_return_is_the_paper_objective():
    J = np.zeros((5, 5))
    J[:, 0] = 1
    ch = np.array([0, 1, 1, 2, 2])
    # 4 successes, 1 failure, 2 hops: (4 - 1) * 100 - 2 * 20
    assert P._period_return(J, ch, 100.0, 20.0) == 260.0


def test_zhao_sarsa_migration_reaches_good_quality():
    ch, ef = _env(5)
    h, j = P.PAPERS["zhao_sarsa_mig"].build(ch, ef, 0)
    rollout(h, j, ef, n_slots=2500, episode=2500, rng=np.random.default_rng(0))
    assert np.mean(h.good) > 0.85 and h.trainings > 0


def test_rcl_reuses_a_stored_task_when_a_pattern_recurs():
    ch, ef = _env(8)
    h, j = P.PAPERS["zhao_rcl"].build(ch, ef, 0)
    rollout(h, j, ef, n_slots=8 * 30 * 6, episode=8 * 30 * 6, rng=np.random.default_rng(0))
    assert len(h.tasks) == 3 and h.trainings == 3


def test_drlfhs_sequence_meets_the_lempel_bound():
    s = P.search_optimal_fhs(3, 16, seed=0)
    assert P.hamming_autocorr(s) == P.lempel_bound(3, 16) == 5


def test_radar_qfh_never_stays_after_a_jammed_pulse():
    ch, _ = _env(600)
    h = P.RadarQFHHopper(ch, seed=0)
    assert np.all(np.isinf(h.Q[0, :, 1])) and np.all(np.isinf(h.Q[599, :, 1]))
    assert 0.0 < P.RadarSweepJammer.p_detect(5000.0) < P.RadarSweepJammer.p_detect(8000.0) <= 1


def test_radar_reproduces_the_case_ordering():
    ch, ef = _env(600)
    hops = {}
    for case, (mj, mi) in {"1": (15, 15), "2": (10, 15)}.items():
        h = P.RadarQFHHopper(ch, seed=0)
        j = P.RadarSweepJammer(ch, ef, M_jam=mj, M_int=mi, target=h, seed=1)
        rollout(h, j, ef, n_slots=60 * 600, episode=600, rng=np.random.default_rng(0))
        h.hops = 0
        rollout(h, j, ef, n_slots=5 * 600, episode=600, rng=np.random.default_rng(1))
        hops[case] = h.hops / 5
    assert hops["2"] < hops["1"]                   # weaker jamming, fewer hops (Fig. 6b)


@pytest.mark.parametrize("aux", [True, False])
def test_cgsp_hopper_runs_and_learns_against_the_sweep(aux):
    ch, ef = _env(10)
    h = P.CGSPDQNHopper(ch, aux=aux, seed=0)
    r = rollout(h, P.CGSPJammer(ch, ef, mode="comb"), ef, n_slots=3000, episode=100,
                rng=np.random.default_rng(0))
    assert r["denied"][-500:].mean() < r["denied"][:300].mean()


def test_ddpg_predictor_learns_a_slow_periodic_hopper():
    from fhew.sensor import SensorModel
    ch, _ = _env(16)
    pat = np.random.default_rng(3).integers(16, size=12)
    truth = np.repeat(np.tile(pat, 150), 4)
    p = P.DDPGPredictor(16, seed=0)
    sensor = SensorModel(1.0, 0.0)
    hits = []
    for t, c in enumerate(truth):
        hits.append(int(np.argmax(p.predict()) == c))
        p.observe(sensor.observe([int(c)], ch, np.random.default_rng(t), start_slot=t)[0])
    assert np.mean(hits[-2000:]) > 0.6


def test_surrogate_jammer_respects_the_tone_budget():
    ch, ef = _env(16)
    j = P.SurrogateDQNJammer(ch, ef, n_tones=3, seed=0)
    for t in range(50):
        pw = j.act(_obs(t, t % 16, 16))
        assert (pw > 0).sum() == 3

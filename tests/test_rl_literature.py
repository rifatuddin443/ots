"""Tests for the published RL hoppers, their environments and the RL jammers/predictors."""

from __future__ import annotations

import numpy as np
import pytest

from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.rl import literature as L
from fhew.rl.env import EngagementEnv, HopperObs, ScriptedJammer, run_engagement
from fhew.sensor import SensorModel


@pytest.fixture
def setup():
    ch = ChannelSet.of_size(16)
    sensor = SensorModel(0.95, 0.01)
    effect = EffectModel(ch)
    env = EngagementEnv(ch, sensor, effect, window=90)
    return ch, sensor, effect, env


def _obs(t, denied, last, effect=None, mask=None):
    return HopperObs(slot=t, denied=denied, effect_on_self=float(denied if effect is None
                                                                 else effect),
                     last_channel=last, jammed_mask=mask)


# ------------------------------------------------------------------ environments
def test_qi_jammer_sweep_covers_every_channel_once_per_cycle(setup):
    ch, _, effect, _ = setup
    jam = L.QiBlockingJammer(ch, effect, t_cycle=3, T=9, barrage_frac=0.0, seed=1)
    for c0 in range(0, 9, 3):
        hits = sum(jam.jammed(c0 + k).astype(int) for k in range(3))
        assert np.all(hits == 1)                     # eq. (1): once per sweep cycle
        assert all(jam.jammed(c0 + k).sum() in (5, 6) for k in range(3))   # m = N / t_cycle


def test_qi_jammer_fixed_pattern_recurs_and_band_is_always_jammed(setup):
    ch, _, effect, _ = setup
    jam = L.QiBlockingJammer(ch, effect, t_cycle=3, T=9, seed=2)
    assert len(jam.band) == 2 and jam.band.max() == 15
    jam.reset()
    lv = [jam.act(None) > 0 for _ in range(27)]
    for t in range(18):
        assert np.array_equal(lv[t], lv[t + 9])      # the T-slot matrix recurs
    assert all(m[jam.band].all() for m in lv)
    jam.reseed(np.random.default_rng(99))            # a fixed pattern ignores new keys
    jam.reset()
    assert np.array_equal(jam.act(None) > 0, lv[0])


def test_qi_jammer_redraw_variant_changes_between_periods(setup):
    ch, _, effect, _ = setup
    jam = L.QiBlockingJammer(ch, effect, t_cycle=3, T=9, fixed=False, seed=3)
    jam.reseed(np.random.default_rng(5))
    jam.reset()
    lv = [jam.act(None) > 0 for _ in range(27)]
    assert any(not np.array_equal(lv[t], lv[t + 9]) for t in range(9))


def test_zhang_jammer_graded_levels(setup):
    ch, _, effect, _ = setup
    jam = L.ZhangComplexJammer(ch, effect, seed=0)
    lv = jam.levels(3)
    assert set(np.round(np.unique(lv), 2)) <= {0.0, 0.9, 1.2, 1.4}
    assert (lv >= 1.0).any() and ((lv > 0) & (lv < 1.0)).any()   # denies and degrades


def test_markov_jammer_targets_learned_successor(setup):
    ch, _, effect, _ = setup
    perfect = SensorModel(1.0, 0.0)
    jam = L.MarkovPredictiveJammer(ch, effect, n_tones=1)
    seq = [3, 7] * 20
    for t, c in enumerate(seq):
        power = jam.act(perfect.observe([c], ch, np.random.default_rng(t))[0])
    assert int(np.argmax(power)) == 3                # after 7 comes 3


# ------------------------------------------------------------------ WAH-QL / DQN
def test_wah_reward_is_equation_4():
    c = L.WAHConfig()
    assert c.reward(jammed=False, hopped=False) == 100
    assert c.reward(jammed=False, hopped=True) == 90
    assert c.reward(jammed=True, hopped=False) == 0
    assert c.reward(jammed=True, hopped=True) == -10


def test_wah_ql_initial_q_follows_the_paper_text(setup):
    ch = setup[0]
    h = L.WAHQLHopper(ch, seed=0)
    assert h.Q.shape == (9 * 2 * 16, 16)
    s = 2 * 5                                      # t=0, n=5, not jammed
    assert h.Q[s, 5] == -10 and np.all(np.delete(h.Q[s], 5) == 0)
    old = L.WAHQLHopper(ch, seed=0, cfg=L.WAHConfig(init_stay_penalty=False))
    assert old.Q[s, 5] == 0 and np.all(np.delete(old.Q[s], 5) == -10)


def test_wah_ql_learns_to_leave_a_static_jammed_channel(setup):
    ch, _, effect, env = setup
    jam = ScriptedJammer(ch, effect, 100.0, mode="static", static_channels=tuple(range(12)))
    h = L.WAHQLHopper(ch, seed=1)
    L.train_hopper(h, jam, env, n_slots=9 * 1500, episode=9, rng=np.random.default_rng(0))
    rec = run_engagement(h, jam, env, np.random.default_rng(1))
    assert rec.denied_frac() < 0.4                   # 12 of 16 jammed: uniform gives 0.75


def test_wah_dqn_beats_the_fixed_qi_pattern(setup):
    ch, _, effect, env = setup
    jam = L.QiBlockingJammer(ch, effect, seed=4)
    h = L.WAHDQNHopper(ch, seed=4)
    L.train_hopper(h, jam, env, n_slots=9 * 2500, episode=9, rng=np.random.default_rng(2))
    rec = run_engagement(h, jam, env, np.random.default_rng(3))
    assert rec.denied_frac() < 0.2                   # a random channel is denied ~0.42


# ----------------------------------------------------------- HAQL family
def test_zhang_state_and_action_spaces_are_the_papers():
    cfg = L.ZhangConfig()
    assert int(np.prod(cfg.dims)) == 2048
    sol = L.ZhangQSolver(cfg, "haql")
    assert sol.nA == 24 and sol.next.shape == (2048, 24)


def test_zhang_solvers_find_a_near_optimal_energy_efficiency():
    cfg = L.ZhangConfig(i_max=20_000)
    rng = np.random.default_rng(0)
    seq = rng.integers(0, 60, size=(cfg.n_sequences, 4096))
    model = L.ZhangEEModel(cfg, 60, seq)
    jam = L.zhang_waterfall(1, 60, cfg.T, rng=rng)
    phi = model.table(jam, rng.exponential(1.0, cfg.T))
    for kind in ("haql", "sarsa", "eps_ql"):
        s, _ = L.ZhangQSolver(cfg, kind).solve(phi, np.random.default_rng(1))
        assert phi[s] >= 0.95 * phi.max()


def test_haql_exploration_switches_at_beta():
    cfg = L.ZhangConfig()
    sol = L.ZhangQSolver(cfg, "haql")
    Q = np.zeros((sol.nS, sol.nA))
    Q[:, 7] = 5.0
    nA = np.zeros(sol.nA)
    rs = np.zeros(sol.nA)
    u = np.array([0.5, 0.0])
    picks = [sol._pick(Q, 0, 0, u, np.array([3, 0]), rs, nA, cfg.i_max) for _ in range(5)]
    assert picks == [3] * 5                                   # eps' ~ 0: random action
    picks = [sol._pick(Q, 0, 10_000, u, np.array([3, 0]), rs, nA, cfg.i_max) for _ in range(5)]
    assert picks == [7] * 5                                   # eps' ~ 1: greedy


def test_param_hopper_hops_on_the_chosen_grid(setup):
    ch = ChannelSet.of_size(60)
    effect = EffectModel(ch)
    h = L.ParamQHopper(ch, kind="haql", seed=0, cfg=L.ZhangConfig(i_max=2000))
    jam = L.ZhangComplexJammer(ch, effect)
    out = L.rollout(h, jam, effect, n_slots=200, episode=200, rng=np.random.default_rng(0))
    assert len(out["channel"]) == 200 and np.isclose(h.last_dist.sum(), 1.0)


# ----------------------------------------------------------------- AFS / block / bandit
def test_afs_hops_only_inside_the_chosen_set(setup):
    ch, _, effect, env = setup
    h = L.AFSDRQNHopper(ch, K=4, epoch=10, seed=0)
    rec = run_engagement(h, L.ZhangComplexJammer(ch, effect), env, np.random.default_rng(0))
    for e in range(0, 90, 10):
        assert len(set(rec.true_channel[e:e + 10].tolist())) <= 4
    assert np.isclose(h.last_dist.max(), 0.25)


def test_block_shift_is_uniform_to_an_observer(setup):
    ch, _, effect, env = setup
    h = L.BlockShiftedRLHopper(ch, seed=0)
    env2 = EngagementEnv(ch, env.sensor, effect, window=4000)
    rec = run_engagement(h, L.QiBlockingJammer(ch, effect), env2, np.random.default_rng(0))
    freq = np.bincount(rec.true_channel, minlength=16) / len(rec.true_channel)
    assert freq.max() < 0.1                           # looks uniform without the key


def test_tsallis_weights_avoid_a_jammed_channel(setup):
    ch = setup[0]
    h = L.TsallisINFHopper(ch, seed=0)
    for t in range(400):
        a = h.act(None if t == 0 else _obs(t, h.a == 0, h.a))
    assert np.isclose(h.p.sum(), 1.0)
    assert h.p[0] < 1.0 / 16


# ------------------------------------------------------------ RL predictors
def test_rl_q_predictor_learns_a_cycle():
    M = 8
    pred = L.RLPredictor(M, kind="q", eps=0.05, seed=0)
    s = SensorModel(1.0, 0.0)
    ch = ChannelSet.of_size(M)
    seq = [0, 3, 5, 1] * 100
    obs = s.observe(seq, ch, np.random.default_rng(0))
    hits = []
    for t, o in enumerate(obs[:-1]):
        pred.observe(o)
        hits.append(int(np.argmax(pred.predict()) == seq[t + 1]))
    assert np.mean(hits[-100:]) > 0.9


def test_rl_jammers_run_and_respect_tone_count(setup):
    ch, _, effect, env = setup
    for J in (L.QLearningJammer, L.DQNJammer):
        jam = J(ch, effect, n_tones=3, seed=0)
        h = L.WAHQLHopper(ch, seed=0)
        rec = run_engagement(h, jam, env, np.random.default_rng(0))
        assert rec.n_tones.max() <= 3
        assert 0.0 <= rec.denied_frac() <= 1.0


def test_registry_covers_every_hopper_and_home(setup):
    ch, _, effect, _ = setup
    for name, (fac, home, cite) in L.HOPPERS.items():
        h = fac(ch, 0)
        assert isinstance(h, L.HopperPolicy) and cite
        L.home_jammer(home, ch, effect)

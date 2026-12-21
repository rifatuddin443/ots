"""Exact DP allocation reference and the learned MLP allocator head."""

from itertools import product

import numpy as np
import pytest

from fhew.allocator import (
    AllocationController,
    EffectModel,
    MLPAllocator,
    exact_dp,
    expected_effect,
    greedy_knapsack,
    water_filling,
)
from fhew.channels import ChannelSet


def test_dp_matches_brute_force():
    rng = np.random.default_rng(0)
    ch = ChannelSet.of_size(4)
    Q, B = 8, 2.4
    for _ in range(15):
        p = rng.dirichlet(np.ones(4))
        eff = EffectModel(ch, gain=np.exp(rng.normal(0, 0.3, 4)))
        for cap in (None, 1, 2):
            best = max(expected_effect(p, np.array(q) * B / Q, eff)
                       for q in product(range(Q + 1), repeat=4)
                       if sum(q) <= Q and (cap is None or sum(x > 0 for x in q) <= cap))
            x = exact_dp(p, eff, B, grid=Q, max_tones=cap)
            assert expected_effect(p, x, eff) == pytest.approx(best, abs=1e-12)


def test_dp_feasible_and_dominates_greedy():
    rng = np.random.default_rng(1)
    ch = ChannelSet.of_size(16)
    for _ in range(40):
        p, gain, budget, cap = MLPAllocator.random_instance(rng)
        eff = EffectModel(ch, gain=gain)
        x = exact_dp(p, eff, budget, max_tones=cap, grid=240)
        assert x.sum() <= budget + 1e-9 and (x >= 0).all()
        assert cap is None or (x > 0).sum() <= cap
        jg = expected_effect(p, greedy_knapsack(p, eff, budget, max_tones=cap), eff)
        assert expected_effect(p, x, eff) >= jg - 0.01      # grid tolerance only


def test_dp_respects_blacklisted_channels():
    ch = ChannelSet(size=6, blacklist=(0, 1))
    eff = EffectModel(ch)
    p = np.array([0.5, 0.3, 0.1, 0.05, 0.03, 0.02])
    x = exact_dp(p, eff, 3.0)
    assert x[0] == 0 and x[1] == 0 and x.sum() > 0


def test_mlp_head_is_feasible_and_beats_water_filling():
    rng = np.random.default_rng(2)
    ch = ChannelSet.of_size(16)
    head = MLPAllocator(hidden=32, seed=0)
    info = head.fit(n_instances=400, imitation_steps=250, effect_steps=150, batch=64,
                    grid=40)
    assert info["n_params"] > 0
    r_mlp, r_wf = [], []
    for _ in range(60):
        p, gain, budget, cap = MLPAllocator.random_instance(rng)
        eff = EffectModel(ch, gain=gain)
        x = head(p, eff, budget, max_tones=cap)
        assert x.sum() <= budget * (1 + 1e-9) and (x >= 0).all()
        assert cap is None or (x > 0).sum() <= cap
        jd = expected_effect(p, exact_dp(p, eff, budget, max_tones=cap, grid=60), eff)
        r_mlp.append(expected_effect(p, x, eff) / jd)
        r_wf.append(expected_effect(p, water_filling(p, eff, budget), eff) / jd)
    assert np.mean(r_mlp) > np.mean(r_wf) + 0.2


def test_mlp_state_roundtrip():
    a, b = MLPAllocator(hidden=16, seed=0), MLPAllocator(hidden=16, seed=9)
    b.load_state_dict(a.state_dict())
    p = np.random.default_rng(0).dirichlet(np.ones(16))
    eff = EffectModel(ChannelSet.of_size(16))
    assert np.allclose(a(p, eff, 3.0), b(p, eff, 3.0))


def test_controller_accepts_exact_dp():
    ch = ChannelSet.of_size(16)
    ctrl = AllocationController(EffectModel(ch), 3.0, allocator="exact_dp", max_tones=3)
    p = np.zeros(16)
    p[[2, 5]] = [0.7, 0.3]
    power, mode = ctrl.allocate(p)
    assert mode == "predictive" and power[2] > 0 and (power > 0).sum() <= 3

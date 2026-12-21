"""The DQN hopper, the reactive refit variant and the learned-hopper generators."""

import numpy as np
import pytest

from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.evasion import JammingFeedback
from fhew.generators import make_generator
from fhew.rl.dqn import (DQNConfig, DQNHopperAgent, ReactiveRefitHopper,
                         pretrained_hopper, train_dqn_hopper)
from fhew.rl.env import EngagementEnv, HopperObs, ScriptedJammer, run_engagement
from fhew.sensor import SensorModel

M = 16
CH = ChannelSet.of_size(M)
EFF = EffectModel(CH)
ENV = EngagementEnv(CH, SensorModel(0.95, 0.01), EFF, window=60)


def _static():
    return ScriptedJammer(CH, EFF, 3.0, mode="static", static_channels=(0, 1, 2))


def test_dqn_learns_to_avoid_a_static_jammer():
    agent = train_dqn_hopper(_static, CH, ENV, n_episodes=40, seed=0,
                             cfg=DQNConfig(eps_decay_steps=1500, warmup=128))
    assert agent.n_updates > 100 and len(agent.buf) > 1000
    frozen = agent.freeze()
    esc = [run_engagement(frozen, _static(), ENV, np.random.default_rng(s)).hopper_payoff()
           for s in range(5)]
    assert np.mean(esc) > 0.93            # a uniform hopper escapes only 13/16 = 0.81


def test_terminal_transition_and_frozen_agent_does_not_learn():
    agent = DQNHopperAgent(CH, training=True, seed=1)
    run_engagement(agent, _static(), ENV, np.random.default_rng(0))
    agent.end_episode()
    assert agent.buf[-1][4] is True       # the final transition is terminal
    frozen = agent.freeze()
    run_engagement(frozen, _static(), ENV, np.random.default_rng(1))
    assert len(frozen.buf) == 0 and frozen.n_updates == 0


def test_reactive_hopper_refits_when_jammed_and_freezes_after():
    base = DQNHopperAgent(CH, seed=2)
    h = ReactiveRefitHopper(CH, base=base, refit_threshold=0.3, rng=np.random.default_rng(0))
    h.reset()
    last = h.act(None)
    for t in range(8):                     # sustained denial -> learning switches on
        h.observe_reward(0.0)
        last = h.act(HopperObs(slot=t, denied=True, effect_on_self=1.0, last_channel=last))
    assert h.training and h.refits == 1
    for t in range(8, 40):                 # escape -> it freezes again
        h.observe_reward(1.0)
        last = h.act(HopperObs(slot=t, denied=False, effect_on_self=0.0, last_channel=last))
    assert not h.training and h.refit_slots > 0
    h.reset()                              # each engagement restarts from the base weights
    assert h.refits == 0
    for (k, a), (_, b) in zip(sorted(h.q.state_dict().items()),
                              sorted(base.q.state_dict().items())):
        assert np.allclose(a, b), k


@pytest.mark.parametrize("name", ["rl_dqn_hopper", "rl_ppo_hopper", "rl_reactive_hopper"])
def test_learned_hopper_generators(name):
    g = make_generator(name, M, rng=np.random.default_rng(3))
    seq = g.sequence(30)                   # open loop (plain Generator contract)
    assert seq.min() >= 0 and seq.max() < M
    g.reset()
    c = g.next_channel(None)
    for t in range(10):                    # closed loop with jamming feedback
        jm = np.zeros(M, dtype=bool)
        jm[c] = True
        c = g.next_channel(JammingFeedback(slot=t, effect_on_self=1.0, denied=True,
                                           jammed_mask=jm))
        assert 0 <= c < M
    assert pretrained_hopper("dqn", M) is pretrained_hopper("dqn", M)     # cached

"""The published-protocol experts and the leave-one-protocol-out apparatus (exp55)."""

import numpy as np
import pytest

from fhew.channels import ChannelSet
from fhew.sensor import Detection, Observation, SensorModel
from experiments import lorawan_loed as L
from experiments import protocol_experts as P


def _stream(true, M):
    return [Observation(t, (Detection(t, int(c)),) if c >= 0 else (), M) for t, c in enumerate(true)]


def test_channel_predictor_accepts_extra_experts():
    from fhew.predict import ChannelPredictor
    from fhew.experts import ContextMixingHypothesis

    ch = ChannelSet.of_size(8)
    extra = ContextMixingHypothesis("extra_ctx", ch, max_order=2)
    pred = ChannelPredictor(ch, SensorModel(p_d=1.0, p_fa=0.0), extra_experts=[extra])
    assert "extra_ctx" in pred.expert_weights()


@pytest.mark.skipif(L._numba is None, reason="the protocol-state search needs numba to be quick")
def test_loramac_expert_leave_one_out_recovers_and_ablates():
    M = 8
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(p_d=0.85, p_fa=0.0)
    from fhew.config import prediction_expert_specs

    specs = [s for s in prediction_expert_specs(M) if s.family not in ("lfsr", "filtered_lfsr")]
    s0 = int(np.random.default_rng(0).integers(0, 2 ** 32))
    W = 320
    heard = np.sort(np.random.default_rng(1).choice(W, 270, replace=False))
    true = np.full(W, -1)
    true[heard] = L.loramac_sequence(s0, M, heard)
    obs = _stream(true, M)

    loo = P.leave_one_out(ch, sensor, specs, P.loramac_expert(ch, fit_n=40), true, obs)
    # the protocol expert recovers the rule and predicts it exactly; removing it drops
    # prediction to the rule-blind universal number. That gap is the no-leakage proof.
    assert loo.with_expert >= 0.95
    assert loo.without_expert < 0.6
    assert loo.protocol_weight > 0.5

    # on an emitter the protocol does not match, the expert finds nothing and is harmless.
    rand = np.random.default_rng(2).integers(0, M, W)
    loo2 = P.leave_one_out(ch, sensor, specs, P.loramac_expert(ch, fit_n=40), rand, _stream(rand, M))
    assert abs(loo2.with_expert - loo2.without_expert) < 0.1

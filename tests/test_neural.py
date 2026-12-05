"""The neural next-hop expert: models, pretraining, and its place in the mixture."""

import numpy as np
import pytest

from fhew import nn
from fhew import neural as N
from fhew.channels import ChannelSet
from fhew.config import prediction_expert_specs
from fhew.experts import HypothesisSpec, NeuralPredictorHypothesis, build_hypothesis
from fhew.generators import make_generator
from fhew.predict import ChannelPredictor, predict_over_episode
from fhew.sensor import Detection, Observation, SensorModel

M = 8
SMALL = {"gru": {"hidden": 24},
         "transformer": {"d_model": 16, "layers": 1, "heads": 2, "ff": 32, "window": 24},
         "mamba2": {"d_model": 16, "layers": 1, "heads": 2, "d_state": 4, "expand": 1}}


def _obs(slot, chans, m=M):
    return Observation(slot=slot, detections=tuple(Detection(slot, c) for c in chans),
                       n_channels=m)


@pytest.mark.parametrize("p_fa", [0.0, 0.02])
def test_mask_recovered_exactly_from_emission(p_fa):
    sensor = SensorModel(p_d=0.85, p_fa=p_fa)
    for chans in [(), (3,), (1, 5, 6)]:
        mask = N.mask_from_log_emission(sensor.emission_loglikelihood(_obs(0, chans)))
        assert set(np.flatnonzero(mask)) == set(chans)


@pytest.mark.parametrize("arch", N.ARCHS)
def test_streaming_inference_matches_full_forward(arch):
    net = N.build_net(arch, M, seed=3, **SMALL[arch])
    x = N.batch_features(np.random.default_rng(0).random((1, 15, M)) < 0.2)
    with nn.no_grad():
        full, _ = net.forward(nn.Tensor(x))
    st, outs = net.init_state(), []
    for t in range(15):
        st, lg = net.step(st, x[0, t])
        outs.append(lg)
    assert np.allclose(full.data[0], np.array(outs), atol=1e-5)


def test_pretraining_learns_an_in_context_rule():
    cfg = N.PretrainConfig(arch="gru", n_channels=M, families=("arithmetic",),
                           n_per_family=40, gen_len=48, seq_len=32, steps=250,
                           batch=32, lr=1e-2, model_kw={"hidden": 32})
    net, info = N.pretrain(cfg)
    seqs, _ = N.library_sequences(("arithmetic",), M, 16, 32, seed=5)
    ll = N.evaluate_logloss(net, seqs, M, p_d=0.95, p_fa=0.0)
    assert info["final_loss"] < np.log(M)
    assert ll < np.log(M) - 0.5          # well below the no-skill floor


def test_cache_returns_one_network_and_survives_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("FHEW_MODEL_DIR", str(tmp_path))
    kw = dict(steps=3, n_per_family=2, families=("lfsr",), model_kw={"hidden": 8})
    a = N.pretrained("gru", M, **kw)
    assert N.pretrained("gru", M, **kw) is a
    N._CACHE.clear()
    b = N.pretrained("gru", M, **kw)                 # reloaded from disk, not retrained
    assert list(tmp_path.glob("*.npz"))
    for (ka, va), (kb, vb) in zip(sorted(a.state_dict().items()), sorted(b.state_dict().items())):
        assert ka == kb and np.allclose(va, vb)


@pytest.mark.parametrize("arch", N.ARCHS)
def test_neural_expert_runs_inside_the_untouched_mixture(arch):
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(p_d=0.9, p_fa=0.02)
    net = N.build_net(arch, M, seed=0, **SMALL[arch])
    specs = [HypothesisSpec("context_mixing", "markov", "context_mixing"),
             HypothesisSpec("neural", "any", "neural", options={"net": net}),
             HypothesisSpec("barrage", "none", "barrage")]
    pred = ChannelPredictor(ch, sensor, specs=specs)
    rng = np.random.default_rng(1)
    true = make_generator("arithmetic", M, rng=rng).sequence(40)
    score = predict_over_episode(pred, true, sensor.observe(true, ch, rng))
    assert score.n_slots == 39 and np.isfinite(score.logloss)
    p = pred.predict_next()
    assert np.isclose(p.sum(), 1.0) and (p > 0).all()
    assert set(pred.expert_weights()) == {"context_mixing", "neural", "barrage"}
    pred.mixture.forget(0.0)                          # regime-switch hook works
    assert np.allclose(pred.predict_next(), ch.uniform())


def test_hypothesis_floor_and_channel_count_check():
    ch = ChannelSet.of_size(M)
    net = N.build_net("gru", M, seed=0, hidden=8)
    h = build_hypothesis(HypothesisSpec("n", "any", "neural",
                                        options={"net": net, "floor": 0.2}), ch, 10)
    assert isinstance(h, NeuralPredictorHypothesis)
    h.step(SensorModel(0.9, 0.01).emission_loglikelihood(_obs(0, (2,))))
    h.observe_clean(2)
    assert h.predict_next().min() >= 0.2 / M - 1e-12
    with pytest.raises(ValueError):
        NeuralPredictorHypothesis("n", ChannelSet.of_size(M + 1), net=net)


def test_prediction_specs_opt_in():
    labels = [s.label for s in prediction_expert_specs(16)]
    assert "neural" not in labels
    specs = prediction_expert_specs(16, neural="mamba2", neural_pretrain={"steps": 5})
    neural = [s for s in specs if s.label == "neural"][0]
    assert neural.options["arch"] == "mamba2" and neural.options["pretrain"] == {"steps": 5}


def test_transformer_streams_past_its_window_on_trained_positions():
    net = N.build_net("transformer", M, seed=4, **SMALL["transformer"])     # window 24
    x = N.batch_features(np.random.default_rng(1).random((1, 40, M)) < 0.2)
    st = net.init_state()
    for t in range(40):
        st, lg = net.step(st, x[0, t])
    assert len(st) == net.window - 1     # never reads the untrained last position
    with nn.no_grad():
        ref, _ = net.forward(nn.Tensor(x[:, 40 - (net.window - 1):]))
    assert np.allclose(ref.data[0, -1], lg, atol=1e-5)


def test_held_out_families_are_not_contained_in_pretraining():
    """No pretraining family may contain a held-out family as a parameter instance."""
    from fhew import neural as N
    held = set(N.HELD_OUT_FAMILIES)
    assert not held & set(N.PRETRAIN_FAMILIES)
    # the families whose parameter space includes the lag-2 Fibonacci rule are out
    for fam in ("linear_rec", "nonlinear_rec", "hybrid_switch"):
        assert fam not in N.PRETRAIN_FAMILIES
    # the held-out quadratic generator is the truncated one, not a period-M table
    assert "quadratic_cg_trunc" in held and "quadratic_cg" not in held


def test_quadratic_cg_params_vary_and_truncated_variant_is_not_order_one():
    import numpy as np
    from fhew.generators import make_generator
    rng = np.random.default_rng(0)
    params = {tuple(make_generator("quadratic_cg", 16, rng=rng).describe()[k]
                    for k in "abc") for _ in range(20)}
    assert len(params) > 5                       # not one fixed 16-cycle any more
    g = make_generator("quadratic_cg_trunc", 16, rng=rng)
    seq = g.sequence(600)
    # the same channel is followed by different next channels: no order-1 map
    nxt = {}
    for a, b in zip(seq[:-1], seq[1:]):
        nxt.setdefault(int(a), set()).add(int(b))
    assert max(len(v) for v in nxt.values()) > 3


def test_quadratic_cg_never_draws_an_affine_lcg_instance():
    # a with 2a = 0 (mod m) makes a x^2 = a x (mod m): the "quadratic" map is an LCG
    # (a = 0, or a = m/2 since x(x-1) is even), so it is excluded from random draws.
    import numpy as np
    from fhew.generators import QuadraticCongruentialGenerator as Q
    for m in (8, 16, 64, 128, 4096):
        rng = np.random.default_rng(1)
        for _ in range(200):
            a, b, c = Q.full_period_params(m, rng)
            assert not Q.is_affine(a, m)
            assert Q._period(a, b, c, m) == m
    # the excluded case really is affine: x^2 * m/2 = x * m/2 (mod m) for every x
    m = 16
    assert Q.is_affine(0, m) and Q.is_affine(m // 2, m)
    assert all((m // 2) * x * x % m == (m // 2) * x % m for x in range(m))
    assert not Q.is_affine(2, m)

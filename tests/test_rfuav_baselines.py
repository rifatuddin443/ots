"""The literature's hop predictors re-implemented for exp44 (TCN, CNN + attention, BLE)."""

import numpy as np
import pytest

from experiments import rfuav_baselines as B
from fhew.sensor import Detection, Observation


def _masks(seq, M):
    m = np.zeros((len(seq), M))
    for t, c in enumerate(seq):
        if c >= 0:
            m[t, c] = 1
    return m


def _obs(seq, M):
    return [Observation(slot=i, n_channels=M, detections=(Detection(i, int(c)),) if c >= 0
                        else ()) for i, c in enumerate(seq)]


def test_inputs_see_only_the_past():
    M, seq = 6, np.array([1, 4, -1, 2, 5, 0, 3])
    m = _masks(seq, M)
    w = B.windows(m, np.array([0, 3]), 4)
    assert w.shape == (2, 4, M + 1)
    np.testing.assert_array_equal(w[0, :3], 0)                 # padding before slot 0
    np.testing.assert_array_equal(w[1, :, :M].argmax(1)[[0, 1, 3]], [1, 4, 2])
    assert w[1, 2, M] == 1                                      # slot 2 was empty
    pri = B.hop_prior(m, np.array([3, 6]), 3)
    np.testing.assert_array_equal(pri, [[1, 4, 2], [5, 0, 3]])


@pytest.mark.parametrize("name", list(B.MODELS))
def test_networks_are_causal(name):
    M, W, K = 5, 32, 16
    rng = np.random.default_rng(0)
    net = B.MODELS[name](M, rng)
    m = (rng.random((60, M)) < 0.3).astype(float)
    ends = np.array([40])
    base = B.predict(net, B.windows(m, ends, W), B.hop_prior(m, ends, K))
    m2 = m.copy()
    m2[41:] = 1 - m2[41:]                                       # change only the future
    after = B.predict(net, B.windows(m2, ends, W), B.hop_prior(m2, ends, K))
    np.testing.assert_allclose(base, after)
    assert base.shape == (1, M)


def test_split_keeps_test_targets_out_of_training():
    true = np.arange(100) % 7
    sp = B.make_split({"a": _masks(true, 7), "b": _masks(true, 7)}, true)
    last_train = max(int(e.max()) for _, e, _ in sp.train + sp.val) + 1
    first_test = min(int(e.min()) for _, e, _ in sp.test.values()) + 1
    assert last_train < first_test == 50
    assert set(sp.test) == {"a", "b"}


@pytest.mark.parametrize("name", list(B.MODELS))
def test_networks_learn_a_fixed_hop_table(name):
    M = 8
    table = np.array([3, 1, 4, 0, 6, 2, 7, 5])
    true = np.tile(table, 30)
    sp = B.make_split({"captured": _masks(true, M)}, true)
    out = B.evaluate_trained(name, sp, true, seeds=(0,), steps=150, pretrain_steps=60)
    assert out["sensors"]["captured"]["top1"] > 0.95


def test_delay_vectors_are_the_phase_space_embedding():
    M, seq = 5, np.array([1, 4, -1, 2, 0, 3])
    win = B.windows(_masks(seq, M), np.array([5]), 6)
    v = B.delay_vectors(win, M, m=3, tau=1)[0]                  # (T, 2m)
    np.testing.assert_allclose(v[5], [3 / 4, 1, 0 / 4, 1, 2 / 4, 1])
    np.testing.assert_allclose(v[3, 2:4], [0, 0])               # slot 2 was empty
    np.testing.assert_allclose(v[0, 2:], 0)                     # nothing before slot 0


def test_cnn_lstm_pretraining_uses_only_simulated_hoppers():
    state, fams = B.pretrain_synthetic("cnn_lstm", 7, steps=5)
    assert set(fams) <= set(B.SYNTH_FAMILIES) and len(fams) >= 8
    assert set(state) == set(B.CNNLSTM(7, np.random.default_rng(0)).state_dict())


def test_ble_recovery_finds_the_increment_across_missed_hops():
    M, h = 37, 11
    seq = (5 + h * np.arange(200)) % M
    seen = seq.copy()
    seen[np.random.default_rng(0).random(200) < 0.3] = -1      # 30% missed
    ble = B.BLERecovery(M)
    hits = []
    for t, o in enumerate(_obs(seen, M)[:-1]):
        ble.observe(o)
        if t > 30:
            hits.append(int(np.argmax(ble.predict())) == seq[t + 1])
    assert ble.params() == (M, h) and np.mean(hits) == 1.0


def test_ble_recovery_stays_uniform_without_a_rule():
    M = 16
    seq = np.random.default_rng(1).integers(0, M, 300)
    ble = B.BLERecovery(M)
    for o in _obs(seq, M):
        ble.observe(o)
    assert ble.params() is None
    np.testing.assert_allclose(ble.predict(), 1.0 / M)


def test_scores_count_the_change_hops():
    p = np.eye(4)[[1, 2, 2, 3]]
    s = B.scores(p, np.array([1, 2, 0, 3]), np.array([1, 1, 0, 3]))
    assert s["top1"] == 0.75 and s["change"] == 1.0 and s["n"] == 4

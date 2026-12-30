"""exp52's share-rate runs and the share-on-detections option."""

import numpy as np

from experiments import exp52_share_rate as E52
from experiments import tsch_logatec as T
from fhew.channels import ChannelSet
from fhew.config import prediction_expert_specs
from fhew.predict import ChannelPredictor
from fhew.sensor import Detection, Observation, SensorModel


#: experts that model the source changing (a per-slot hazard of redrawing their state):
#: over a long silence they spread their own forecast, whatever the mixture's share
#: does, and that is the source model at work, not the share artefact this file tests
SOURCE_HAZARD_EXPERTS = ("sweep", "cycle")


def _silent_run(share_on_silence: bool, alpha: float = 0.02):
    """Lock on a 4-channel cycle from 60 dense slots, then 2,000 empty ones."""
    ch = ChannelSet.of_size(4)
    specs = [s for s in prediction_expert_specs(4, lcg_seed_max=16, weak_keyspace=16)
             if s.label not in SOURCE_HAZARD_EXPERTS]
    pred = ChannelPredictor(ch, SensorModel(p_d=0.02, p_fa=0.0), specs=specs,
                            horizon=2100, alpha=alpha, share_on_silence=share_on_silence)
    true = (3 * np.arange(2100)) % 4
    for t in range(2060):
        dets = (Detection(t, int(true[t])),) if t < 60 else ()
        pred.observe(Observation(t, dets, 4))
    return float(pred.predict_next()[true[2060]])


def test_share_on_detections_only_keeps_the_lock_through_a_silence():
    assert _silent_run(False) > 0.95          # share gated to detections: still sharp
    assert _silent_run(True) < 0.6            # every-slot share: bled towards the others


def test_default_mixture_is_unchanged_by_the_option_on_dense_streams():
    ch = ChannelSet.of_size(4)
    specs = prediction_expert_specs(4, lcg_seed_max=16, weak_keyspace=16)
    a = ChannelPredictor(ch, SensorModel(p_d=1.0, p_fa=0.0), specs=specs)
    b = ChannelPredictor(ch, SensorModel(p_d=1.0, p_fa=0.0), specs=specs, share_on_silence=False)
    for t, c in enumerate((3 * np.arange(30)) % 4):
        o = Observation(t, (Detection(t, int(c)),), 4)
        a.observe(o)
        b.observe(o)
    np.testing.assert_allclose(a.predict_next(), b.predict_next())


def test_segment_task_splits_the_second_half_by_time_since_a_detection():
    L, k0 = 400, 777
    ks = np.arange(0, 120, 3)
    obs = [(int(k), E52.E51.CH_INDEX[int(c)]) for k, c in zip(ks, T.slot_channel(k0 + ks))]
    r = E52.segment_task({"stream": "node_1", "seg": 0, "k0": k0, "length": L, "obs": obs})
    for k, _, _ in E52.CONFIGS:
        n = sum(cnt for _, cnt in r[k]["by_since"])
        assert n == L - L // 2
    # silence from slot 120 on: the gated mixture keeps the cycle, alpha 0 too
    assert r["a0.02_gated"]["top1"] == 1.0


def test_forget_after_alpha_zero_resets_to_uniform_without_nan():
    ch = ChannelSet.of_size(4)
    pred = ChannelPredictor(ch, SensorModel(p_d=1.0, p_fa=0.0),
                            specs=prediction_expert_specs(4, lcg_seed_max=16, weak_keyspace=16),
                            alpha=0.0)
    for t, c in enumerate((3 * np.arange(20)) % 4):
        pred.observe(Observation(t, (Detection(t, int(c)),), 4))
    pred.mixture.log_w[0] = -np.inf                      # an expert ruled out exactly (exp(-x) underflow)
    for retain in (0.0, 0.5):
        pred.mixture.forget(retain)
        w = pred.mixture.weights()
        assert np.isfinite(w).all() and abs(w.sum() - 1) < 1e-9

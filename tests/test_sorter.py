"""Layer-0 emitter sorting: scenes, Kalman tracks, the GAT sorter and its baselines."""

import numpy as np
import pytest

from fhew.channels import ChannelSet
from fhew.generators import make_generator
from fhew.sensor import Detection, Observation
from fhew.sorter import (CLUTTER_ID, ClusteringSorter, FingerprintedDetection, GATSorter,
                         NoSorter, SceneConfig, Track, TrackerOnlySorter,
                         association_metrics, decoy_of, random_emitter, simulate_scene,
                         track_of, training_scenes)

CH = ChannelSet.of_size(16)
CFG = SceneConfig()


def _decoy_scene(seed, gap=None, window=80):
    rng = np.random.default_rng(seed)
    real = random_emitter(0, make_generator("csprng", 16, rng=rng), rng, CFG)
    dec = decoy_of(real, 99, make_generator("lfsr", 16, rng=rng), rng, CFG,
                   fingerprint_gap=gap)
    return simulate_scene([real, dec], CH, CFG, window, rng)


@pytest.fixture(scope="module")
def gat():
    s = GATSorter(CFG, seed=0)
    s.fit(training_scenes(60, CH, CFG, window=60, seed=1), steps=300)
    return s


def test_fingerprinted_detection_is_a_schema_v1_detection():
    d = FingerprintedDetection(slot=3, channel=5, power=-60.0, bearing=10.0, cfo=1.2, rise=0.8)
    assert isinstance(d, Detection) and d.channel == 5 and d.emitter_id is None


def test_scene_truth_and_labels():
    sc = _decoy_scene(0)
    assert len(sc.observations) == 80
    for o, tr, lab in zip(sc.observations, sc.truth, sc.labels()):
        for d, e in zip(o.detections, lab):
            if e != CLUTTER_ID:
                assert tr[e] == d.channel           # every emitter detection is genuine


def test_kalman_track_follows_a_drifting_bearing():
    cfg = SceneConfig(bearing_sigma=0.5)
    rng = np.random.default_rng(0)
    dets = [FingerprintedDetection(slot=t, channel=0, bearing=0.8 * t + rng.normal(0, 0.5),
                                   power=-60.0, cfo=1.0, rise=1.0) for t in range(30)]
    tr = Track(dets[0], cfg)
    for d in dets[1:]:
        tr.update(d)
    nxt = FingerprintedDetection(slot=30, channel=0, bearing=24.0, power=-60.0, cfo=1.0,
                                 rise=1.0)
    assert abs(tr.edge_features(nxt, 30)[0]) < 3.0            # predicted, not surprised
    off = FingerprintedDetection(slot=30, channel=0, bearing=24.0, power=-60.0, cfo=4.0,
                                 rise=1.0)
    assert abs(tr.edge_features(off, 30)[2]) > 5.0            # wrong oscillator


def test_gat_sorter_separates_a_towed_decoy(gat):
    sc = _decoy_scene(10)
    m = association_metrics(sc, gat.sort(sc.observations))
    assert m["purity"] > 0.95 and m["completeness"] > 0.9 and m["n_tracks"] <= 3
    base = association_metrics(sc, TrackerOnlySorter(CFG).sort(sc.observations))
    assert m["completeness"] >= base["completeness"]


def test_streams_feed_single_emitter_observations(gat):
    sc = _decoy_scene(11)
    res = gat.sort(sc.observations)
    streams = res.streams()
    tid = track_of(sc, res, 0)
    assert tid in streams and len(streams[tid]) == len(sc.observations)
    assert all(len(o.detections) <= 1 for o in streams[tid])
    assert isinstance(streams[tid][0], Observation)


def test_single_emitter_is_a_pass_through(gat):
    rng = np.random.default_rng(3)
    cfg = SceneConfig(p_fa=0.0)
    em = random_emitter(0, make_generator("lfsr", 16, rng=rng), rng, cfg)
    sc = simulate_scene([em], CH, cfg, 60, rng)
    res = gat.sort(sc.observations)
    assert len(res.confirmed) == 1
    m = association_metrics(sc, res)
    assert m["purity"] == 1.0 and m["completeness"] > 0.95


def test_baselines_run_and_no_sorter_is_one_stream():
    sc = _decoy_scene(12)
    for s in (TrackerOnlySorter(CFG), TrackerOnlySorter(CFG, use_fingerprint=True),
              ClusteringSorter(CFG)):
        m = association_metrics(sc, s.sort(sc.observations))
        assert 0.0 <= m["purity"] <= 1.0
    res = NoSorter().sort(sc.observations)
    assert res.confirmed == [1]
    assert sum(len(o.detections) for o in res.streams()[1]) == \
        sum(len(o.detections) for o in sc.observations)


def test_mht_separates_a_towed_decoy_without_learning():
    from fhew.sorter import MHTSorter
    sc = _decoy_scene(20)
    m = association_metrics(sc, MHTSorter(CFG).sort(sc.observations))
    assert m["purity"] > 0.97 and m["completeness"] > 0.95 and m["n_tracks"] == 2
    base = association_metrics(sc, TrackerOnlySorter(CFG).sort(sc.observations))
    assert m["completeness"] > base["completeness"]


def test_mht_resolves_crossing_tracks_and_rejects_clutter():
    from fhew.sorter import MHTSorter
    rng = np.random.default_rng(4)
    cfg = SceneConfig(p_fa=0.02)
    a = random_emitter(0, make_generator("lfsr", 16, rng=rng), rng, cfg)
    b = random_emitter(1, make_generator("markov", 16, rng=rng), rng, cfg)
    b.bearing0 = a.bearing0 + 20.0
    b.bearing_rate = a.bearing_rate - 20.0 / 40
    b.bearing_accel = a.bearing_accel
    sc = simulate_scene([a, b], CH, cfg, 80, rng)
    res = MHTSorter(cfg).sort(sc.observations)
    m = association_metrics(sc, res)
    assert m["n_tracks"] == 2 and m["purity"] > 0.97 and m["swaps"] <= 2
    clutter = [tid for lab, ass in zip(sc.labels(), res.assignments)
               for e, tid in zip(lab, ass) if e == CLUTTER_ID]
    assert clutter and np.mean([t == 0 for t in clutter]) > 0.9   # false alarms dropped


def test_dbscan_finds_separated_blobs_and_marks_noise():
    from fhew.sorter import dbscan
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.1, size=(30, 2))
    b = rng.normal(5, 0.1, size=(30, 2))
    X = np.vstack([a, b, [[20.0, 20.0]]])
    lab = dbscan(X, eps=0.6, min_samples=4)
    assert len(set(lab[:30])) == 1 and len(set(lab[30:60])) == 1
    assert lab[0] != lab[30] and lab[-1] == -1


def test_dbscan_sorter_separates_a_towed_decoy():
    from fhew.sorter import DBSCANSorter, association_metrics
    far = [association_metrics(sc, DBSCANSorter(CFG).sort(sc.observations))
           for sc in (_decoy_scene(s) for s in range(3))]
    assert np.mean([m["purity"] for m in far]) > 0.9

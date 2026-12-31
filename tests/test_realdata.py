"""Real hop tables (Mavic 3 Pro, Phantom 3) and the scoring of Experiments 44 and 45."""

import numpy as np
import pytest

from experiments import exp45_real_mavic3pro as E45
from experiments import exp46_real_phantom3 as E46
from fhew import realdata as R


@pytest.fixture(scope="module")
def caps():
    return R.load_captures()


def test_table_is_the_expected_link(caps):
    assert {n: len(c) for n, c in caps.items()} == {"pack1": 757, "pack2": 1679}
    for c in caps.values():
        gaps = np.diff(c.t_ms)                      # 6 ms / 4 ms alternation, no jump
        assert np.allclose(np.sort(np.unique(gaps.round(1))), [4.0, 6.0])
        hop = c.truth >= 0
        assert np.nanmedian(np.abs(c.start_ms - c.t_ms)) < 0.02
        assert np.all(c.energy_db.argmax(1)[hop] == c.truth[hop])
        assert np.all(c.energy_db.max(1)[~hop] <= R.HOP_THRESHOLD_DB)


def test_sixty_ms_pattern_period(caps):
    """The dominant period is 12 slots = 60 ms, RFUAV's published FHSPP for this model."""
    for c in caps.values():
        x, best = c.truth, {}
        for lag in range(1, 40):
            both = (x[lag:] >= 0) & (x[:-lag] >= 0)
            best[lag] = np.mean(x[lag:][both] == x[:-lag][both])
        assert max(best, key=best.get) == 12


def test_detect_matches_the_detector_design(caps):
    c, rng = caps["pack2"], np.random.default_rng(0)
    empty = c.truth < 0
    fa = np.mean([R.detect(c, -10.0, 0.05, rng)[empty].mean() for _ in range(20)])
    assert fa == pytest.approx(0.05, abs=0.005)
    # hop power varies by ~25 dB in this capture, so P_d falls gradually with the median SNR
    pd = [R.detect(c, s, 0.01, rng)[~empty, c.truth[~empty]].mean() for s in (20, 0, -11, -16)]
    assert pd[0] > 0.98 and pd[0] > pd[1] > pd[2] > pd[3]


def test_observations_and_out_of_band_symbol():
    mask = np.zeros((3, 4), dtype=bool)
    mask[0, 1] = mask[2, [0, 2]] = True
    seen = [sorted(o.detected_channels) for o in R.to_observations(mask)]
    assert seen == [[1], [], [0, 2]]
    assert sorted(R.to_observations(mask, empty_as=3)[1].detected_channels) == [3]


def test_overlap_score_extremes(caps):
    c = caps["pack1"]
    s = np.arange(100, 160)
    perfect = R.overlap_score(c, s, c.truth[s])
    assert 0.85 < perfect["iou"] <= 1.0
    wrong = np.where(c.truth[s] >= 0, (c.truth[s] + 5) % R.N_CHANNELS, -1)
    assert R.overlap_score(c, s, wrong)["iou"] == 0.0
    # hops forecast where there are none cost overlap
    assert R.overlap_score(c, s, np.maximum(c.truth[s], 0))["iou"] < perfect["iou"]


def test_forecasts_are_causal(caps):
    """Changing the future must not change a forecast already made."""
    c = caps["pack1"]
    mask = R.native_detections(c)[:80]
    later = mask.copy()
    later[50:] = np.roll(later[50:], 7, axis=1)
    for name in ("ots", "ppm", "repeat12"):
        a, b = E45.run_online(name, mask), E45.run_online(name, later)
        assert np.array_equal(a[:51], b[:51])
    a = E45.rollout("ots", mask, [40])
    assert np.array_equal(a, E45.rollout("ots", later, [40]))


def test_ots_learns_the_real_pattern(caps):
    """Default predictor, first regime of the first capture (132 slots)."""
    c = caps["pack1"]
    p = E45.run_online("ots", R.native_detections(c)[:132])
    late = slice(36, 132)
    ok = c.truth[late] >= 0
    assert (p[late].argmax(1) == c.truth[late])[ok].mean() > 0.9


# ------------------------------------------------------- Phantom 3 (DroneRFa)
@pytest.fixture(scope="module")
def phantom():
    return R.load_stretches()


def test_phantom_table_follows_one_rule(phantom):
    assert len(phantom) == 13 and E46.SETUP in phantom
    steps, seen = [], []
    for stretches in phantom.values():
        for s in stretches:
            assert 13 <= len(s) <= 15 and s.truth.max() < R.PHANTOM3.n_channels
            on = np.nonzero(s.truth >= 0)[0]
            seen += s.detections()[on, s.truth[on]].tolist()
            ok = (s.truth[1:] >= 0) & (s.truth[:-1] >= 0)
            steps += (np.diff(s.truth)[ok] % 37).tolist()
    assert np.mean(np.array(steps) == 15) > 0.95        # +15 mod 37, one value skipped
    # the table is rounded to 0.1 dB, which costs the few labels that sit on a threshold
    assert np.mean(seen) > 0.995


def test_narrowband_rejects_wide_bursts():
    e = np.zeros((2, 37))
    e[0, 10] = 15.0                                      # a hop
    e[1, 5:15] = 15.0                                    # Wi-Fi: ten channels wide
    m = R.narrowband(e, R.PHANTOM3)
    assert np.nonzero(m[0])[0].tolist() == [10] and not m[1].any()


def test_phantom_run_is_causal_and_infers_the_rule(phantom):
    st = phantom[E46.SETUP][:3]
    probs, multi = E46.run(E46.OTS(), st, carry=False, ahead=True)
    late = np.concatenate([h[5:] for h in E46.hits(st, probs)])
    assert np.nanmean(late) > 0.8
    assert all(set(c) == set(range(E46.HISTORY, len(s) - E46.HORIZON + 1))
               for s, c in zip(st, multi))
    cut = R.Stretch(st[0].recording, 0, st[0].truth[:8], st[0].energy_db[:8])
    again, _ = E46.run(E46.OTS(), [cut], carry=False)
    assert np.array_equal(again[0], probs[0][:8])


def test_window_iou():
    s = R.Stretch("x", 0, np.array([1, 2, -1, 4]), np.zeros((4, 37)))
    assert E46.window_iou(s, 0, [1, 2, 9, 4]) == 1.0     # the unlabelled slot is not scored
    assert E46.window_iou(s, 0, [1, 9, 9, 9]) == pytest.approx(1 / 5)


def test_holdout_recordings_are_new_and_follow_the_same_rule(phantom):
    held = R.load_stretches(R.PHANTOM3_HOLDOUT)
    assert len(held) == 3 and not set(held) & set(phantom)
    steps = np.concatenate([np.diff(s.truth)[(s.truth[1:] >= 0) & (s.truth[:-1] >= 0)] % 37
                            for st in held.values() for s in st])
    assert np.mean(steps == 15) > 0.95

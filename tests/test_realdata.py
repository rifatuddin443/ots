"""Real Mavic 3 Pro hop table (RFUAV) and the Experiment 44 scoring around it."""

import numpy as np
import pytest

from experiments import exp44_real_mavic3pro as E44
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
        a, b = E44.run_online(name, mask), E44.run_online(name, later)
        assert np.array_equal(a[:51], b[:51])
    a = E44.rollout("ots", mask, [40])
    assert np.array_equal(a, E44.rollout("ots", later, [40]))


def test_ots_learns_the_real_pattern(caps):
    """Default predictor, first regime of the first capture (132 slots)."""
    c = caps["pack1"]
    p = E44.run_online("ots", R.native_detections(c)[:132])
    late = slice(36, 132)
    ok = c.truth[late] >= 0
    assert (p[late].argmax(1) == c.truth[late])[ok].mean() > 0.9

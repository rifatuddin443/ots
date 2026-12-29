"""The IQ front end, checked against synthetic recordings whose hop sequence is known."""

import numpy as np
import pytest

from fhew import iq as Q


def _record(channels, *, nfft=256, avg=4, **kw):
    x, t = Q.synth_iq(channels, **kw)
    src = Q.IQArray(x, kw.get("fs", 20e6))
    sg = Q.spectrogram(src, nfft=nfft, avg=avg)
    return src, sg, Q.hop_track(Q.find_bursts(sg, avg)), t


@pytest.mark.parametrize("kw,nch", [
    ({}, 12),
    # what an RFUAV recording looks like: uneven hop spacing, a notch in the middle of
    # every hop, and a wideband video link at the same level next to the hop set
    (dict(gaps_s=(1.5e-3, 2.5e-3), split=True, video=(7e6, 3e6), bw=8e5), 10),
    (dict(step=2.5e6), 6),
    (dict(step=5e5, bw=1.5e6), 14),                      # channels overlap
])
def test_recovers_every_hop_and_the_raster(kw, nch):
    true = np.tile(np.random.default_rng(3).permutation(nch), 10)[:60]
    _, _, track, t = _record(true, **kw)
    assert len(track) == len(true)
    assert np.abs(track.t - t).max() < 1e-4
    r = Q.channelise(track.fc)
    assert r.size == nch and r.step == pytest.approx(kw.get("step", 1e6), rel=0.02)
    np.testing.assert_array_equal(r.index, true)
    _, clock = Q.settle(track)
    np.testing.assert_array_equal(clock.slot, np.arange(len(true)))


@pytest.mark.parametrize("gaps,k", [
    ([3.84e-3], 1),
    ([4e-3, 6e-3], 2),
    ([1.37e-3, 1.37e-3, 2.74e-3], 3),        # a miss after a short gap looks like a long one
])
def test_missed_hops_leave_empty_slots(gaps, k):
    n = 400
    rng = np.random.default_rng(0)
    t = np.cumsum(np.resize(gaps, n)) * (1 + 30e-6) + rng.uniform(-2.5e-5, 2.5e-5, n)
    keep = np.sort(rng.choice(np.arange(1, n - 1), n - 40, replace=False))
    c = Q.hop_clock(t[keep])
    assert c.per_frame == k and c.on.all()
    np.testing.assert_array_equal(c.slot, keep - keep[0])
    np.testing.assert_allclose(c.t_slot, t[keep[0]:keep[-1] + 1], atol=1.5e-4)


def test_settle_removes_bursts_that_are_not_the_emitter():
    n = 300
    t = np.arange(n) * 4e-3
    fc = 2e6 * (np.arange(n) * 7 % 11)
    t2 = np.append(t, [0.4021, 0.8013])                    # a look-alike off the clock
    fc2 = np.append(fc, [4e6, 5.1e6])                      # ... and one on a stray channel
    o = np.argsort(t2)
    ones = np.ones(n + 2)
    track, clock = Q.settle(Q.HopTrack(t2[o], 1e-3 * ones, fc2[o], 1e6 * ones, 30 * ones))
    assert track.info["n_stray_frequency"] == 1 and track.info["n_off_clock"] == 1
    np.testing.assert_allclose(track.fc, fc)
    np.testing.assert_array_equal(clock.slot, np.arange(n))


def test_channelise_without_a_grid_falls_back_to_distinct_frequencies():
    f = np.array([0.0, 1.13e6, 4.71e6, 5.93e6, 11.37e6])
    fc = np.repeat(f, 5) + np.random.default_rng(0).normal(0, 1e4, 25)
    r = Q.channelise(fc, max_size=8)
    assert np.isnan(r.step) and r.size == 5
    np.testing.assert_allclose(r.freqs, f, atol=3e4)


def test_detector_meets_its_design_point():
    from scipy import stats

    true = np.tile(np.random.default_rng(1).permutation(12), 40)[:400]
    src, sg, track, _ = _record(true, gaps_s=(7e-4,))
    r = Q.channelise(track.fc)
    floor = float(np.median(Q.noise_floor(sg.power, 4)))
    bw, ref = float(np.median(track.bw)), float(np.median(track.snr_db))
    E, n = Q.channel_energy(src, track.t, r.freqs, bw, integrate_s=3e-4, snr_db=-6.0,
                            ref_snr_db=ref, floor=floor, nfft=256, offset_s=5e-5)
    hit = Q.detect(E, n, p_fa=0.01)
    on = np.zeros_like(hit)
    on[np.arange(len(hit)), r.index] = True
    theory = stats.ncx2.sf(stats.chi2.isf(0.01, 2 * n), 2 * n, 2 * n * 10 ** -0.6)
    assert hit[on].mean() == pytest.approx(theory, abs=0.08)
    assert hit[~on].mean() == pytest.approx(0.01, abs=0.006)


def test_file_reader_matches_the_dataset_format(tmp_path):
    x, _ = Q.synth_iq(np.arange(6), fs=5e6, f0=-2e6, step=5e5, bw=3e5)
    path = tmp_path / "pack.iq"
    x.view(np.float32).astype("<f4").tofile(path)        # interleaved float32 I, Q
    f = Q.IQFile(path, 5e6)
    assert len(f) == len(x) and f.duration == pytest.approx(len(x) / 5e6)
    np.testing.assert_array_equal(f.read(1000, 512), x[1000:1512])


def test_observations_carry_the_mask():
    mask = np.array([[True, False, False], [False, False, False], [False, True, True]])
    obs = Q.observations(mask)
    assert [sorted(o.detected_channels) for o in obs] == [[0], [], [1, 2]]
    assert all(o.n_channels == 3 for o in obs)


@pytest.mark.parametrize("p_d,p_fa,M", [(0.95, 0.05, 16), (0.6, 0.01, 47), (0.8, 0.1, 6)])
def test_sensor_rates_are_recovered_without_the_truth(p_d, p_fa, M):
    rng = np.random.default_rng(0)
    n = 4000
    mask = rng.random((n, M)) < p_fa
    mask[np.arange(n), rng.integers(0, M, n)] = rng.random(n) < p_d
    est = Q.calibrate_sensor(mask)
    assert est[0] == pytest.approx(p_d, abs=0.06) and est[1] == pytest.approx(p_fa, abs=0.012)

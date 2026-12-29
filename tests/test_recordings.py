"""The recording front end (fhew.recordings) and the experiment that runs on it (exp44).

The IQ tests render a *known* hop sequence to a file and require it back exactly, with
the faults met in the first real recording: a video downlink over some of the hop
channels, a DC line, an IQ image, start jitter.
"""

import numpy as np
import pytest

from experiments import exp44_tampere_recordings as E44
from fhew.recordings import (
    EMPTY,
    ChannelGrid,
    HopRecording,
    IQFormat,
    RecordingError,
    SlotTiming,
    Spectrogram,
    estimate_channel_grid,
    extract_recordings,
    find_cycle,
    fit_sensor,
    fold_cycle,
    inspect_iq,
    join_recordings,
    resense,
    write_synthetic_iq,
)
from fhew.sensor import SensorModel

FMT = IQFormat(sample_rate=20e6)
RADIO = dict(first_hz=2.4322e9, spacing_hz=1.3e6, period_s=2e-3, on_s=1e-3, bandwidth_hz=0.8e6)


def random_hops(n=80, M=12, seed=1, empty=()):
    seq = np.random.default_rng(seed).integers(0, M, n)
    seq[:2] = 0, M - 1                       # both band edges, so M is identifiable
    seq[list(empty)] = EMPTY
    return seq


def roundtrip(tmp_path, seq, fmt=FMT, **kw):
    path = write_synthetic_iq(tmp_path / "x.bin", seq, fmt=fmt, **{**RADIO, **kw})
    return extract_recordings([path], fmt, source="synthetic")[0]


def recording(seq, M, name="r", period_s=0.014):
    """A HopRecording made straight from a sequence, without going through IQ."""
    seq = np.asarray(seq)
    counts = np.bincount(seq[seq != EMPTY], minlength=M)
    grid = ChannelGrid(tuple(2.404e9 + 1.7e6 * np.arange(M)), tuple(int(c) for c in counts),
                       True, 1.7e6, 0.0)
    return HopRecording(name, "synthetic", grid,
                        SlotTiming(period_s, 0.0, 0.003, 1.0, 1e-5, 1e-5, 1e-5, 0.0, 3e-5),
                        [[] if c == EMPTY else [(int(c), 70.0)] for c in seq])


# ----------------------------------------------------------- IQ -> hop sequence
@pytest.mark.parametrize("kw", [
    {},
    {"jitter_s": 60e-6},
    {"snr_db": 20},
    {"video_hz": 2.4405e9},                  # 10 MHz downlink over the middle channels
    {"on_s": 1.95e-3},                       # 50 us between hops
    {"on_s": 2e-3},                          # no idle time at all
], ids=["clean", "jitter", "20dB", "video", "short-gap", "no-gap"])
def test_known_sequence_is_recovered_exactly(tmp_path, kw):
    seq = random_hops(empty=(10, 33))        # missed hops must stay in their slots
    rec = roundtrip(tmp_path, seq, **kw)
    assert rec.M == 12 and rec.grid.uniform
    assert rec.grid.spacing_hz == pytest.approx(1.3e6, rel=0.01)
    assert rec.timing.period_s == pytest.approx(2e-3, rel=0.002)
    np.testing.assert_array_equal(rec.reference(), seq)
    assert rec.problems() == []
    assert (rec.info["wideband"] is not None) == ("video_hz" in kw)


def test_unvisited_channels_count_towards_M(tmp_path):
    used = np.array([0, 1, 2, 4, 7, 8, 11])
    rec = roundtrip(tmp_path, used[np.random.default_rng(0).integers(0, 7, 80)])
    assert (rec.M, rec.grid.occupied) == (12, 7)
    three = np.array([0, 3, 5])[np.random.default_rng(0).integers(0, 3, 80)]
    assert roundtrip(tmp_path, three).M == 6


def test_jitter_is_measured(tmp_path):
    rec = roundtrip(tmp_path, random_hops(), jitter_s=60e-6)
    assert rec.timing.jitter_rms_s == pytest.approx(60e-6, rel=0.3)


def test_file_format_options(tmp_path):
    seq = random_hops()
    odd = IQFormat(sample_rate=20e6, byte_order="big", swap_iq=True)
    np.testing.assert_array_equal(roundtrip(tmp_path, seq, fmt=odd).reference(), seq)
    assert inspect_iq(tmp_path / "x.bin", odd)["byte_order_ok"]
    assert not inspect_iq(tmp_path / "x.bin", FMT)["byte_order_ok"]


def test_noise_floor_ignores_a_signal_that_is_on_most_of_the_time():
    rng = np.random.default_rng(0)
    power = rng.gamma(4, 1 / 4, size=(4000, 16)).astype(np.float32)
    power[:2900, 5] += 1e5                    # 72 % duty, like the Inspire 2 downlink
    spec = Spectrogram(power, 1e-3, np.arange(16.0), n_avg=4, quantisation=0.0)
    quiet = np.median(power[:, 0])
    assert np.median(power[:, 5]) > 1e4       # what a plain median would have used
    assert quiet < spec.noise_floor()[5] < 2 * quiet      # up to 3 dB high, never lost
    assert spec.noise_floor()[0] == pytest.approx(quiet, rel=0.1)


# ------------------------------------------------------- refusing what is not a hopper
def test_signals_that_do_not_hop_are_refused(tmp_path):
    noise = np.random.default_rng(0).integers(-200, 200, 2_000_000).astype("<i2")
    noise.tofile(tmp_path / "noise.bin")
    with pytest.raises(RecordingError, match="bursts found"):
        extract_recordings([tmp_path / "noise.bin"], FMT)
    with pytest.raises(RecordingError, match="does not hop"):
        roundtrip(tmp_path, np.full(40, 3))
    with pytest.raises(RecordingError, match="no channel grid"):
        estimate_channel_grid(np.random.default_rng(0).uniform(0, 20e6, 300), 1.2e5)


def test_problems_name_what_is_wrong():
    assert recording(random_hops(80), 12).problems() == []
    sparse = np.full(200, EMPTY)
    sparse[::4] = np.arange(50) % 12
    assert any("empty" in p for p in recording(sparse, 12).problems())
    two = recording(random_hops(80), 12)
    two.slots = [s + [((s[0][0] + 5) % 12, 69.5)] for s in two.slots]
    assert any("near-equal" in p for p in two.problems())


# ------------------------------------------------------------ sequences and streams
def test_split_recordings_join_only_where_they_overlap():
    full = (16 + 5 * np.arange(60)) % 42      # the Inspire 2 5.8 GHz pattern
    a, b = recording(full[:36], 42), recording(full[15:51], 42)
    for first, second in ((a, b), (b, a)):
        joined = join_recordings(first, second)
        np.testing.assert_array_equal(joined.reference(), full[:51])
        assert joined.info["joined"]["overlap_slots"] == 21
    assert join_recordings(recording(random_hops(40, 42, 1), 42),
                           recording(random_hops(40, 42, 2), 42)) is None
    assert join_recordings(a, recording(full[15:51], 42, period_s=0.02)) is None


def test_cycle_needs_an_observed_repeat():
    once = np.random.default_rng(0).permutation(45)
    twice = np.tile(once, 2)[:72]
    assert find_cycle(once) is None
    assert find_cycle(twice[:50]) is None     # five repeated slots are not evidence
    assert find_cycle(twice)["period"] == 45
    gappy = twice.copy()
    gappy[[3, 50]] = EMPTY
    np.testing.assert_array_equal(fold_cycle(gappy, 45), once)


def test_resense_and_fit_sensor():
    seq = np.where(np.arange(4000) % 4 == 0, EMPTY, 11)
    ch = recording(seq, 12).channels()
    obs = resense(seq, ch, SensorModel(0.7, 0.02), np.random.default_rng(0))
    hit = np.array([o.detection_mask() for o in obs])
    known = seq != EMPTY
    assert hit[known, 11].mean() == pytest.approx(0.7, abs=0.03)
    assert hit[~known].mean() == pytest.approx(0.02, abs=0.005)   # incl. channel 11
    assert hit[:, :11].mean() == pytest.approx(0.02, abs=0.005)
    s = fit_sensor(recording(random_hops(80, empty=range(10, 26)), 12).observations())
    assert s.p_d == pytest.approx(0.8) and 0 < s.p_fa < 0.01


def test_saved_recording_is_unchanged(tmp_path):
    rec = recording(random_hops(40, empty=(7,)), 12)
    back = HopRecording.load(rec.save(tmp_path / "r.hops.json"))
    assert back.to_dict() == rec.to_dict() and back.grid == rec.grid


def test_file_plan_groups_parts_and_picks_the_band_format(tmp_path):
    from fhew.config import load_yaml
    from scripts.extract_hops import plan

    for name in ("a_2G.bin", "a_5G_1of2.bin", "a_5G_2of2.bin", "load_bin.py", "notes.txt"):
        (tmp_path / name).write_bytes(b"\0" * 8)
    jobs = {j["name"]: j for j in plan(tmp_path, load_yaml("configs/tampere.yaml"))}
    assert set(jobs) == {"a_2G", "a_5G"}
    assert [p.name for p in jobs["a_5G"]["paths"]] == ["a_5G_1of2.bin", "a_5G_2of2.bin"]
    assert jobs["a_2G"]["fmt"] == IQFormat()
    assert jobs["a_5G"]["fmt"].sample_rate == 200e6


# ------------------------------------------------------------------------ exp44
def test_slots_without_a_detected_hop_are_not_scored():
    """Truth ``-1`` must not be read as the last channel."""
    M = 12

    class LastChannel(E44.Unigram):
        def predict(self):
            return np.eye(self.M)[self.M - 1]

    seq = random_hops(60, M=M - 1, empty=range(20, 40))
    seq[1] = 0                                # the last channel never occurs
    r = E44.run_baseline(LastChannel(M), seq, recording(seq, M).observations())
    assert r["top1"] == 0.0 and r["n"] == 60 - E44.WARMUP - 1 - 20


def test_ots_on_the_inspire_2_hop_rule():
    """c + 2 mod 45, 72 hops: what the 2.4 GHz recording holds."""
    rec = recording((21 + 2 * np.arange(72)) % 45, 45, name="inspire-like")
    out = E44.analyse(rec, n_seeds=2, n_shuffles=3)
    assert out["measured"]["ots"]["top1"] == 1.0
    assert out["measured"]["ots"]["coverage"] == 1.0
    assert out["shuffled"]["max_top1"] < 0.2
    assert out["cycle"]["period"] == 45
    assert out["experts_left_out"] == ["filtered_lfsr", "lfsr"]
    assert out["identification"]["claim_holds"] is True
    assert out["lossy"]["light"]["ots"]["top1"]["mean"] > 0.9
    assert out["looped"]["sensors"]["light"]["ots"]["top1_late"]["mean"] > 0.9


def test_ots_gains_nothing_on_random_hops(tmp_path):
    rec = recording(random_hops(80, 37), 37, name="random")
    results = E44.compute(n_seeds=1, n_shuffles=4, recordings=[rec])
    r = results["recordings"][0]
    assert r["measured"]["ots"]["top1"] < 0.15 and r["shuffled"]["p_value"] > 0.05
    assert r["cycle"] is None and "looped" not in r
    assert r["identification"]["claim_holds"] is not True
    assert "random" in E44.report(results)
    assert E44.plot(results, tmp_path / "f.png").exists()


def test_exp44_without_usable_data_says_so(tmp_path):
    none = E44.compute(hops_dir=tmp_path)
    assert "extract_hops" in none["meta"]["error"]
    bad = E44.compute(recordings=[recording(np.arange(20) % 12, 12)])
    assert bad["recordings"] == [] and "hops detected" in bad["skipped"][0]["problems"][0]
    for results in (none, bad):
        assert E44.report(results) and E44.plot(results, tmp_path / "f.png").exists()

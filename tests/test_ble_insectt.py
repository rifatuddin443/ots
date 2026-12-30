"""BLE channel selection and the single-channel reconstruction (exp50)."""

import numpy as np
import pytest

from experiments.ble_insectt import (
    CSA1_HOPS,
    SNIFFED_CHANNEL,
    channel_identifier,
    csa1_channels,
    csa2_channels,
    fit_csa1,
    fit_csa2,
    fit_interval,
    used_channels,
)

SPEC_AA = 0x8E89BED6          # Core Spec Vol 6 Part C, CSA#2 sample data
NINE = sum(1 << c for c in (9, 10, 21, 22, 23, 33, 34, 35, 36))


def test_csa2_matches_the_core_spec_sample_data():
    assert channel_identifier(SPEC_AA) == 0x305F
    assert csa2_channels(SPEC_AA, 0x1FFFFFFFFF, np.array([1, 2, 3])).tolist() == [20, 6, 21]
    assert csa2_channels(SPEC_AA, NINE, np.array([6, 7, 8])).tolist() == [23, 9, 34]


def test_channel_maps_decode_as_the_readme_says():
    assert used_channels(0x1E00E00700).tolist() == [8, 9, 10, 21, 22, 23, 33, 34, 35, 36]
    assert used_channels(0x1FFFFFFC00).tolist() == list(range(10, 37))
    assert len(used_channels(0x1FFFFFFFFF)) == 37


@pytest.mark.parametrize("chmap", [0x1FFFFFFFFF, 0x1FFFFFFC00, 0x1E00E00700])
def test_csa1_is_period_37_and_stays_in_the_map(chmap):
    seq = csa1_channels(7, 3, chmap, 200)
    assert np.array_equal(seq[:37], seq[37:74])
    assert set(seq.tolist()) <= set(used_channels(chmap).tolist())
    if chmap == 0x1FFFFFFFFF:
        assert np.array_equal(seq, (3 + 7 * np.arange(200)) % 37)


def _capture(seq, rng, *, p_d=0.9, interval=7.5e-3, ratio=0.9955, jitter=2e-4):
    """Times at which a channel-22 sniffer with a slow clock catches the hops."""
    hit = np.nonzero((seq == SNIFFED_CHANNEL) & (rng.random(seq.size) < p_d))[0]
    times = hit * interval * ratio + rng.normal(0.0, jitter, hit.size)
    return hit, times


def test_csa2_round_trip_recovers_interval_and_counter():
    rng = np.random.default_rng(0)
    aa, chmap, offset = 0x5049613D, 0x1E00E00700, 12345
    seq = csa2_channels(aa, chmap, offset + np.arange(6000))
    hit, times = _capture(seq, rng)
    timing = fit_interval(times, {7.5, 12.5, 18.75})
    assert timing.interval_ms == 7.5
    assert np.array_equal(timing.n, hit - hit[0])
    fit = fit_csa2(aa, chmap, timing.n)
    assert fit.match == 1.0
    assert [p["counter_offset"] for p in fit.params] == [offset + hit[0]]
    assert fit.p_d == pytest.approx(0.9, abs=0.05)


def test_csa1_hop_is_identified_only_when_channel_22_receives_remaps():
    rng = np.random.default_rng(1)
    remapped = csa1_channels(9, 4, 0x1E00E00700, 4000)     # 4, 14, 24 remap onto 22
    _, times = _capture(remapped, rng)
    fit = fit_csa1(0x1E00E00700, fit_interval(times, {7.5}).n)
    assert fit.match == 1.0 and {p["hop"] for p in fit.params} == {9}

    plain = csa1_channels(9, 4, 0x1FFFFFFFFF, 4000)        # ch 22 only every 37 events
    _, times = _capture(plain, rng)
    fit = fit_csa1(0x1FFFFFFFFF, fit_interval(times, {7.5}).n)
    assert fit.match == 1.0 and {p["hop"] for p in fit.params} == set(CSA1_HOPS)

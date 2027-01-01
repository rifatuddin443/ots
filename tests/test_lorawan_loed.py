"""The LoED (LoRaWAN) loader, the LoRaMac-node channel rule and exp53's episode runner."""

import io
import zipfile

import numpy as np
import pytest

from experiments import exp53_lorawan_loed as E53
from experiments import lorawan_loed as L

HEADER = ("time,device_address,physical_payload,gateway,crc_status,frequency,spreading_factor,"
          "bandwidth,code_rate,rssi,snr,size,mtype,fcnt,fport\n")


def _row(t, dev, gw, crc, f, mtype, fcnt, bw=125):
    return f"2020-07-06T00:00:{t:09.6f}Z,{dev},AAAA,{gw},{crc},{f},7,{bw},4/5,-90,5,-1,{mtype},{fcnt},1\n"


def _zip(tmp_path, text):
    p = tmp_path / "loed.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("LoED_LoRaWAN_at_edge_dataset/06_07_2020.csv", text)
        z.writestr("__MACOSX/LoED_LoRaWAN_at_edge_dataset/._06_07_2020.csv", "junk")
    return p


def test_load_keeps_good_data_uplinks_and_merges_gateways(tmp_path):
    text = HEADER + "".join([
        _row(1.0, "26012e98", "gwA", 1, 868100000, "010", 10),
        _row(1.2, "26012e98", "gwB", 1, 868100000, "010", 10),   # same frame, second gateway
        _row(9.0, "26012e98", "gwA", 1, 867300000, "100", 10),   # retransmission of FCnt 10
        _row(20.0, "26012e98", "gwA", 1, 868500000, "010", 11),
        _row(21.0, "26012e98", "gwA", -1, 868300000, "010", 12),  # bad CRC
        _row(22.0, "26012e98", "gwA", 1, 868300000, "000", 12),   # join request
        _row(23.0, "26012e98", "gwA", 1, 868300000, "010", 12, bw=250),
        _row(24.0, "26012e98", "gwA", 1, 868800000, "010", 12),   # not an LoRa uplink channel
        _row(30.0, "0065d74a", "gwA", 1, 867900000, "010", 3),
    ])
    up = L.load_uplinks(_zip(tmp_path, text))
    assert up["dev"].tolist() == [0x0065D74A, 0x26012E98, 0x26012E98, 0x26012E98]
    assert up["fcnt"].tolist() == [3, 10, 10, 11]
    assert up["ch"].tolist() == [7, 0, 4, 2]
    assert up["n_gw"].tolist() == [1, 2, 1, 1]
    assert up["retx"].tolist() == [False, False, True, False]


def test_timestamps_are_epoch_seconds_and_the_merge_window_is_in_seconds(tmp_path):
    # pandas 3 keeps microsecond resolution for these strings; casting to int64 / 1e9 would
    # make every time 1000x too small and merge frames that arrive seconds apart.
    text = HEADER + "".join([
        _row(1.5, "26012e98", "gwA", 1, 868100000, "010", 10),
        _row(4.5, "26012e98", "gwB", 1, 868100000, "010", 10),   # 3 s later: not the same reception
        _row(20.0, "26012e98", "gwA", 1, 868300000, "010", 11),
    ])
    up = L.load_uplinks(_zip(tmp_path, text))
    day0 = 1593993600.0                                           # 2020-07-06T00:00:00Z
    assert up["t"].tolist() == pytest.approx([day0 + 1.5, day0 + 4.5, day0 + 20.0])
    assert up["n_gw"].tolist() == [1, 1, 1]
    assert up["retx"].tolist() == [False, True, False]


def test_segments_unwrap_fcnt_and_split_on_resets():
    fc = np.array([65533, 65534, 65535, 0, 3, 4, 1, 2, 200], dtype=np.int64)
    up = {"dev": np.full(fc.size, 7, dtype=np.int64), "t": np.arange(fc.size, dtype=float),
          "fcnt": fc, "ch": np.arange(fc.size) % 3, "sf": np.full(fc.size, 7),
          "n_gw": np.ones(fc.size, dtype=np.int64), "retx": np.zeros(fc.size, dtype=bool)}
    segs = L.segments(up)
    assert [s.k.tolist() for s in segs] == [[0, 1, 2, 3, 6, 7], [0, 1], [0]]
    assert segs[0].fcnt0 == 65533 and segs[0].span == 8 and segs[0].p_d == 6 / 8


def _rand1_reference(seed, n_draws, n_channels):
    """LoRaMac-node utilities.c, line for line in 32-bit arithmetic."""
    nxt, out = seed, []
    for _ in range(n_draws):
        nxt = (nxt * 1103515245 + 12345) & 0xFFFFFFFF
        out.append((nxt % 2147483647) % n_channels)
    return out, nxt


def test_loramac_sequence_matches_the_stack_and_lcg_jumps_compose():
    ref, _ = _rand1_reference(seed=1, n_draws=50, n_channels=8)
    state1 = (1 * 1103515245 + 12345) & 0xFFFFFFFF          # state after the first draw
    assert L.loramac_sequence(state1, 8, np.arange(50)).tolist() == ref
    A, C = L.lcg_jump(37)
    _, s37 = _rand1_reference(seed=12345, n_draws=37, n_channels=8)
    assert (A * 12345 + C) & 0xFFFFFFFF == s37


@pytest.mark.skipif(L._numba is None, reason="the exhaustive search needs numba to be quick")
def test_recover_state_finds_the_seed_through_missed_uplinks():
    rng = np.random.default_rng(3)
    for n in (8, 3):
        s0 = int(rng.integers(0, 2 ** 32))
        k = np.r_[0, np.sort(rng.choice(np.arange(1, 120), 39, replace=False))]
        idx = L.loramac_sequence(s0, n, k)
        assert L.recover_state(k, idx, n) == [s0] or s0 in L.recover_state(k, idx, n)
        wrong = idx.copy()
        wrong[5] = (wrong[5] + 1) % n
        assert s0 not in L.recover_state(k, wrong, n)


@pytest.mark.skipif(L._numba is None, reason="the exhaustive search needs numba to be quick")
def test_exp53_episode_scores_heard_uplinks_and_the_rule_reference():
    rng = np.random.default_rng(5)
    s0 = int(rng.integers(0, 2 ** 32))
    W, M = 120, 8
    heard = np.sort(rng.choice(W, 100, replace=False))
    idx = L.loramac_sequence(s0, M, heard)
    task = {"dev": "x", "win": 0, "k0": 0, "window": W, "M": M, "p_d": 0.83,
            "obs": list(zip(heard.tolist(), idx.tolist())), "draws": 1}
    E53.FIT_N, fit_n = 30, E53.FIT_N
    try:
        r = E53.run_task(task)
    finally:
        E53.FIT_N = fit_n
    assert r["n_heard"] == 100
    assert r["rule"]["fit"] and r["rule"]["top1_steady"] == 1.0
    n_calls = int(np.sum(heard >= 1))               # a call is scored only where t+1 was heard
    assert r["proposed"]["n_scored"] == r["markov1"]["n_scored"] == n_calls
    assert 0.0 <= r["proposed"]["top1"] <= 1.0

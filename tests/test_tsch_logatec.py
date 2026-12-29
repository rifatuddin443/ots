"""The 6TiSCH (LOG-a-TEC) loader and exp29's episode runner on synthetic logs."""

import numpy as np

from experiments import exp29_tsch_logatec as E29
from experiments import tsch_logatec as T

# The two TSCH-LOG examples in the dataset's README, a missed reception and noise.
LOG = """2022-11-18 10:21:05.933538
----------------------------------------------------------------------
[10:21:08.711898]: [INFO: TSCH-LOG  ] {asn 00.003b40c8 link  0   7   0  0  0 ch 11} !dl-miss RxBeforeListen -4147 22
[10:21:09.950864]: [INFO: App       ] Root not reachable..
[10:21:10.000000]: [INFO: TSCH-LOG  ] {asn 00.000277a4 link  0   7   0  0  0 ch 11} uc-1-0 rx LL-be39->LL-2565, len  49, seq  83, edr -25
[10:21:20.143644]: [INFO: TSCH-LOG  ] {asn 00.00027d07 link  0   7   0  0  0 ch 26} bc-0-0 tx LL-2565->LL-NULL, len  35, seq 255, st 0  1
[10:21:28.565204]: T  1 [ 16:326049] D 0x6E98 (C 15 L  0 S 46 | P3.0) U
[23:59:59.000000]: [INFO: TSCH-LOG  ] {asn 01.00000000 link  0   7   1  1  0 ch 15} uc-1-0 tx LL-c41b->LL-6e98, len  21, seq  46, st 2  8
[00:00:01.000000]: [INFO: TSCH-LOG  ] {asn 00.00000007 link  0   7   0  0  0 ch 26} uc-1-0 tx LL-c41b->LL-6e98, len  21, seq  47, st 0  1
"""


def test_parse_log_reads_asn_link_channel_and_slot_kind():
    rows = T.parse_log(LOG, dev=101, order=0)
    assert len(rows) == 5
    r = [dict(zip(T.COLUMNS, row)) for row in rows]
    assert r[0]["asn"] == 0x003B40C8 and r[0]["ch"] == 11 and r[0]["kind"] == T.KIND_OTHER
    assert r[1]["kind"] == T.KIND_RX and r[1]["bc"] == 0 and r[1]["ftype"] == 1
    assert r[2]["kind"] == T.KIND_TX and r[2]["bc"] == 1 and r[2]["ch"] == 26 and (r[2]["st"], r[2]["ntx"]) == (0, 1)
    assert r[3]["asn"] == 1 << 32 and (r[3]["burst"], r[3]["timeslot"]) == (1, 1) and (r[3]["st"], r[3]["ntx"]) == (2, 8)
    assert (r[0]["sf_handle"], r[0]["sf_size"], r[0]["choff"]) == (0, 7, 0)
    assert r[4]["t"] - r[3]["t"] == 2.0          # rolled over midnight
    assert r[0]["dev"] == 101


def test_hopping_law_recovers_the_sequence_and_counts_violations():
    rng = np.random.default_rng(0)
    asn = rng.integers(0, 10**6, 4000)
    ch = np.asarray(T.HOP_CHANNELS)[asn % 4]
    seq, agree = T.hopping_law(asn, ch)
    assert seq == T.HOP_CHANNELS and agree == 1.0
    ch[:40] = 15 if ch[0] != 15 else 20
    assert T.hopping_law(asn, ch)[1] < 1.0
    # one hop per slotframe of 7 slots: the shared cell cycles 11 -> 26 -> 20 -> 15
    assert T.slot_channel(np.arange(5)).tolist() == [11, 26, 20, 15, 11]


def test_main_epoch_drops_rows_from_an_earlier_network_run():
    rng = np.random.default_rng(1)
    asn = np.sort(rng.integers(0, 4 * 10**7, 5000))
    t = 1.6688e9 + asn * 0.0098 + rng.normal(0, 2, asn.size)
    old_asn = rng.integers(5 * 10**7, 6 * 10**7, 200)           # previous run, ASN not reset yet
    t_old = 1.6688e9 + rng.uniform(-600, 600, 200)
    mask, fit = T.main_epoch(np.r_[t, t_old], np.r_[asn, old_asn])
    assert mask[:5000].all() and not mask[5000:].any()
    assert abs(fit["slot_s"] - 0.0098) < 1e-5


def test_streams_keep_tx_on_the_shared_cell_one_row_per_slotframe_and_channel():
    k = np.array([10, 10, 10, 11, 12, 12])
    slots = {
        "asn": k * 7 + np.array([0, 0, 0, 0, 0, 1]),
        "kind": np.array([0, 0, 1, 0, 0, 0]),
        "timeslot": np.array([0, 0, 0, 0, 0, 1]),
        "sf_size": np.full(6, 7),
        "ch": np.array([20, 20, 20, 26, 15, 15]),
        "dev": np.array([81, 82, 81, 81, 82, 82]),
    }
    st = T.streams(slots, np.ones(6, dtype=bool))
    assert st["network"]["k"].tolist() == [10, 11, 12] and st["network"]["multi"] == 0
    assert st["node_81"]["k"].tolist() == [10, 11] and st["node_82"]["k"].tolist() == [10, 12]


def test_run_task_learns_the_cycle_from_sparse_real_style_detections():
    rng = np.random.default_rng(2)
    window, k0 = 200, 123457
    true = [E29.CH_INDEX[c] for c in T.slot_channel(k0 + np.arange(window))]
    obs = [(t, true[t]) for t in range(window) if rng.random() < 0.3]
    r = E29.run_task({"stream": "network", "win": 0, "k0": k0, "window": window,
                      "p_d": 0.3, "p_fa": 0.0, "obs": obs})
    assert r["proposed"]["top1_steady"] == 1.0 and r["proposed"]["lock"] is not None
    assert r["proposed"]["top1_observed"] > 0.8          # whole window, learning included
    assert r["n_detections"] == len(obs)
    # without a sensor model a gap empties the counters' context
    assert r["markov1"]["top1_steady"] < 0.8


def test_literature_tasks_cut_segments_inside_the_run_with_relative_offsets():
    st = {"network": {"k": np.arange(0, 20000, 2), "ch": T.slot_channel(np.arange(0, 20000, 2))},
          "node_5": {"k": np.array([30000]), "ch": T.slot_channel(np.array([30000]))}}
    tasks = E29.literature_tasks(st, 0, 40000, n_segments=2, seeds=(0,), steps=5)
    assert [t["stream"] for t in tasks] == ["network"] * 2 + ["node_5"] * 2
    for t in tasks:
        assert 0 < t["k0"] and t["k0"] + t["length"] < 40000
        assert all(0 <= off < t["length"] for off, _ in t["obs"])
        for off, c in t["obs"]:
            assert T.HOP_CHANNELS[c] == T.slot_channel(np.array([t["k0"] + off]))[0]


def test_literature_task_scores_every_method_on_the_same_second_half():
    rng = np.random.default_rng(0)
    L, k0 = 400, 9871
    ks = np.nonzero(rng.random(L) < 0.4)[0]
    obs = [(int(k), E29.CH_INDEX[int(c)]) for k, c in zip(ks, T.slot_channel(k0 + ks))]
    r = E29.literature_task({"stream": "network", "seg": 0, "k0": k0, "length": L,
                             "obs": obs, "seeds": (0,), "steps": 10})
    assert set(r["results"]) == set(E29.LIT_METHODS)
    assert all(v["n"] == L - L // 2 for v in r["results"].values())
    assert r["results"]["ots"]["top1"] > 0.95             # learns the cycle with no labels
    assert r["n_detections"] == len(obs)
    s = E29.summarise_literature([r])
    assert s["groups"]["network"]["ots"] == r["results"]["ots"]["top1"]

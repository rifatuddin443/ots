"""The Rusins wearable-Bluetooth loader, the BR/EDR hop kernel and exp54's episode runner."""

import json

import numpy as np
import pytest

from experiments import bt_rusins as B
from experiments import exp54_bluetooth_rusins as E54

PHONE = "34:82:C5:37:DC:48"          # the recordings' Samsung Galaxy S20 FE


def test_lap_bits_are_in_air_order():
    assert B.lap_from_bits("000100100011101111101100") == 0x37DC48     # the phone
    assert B.lap_from_bits("110011001101000101111001") == B.GIAC_LAP    # inquiry
    assert B.lap_from_bits(None) == -1
    assert B.address28(PHONE) == (0x5 << 24) | 0x37DC48


def test_channel_from_the_five_mhz_file_and_local_offset():
    ch, off = B.channel_of(0, 0, 1483.79)          # README's example burst: 2479 MHz
    assert ch == 77 and off < 0.05
    ch, off = B.channel_of(2, 4, 374.33)           # 2425.5 MHz file, +0.374 MHz
    assert ch == 24 and off > 0.1


def test_slot_grid_absorbs_clock_drift_and_ignores_a_bad_timestamp():
    k_true = np.r_[0, np.cumsum(np.random.default_rng(0).integers(1, 60, 400))]
    t = 5.0 + k_true * B.SLOT_S * (1 + 15e-6) + 0.34 * B.SLOT_S
    t[k_true % 2 == 1] += 6e-6                     # slave packets start a little late
    t[200] += 0.48 * B.SLOT_S                      # one burst with a bad start time
    k = B.slot_indices(t)
    assert np.array_equal(np.delete(k, 200), np.delete(k_true, 200))


def _packets(rows):
    return {"t": np.array([r[0] for r in rows]), "ch": np.array([r[1] for r in rows]),
            "off": np.array([r[2] for r in rows]), "lap": np.array([r[3] for r in rows]),
            "is_id": np.array([r[4] for r in rows]), "length": np.full(len(rows), 700)}


def test_connection_streams_drop_inquiry_and_id_and_merge_duplicates():
    s = B.SLOT_S
    rows = [(0.0, 10, 0.02, 0x37DC48, False), (s, 50, 0.02, 0x37DC48, False),
            (s, 50, 0.03, 0x37DC48, False),                      # same burst, overlapping file
            (2 * s, 7, 0.4, 0x37DC48, False),                    # off the raster
            (3 * s, 9, 0.01, 0x37DC48, True),                    # ID packet (page)
            (4 * s, 3, 0.01, B.GIAC_LAP, False),                 # inquiry
            (5 * s, 33, 0.01, 0x37DC48, False)]
    st = B.connection_streams(_packets(rows), "rec", min_slots=1)
    assert len(st) == 1 and st[0].lap == 0x37DC48
    assert st[0].k.tolist() == [0, 1, 5] and st[0].ch.tolist() == [10, 50, 33]


def test_kernel_compiled_and_numpy_agree_and_stay_in_band():
    A = B.address28(PHONE)
    clk = np.random.default_rng(1).integers(0, 1 << 28, 3000) & ~1
    h = B.hop_basic(clk, A)
    assert h.min() >= 0 and h.max() < 79 and np.unique(h).size == 79
    if B._numba is not None:
        args = B._kernel_inputs(A)
        for same in (False, True):
            hn = [B._hop1(int(c), *args, B._I1A, B._I2A, B.BANK, same) for c in clk[:300]]
            assert hn == B.hop_basic(clk[:300], A, same_channel=same).tolist()
    # AFH's same-channel mechanism: the slave slot reuses the master slot's channel
    m = clk[clk & 2 == 0][:50]
    assert np.array_equal(B.hop_basic(m + 2, A, same_channel=True), B.hop_basic(m, A))


@pytest.mark.skipif(B._numba is None, reason="the 2^27 clock search needs numba to be quick")
def test_clock_search_and_afh_switch_on_a_synthetic_piconet():
    rng = np.random.default_rng(2)
    A = B.address28("74:2A:8A:74:E4:B1")
    c0 = int(rng.integers(0, 1 << 27)) * 2
    k = np.unique(rng.integers(0, 6000, 900))
    same = k >= 3000                                # adaptive hopping from slot 3000 on
    ch = np.where(same, B.hop_basic((c0 + 2 * k) & 0xFFFFFFF, A, same_channel=True),
                  B.hop_basic((c0 + 2 * k) & 0xFFFFFFF, A))
    ch[7] = (ch[7] + 5) % 79                        # one wrong detection
    got = B.find_clock(k[:16] - k[0], ch[:16], A, tol=1)
    assert (c0 + 2 * k[0]) & 0xFFFFFFF in got
    r = B.recover_rule(k, ch, A, starts=(0.1,))
    assert r["clock0"] == c0 and r["either"] > 0.99
    sw = B.afh_switch(k, ch, A, c0)
    assert abs(sw["switch_slot"] - 3000) <= 40 and sw["explained"] > 0.99


def test_metadata_covers_every_recording_with_its_addresses():
    meta = B.load_metadata(E54.DEFAULT_META)
    assert len(meta) == 102
    jbl = meta["JBL_TUNE510BT-recording_1-paired"]
    assert jbl["bd_addr"] == "74:2A:8A:74:E4:B1" and jbl["master_bd_addr"] == PHONE
    assert json.loads(E54.DEFAULT_META.read_text())["source"]["licence"].startswith("CC-BY-SA")


@pytest.mark.skipif(B._numba is None, reason="the 2^27 clock search needs numba to be quick")
def test_exp54_episode_scores_single_detection_slots_and_the_rule():
    rng = np.random.default_rng(4)
    A = B.address28(PHONE)
    c0 = int(rng.integers(0, 1 << 27)) * 2
    W = 400
    k = np.sort(rng.choice(W, 120, replace=False))
    ch = B.hop_basic((c0 + 2 * k) & 0xFFFFFFF, A, same_channel=True)
    obs = list(zip(k.tolist(), ch.tolist())) + [(int(k[10]), int((ch[10] + 1) % 79))]   # ambiguous slot
    task = {"piconet": "p", "win": 0, "k0": 0, "window": W, "obs": obs, "blind": [0, 1, 78],
            "p_d": 0.3, "p_fa": 1e-4, "rule_mode": "afh", "rule_reason": "", "address": PHONE}
    r = E54.run_task(task)
    assert r["n_single"] == 119 and r["n_occupied"] == 120
    # a few clocks fit the first half; the online filter may miss a hop before it settles
    assert r["rule"]["fit"] and r["rule"]["top1_steady"] >= 0.95
    assert r["proposed"]["n_scored"] == r["ppm"]["n_scored"] == int(np.sum(np.delete(k, 10) >= 1))


def test_null_margin_mechanism_and_preserves_genuine_sources():
    """The abstention gate (exp54): a soft winner must beat H_0 by the per-hop
    margin; H_0 and exact claims are exempt; a genuine chaotic source still clears it."""
    import numpy as np
    from fhew.channels import ChannelSet
    from fhew.sensor import SensorModel
    from fhew.config import build_bank
    from fhew.generators import make_generator
    from experiments import exp54_bluetooth_rusins as E54

    M = 79
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(p_d=0.6, p_fa=1e-4)
    bank = build_bank(ch, 320, sensor, E54.bank_specs(),
                      stopping={"kind": "msprt", "delta": 0.05}, null_margin=0.5)
    bank.reset()
    soft = next(k for k, h in enumerate(bank._hyps) if h.label == "chaos")
    bank._n_clean = 100
    bank.cum_loglik[0] = 0.0                       # H_0
    bank._next_hops[soft] = ch.uniform()          # a soft (non-exact) forecast
    bank.cum_loglik[soft] = 40.0                   # 0.40 nats / hop: below the gate
    assert not bank._passes_null_margin(soft)
    bank.cum_loglik[soft] = 70.0                   # 0.70 nats / hop: above the gate
    assert bank._passes_null_margin(soft)
    assert bank._passes_null_margin(0)             # H_0 is never gated
    exact = next((k for k, h in enumerate(bank._hyps) if h.label in ("lcg_full", "weak_seed")), None)
    if exact is not None:                          # an exact claim is exempt (refutation governs)
        bank._next_hops[exact] = np.eye(M)[3]
        bank.cum_loglik[exact] = 1.0
        assert bank._passes_null_margin(exact)

    # safety: a genuine chaotic source still declares with the gate on (no false negative).
    seq = make_generator("logistic", M, rng=np.random.default_rng(2)).sequence(300)
    obs = sensor.observe(np.asarray(seq), ch, np.random.default_rng(2))
    b2 = build_bank(ch, 320, sensor, E54.bank_specs(),
                    stopping={"kind": "msprt", "delta": 0.05}, null_margin=E54.NULL_MARGIN)
    b2.reset()
    declared = False
    for o in obs:
        b2.update(o)
        declared = declared or b2.declared
    assert declared


def test_floor_families_bar_declaration_but_keep_posterior():
    """markov/chaos as the none-of-the-above floor (exp54): a bank with them listed as
    floor families never *declares* them, while an exact-recovery family still declares."""
    import numpy as np
    from fhew.channels import ChannelSet
    from fhew.sensor import SensorModel
    from fhew.config import build_bank
    from fhew.generators import make_generator
    from experiments import exp54_bluetooth_rusins as E54

    M = 79
    ch = ChannelSet.of_size(M)
    sensor = SensorModel(p_d=0.6, p_fa=1e-4)

    def run(seq, floor):
        rng = np.random.default_rng(0)
        obs = sensor.observe(np.asarray(seq), ch, rng)
        bank = build_bank(ch, len(seq) + 8, sensor, E54.bank_specs(),
                          stopping={"kind": "msprt", "delta": 0.05}, floor_families=floor)
        bank.reset()
        for o in obs:
            bank.update(o)
            if bank.declared:
                return bank._hyps[bank.declared_index].label
        return None

    chaos = make_generator("logistic", M, rng=np.random.default_rng(2)).sequence(300)
    # with the flexible families declarable, a chaotic stream is named 'chaos';
    # as floor families, the same stream abstains.
    assert run(chaos, frozenset()) == "chaos"
    assert run(chaos, E54.FLOOR_FAMILIES) is None
    # an exact-recovery family is unaffected by the floor list.
    lcg = make_generator("lcg_full", M, rng=np.random.default_rng(3)).sequence(300)
    assert run(lcg, E54.FLOOR_FAMILIES) == "lcg_full"

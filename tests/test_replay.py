"""Recorded hops in the closed loop (fhew.replay) and CaM on real sequences (exp74)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.cam_jobs import duel_job
from fhew.allocator import EffectModel
from fhew.cam import CaMCalibrator, miss_target, unbiased_weights
from fhew.channels import ChannelSet
from fhew.duel import OTSJammer, run_duel
from fhew.replay import OUT_OF_BAND, RecordedReceiver, TapeEmitter
from fhew.selfint import SelfInterferenceModel
from fhew.sensor import SensorModel

M = 8


# ------------------------------------------------------------------ tape emitter
def test_tape_emitter_replays_and_normalises_out_of_band():
    em = TapeEmitter([3, -7, 5, 0])
    assert [em.next_channel(None) for _ in range(4)] == [3, OUT_OF_BAND, 5, 0]
    with pytest.raises(IndexError):
        em.next_channel(None)
    em.reset()
    assert em.next_channel(None) == 3
    with pytest.raises(ValueError):
        TapeEmitter([])


def _jammer(ch, sensor, cam=None, window=60):
    eff = EffectModel(ch)
    return OTSJammer(ch, sensor, eff, budget=ch.size * float(eff.costs().max()),
                     plan="conformal", cam=cam, horizon=window + 8)


def test_run_duel_replays_the_tape_and_never_covers_out_of_band():
    ch = ChannelSet.of_size(M)
    rng = np.random.default_rng(0)
    tape = np.array([(3 * t) % M for t in range(60)])
    tape[::7] = OUT_OF_BAND
    sensor = SensorModel(0.9, 0.01)
    res = run_duel(TapeEmitter(tape), _jammer(ch, sensor), sensor, ch, rng, window=60)
    seen = np.array([r.true_channel for r in res.slots])
    assert np.array_equal(seen, tape)
    oob = [r for r in res.slots if r.true_channel < 0]
    assert oob and all(not r.covered and not r.denied and r.effect_on_true == 0.0
                       for r in oob)
    # in-band hops are covered at least sometimes (the failure control for the line above:
    # a run that covered nothing would make the out-of-band check vacuous)
    assert any(r.covered for r in res.slots if r.true_channel >= 0)


# ------------------------------------------------------------- out-of-band sensing
def test_sensors_see_only_false_alarms_on_an_out_of_band_hop():
    ch = ChannelSet.of_size(M)
    rng = np.random.default_rng(1)
    # no false alarms: an out-of-band hop produces nothing, an in-band one a detection
    quiet = SensorModel(1.0, 0.0)
    assert quiet.observe([OUT_OF_BAND], ch, rng)[0].detections == ()
    assert len(quiet.observe([2], ch, rng)[0].detections) == 1
    si = SelfInterferenceModel.binary(0.999, 0.0)
    assert si.observe(OUT_OF_BAND, np.zeros(M), rng).detections == ()
    # with false alarms the rate per channel is P_fa on every channel (none is the hop)
    noisy = SelfInterferenceModel.binary(0.9, 0.2)
    hits = np.array([noisy.observe(OUT_OF_BAND, np.zeros(M), rng).detection_mask()
                     for _ in range(4000)])
    assert np.allclose(hits.mean(0), 0.2, atol=0.03)


# --------------------------------------------------------------- recorded receiver
def test_recorded_receiver_blanks_transmit_channels_only():
    mask = np.zeros((3, M), dtype=bool)
    mask[0, [1, 4]] = True
    mask[1, 6] = True
    rec = RecordedReceiver(mask, 0.9, 0.01)
    power = np.zeros(M)
    power[4] = 1.0
    o = rec.observe(0, power, None, slot=0)
    assert [d.channel for d in o.detections] == [1]
    assert o.blanked == frozenset({4})
    d, f = np.asarray(o.channel_pd), np.asarray(o.channel_pfa)
    assert d[4] == 0.0 and f[4] == 0.0 and d[1] == pytest.approx(0.9)
    o2 = rec.observe(0, np.zeros(M), None, slot=1)
    assert [x.channel for x in o2.detections] == [6] and o2.blanked == frozenset()
    ideal = RecordedReceiver(mask, 0.9, 0.01, blank=False)
    assert [x.channel for x in ideal.observe(0, power, None, slot=0).detections] == [1, 4]


# ----------------------------------------------- CaM reads out-of-band as covered
def test_cam_is_unbiased_for_the_in_band_miss_not_the_full_stream_miss():
    """E[e_hat | hop out of band] = K = 0: the same as a covered hop (Proposition O)."""
    S = [0, 2, 5]
    d = np.full(M, 0.8)
    f = np.full(M, 0.03)
    d[S] = 0.0
    f[S] = 0.0
    phi = miss_target(S, M)
    K, w = unbiased_weights(phi, d, f)
    assert K == pytest.approx(0.0)
    rng = np.random.default_rng(2)
    n = 60_000
    D = rng.random((n, M)) < f          # an out-of-band hop: false alarms only
    est = K + ((D - f) * w).sum(1)
    assert abs(est.mean()) < 0.02        # reads as covered (in-band miss bit = 0) ...
    assert abs(est.mean() - 1.0) > 0.9   # ... not as the full-stream miss it is


def test_cam_bound_holds_in_band_and_fails_full_stream_with_out_of_band_hops():
    """Closed loop on a tape: the exp74 prediction on a case small enough for a test."""
    tape = np.array([(5 * t) % 16 for t in range(300)])
    rng = np.random.default_rng(0)
    tape_oob = tape.copy()
    tape_oob[rng.random(tape.size) < 0.2] = OUT_OF_BAND
    job = dict(M=16, seed=1, true_sensor=(0.8, 0.02), window=300, si={"kind": "binary"},
               calibrate_on="cam")
    clean = duel_job({**job, "tape": tape.tolist()})
    oob = duel_job({**job, "tape": tape_oob.tolist()})
    # control: with every hop in band both checks agree and hold
    assert not clean["cam_cs_violated"] and not clean["cam_cs_violated_inband"]
    assert oob["oob_frac"] > 0.1
    assert not oob["cam_cs_violated_inband"]
    assert oob["cam_cs_violated"]
    assert oob["coverage_inband"] > oob["coverage"] + 0.1


# ----------------------------------------------------------------- IPW baseline
def test_ipw_step_weights_the_clean_label_by_the_past_propensity():
    ch = ChannelSet.of_size(M)
    jam = _jammer(ch, SensorModel(0.9, 0.01))
    a0 = jam.cpred.alpha_t
    jam._pending_set = [0, 1]
    jam._ipw_step(5)                     # first slot: pi = (0+1)/(0+2), clean miss
    assert jam.cpred.alpha_t == pytest.approx(a0 + 0.03 * (0.1 - 1 / 0.5))
    a1 = jam.cpred.alpha_t
    jam._pending_set = [0, 1]
    jam._ipw_step(None)                  # unobserved slot books e = 0
    assert jam.cpred.alpha_t == pytest.approx(min(a1 + 0.03 * 0.1, 1.0))
    a2 = jam.cpred.alpha_t
    jam._pending_set = [0, 1]
    jam._ipw_step(0)                     # a covered clean label books 0 ...
    assert jam.cpred.alpha_t == pytest.approx(min(a2 + 0.03 * 0.1, 1.0))
    assert (jam._ipw_n, jam._ipw_obs) == (3, 2)   # ... and pi used past slots only


# --------------------------------------------------------------- exp74 plumbing
def test_exp74_rates_box_and_rotation():
    from experiments import exp74_cam_real as E

    tape = np.array([1, 2, -1, 3, 0, 1, 2, -1])
    mask = np.zeros((tape.size, 4), dtype=bool)
    for t, c in enumerate(tape):
        if c >= 0 and t % 4:            # two of the six in-band hops missed
            mask[t, c] = True
    mask[0, 3] = True                    # one false alarm off the hop
    c = E.counts(tape, mask)
    assert (c["hits"], c["hops"], c["fa"], c["cells"]) == (4, 6, 1, mask.size - 6)
    pd, pfa = E.rates(c)
    assert pd == pytest.approx(4 / 6) and pfa == pytest.approx(1 / (mask.size - 6))
    assert E.operating_point(1.0, 0.0) == (0.99, 1e-4)
    (pd_lo, pd_hi), (fa_lo, fa_hi) = E.sensor_box(c)
    assert pd_lo < 4 / 6 < pd_hi and fa_lo < pfa < fa_hi and pd_lo > fa_hi
    # Clopper-Pearson is exact: at 0 of n the upper bound solves (1 - p)^n = a/2
    lo, hi = E.clopper_pearson(0, 100, 0.95)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 100))
    # the engagement stretch is the recording after the held-out part, rotated
    lk = E.Link("Futaba (affine)", "toy", 8, np.array([(3 * t) % 8 for t in range(80)]),
                {"captured": np.eye(8, dtype=bool)[[(3 * t) % 8 for t in range(80)]]})
    h = E.split(80)
    u = E.unit_setup(lk, "captured", 1, 5)
    assert np.array_equal(u["tape"], np.roll(lk.tape[h:], -u["offset"]))
    assert u["point"] == (0.99, 1e-4) and u["held"]["hops"] == h
    offs = [E.unit_setup(lk, "captured", s, 5)["offset"] for s in range(5)]
    assert len(set(offs)) == 5           # distinct start offsets


def test_exp74_a1_check_separates_iid_from_bursty_detections():
    from experiments import exp74_cam_real as E

    rng = np.random.default_rng(3)
    n, m = 20_000, 16
    tape = rng.integers(0, m, n)
    iid = E.simulate_mask(tape, m, (0.8, 0.02), rng)
    a = E.a1_check(tape, iid)
    # failure control: independent detections must read as independent
    assert abs(a["miss_lag1"]) < 0.03 and abs(a["fa_count_lag1"]) < 0.03
    assert a["fa_persistence"] == pytest.approx(1.0, abs=0.15)
    assert a["adjacent_fa_share"] == pytest.approx(a["adjacent_fa_share_iid"], abs=0.02)
    # bursty misses (runs of 5 missed slots) and a stuck false alarm must not
    bursty = iid.copy()
    for s in range(0, n, 50):
        bursty[np.arange(s, s + 5), tape[s:s + 5]] = False
    bursty[:, 7] |= (np.arange(n) // 20) % 2 == 0
    b = E.a1_check(tape, bursty)
    assert b["miss_lag1"] > 0.2 and b["fa_persistence"] > 2.0


def test_exp74_tiny_run():
    from experiments import exp74_cam_real as E

    seq = [(3 * t) % 8 for t in range(90)]
    lk = E.Link("Futaba (affine)", "toy", 8, np.array(seq),
                {"captured": np.eye(8, dtype=bool)[seq]})
    jobs = E.build_jobs([lk], n_seeds=2)
    assert len(jobs) == 2 * len(E.ARMS)
    robust = [j for (k, j) in jobs if k[3] == "CaM robust"][0]
    assert robust["robust_box"] is not None and robust["cam_robust"]
    rows = E.run_all(jobs, processes=1)
    by_arm = {k[3]: r for (k, _), r in zip(jobs, rows)}
    assert by_arm["CaM nominal"]["coverage_inband"] > 0.8
    assert not by_arm["CaM nominal"]["cam_cs_violated_inband"]
    assert by_arm["naive"]["set_size"] > by_arm["CaM nominal"]["set_size"]


def test_exp74_recorded_ble_keeps_the_sniffers_column():
    from experiments import exp74_cam_real as E

    tape = np.array([22, 3, 22, 5, 22, 7] * 20)
    col = np.zeros(tape.size, dtype=bool)
    col[[0, 4, 6, 9]] = True                      # three sightings of hops on 22, one stray
    lk = E.Link("BLE CSA#2 (keyed)", "BLE toy", 37, tape, {"ch22 real": None},
                simulated_sensor=(0.9, 0.0), real_column=(22, col))
    m0 = E.link_mask(lk, tape, "ch22 real", 0)
    m1 = E.link_mask(lk, tape, "ch22 real", 1)
    assert np.array_equal(m0[:, 22], col) and np.array_equal(m1[:, 22], col)
    off = np.ones(37, dtype=bool)
    off[22] = False
    assert not np.array_equal(m0[:, off], m1[:, off])   # the other channels are redrawn
    inb = tape != 22
    assert m0[np.flatnonzero(inb), tape[inb]].mean() == pytest.approx(0.9, abs=0.1)

"""Tests for the three cheap dedicated experts added for the extended families:
GF(p) linear-recurrence recovery (pary_bm), without-replacement (per-frame
permutation), and two-level sub-band prediction.

Each is checked for: the accuracy lift on its target family, graceful behaviour
(no false confidence) on a source it does not match, and wiring into the
prediction expert specs.
"""

import numpy as np
import pytest

from fhew.channels import ChannelSet
from fhew.config import prediction_expert_specs
from fhew.experts import (
    PAryLinearRecurrenceHypothesis,
    SubbandHypothesis,
    WithoutReplacementHypothesis,
    build_hypothesis,
    HypothesisSpec,
    _gf_solve,
)
from fhew.generators import make_generator
from fhew.likelihood import SensorAwareEmission
from fhew.sensor import SensorModel

M = 16
CH = ChannelSet.of_size(M)
PERFECT = SensorModel(p_d=1.0, p_fa=0.0)


def _drive(h, sensor, true_channels, rng):
    """Feed one hypothesis a sensed stream; return its top-1 hit per next hop."""
    em = SensorAwareEmission(sensor)
    obs = sensor.observe(np.asarray(true_channels), CH, rng)
    hits = []
    for t, o in enumerate(obs[:-1]):
        h.step(em.log_emission(o))
        oc = getattr(h, "observe_clean", None)
        if oc is not None:
            oc(o.detections[0].channel if len(o.detections) == 1 else None)
        hits.append(int(np.argmax(h.predict_next()) == true_channels[t + 1]))
    return hits


def _topk_cover(h, sensor, true_channels, rng, k):
    em = SensorAwareEmission(sensor)
    obs = sensor.observe(np.asarray(true_channels), CH, rng)
    cov = []
    for t, o in enumerate(obs[:-1]):
        h.step(em.log_emission(o))
        h.observe_clean(o.detections[0].channel if len(o.detections) == 1 else None)
        topk = set(np.argsort(h.predict_next())[-k:].tolist())
        cov.append(int(int(true_channels[t + 1]) in topk))
    return cov


# ------------------------------------------------------------- GF(p) solver ----
def test_gf_solve_round_trips_mod_prime():
    p = 13
    A = [[2, 1], [3, 4]]
    x = [5, 7]
    b = [(A[i][0] * x[0] + A[i][1] * x[1]) % p for i in range(2)]
    assert _gf_solve(A, b, p) == x
    # singular system returns None
    assert _gf_solve([[2, 4], [1, 2]], [1, 3], p) is None


# ------------------------------------------- pary_bm: lempel_greenberger -> 1.0 -
def test_pary_bm_locks_lempel_greenberger():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        g = make_generator("lempel_greenberger", M, rng=rng)
        truth = g.sequence(120)
        h = PAryLinearRecurrenceHypothesis("pary_bm", CH)
        hits = _drive(h, PERFECT, truth, np.random.default_rng(100 + seed))
        assert np.mean(hits[40:]) > 0.95                 # locked and predicting exactly


def test_pary_bm_recovers_any_affine_gf_p_recurrence():
    # a hand-built affine recurrence over GF(13): c_t = 3 c_{t-1} + 5 c_{t-2} + 2
    p = 13
    seq = [1, 4]
    for _ in range(120):
        seq.append((3 * seq[-1] + 5 * seq[-2] + 2) % p)
    truth = np.array(seq[:120]) % M
    h = PAryLinearRecurrenceHypothesis("pary_bm", CH, prime=p)
    hits = _drive(h, PERFECT, truth, np.random.default_rng(0))
    assert np.mean(hits[30:]) > 0.95


def test_pary_bm_does_not_lock_a_keyed_csprng():
    # no low-order GF(p) recurrence fits -> must stay near chance (no false break)
    acc = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        truth = make_generator("csprng", M, rng=rng).sequence(160)
        h = PAryLinearRecurrenceHypothesis("pary_bm", CH)
        acc.append(np.mean(_drive(h, PERFECT, truth, np.random.default_rng(seed))))
    assert np.mean(acc) < 0.20                           # ~ chance, far below a lock


# --------------------------------- without_replacement: permutation_frame -> ~0.2
def test_without_replacement_beats_chance_on_permutation_frame():
    acc = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        truth = make_generator("permutation_frame", M, rng=rng).sequence(200)
        h = WithoutReplacementHypothesis("wr", CH)
        acc.append(np.mean(_drive(h, PERFECT, truth, np.random.default_rng(seed))[20:]))
    assert np.mean(acc) > 0.15                            # well above the 1/16 floor


def test_without_replacement_nails_the_last_hop_of_a_frame():
    # once M-1 of the M channels of a frame are seen, the last is certain
    rng = np.random.default_rng(0)
    truth = make_generator("permutation_frame", M, rng=rng).sequence(M).tolist()
    h = WithoutReplacementHypothesis("wr", CH)
    em = SensorAwareEmission(PERFECT)
    obs = PERFECT.observe(np.asarray(truth), CH, np.random.default_rng(1))
    for t in range(M - 1):
        h.step(em.log_emission(obs[t]))
        h.observe_clean(int(truth[t]))
    # after M-1 distinct channels, predict_next must put ~all mass on the last one
    assert int(np.argmax(h.predict_next())) == truth[M - 1]
    assert h.predict_next().max() > 0.9


def test_without_replacement_is_harmless_on_with_replacement_source():
    # a keyed CSPRNG draws with replacement: the expert must stay near chance
    rng = np.random.default_rng(3)
    truth = make_generator("csprng", M, rng=rng).sequence(160)
    h = WithoutReplacementHypothesis("wr", CH)
    assert np.mean(_drive(h, PERFECT, truth, np.random.default_rng(3))[20:]) < 0.20


# -------------------------------------------- subband: band set covers ~1.0 -----
def test_subband_band_set_covers_the_true_hop():
    # top-(2*band_size)=8 channels (two bands) should cover the true hop ~always
    acc = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        truth = make_generator("subband_hop", M, rng=rng, n_bands=4, band_dwell=5).sequence(200)
        h = SubbandHypothesis("sb", CH, n_bands=4)
        acc.append(np.mean(_topk_cover(h, PERFECT, truth, np.random.default_rng(seed), k=8)[20:]))
    assert np.mean(acc) > 0.9


def test_subband_flattens_on_a_structureless_source():
    # uniform source: the band chain stays flat, so top-8 coverage ~ 8/16 = 0.5
    rng = np.random.default_rng(1)
    truth = make_generator("uncoordinated_fh", M, rng=rng).sequence(200)
    h = SubbandHypothesis("sb", CH, n_bands=4)
    cov = np.mean(_topk_cover(h, PERFECT, truth, np.random.default_rng(1), k=8)[20:])
    assert 0.35 < cov < 0.65


# ------------------------------------------------------------------- wiring -----
def test_extended_experts_wired_into_prediction_specs():
    labels = {s.label for s in prediction_expert_specs(M)}
    assert {"pary_bm", "without_replacement", "subband"} <= labels
    off = {s.label for s in prediction_expert_specs(M, extended=False)}
    assert not ({"pary_bm", "without_replacement", "subband"} & off)
    for s in prediction_expert_specs(M):
        if s.kind in ("pary_bm", "without_replacement", "subband"):
            assert build_hypothesis(s, CH, 64) is not None


@pytest.mark.parametrize("kind,family", [("pary_bm", "lempel_greenberger"),
                                          ("without_replacement", "permutation_frame"),
                                          ("subband", "subband_hop")])
def test_build_hypothesis_constructs_each_new_kind(kind, family):
    h = build_hypothesis(HypothesisSpec(kind, family, kind), CH, 64)
    h.reset()
    d = h.predict_next()
    assert d.shape == (M,) and abs(float(d.sum()) - 1.0) < 1e-6

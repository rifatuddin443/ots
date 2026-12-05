"""Online conformal baselines (DtACI, SAOCP-style, split CP, plug-in), batch CRC,
look-through self-blanking and the blanking-aware emission."""

import numpy as np
import pytest

from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.conformal import aps_set
from fhew.duel import OTSJammer, blank_jammed, run_duel
from fhew.evasion import NO_EVASION_CFG, AdaptiveEvasionGenerator
from fhew.online_conformal import (
    ACICalibrator,
    DtACICalibrator,
    PlugInCalibrator,
    SAOCPCalibrator,
    SplitConformalCalibrator,
    aps_score,
    crc_lambda,
    score_trace,
    set_at,
    worst_window,
)
from fhew.rl.psro import fast_ots_specs
from fhew.sensor import Detection, Observation, SensorModel


def _toy_trace(T=1500, M=8, seed=0, switch=None):
    """A predictive trace whose calibration changes at ``switch``.

    Before the switch the label is drawn from ``p`` (calibrated); after it the
    label is drawn uniformly (the model is suddenly overconfident).
    """
    rng = np.random.default_rng(seed)
    ps, lab = [], []
    for t in range(T):
        p = rng.dirichlet(np.full(M, 0.3))
        ps.append(p)
        if switch is not None and t >= switch:
            lab.append(int(rng.integers(0, M)))
        else:
            lab.append(int(rng.choice(M, p=p)))
    lab = np.asarray(lab)
    return np.asarray(ps), lab, lab.copy()


def test_aps_score_matches_set_membership():
    rng = np.random.default_rng(1)
    for _ in range(200):
        p = rng.dirichlet(np.ones(6))
        y = int(rng.integers(0, 6))
        q = float(rng.uniform(0, 1))
        s = aps_score(p, y)
        top = int(np.argmax(p)) == y
        assert (y in set_at(p, q)) == (s < q or top)
    assert set_at(np.ones(4) / 4, 1.0) and len(set_at(np.ones(4) / 4, 1.0)) == 4
    assert set_at([0.7, 0.2, 0.1], 0.5) == aps_set([0.7, 0.2, 0.1], 0.5)


@pytest.mark.parametrize("cls", [ACICalibrator, DtACICalibrator, SAOCPCalibrator])
def test_online_calibrators_reach_target_on_a_calibrated_stream(cls):
    ps, clean, tru = _toy_trace(T=2000, seed=3)
    sc = score_trace(cls(alpha=0.1), ps, clean, tru, window=100)
    assert abs(sc.coverage - 0.9) < 0.04
    assert sc.n_updates == len(ps)


def test_aci_calibrator_long_run_bound_holds_on_any_sequence():
    rng = np.random.default_rng(5)
    cal = ACICalibrator(alpha=0.2, gamma=0.05)
    q1 = cal.q
    for _ in range(800):                       # adversarial-ish labels
        p = rng.dirichlet(np.ones(10) * 0.2)
        y = int(np.argsort(p)[int(rng.integers(3, 10))])   # rarely the top
        cal.update(p, y)
    miss = cal.n_miss / cal.n_updates
    assert miss <= 0.2 + (cal.q - q1) / (0.05 * cal.n_updates) + 1e-9


def test_adaptive_calibrators_recover_after_a_switch_better_than_split_cp():
    ps, clean, tru = _toy_trace(T=1200, seed=7, switch=400)
    split = score_trace(SplitConformalCalibrator(alpha=0.1, n_cal=100), ps, clean, tru,
                        window=100)
    dtaci = score_trace(DtACICalibrator(alpha=0.1), ps, clean, tru, window=100)
    saocp = score_trace(SAOCPCalibrator(alpha=0.1), ps, clean, tru, window=100)
    assert dtaci.coverage > split.coverage + 0.05
    assert saocp.coverage > split.coverage + 0.05
    assert dtaci.worst_window_coverage > split.worst_window_coverage


def test_plug_in_threshold_is_fixed_and_split_cp_freezes():
    ps, clean, tru = _toy_trace(T=300, seed=2)
    pl = PlugInCalibrator(alpha=0.1)
    sp = SplitConformalCalibrator(alpha=0.1, n_cal=50)
    for t in range(300):
        pl.update(ps[t], clean[t])
        sp.update(ps[t], clean[t])
    assert pl.threshold() == pytest.approx(0.9)
    assert sp.q is not None and len(sp.scores) == 50


def test_saocp_expert_lifetimes_follow_the_geometric_cover():
    cal = SAOCPCalibrator(alpha=0.1, g=4)
    assert [cal._nu(t) for t in (1, 2, 3, 4, 8, 12)] == [0, 1, 0, 2, 3, 2]
    ps, clean, tru = _toy_trace(T=200, seed=4)
    score_trace(cal, ps, clean, tru)
    # every live expert is still within its lifetime, and there are O(log t) of them
    assert all(e[3] > cal.t for e in cal.experts)
    assert len(cal.experts) <= 4 * (int(np.log2(cal.t)) + 2)


def test_worst_window():
    assert worst_window([1, 1, 0, 0, 1, 1], 2) == 0.0
    assert worst_window([1, 0, 1], 10) == pytest.approx(2 / 3)


def test_crc_lambda_picks_smallest_feasible_and_flags_infeasible():
    lams = np.linspace(0, 1, 5)
    # loss non-increasing in lambda: 0.9, 0.7, 0.5, 0.3, 0.1 on every slot
    L = np.tile(np.array([0.9, 0.7, 0.5, 0.3, 0.1]), (99, 1))
    lam, ok = crc_lambda(L, lams, alpha=0.32)
    # n/(n+1)*0.3 + 1/100 = 0.307 <= 0.32 -> lambda index 3
    assert ok and lam == pytest.approx(0.75)
    lam, ok = crc_lambda(L, lams, alpha=0.05)
    assert not ok and lam == pytest.approx(1.0)


def test_blank_jammed_removes_detections_and_marks_blanked():
    o = Observation(slot=0, n_channels=4,
                    detections=(Detection(0, 1), Detection(0, 3)))
    pw = np.array([0.0, 1.0, 0.0, 0.0])
    b = blank_jammed(o, pw)
    assert [d.channel for d in b.detections] == [3] and b.blanked == frozenset({1})
    assert blank_jammed(o, pw, aware=False).blanked == frozenset()
    assert blank_jammed(o, np.zeros(4)) is o


def test_blanked_channels_carry_no_evidence_in_the_emission():
    s = SensorModel(p_d=0.9, p_fa=0.02)
    o = Observation(slot=0, n_channels=4, detections=(), blanked=frozenset({2}))
    ll = s.emission_loglikelihood(o)
    assert ll[2] == 0.0 and ll[0] < 0.0          # unseen vs informative miss
    s0 = SensorModel(p_d=0.9, p_fa=0.0)
    ll0 = s0.emission_loglikelihood(o)
    assert ll0[2] == 0.0 and ll0[0] < 0.0


def test_look_through_mode_is_silent_on_look_through_slots_and_calibrates_only_there():
    ch = ChannelSet.of_size(8)
    sensor = SensorModel(0.95, 0.01)
    effect = EffectModel(ch)
    budget = 3.0 * float(effect.costs().max())

    def duel(lt, co):
        rng = np.random.default_rng(11)
        jam = OTSJammer(ch, sensor, effect, budget=budget, plan="knapsack", max_tones=4,
                        specs=fast_ots_specs(), cdt_alpha=0.3)
        em = AdaptiveEvasionGenerator.from_family("lfsr", ch, rng, base_params={"length": 5},
                                                  config=NO_EVASION_CFG)
        return run_duel(em, jam, sensor, ch, rng, window=60, look_through=lt,
                        calibrate_on=co), jam

    res, jam = duel(4, "look_through")
    lt_slots = [r for r in res.slots if r.look_through]
    assert [r.slot for r in lt_slots] == list(range(0, 60, 4))
    silent = effect.effect_on(np.zeros(8), 0)        # zero power: the logistic floor
    assert all(r.effect_on_true == pytest.approx(silent) and not r.denied
               for r in lt_slots)
    # the CDT booked at most one loss per look-through slot (after the first)
    assert len(jam.alloc.cdt.losses) <= len(lt_slots)
    res_n, jam_n = duel(4, "clean")
    assert len(jam_n.alloc.cdt.losses) > len(jam.alloc.cdt.losses)
    with pytest.raises(ValueError):
        duel(4, "bogus")


@pytest.mark.parametrize("which", ["dtaci", "saocp"])
def test_jammer_accepts_a_strongly_adaptive_set_calibrator(which):
    ch = ChannelSet.of_size(8)
    sensor = SensorModel(0.95, 0.01)
    effect = EffectModel(ch)
    rng = np.random.default_rng(3)
    jam = OTSJammer(ch, sensor, effect, budget=3.0 * float(effect.costs().max()),
                    plan="conformal", max_tones=4, specs=fast_ots_specs(), alpha=0.2,
                    set_calibrator=which)
    em = AdaptiveEvasionGenerator.from_family("markov", ch, rng, base_params={"alpha": 0.2},
                                              config=NO_EVASION_CFG)
    res = run_duel(em, jam, sensor, ch, rng, window=80)
    cal = res.meta["calibration"]["set_calibrator"]
    assert cal["n_updates"] > 30 and 0.0 <= cal["miss_rate"] <= 1.0
    with pytest.raises(ValueError):
        OTSJammer(ch, sensor, effect, plan="conformal", set_calibrator="nope")

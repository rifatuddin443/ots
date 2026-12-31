"""Tests for the switch tracker (fhew.tracker) and the control-room session.

The transmitter switching generator mid-engagement is the case the time-anchored
identification bank cannot follow on its own; these check that the tracker
notices the switch, dates it, re-identifies the new generator (including a
counter-based one) and keeps predicting, without false alarms on a stationary
source -- and that the control-room session the dashboard drives respects the
channel-count constraint and produces serialisable records.
"""

import json

import numpy as np
import pytest

from experiments.common import draw_episode_params
from fhew import ChannelSet, SensorModel
from fhew.experts import DeterministicHypothesis
from fhew.generators import make_generator
from fhew.tracker import ExpertLibrary, SwitchTracker, default_protect, tracker_bank_specs

M = 16


@pytest.fixture(scope="module")
def library():
    return ExpertLibrary.build(ChannelSet.of_size(M), 256)


def _drive(tracker, plan, n, sensor, seed):
    """Run ``plan = [(algo, from_slot), ...]`` for ``n`` slots; return truth + steps."""
    rng = np.random.default_rng(seed)
    ch = tracker.channels
    starts = dict((s, a) for a, s in plan)
    gen, truth, steps, hits = None, [], [], []
    for t in range(n):
        if t in starts:
            a = starts[t]
            gen = make_generator(a, ch.size, rng=rng, **draw_episode_params(a, rng))
        c = gen.next_channel()
        if t:
            hits.append(tracker.predict_top1() == c)
        steps.append(tracker.observe(sensor.observe([c], ch, rng, start_slot=t)[0]))
        truth.append(c)
    return truth, steps, hits


def test_register_experts_need_power_of_two_channels():
    assert {s.family for s in tracker_bank_specs(16)} >= {"lfsr", "filtered_lfsr"}
    fams = {s.family for s in tracker_bank_specs(12)}
    assert "lfsr" not in fams and "filtered_lfsr" not in fams and "weak_seed" in fams


def test_protection_grows_as_the_sensor_worsens():
    assert default_protect(SensorModel(1.0, 0.0), M) <= default_protect(SensorModel(0.8, 0.02), M) \
        <= default_protect(SensorModel(0.6, 0.05), M)


def test_segments_share_tables_but_not_state(library):
    tr = SwitchTracker(ChannelSet.of_size(M), SensorModel(1.0, 0.0), library=library)
    a, b = tr._spawn(), tr._spawn()
    ha = [h for h in a.bank.hypotheses if isinstance(h, DeterministicHypothesis)]
    hb = [h for h in b.bank.hypotheses if isinstance(h, DeterministicHypothesis)]
    assert ha and all(x._filter.traj is y._filter.traj for x, y in zip(ha, hb))      # shared table
    assert all(x._filter.log_w is not y._filter.log_w for x, y in zip(ha, hb))       # own weights
    lib = [h for h in library.bank if isinstance(h, DeterministicHypothesis)]
    assert all(x._filter.traj is y._filter.traj for x, y in zip(ha, lib))


def test_switch_to_counter_based_generator_is_detected_and_identified(library):
    """LFSR, then a freshly keyed weak-seed PRNG: only a segment anchored at the
    switch can lock onto the weak seed's counter-0 output."""
    sensor = SensorModel(1.0, 0.0)
    tr = SwitchTracker(ChannelSet.of_size(M), sensor, library=library)
    _, steps, hits = _drive(tr, [("lfsr", 0), ("weak_seed", 50)], 100, sensor, seed=11)
    assert [d for d, _ in tr.switches if d < 50] == []                  # no alarm before the switch
    det = [(d, s) for d, s in tr.switches if d >= 50]
    assert det and det[0][0] - 50 <= 3 and det[0][1] == 50              # caught fast, dated exactly
    end = steps[-1].ident
    assert end.label == "weak_seed" and end.locked and end.start_slot == 50
    assert all(hits[-20:])                                              # predicting every hop again


def test_noisy_switch_between_known_families(library):
    sensor = SensorModel(0.9, 0.01)
    tr = SwitchTracker(ChannelSet.of_size(M), sensor, library=library)
    _, steps, hits = _drive(tr, [("tent", 0), ("lcg", 60)], 120, sensor, seed=5)
    assert steps[59].ident.label == "chaos"
    assert any(d >= 60 for d, _ in tr.switches)
    assert steps[-1].ident.label == "lcg" and steps[-1].ident.locked
    assert np.mean(hits[-20:]) >= 0.8


def test_no_false_switch_or_algebraic_claim_on_a_csprng(library):
    sensor = SensorModel(0.8, 0.02)
    tr = SwitchTracker(ChannelSet.of_size(M), sensor, library=library)
    _, steps, _ = _drive(tr, [("csprng", 0)], 120, sensor, seed=3)
    assert tr.switches == []
    algebraic = {"lfsr", "filtered_lfsr", "lcg", "lcg_full", "weak_seed"}
    assert not any(s.ident.locked and s.ident.label in algebraic for s in steps)


def test_control_session_runs_a_switch_plan():
    from dashboard.control import ControlSession, run_plan
    s = ControlSession(8, 90, p_d=1.0, p_fa=0.0, seed=2)
    rows = run_plan(s, [("lcg", 0), ("henon", 45)])
    assert [r["algo"] for r in rows] == ["lcg", "henon"]
    assert rows[0]["id_correct"] and rows[1]["id_correct"]
    assert rows[1]["detect_delay"] is not None and rows[1]["detect_delay"] <= 5
    assert s.done and len(s.records) == 90
    json.dumps({"info": s.info(), "records": s.records})                # what the server sends
    rec = s.records[-1]
    assert set(rec) >= {"hop", "algo", "truth", "dets", "call", "hit", "next", "id", "post", "switch_detected"}
    assert len(rec["post"]) == len(s.labels)


def test_control_session_closed_loop_record_shape():
    """With evasion + deception on, records carry the closed-loop fields and stay
    JSON-serialisable (what the server streams to the page)."""
    from dashboard.control import ControlSession
    s = ControlSession(16, 60, p_d=1.0, p_fa=0.0, seed=3, evade=True, deceive=True,
                       n_decoys=2, max_tones=3)
    info = s.info()
    assert info["closed_loop"] and info["evade"] and info["deceive"] and info["n_decoys"] == 2
    recs = s.step("lfsr", 40)
    json.dumps({"info": info, "records": recs})
    assert recs[0]["lit"] == [] and recs[0]["denied"] is False          # no jam on hop 1
    r = recs[-1]
    assert set(r) >= {"lit", "next_lit", "denied", "decoys", "pressure"}
    assert all(0 <= c < 16 for c in r["lit"]) and len(r["lit"]) <= 3
    assert all(0 <= c < 16 for c in r["decoys"])


def test_control_session_open_loop_unchanged():
    """No adversary -> no closed-loop fields on the records (back-compat)."""
    from dashboard.control import ControlSession
    s = ControlSession(16, 30, p_d=1.0, p_fa=0.0, seed=6)
    assert not s.info()["closed_loop"]
    r = s.step("lfsr", 20)[-1]
    assert "lit" not in r and "denied" not in r


def test_control_session_evasion_escapes_the_jammer():
    """A fixed LFSR tape is almost perfectly predicted (so fully jammable); turning on
    evasion collapses the prediction and lets most hops through the barrage."""
    from dashboard.control import ControlSession
    base = ControlSession(16, 120, p_d=1.0, p_fa=0.0, seed=4)
    base.step("lfsr", 120)
    base_top1 = np.mean([r["hit"] for r in base.records if r["hit"] is not None])
    assert base_top1 > 0.8
    ev = ControlSession(16, 120, p_d=1.0, p_fa=0.0, seed=4, evade=True, max_tones=3)
    ev.step("lfsr", 120)
    ev_top1 = np.mean([r["hit"] for r in ev.records if r["hit"] is not None])
    denial = np.mean([r["denied"] for r in ev.records if r["hop"] > 1])
    assert ev_top1 < base_top1 - 0.3
    assert denial < 0.5


def test_control_session_jammer_live_scores_a_passive_baseline():
    """``jammer_live`` runs the predict-then-jam loop against a PASSIVE transmitter, so a
    plain run gains ``lit``/``denied`` and serves as the scoreboard's matched baseline. On a
    perfectly predicted LFSR tape the passive radio is denied almost every hop."""
    from dashboard.control import ControlSession
    base = ControlSession(16, 100, p_d=1.0, p_fa=0.0, seed=11, jammer_live=True)
    assert base.info()["closed_loop"] and base.info()["jammer_live"]
    assert not base.evade and not base.deceive
    base.step("lfsr", 100)
    r = base.records[-1]
    assert set(r) >= {"lit", "next_lit", "denied"}          # scored like a closed loop
    assert "pressure" not in r and "decoys" not in r        # but the transmitter is passive
    denial = np.mean([x["denied"] for x in base.records if x["hop"] > 1])
    assert denial > 0.8                                     # the passive radio gets hammered


def test_control_session_scoreboard_pair_is_matched_and_fair():
    """The scoreboard pairs a passive baseline with a red-team run on the SAME seed. Deception
    only corrupts observations, so the carrier (true channel sequence) must be identical to the
    baseline's -- the only measured difference is the countermeasure. Evasion then drops denial."""
    from dashboard.control import ControlSession
    base = ControlSession(16, 90, p_d=1.0, p_fa=0.0, seed=12, jammer_live=True)
    base.step("lfsr", 90)
    dec = ControlSession(16, 90, p_d=1.0, p_fa=0.0, seed=12, deceive=True, decoy="lcg", n_decoys=2)
    dec.step("lfsr", 90)
    assert base.truth == dec.truth                          # deception leaves the carrier intact
    ev = ControlSession(16, 90, p_d=1.0, p_fa=0.0, seed=12, evade=True, max_tones=3)
    ev.step("lfsr", 90)
    base_denial = np.mean([r["denied"] for r in base.records if r["hop"] > 1])
    ev_denial = np.mean([r["denied"] for r in ev.records if r["hop"] > 1])
    assert ev_denial < base_denial - 0.3                    # fighting back measurably helps


def test_control_session_deception_can_mislead_identification():
    """A keyed CSPRNG is correctly 'unknown'; coherent LFSR decoys drag the ID to a
    false algebraic break -- the active-adversary counterpart of the H_0 story."""
    from dashboard.control import ControlSession
    base = ControlSession(16, 120, p_d=0.95, p_fa=0.01, seed=5)
    base.step("csprng", 120)
    assert base.records[-1]["id"]["label"] != "lfsr"
    dec = ControlSession(16, 120, p_d=0.95, p_fa=0.01, seed=5, deceive=True,
                         decoy="lfsr", n_decoys=3)
    dec.step("csprng", 120)
    assert dec.records[-1]["id"]["label"] == "lfsr"
    assert any(r.get("decoys") for r in dec.records)


def test_control_session_evasion_can_be_switched_on_and_off_mid_run():
    """The red-team levers belong to the hop, not the session. Evasion armed in the middle
    of a run takes effect on the next hop: the jammer that was landing nearly every hop
    starts missing, the past is untouched, and dropping the lever lets the jammer back in."""
    from dashboard.control import ControlSession
    base = ControlSession(16, 160, p_d=1.0, p_fa=0.0, seed=21)
    base.step("lfsr", 160)
    s = ControlSession(16, 160, p_d=1.0, p_fa=0.0, seed=21)
    quiet = s.step("lfsr", 60)
    assert not s.info()["closed_loop"] and all("denied" not in r for r in quiet)   # open loop so far
    on = s.step("lfsr", 50, evade=True)
    assert s.truth[:60] == base.truth[:60]                    # nothing before the toggle moved
    assert on[0]["hop"] == 61 and on[0]["redteam"]["evade"] and on[0]["evade"]
    assert "redteam" not in on[1]                             # stamped once, on the hop it changed
    assert set(on[0]) >= {"lit", "next_lit", "denied", "pressure"}
    assert np.mean([r["denied"] for r in on]) < 0.5           # the radio slips the barrage
    off = s.step("lfsr", 50, evade=False)
    assert off[0]["redteam"]["evade"] is False and "pressure" not in off[0]
    assert "denied" in off[-1]                                # still scored: the loop stays closed
    assert np.mean([r["denied"] for r in off[10:]]) > 0.8     # passive again -> jammed again
    json.dumps(s.records)


def test_control_session_mid_run_evasion_does_not_rewind_the_radio():
    """Arming evasion wraps the generator where it stands. Against a keyed CSPRNG the jammer
    can only guess, so the evading radio still spends much of its time on its own tape; a
    radio rewound to its seed would agree with the tape only by chance (1 in 16)."""
    from dashboard.control import ControlSession
    base = ControlSession(16, 80, p_d=1.0, p_fa=0.0, seed=8)
    base.step("csprng", 80)
    s = ControlSession(16, 80, p_d=1.0, p_fa=0.0, seed=8)
    s.step("csprng", 20)
    s.step("csprng", 60, evade=True)
    assert s.truth[:20] == base.truth[:20]
    on_tape = np.mean([a == b for a, b in zip(s.truth[20:], base.truth[20:])])
    assert on_tape > 0.25


def test_control_session_first_live_barrage_is_the_one_the_page_drew():
    """In an open-loop run the page draws the next barrage itself, from the record's rounded
    ``next_p`` / ``kappa`` and its own budget control. When the loop closes mid-run, the
    barrage that goes live for the next hop must be exactly that one."""
    import math
    from dashboard.control import SURE_P, ControlSession

    def page_barrage(r, max_tones, m):                         # views/control.js: litTones
        cap = max(1, min(max_tones, m, 8))
        if cap < 2 or r["next_p"] >= SURE_P:
            n = 1
        else:
            k = min(1.0, max(0.0, r["kappa"]))
            n = max(2, min(cap, math.floor(1 + (cap - 1) * (1 - k) + 0.5)))
        return r["jam"][:n]

    for algo, seed in (("markov", 7), ("logistic", 3), ("lfsr", 4), ("csprng", 9)):
        s = ControlSession(16, 60, p_d=0.9, p_fa=0.02, seed=seed)
        last = s.step(algo, 30, max_tones=3)[-1]
        # the budget was raised after the last hop was played: the page re-drew, so must we
        first = s.step(algo, 1, evade=True, max_tones=5)[0]
        assert first["lit"] == page_barrage(last, 5, 16)


def test_control_session_deception_can_be_switched_and_changed_mid_run():
    """Decoys can start, change and stop inside one engagement, and each change is stamped
    on the hop it took effect so the page can log it."""
    from dashboard.control import ControlSession
    s = ControlSession(16, 160, p_d=0.95, p_fa=0.01, seed=5)
    quiet = s.step("csprng", 50)
    assert quiet[-1]["id"]["label"] != "lfsr" and "decoys" not in quiet[-1]
    lfsr = s.step("csprng", 60, deceive=True, decoy="lfsr", n_decoys=3)
    assert lfsr[-1]["id"]["label"] == "lfsr"                  # the decoys drag the ID to a false break
    assert any(r["decoys"] for r in lfsr)
    lcg = s.step("csprng", 10, deceive=True, decoy="lcg", n_decoys=2)
    done = s.step("csprng", 40, deceive=False)
    assert "decoys" not in done[-1] and done[-1]["deceive"] is False
    stamps = [(r["hop"], r["redteam"]["deceive"], r["redteam"]["decoy"], r["redteam"]["n_decoys"])
              for r in s.records if "redteam" in r]
    assert stamps == [(51, True, "lfsr", 3), (111, True, "lcg", 2), (121, False, "lcg", 2)]
    assert lcg[0]["redteam"]["decoy"] == "lcg"
    # an LFSR decoy on a non-power-of-two band falls back to Markov and is not re-drawn every step
    t = ControlSession(12, 40, seed=2)
    t.step("lcg", 5, deceive=True, decoy="lfsr")
    first = t.decoyer
    t.step("lcg", 5, deceive=True, decoy="lfsr")
    assert t.decoyer is first and t.redteam_state()["decoy"] == "markov"


def test_control_step_endpoint_takes_the_levers():
    """The page sends the levers with every step; leaving them out keeps the session's."""
    from dashboard import serve
    q = lambda **kw: {k: [str(v)] for k, v in kw.items()}      # noqa: E731 - a parsed query string
    sid = serve.control_new(q(channels=16, hops=60))["session"]
    a = serve.control_step(q(session=sid, algo="lfsr", n=20))
    assert a["redteam"]["evade"] is False and "denied" not in a["records"][-1]
    b = serve.control_step(q(session=sid, algo="lfsr", n=20, evade=1, deceive=1, decoy="lcg",
                             n_decoys=2, max_tones=4))
    assert b["redteam"] == {"closed_loop": True, "evade": True, "deceive": True, "decoy": "lcg",
                            "n_decoys": 2, "max_tones": 4}
    assert b["records"][0]["redteam"]["evade"] and "denied" in b["records"][0]
    c = serve.control_step(q(session=sid, algo="lfsr", n=5))
    assert c["redteam"]["evade"] and "redteam" not in c["records"][0]
    d = serve.control_step(q(session=sid, algo="lfsr", n=5, evade=0, deceive=0))
    assert d["redteam"]["evade"] is False and d["records"][0]["redteam"]["deceive"] is False
    json.dumps(d)


def test_control_session_refuses_register_algorithms_off_power_of_two():
    from dashboard.control import ControlSession, algorithms_for
    avail = {a["id"]: a["available"] for a in algorithms_for(12)}
    assert not avail["lfsr"] and not avail["filtered_lfsr"] and avail["lcg"]
    s = ControlSession(12, 30, seed=1)
    with pytest.raises(ValueError):
        s.step("lfsr")
    assert s.step("lcg", 3)[-1]["hop"] == 3


@pytest.mark.parametrize("kw", [{"n_channels": 3}, {"n_channels": 65}, {"hops": 5}, {"p_d": 0.1}])
def test_control_session_validates_settings(kw):
    from dashboard.control import ControlSession
    with pytest.raises(ValueError):
        ControlSession(**kw)


# ============================== the recurrence learner (faster re-learning)
def _recurrence_hits(gen_name, sensor, seed, n=40, M=16):
    from fhew.experts import RecurrenceHypothesis
    from fhew.likelihood import SensorAwareEmission
    ch = ChannelSet.of_size(M)
    rng = np.random.default_rng(seed)
    seq = make_generator(gen_name, M, rng=rng).sequence(n)
    h, em, hits = RecurrenceHypothesis("recurrence", ch), SensorAwareEmission(sensor), []
    for t, o in enumerate(sensor.observe(seq, ch, rng)):
        if t:
            hits.append(int(np.argmax(h.predict_next())) == seq[t])
        h.step(em.log_emission(o))
        h.observe_clean(o.detections[0].channel if len(o.detections) == 1 else None)
    return hits


@pytest.mark.parametrize("M", [12, 16])
def test_recurrence_learner_pins_down_a_lagged_generator_in_a_few_hops(M):
    assert all(_recurrence_hits("lagged_fib", SensorModel(1.0, 0.0), seed=1, M=M)[5:])


def test_recurrence_learner_survives_a_noisy_sensor_and_invents_nothing():
    noisy = [np.mean(_recurrence_hits("lagged_fib", SensorModel(0.8, 0.02), seed=s)[20:]) for s in range(4)]
    assert np.mean(noisy) >= 0.7
    rand = [np.mean(_recurrence_hits("csprng", SensorModel(1.0, 0.0), seed=s)) for s in range(4)]
    assert np.mean(rand) <= 0.2                                         # chance is 1/16


def _hits_after_switch(library, gen, n):
    sensor = SensorModel(1.0, 0.0)
    tr = SwitchTracker(ChannelSet.of_size(M), sensor, library=library)
    _, _, hits = _drive(tr, [("weak_seed", 0), (gen, 40)], 40 + n, sensor, seed=7)
    return hits[39:]


def test_tracker_predicts_a_searched_rule_soon_after_the_switch(library):
    assert all(_hits_after_switch(library, "arithmetic", 40)[8:])


def test_tracker_learns_a_held_out_lagged_generator_in_context(library):
    # no rule family holds the order-2 recurrence, so it is learnt from its repeats:
    # c_t = c_{t-1} + c_{t-2} (mod 16) has period 24
    hits = _hits_after_switch(library, "lagged_fib", 70)
    assert not all(hits[8:24])
    assert all(hits[30:])

"""exp44: the committed RFUAV hop records and the pieces of the real-data experiment."""

import numpy as np
import pytest

from experiments import exp44_rfuav as X
from fhew.sensor import Detection, Observation


@pytest.fixture(scope="module")
def records():
    return X.load_records()


def test_committed_records_are_complete_and_consistent(records):
    assert len(records) == 18
    used = [r for r in records if "excluded" not in r]
    assert {r["model"] for r in records} - {r["model"] for r in used} == {
        "DAUTEL EVO NANO", "Herelink Hx4"}
    for r in used:
        true = np.asarray(r["true"])
        assert len(true) == r["n_slots"] == len(r["t_slot"])
        assert true.max() < r["M"] and (true >= 0).sum() == r["n_hops"]
        assert np.all(np.diff(r["t_slot"]) > 0)
        assert set(r["sensors"]) == set(X.SENSORS)
        for s in r["sensors"].values():
            assert len(s["hits"]) == r["n_slots"]
            assert all(0 <= c < r["M"] for h in s["hits"] for c in h)
        cap = r["sensors"]["captured"]
        assert cap["p_d"] > 0.99            # the reference detects itself at full SNR


def test_reference_structure_matches_what_the_radios_are_known_to_do(records):
    by = {r["model"]: r for r in records}
    frsky = X.structure(np.asarray(by["FRSKY X20R"]["true"]), by["FRSKY X20R"]["M"])
    assert frsky["period"] == 47 and frsky["affine"]["share"] == 1.0
    assert frsky["affine"]["a"] == 1                    # an arithmetic progression mod 47
    fut = X.structure(np.asarray(by["FUTABA T18SZ"]["true"]), by["FUTABA T18SZ"]["M"])
    assert fut["period"] == 22 and fut["affine"]["q"] == 23 and fut["affine"]["a"] == 5
    assert len(fut["unused_channels"]) == 1             # the affine map's fixed point


def test_pack_files_follow_the_seconds_and_stop_at_a_hole(tmp_path):
    for name in ("pack1_0-1s.iq", "pack1_1-2s.iq", "pack1_10-11s.iq", "pack1_2-3s.iq"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in X.pack_files(tmp_path)] == [
        "pack1_0-1s.iq", "pack1_1-2s.iq", "pack1_2-3s.iq"]
    (tmp_path / "pack1_2-3s.iq").unlink()
    assert [p.name for p in X.pack_files(tmp_path)] == ["pack1_0-1s.iq", "pack1_1-2s.iq"]


def test_pattern_breaks_dates_a_table_change():
    a, b = np.arange(8), np.array([3, 1, 4, 0, 6, 2, 7, 5])
    x = np.concatenate([np.tile(a, 12), np.tile(b, 12)])
    pb = X.pattern_breaks(x)
    assert pb["period"] == 8 and pb["breaks"] == [96]
    x[40] = -1                                          # a missed hop is not a break
    assert X.pattern_breaks(x)["breaks"] == [96]


def _obs(seq, M):
    return [Observation(slot=i, n_channels=M, detections=(Detection(i, int(c)),) if c >= 0
                        else ()) for i, c in enumerate(seq)]


def test_repeat_and_stay_baselines():
    M, table = 8, [3, 1, 4, 0, 6, 2, 7, 5]
    seq = np.tile(table, 4)
    rep, stay = X.Repeat(M), X.Stay(M)
    calls = []
    for o in _obs(seq, M):
        rep.observe(o)
        stay.observe(o)
        calls.append(int(np.argmax(rep.predict())))
    assert calls[8:-1] == seq[9:].tolist()              # after one period, all right
    assert int(np.argmax(stay.predict())) == seq[-1]


def test_score_record_on_a_small_synthetic_record():
    M, n = 8, 130
    true = (np.arange(n) * 3 + 1) % M
    hits = [[int(c)] for c in true]
    hits[50] = []
    rec = {"model": "toy", "M": M, "n_slots": n, "true": true.tolist(),
           "sensors": {"captured": {"p_d": 1.0, "p_fa": 0.0, "p_d_design": 0.95,
                                    "hits": hits}}}
    v = X.score_record(rec, "captured", window=120, max_windows=1)
    assert v["n_windows"] == 1 and v["ots"]["steady"] == 1.0
    assert v["ots"]["top1"] > v["markov1"]["top1"] - 1e-9
    assert v["stay"]["change"] == 0.0

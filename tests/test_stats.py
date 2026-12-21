"""Statistics helpers (fhew.stats) and the bank's minimum-evidence gate."""

import numpy as np
import pytest

from fhew.stats import holm, mean_ci, paired_test, wilson_ci


def test_paired_test_detects_a_shift_and_not_noise():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 60)
    r = paired_test(a + 0.5, a)
    assert r["diff"] == pytest.approx(0.5) and r["ci"][0] > 0 and r["p_wilcoxon"] < 1e-6
    r0 = paired_test(a + rng.normal(0, 0.01, 60), a)
    assert r0["ci"][0] < 0 < r0["ci"][1] or abs(r0["diff"]) < 0.01
    same = paired_test(a, a)
    assert same["diff"] == 0 and same["p_bootstrap"] == 1.0


def test_holm_is_monotone_and_bounded():
    p = [0.01, 0.04, 0.03, 0.2]
    adj = holm(p)
    assert all(x >= y for x, y in zip(adj, p))
    assert adj[0] == pytest.approx(0.04) and max(adj) <= 1.0
    order = np.argsort(p)
    assert all(adj[order[i]] <= adj[order[i + 1]] for i in range(len(p) - 1))


def test_wilson_and_mean_ci():
    lo, hi = wilson_ci(0, 30)
    assert lo == 0.0 and 0 < hi < 0.15
    lo, hi = wilson_ci(15, 30)
    assert lo < 0.5 < hi
    m = mean_ci(np.ones(10))
    assert m["mean"] == 1.0 and m["ci"] == [1.0, 1.0]


def test_min_clean_gate_delays_declaration():
    from experiments import common as C
    from fhew.channels import ChannelSet
    from fhew.sensor import SensorModel
    from fhew.sim import run_bank
    ch = ChannelSet.of_size(16)
    sensor = SensorModel(0.95, 0.0)
    specs = C.default_specs(16)
    tgt = C.default_target_labels(specs)
    ep = C.episode_for("lfsr", ch, sensor, 60, 3, target_labels=tgt)
    free = run_bank(C.make_bank(ch, 60, sensor, specs), ep, eval_nexthop=False)
    gated = run_bank(C.make_bank(ch, 60, sensor, specs, min_clean=8), ep, eval_nexthop=False)
    n_clean_at = np.cumsum([len(o.detections) == 1 for o in ep.observations])
    assert gated.correct and gated.tau_stop >= free.tau_stop
    assert n_clean_at[gated.tau_stop - 1] >= 8

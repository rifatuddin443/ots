"""Pure functions of the Paper B table (B2) and difficulty (B3) scripts."""

import math

import numpy as np
import pytest

from experiments.paperB_difficulty import (cond_entropy, describe, min_period, rule_stats,
                                           spearman_ci, step_entropy)
from experiments.paperB_tables import build_table, to_flat


# ------------------------------------------------------------------------ entropy (B3)
def test_entropy_iid_uniform_close_to_log2M():
    x = np.random.default_rng(0).integers(0, 4, 20000)
    for k in (0, 1, 2):
        assert cond_entropy(x, k, M=4)["h"] == pytest.approx(2.0, abs=0.01)


def test_entropy_deterministic_cycle_is_zero():
    x = np.tile(np.arange(7), 30)
    assert cond_entropy(x, 0, M=7)["h"] == pytest.approx(math.log2(7), abs=0.02)
    assert cond_entropy(x, 1, M=7)["h"] == 0.0
    assert cond_entropy(x, 2, M=7)["h"] == 0.0


def test_miller_madow_corrects_plugin_bias_upwards():
    x = np.random.default_rng(1).integers(0, 8, 60)       # short: plug-in biased low
    mm, ml = cond_entropy(x, 0), cond_entropy(x, 0, correction="none")   # no clipping
    assert ml["h"] < 3.0 and mm["h"] > ml["h"]
    assert mm["h"] - ml["h"] == pytest.approx((mm["k_joint"] - 1) / (2 * 60 * math.log(2)))


def test_entropy_skips_empty_slots_and_segment_gaps():
    # an empty slot (-1) and a segment boundary break the context; nothing to count
    assert cond_entropy([np.array([0, -1, 1]), np.array([2])], 1)["n"] == 0
    assert cond_entropy([np.array([0, 1]), np.array([1, 0])], 1)["n"] == 2


def test_step_rule_and_period_descriptors():
    M = 37
    x = (5 + 15 * np.arange(200)) % M                      # constant step, Phantom-3 like
    assert step_entropy(x, M)["h"] == 0.0
    r = rule_stats(x, M)
    assert r["rule_break_rate"] == 0.0 and r["rule_hit"] > 0.9
    assert min_period(x) == 37
    rnd = np.random.default_rng(2).integers(0, M, 400)
    assert rule_stats(rnd, M)["rule_hit"] < 0.1
    d = describe(x, M)
    assert d["hops"] == 200 and d["empty_fraction"] == 0.0 and d["h1"] == 0.0


def test_spearman_ci_monotone():
    x = np.arange(20.0)
    s = spearman_ci(x, x ** 2, n_boot=200)
    assert s["rho"] == pytest.approx(1.0) and s["ci"][0] > 0.9


# ------------------------------------------------------------------ table builder (B2)
def _spec(per, **kw):
    base = {"dataset": "D", "experiment": "expX", "condition": "c", "protocol": "cold start",
            "unit": "links", "per_link": per, "free": ["ppm", "stay"], "trained": ["tcn"],
            "chance": 0.1, "notes": "", "simulated": False, "version": "test", "own": None}
    return base | kw


def test_build_table_picks_best_by_mean_and_holm_over_table():
    rng = np.random.default_rng(0)
    per = {f"l{i}": {"ots": 0.8 + 0.01 * rng.standard_normal(), "ppm": 0.5, "stay": 0.6,
                     "tcn": 0.79} for i in range(10)}
    specs = [_spec(per), _spec(per, condition="c2"),
             {"dataset": "E", "experiment": "expY", "missing": True, "version": "missing"}]
    rows = build_table(specs)
    r = rows[0]
    assert r["n_links"] == 10 and r["free"]["method"] == "stay"
    assert r["free"]["diff"] == pytest.approx(np.mean([v["ots"] for v in per.values()]) - 0.6)
    assert r["ots"]["ci"][0] < r["ots"]["mean"] < r["ots"]["ci"][1]
    # 4 tests in the table: Holm adjusts each at least by its p value
    assert all(rows[i][f]["p_holm"] >= rows[i][f]["p"] for i in (0, 1)
               for f in ("free", "trained"))
    assert rows[2]["missing"] and to_flat(rows[2])["version"] == "missing"


def test_build_table_method_missing_on_a_link_is_not_best():
    per = {"a": {"ots": 0.5, "ppm": 0.4, "stay": float("nan")},
           "b": {"ots": 0.6, "ppm": 0.3, "stay": 0.99}}
    r = build_table([_spec(per, trained=[])])[0]
    assert r["free"]["method"] == "ppm" and r["trained"] is None


def test_build_table_single_radio_uses_own_statistics():
    own = {"ots": {"mean": 0.7, "ci": [0.6, 0.8]},
           "free": {"method": "ppm", "mean": 0.5, "ci": [0.4, 0.6],
                    "test": {"diff": 0.2, "ci": [0.1, 0.3], "p_bootstrap": 0.001,
                             "p_wilcoxon": 0.002, "n": 50}}}
    r = build_table([_spec({"radio": {"ots": 0.7, "ppm": 0.5}}, own=own)])[0]
    assert r["free"]["p_holm"] == pytest.approx(0.001) and r["trained"] is None
    assert r["ots"]["ci"] == [0.6, 0.8]

"""Non-training helpers of Paper B's tuned-baseline experiment (task B4)."""

import numpy as np
import pytest

from experiments import paperB_tuned_baselines as T
from experiments import rfuav_baselines as LB


def test_grid_is_documented_and_buildable():
    assert set(T.GRID) == set(T.FAMILIES)
    for fam, cfgs in T.GRID.items():
        labels = [T.config_label(c) for c in cfgs]
        assert len(set(labels)) == len(labels), fam          # no duplicate configurations
        for c in cfgs:
            assert c["W"] in (16, 32) and c["lr"] > 0 and c["wd"] >= 0
            net = T.build(fam, 7, c, seed=0)
            win = np.zeros((2, c["W"], 8), dtype=np.float32)
            pri = np.full((2, T.K), 7)
            assert LB.predict(net, win, pri).shape == (2, 7)


def test_val_scores_and_tie_break():
    logits = np.array([[2.0, 0.0], [0.0, 1.0], [3.0, 0.0]])
    acc, nll = T.val_scores(logits, np.array([0, 1, 1]))
    assert acc == pytest.approx(2 / 3)
    assert nll > 0
    assert T.val_scores(np.zeros((0, 2)), np.zeros(0, int))[0] == 0.0
    assert T.better((0.5, 1.0), None)
    assert T.better((0.6, 9.0), (0.5, 0.1))                  # accuracy first
    assert T.better((0.5, 0.9), (0.5, 1.0))                  # then lower loss
    assert not T.better((0.5, float("nan")), (0.5, 1.0))


def test_log_softmax_normalises():
    z = np.random.default_rng(0).normal(size=(4, 5)) * 30
    np.testing.assert_allclose(np.exp(T.log_softmax(z)).sum(1), 1.0, rtol=1e-9)


def test_dji_split():
    assert T.is_dji("DJI MINI3") and T.is_dji("DJI_inspire_2_2G")
    assert not T.is_dji("FUTABA T14SG") and not T.is_dji("Parrot_mambo_control_2G")


def _fake_grids():
    """Two links, one family, two configs; curves (step, acc, nll)."""
    rows = lambda a, b: [{"config": 0, "curve": [(50, a[0], 1.0), (100, a[1], 0.9)]},
                         {"config": 1, "curve": [(50, b[0], 1.0), (100, b[1], 0.8)]}]
    out = []
    for d in ("rfuav", "tampere"):
        out.append({"dataset": d, "link": "A", "family": "tcn",
                    "rows": rows((0.2, 0.9), (0.5, 0.5))})
        out.append({"dataset": d, "link": "B", "family": "tcn",
                    "rows": rows((0.1, 0.1), (0.6, 0.6))})
    return out


def test_select_per_link_and_per_dataset(monkeypatch):
    monkeypatch.setattr(T, "FAMILIES", ("tcn",))
    monkeypatch.setattr(T, "GRID", {"tcn": T.GRID["tcn"][:2]})
    links = [(d, n) for d in ("rfuav", "tampere") for n in ("A", "B")]
    sel = T.select(_fake_grids(), links)
    # RFUAV: per radio -- A picks config 0 at step 100, B config 1 (tie 0.6/0.6 -> lower nll)
    assert (sel["rfuav", "A", "tcn"]["config"], sel["rfuav", "A", "tcn"]["steps"]) == (0, 100)
    assert (sel["rfuav", "B", "tcn"]["config"], sel["rfuav", "B", "tcn"]["steps"]) == (1, 100)
    # Tampere: one choice for the dataset -- mean over A and B: c0 (.15, .5), c1 (.55, .55)
    for n in ("A", "B"):
        assert (sel["tampere", n, "tcn"]["config"], sel["tampere", n, "tcn"]["steps"]) == (1, 100)
    assert sel["tampere", "A", "tcn"]["val_acc"] == 0.5     # the link's own value is kept
    assert sel["rfuav", "A", "best"] == "tcn" and sel["tampere", "best_family"] == "tcn"


def test_summarise_holm_and_groups(monkeypatch):
    monkeypatch.setattr(T, "FAMILIES", ("tcn",))
    rng = np.random.default_rng(1)
    rows = []
    for i in range(6):
        c = {}
        for cond in T.TEST_CONDITIONS["rfuav"]:
            v = {m: float(rng.random()) for m in ("ots", *T.ARMS, "sim_only", "tuned/tcn")}
            v["ots"] = 0.9
            c[cond] = v
        rows.append({"dataset": "rfuav", "dji": i < 2, "conditions": c})
    summary, tests = T.summarise(rows)
    cell = summary["rfuav"]["captured"]
    assert cell["ots"]["all"]["mean"] == pytest.approx(0.9)
    assert cell["tuned_best"]["dji"]["n"] == 2 and cell["tuned_best"]["other"]["n"] == 4
    assert len(tests) == len(T.TEST_CONDITIONS["rfuav"]) * len(T.TESTED_ARMS)
    assert all(t["p_holm"] >= t["p_used"] - 1e-12 for t in tests)
    c = cell["online_ft"]
    assert c["ots_better"] + c["level"] + c["ots_worse"] == 6


def test_online_finetune_is_causal():
    """A prediction never depends on the label of the hop it predicts."""
    M, n = 5, 60
    rng = np.random.default_rng(0)
    true = rng.integers(0, M, n)
    m = np.eye(M)[true].astype(float)
    ends = np.arange(30, n - 1)
    cfg = T.GRID["tcn"][0]
    replay = [(m, np.arange(0, 29), true[1:30])]
    h1 = T.online_finetune(T.build("tcn", M, cfg, 0), cfg, 1e-3, replay, m, true, ends, seed=0)
    true2 = true.copy()
    true2[-1] = (true2[-1] + 1) % M                 # change only the very last label
    h2 = T.online_finetune(T.build("tcn", M, cfg, 0), cfg, 1e-3, replay, m, true2, ends, seed=0)
    np.testing.assert_array_equal(h1[:-1], h2[:-1])

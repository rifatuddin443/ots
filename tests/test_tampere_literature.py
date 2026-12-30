"""exp49: the literature's hop predictors on the Tampere links."""

import numpy as np
import pytest

from experiments import exp49_tampere_literature as X
from experiments import rfuav_baselines as B
from experiments.exp47_tampere_recordings import load_hops, run_baseline
from experiments.exp48_recorded_like_hoppers import draw_hops
from fhew.channels import ChannelSet
from fhew.sensor import SensorModel


def _link(name):
    return next(r for r in load_hops() if r.name == name)


def _ble(slots, h=11, start=3, used=None):
    f = X.BLEFollower()
    used = list(range(37)) if used is None else used
    u = (start + h * np.arange(slots)) % 37
    return np.array([f.data[c if c in used else used[c % len(used)]] for c in u])


def test_draw_hops_takes_a_channel_count_and_keeps_its_old_stream():
    M, hops = draw_hops("step", 50, np.random.default_rng(0), 15)
    assert M == 15 and hops.max() < 15
    rng = np.random.default_rng(3)                      # M drawn first, as exp48 always did
    assert draw_hops("table", 40, np.random.default_rng(3))[0] == int(rng.integers(20, 60))


def test_sim_batch_window_ends_just_before_the_target():
    win, pri, y, kind = X.sim_batch(20, 400, np.random.default_rng(0), sensor="clean")
    assert win.shape == (400, X.W, 21) and pri.shape == (400, X.K)
    # a constant step: on clean windows the target follows from the last two hops
    ok = [(2 * b - a) % 20 == t for (a, b), t, k in zip(pri[:, -2:], y, kind)
          if k == 0 and a < 20 and b < 20]
    assert len(ok) > 40 and np.mean(ok) > 0.9
    # nothing in the window shows the target slot: a padded row is all zero, flag included
    assert (win.sum(axis=2)[:, -1] >= 1).all()


def test_training_half_never_reaches_the_scored_hops():
    rec = _link("DJI_inspire_2_2G")
    half = rec.n_slots // 2
    split = X.training_half(rec)
    for _, ends, _ in split.train + split.val:
        assert (ends + 1).max() < half
    assert min(e.min() for _, e, _ in split.test.values()) + 1 >= half


def test_follower_learns_the_channel_map_and_survives_missed_hops():
    used = [c for c in range(37) if c not in (0, 5, 9, 21)]
    true = _ble(150, used=used)
    ch = ChannelSet.of_size(40)
    clean = SensorModel(p_d=1.0, p_fa=0.0).observe(true, ch, np.random.default_rng(0))
    r = run_baseline(X.BLEFollower(), true, clean)
    assert np.mean([h for s, h in zip(r["slots"], r["hits"]) if s >= 75]) == 1.0
    lossy = SensorModel(p_d=0.7, p_fa=0.004).observe(true, ch, np.random.default_rng(1))
    r = run_baseline(X.BLEFollower(), true, lossy)
    assert np.mean([h for s, h in zip(r["slots"], r["hits"]) if s >= 75]) > 0.9


def test_follower_does_not_invent_a_rule():
    f, rng = X.BLEFollower(), np.random.default_rng(0)
    true = rng.choice(f.data, 200)
    obs = SensorModel(p_d=1.0, p_fa=0.0).observe(true, ChannelSet.of_size(40), rng)
    assert run_baseline(f, true, obs)["top1"] < 0.1


def test_fine_tuning_never_fits_the_training_half_worse():
    rec = _link("DJI_phantom_4_2G")
    split = X.training_half(rec, draws=1)
    fit = X.fit_sim(("tcn", rec.M, 0, 5, 3e-3))
    base = B.MODELS["tcn"](rec.M, np.random.default_rng(0), **X.SIM_KW.get("tcn", {}))
    base.load_state_dict(fit["state"])
    win, pri, y = B._inputs(split.val, X.W, X.K)
    acc = lambda m: (B.predict(m, win, pri).argmax(1) == y).mean()
    assert acc(X.fine_tune("tcn", fit["state"], split, steps=30)) >= acc(base)


def test_whole_run_on_one_link(tmp_path):
    out = X.compute(recordings=[_link("DJI_matrice_210_5G")], nets=["tcn"], net_seeds=(0,),
                    n_seeds=1, sim_steps=5, half_steps=25, jobs=1, sim_episodes=1,
                    log=lambda *a, **k: None)
    link = out["links"][0]
    assert link["conditions"]["measured"]["ots"]["top1"] == 1.0
    assert link["unseen"] == pytest.approx(0.75)
    assert set(link["conditions"]["light"]) >= {"tcn/half", "tcn/sim", "tcn/tuned"}
    assert out["simulated"]["step/clean"]["ots"]["mean"] > 0.95
    assert X.plot(out, tmp_path / "f.png").exists() and "TCN" not in X.report(out)[:5]


def test_every_method_sees_the_same_simulated_episode():
    a, b = X.sim_episode(32, "table", "light", 3), X.sim_episode(32, "table", "light", 3)
    np.testing.assert_array_equal(a[0], b[0])
    assert [o.detections for o in a[1]] == [o.detections for o in b[1]]

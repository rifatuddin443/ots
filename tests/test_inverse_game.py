"""Inverse-game utility recovery: QRE MLE, monotone IVI/LMI, receding horizon, Rademacher."""

import numpy as np
import pytest

from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.inverse_game import (QuantalResponseEmitter, clean_subset,
                               collect_inverse_game_trace, logit_probs, mean_logloss,
                               project_psd, rademacher_bound, recover_monotone_ivi,
                               recover_qre_mle, recover_receding_horizon, softmax_rows,
                               vi_residual)
from fhew.learners import ReactiveSpotJammer
from fhew.sensor import SensorModel

M = 16
CH = ChannelSet.of_size(M)
EFFECT = EffectModel(CH)


def test_qre_mle_is_convex_optimum_on_synthetic_logit_data():
    rng = np.random.default_rng(0)
    theta = np.array([1.5, 0.8, 0.5])
    Phi = [rng.standard_normal((M, 3)) for _ in range(400)]
    actions = [int(rng.choice(M, p=logit_probs(p, theta))) for p in Phi]
    th = recover_qre_mle(Phi, actions, nonneg=False, l2=1e-4)
    assert np.linalg.norm(th - theta) < 0.3
    # the recovered point is a (near) stationary optimum: gradient ~ 0
    from fhew.inverse_game import _nll_and_grad
    _, g = _nll_and_grad(th, Phi, actions, 1.0, 1e-4)
    assert np.linalg.norm(g) < 1e-2


def test_recovery_is_consistent_on_a_real_engagement():
    theta = [2.0, 0.3, 0.6]
    sensor = SensorModel(0.95, 0.01)
    e_small, e_big = [], []
    for s in range(6):
        jam = ReactiveSpotJammer(CH, EFFECT, 9.0, n_tones=3)
        em = QuantalResponseEmitter(M, theta=theta, seed=100 + s)
        tr = collect_inverse_game_trace(em, jam, sensor, CH, EFFECT,
                                        np.random.default_rng(s), window=700)
        Phi, act = clean_subset(tr)
        e_small.append(np.linalg.norm(recover_qre_mle(Phi[:40], act[:40]) - np.array(theta)))
        e_big.append(np.linalg.norm(recover_qre_mle(Phi[:500], act[:500]) - np.array(theta)))
    assert np.mean(e_big) < np.mean(e_small)          # more data -> smaller error


def test_flat_feature_is_unidentifiable_but_prediction_is_fine():
    rng = np.random.default_rng(1)
    theta = np.array([1.0, 1.0, 2.0])
    Phi = []
    for _ in range(300):
        P = rng.standard_normal((M, 3))
        P[:, 2] = 0.5                                 # feature 2 constant across channels
        Phi.append(P)
    actions = [int(rng.choice(M, p=logit_probs(p, theta))) for p in Phi]
    th = recover_qre_mle(Phi, actions, nonneg=False)
    assert abs(th[2]) < 0.3                           # its weight is unrecoverable
    assert np.linalg.norm(th[:2] - theta[:2]) < 0.4   # the identifiable ones are recovered


def test_rademacher_bound_holds_on_heldout():
    rng = np.random.default_rng(2)
    theta = np.array([1.2, 0.6, 0.9])
    Phi = [rng.standard_normal((M, 3)) for _ in range(800)]
    actions = [int(rng.choice(M, p=logit_probs(p, theta))) for p in Phi]
    th = recover_qre_mle(Phi[:400], actions[:400], nonneg=False)
    gap = mean_logloss(Phi[400:], actions[400:], th) - mean_logloss(Phi[:400], actions[:400], th)
    b = rademacher_bound(Phi[:400], th)
    assert gap <= b["gap_bound"] and b["gap_bound"] > 0
    assert rademacher_bound(Phi[:800], th)["gap_bound"] < b["gap_bound"]   # shrinks with n


def test_project_psd_and_vi_residual():
    A = np.array([[1.0, 2.0], [2.0, 1.0]])            # eigvals 3, -1
    P = project_psd(A)
    assert np.linalg.eigvalsh(P).min() >= -1e-9
    assert np.allclose(P, P.T)
    # at a true logit solution with Q=0 the VI residual is ~0
    Phi = np.random.default_rng(0).standard_normal((M, 3))
    theta = np.array([1.0, 0.5, 0.3])
    p = logit_probs(Phi, theta)
    r = vi_residual(Phi, p, theta, np.zeros((M, M)), tau=1.0)
    assert np.linalg.norm(r) < 1e-6


def test_monotone_ivi_recovers_a_psd_game_that_predicts():
    M_ = M
    rng = np.random.default_rng(3)
    Qtrue = np.zeros((M_, M_))
    for i in range(M_):
        for j in range(M_):
            Qtrue[i, j] = 0.6 * np.exp(-abs(i - j) / 2.0)
    Qtrue = project_psd(Qtrue)
    theta = np.array([1.2, 0.6, 0.5])
    recon = QuantalResponseEmitter(M_, theta=[1, 1, 1]).recon

    def fwd(Phi, th, Q):
        p = np.ones(M_) / M_
        for _ in range(300):
            p = softmax_rows(Phi @ th - Q @ p)
        return p

    Phi_list, p_list = [], []
    for _ in range(180):
        avoid = -rng.random(M_)
        stick = np.zeros(M_)
        stick[rng.integers(0, M_)] = 1.0
        Phi = np.stack([avoid, stick, recon], axis=1)
        p_list.append(fwd(Phi, theta, Qtrue))
        Phi_list.append(Phi)
    th, Q, info = recover_monotone_ivi(Phi_list[:140], p_list[:140], iters=500, lr=0.1)
    assert info["psd_eigmin"] >= -1e-6                # LMI satisfied: monotone game
    err = np.mean([np.linalg.norm(fwd(Phi, th, Q) - p)
                   for Phi, p in zip(Phi_list[140:], p_list[140:])])
    assert err < 0.03 and np.linalg.norm(th - theta) < 0.3


def test_receding_horizon_tracks_a_drift():
    from fhew.evasion import JammingFeedback
    sensor = SensorModel(1.0, 0.0)
    em = QuantalResponseEmitter(M, theta=[2.0, 0.3, 0.5], seed=5)
    jam = ReactiveSpotJammer(CH, EFFECT, 9.0, n_tones=3)
    rng = np.random.default_rng(5)
    Phi, act = [], []
    power = np.zeros(M)
    fb = None
    for t in range(300):
        if t == 150:
            em.theta = np.array([0.4, 2.0, 0.5])
        em.observe(fb)
        Phi.append(em.features())
        c = em.act()
        act.append(c)
        obs = sensor.observe([c], CH, rng, start_slot=t)[0]
        power = np.asarray(jam.plan(obs, rng))
        fb = JammingFeedback(slot=t, effect_on_self=float(EFFECT.effect_on(power, c)),
                             denied=False, jammed_mask=power > 1e-12)
    path = recover_receding_horizon(Phi, act, window=40, tikhonov=0.5)
    pre = np.mean([th for t, th in path if t < 140], axis=0)
    post = np.mean([th for t, th in path if t > 210], axis=0)
    assert pre[0] > pre[1]                             # jam-averse before
    assert post[1] > post[0]                           # sticky after

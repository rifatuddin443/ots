"""Finite-difference checks for the numpy autograd engine (fhew.nn)."""

import numpy as np
import pytest

from fhew import nn


def _check(build, arrays, tol=1e-6):
    """Compare autograd grads of scalar ``build(*tensors)`` with central differences."""
    ts = [nn.Tensor(a, requires_grad=True) for a in arrays]
    out = build(*ts)
    out.backward()
    for t, a in zip(ts, arrays):
        def f():
            with nn.no_grad():
                return float(build(*[nn.Tensor(x) for x in arrays]).data)
        num = nn.numerical_grad(f, a)
        assert np.allclose(t.grad, num, atol=tol, rtol=1e-4), (t.grad, num)


rng = np.random.default_rng(0)


def R(*shape):
    return rng.standard_normal(shape).astype(np.float64)


@pytest.mark.parametrize("op", [nn.tanh, nn.sigmoid, nn.silu, nn.softplus, nn.exp])
def test_elementwise(op):
    _check(lambda a: (op(a) * 1.7).sum(), [R(3, 4)])


def test_broadcast_add_mul_matmul():
    _check(lambda a, b, c: ((a @ b + c) * a[:, :1]).sum(), [R(3, 4), R(4, 5), R(5)])


def test_batched_matmul_and_transpose():
    _check(lambda a, b: (a @ b.transpose(0, 2, 1)).sum(), [R(2, 3, 4), R(2, 5, 4)])


def test_softmax_logsoftmax_ce():
    w = R(4, 6)
    _check(lambda a: (nn.softmax(a) * nn.Tensor(w)).sum(), [R(4, 6)])
    _check(lambda a: (nn.log_softmax(a) * nn.Tensor(w)).sum(), [R(4, 6)])
    t = np.array([0, 3, 5, 1])
    _check(lambda a: nn.cross_entropy(a, t, weights=np.array([1., 0., 2., 1.])), [R(4, 6)])


def test_layer_norm_getitem_concat_stack():
    w = R(3, 8)
    _check(lambda x, g, b: (nn.layer_norm(x, g, b) * nn.Tensor(w)).sum(),
           [R(3, 8), R(8), R(8)])
    _check(lambda a, b: nn.concat([a[:, 1:3], b], axis=1).sum()
           + nn.stack([a[0], a[2]], axis=0).mean(), [R(3, 4), R(3, 2)])


def test_huber_mse():
    tgt = R(5)
    _check(lambda a: nn.huber(a, tgt, delta=0.5), [R(5)])
    _check(lambda a: nn.mse(a, tgt), [R(5)])


def test_adam_fits_linear_regression():
    r = np.random.default_rng(1)
    X = r.standard_normal((256, 3)).astype(np.float32)
    w_true = np.array([[1.5], [-2.0], [0.5]], dtype=np.float32)
    y = X @ w_true + 0.3
    lin = nn.Linear(3, 1, r)
    opt = nn.Adam(lin.parameters(), lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        loss = nn.mse(lin(nn.Tensor(X)), y)
        loss.backward()
        opt.step()
    assert float(loss.data) < 1e-3
    assert np.allclose(lin.W.data, w_true, atol=0.05)


def test_state_dict_roundtrip(tmp_path):
    r = np.random.default_rng(2)
    a, b = nn.MLP([4, 8, 2], r), nn.MLP([4, 8, 2], np.random.default_rng(3))
    p = tmp_path / "m.npz"
    a.save(p)
    b.load(p)
    x = nn.Tensor(r.standard_normal((5, 4)))
    with nn.no_grad():
        assert np.allclose(a(x).data, b(x).data)


def test_no_grad_records_nothing():
    a = nn.Tensor(R(2, 2), requires_grad=True)
    with nn.no_grad():
        y = nn.tanh(a) * 2.0
    assert not y.requires_grad and y._prev == ()

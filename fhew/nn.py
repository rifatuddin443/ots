"""A minimal reverse-mode autograd in numpy, and the few layers the learners need.

The RL layer (:mod:`fhew.rl`) was written without torch: its policies are linear,
so their gradients are analytic. The deep-learning pieces added on top of it -- the
neural next-hop expert (:mod:`fhew.neural`), the DQN Q-network (:mod:`fhew.rl.dqn`),
the MLP allocator head (:mod:`fhew.allocator`) and the graph-attention emitter
sorter (:mod:`fhew.sorter`) -- are small networks whose gradients are *not* worth
deriving by hand. This module gives them one shared, dependency-free engine so the
whole package keeps installing with numpy + scipy alone and every result stays
fixed-seed reproducible on a CPU.

It is deliberately small: a :class:`Tensor` that records the op that made it, a
topological ``backward``, the elementwise / reduction / shape ops those four models
use, three fused ops whose naive composition would be slow or unstable
(:func:`softmax`, :func:`cross_entropy`, :func:`layer_norm`), a :class:`Module`
base class with ``state_dict`` save/load, :class:`Linear`, and :class:`Adam`.
Gradients are checked against finite differences in ``tests/test_nn.py``.

Broadcasting follows numpy; a gradient flowing back into a broadcast operand is
summed over the broadcast axes (:func:`_unbroadcast`).
"""

from __future__ import annotations

import contextlib
from typing import Iterable, Iterator, Sequence

import numpy as np

#: default floating dtype for parameters and activations (float32: ~2x faster matmuls)
DTYPE = np.float32

_GRAD = [True]


@contextlib.contextmanager
def no_grad() -> Iterator[None]:
    """Run ops without recording the graph (inference / target computation)."""
    prev = _GRAD[0]
    _GRAD[0] = False
    try:
        yield
    finally:
        _GRAD[0] = prev


def _unbroadcast(g: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum ``g`` down to ``shape`` (the inverse of numpy broadcasting)."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


def _as_array(x) -> np.ndarray:
    a = np.asarray(x)
    if not np.issubdtype(a.dtype, np.floating):
        a = a.astype(DTYPE)
    return a


class Tensor:
    """An ndarray that remembers how it was computed, for reverse-mode autodiff."""

    __slots__ = ("data", "grad", "requires_grad", "_prev", "_backward")

    def __init__(self, data, requires_grad: bool = False):
        self.data = _as_array(data)
        self.grad: np.ndarray | None = None
        self.requires_grad = bool(requires_grad)
        self._prev: tuple["Tensor", ...] = ()
        self._backward = None

    # ------------------------------------------------------------------ plumbing
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def numpy(self) -> np.ndarray:
        return self.data

    def item(self) -> float:
        return float(self.data)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"

    def _accum(self, g: np.ndarray) -> None:
        g = _unbroadcast(np.asarray(g), self.data.shape)
        if self.grad is None:
            self.grad = np.array(g, dtype=self.data.dtype, copy=True)
        else:
            self.grad += g

    def zero_grad(self) -> None:
        self.grad = None

    def backward(self, grad: np.ndarray | None = None) -> None:
        """Back-propagate from this tensor (a scalar loss, unless ``grad`` is given)."""
        order: list[Tensor] = []
        seen: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:                       # iterative DFS: recurrent graphs are deep
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._prev:
                if p.requires_grad and id(p) not in seen:
                    stack.append((p, False))
        self.grad = (np.ones_like(self.data) if grad is None
                     else np.asarray(grad, dtype=self.data.dtype))
        for node in reversed(order):
            if node._backward is not None and node.grad is not None:
                node._backward(node.grad)
        # free the graph so intermediate activations can be collected
        for node in order:
            node._prev = ()
            node._backward = None

    # ---------------------------------------------------------------- operators
    def __add__(self, other):
        return add(self, other)

    __radd__ = __add__

    def __sub__(self, other):
        return add(self, neg(_t(other)))

    def __rsub__(self, other):
        return add(_t(other), neg(self))

    def __mul__(self, other):
        return mul(self, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            return mul(self, reciprocal(other))
        return mul(self, 1.0 / float(other))

    def __neg__(self):
        return neg(self)

    def __matmul__(self, other):
        return matmul(self, other)

    def __getitem__(self, idx):
        return getitem(self, idx)

    def sum(self, axis=None, keepdims: bool = False):
        return tsum(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims: bool = False):
        return tmean(self, axis=axis, keepdims=keepdims)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return reshape(self, shape)

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        return transpose(self, axes or None)


def _t(x) -> Tensor:
    return x if isinstance(x, Tensor) else Tensor(x)


def _make(data: np.ndarray, parents: Sequence[Tensor], backward) -> Tensor:
    out = Tensor(data)
    if _GRAD[0] and any(p.requires_grad for p in parents):
        out.requires_grad = True
        out._prev = tuple(parents)
        out._backward = backward
    return out


# ------------------------------------------------------------------- elementwise
def add(a, b) -> Tensor:
    a, b = _t(a), _t(b)

    def bw(g):
        if a.requires_grad:
            a._accum(g)
        if b.requires_grad:
            b._accum(g)
    return _make(a.data + b.data, (a, b), bw)


def neg(a: Tensor) -> Tensor:
    def bw(g):
        a._accum(-g)
    return _make(-a.data, (a,), bw)


def mul(a, b) -> Tensor:
    a, b = _t(a), _t(b)

    def bw(g):
        if a.requires_grad:
            a._accum(g * b.data)
        if b.requires_grad:
            b._accum(g * a.data)
    return _make(a.data * b.data, (a, b), bw)


def reciprocal(a: Tensor) -> Tensor:
    y = 1.0 / a.data

    def bw(g):
        a._accum(-g * y * y)
    return _make(y, (a,), bw)


def tanh(a: Tensor) -> Tensor:
    y = np.tanh(a.data)

    def bw(g):
        a._accum(g * (1.0 - y * y))
    return _make(y, (a,), bw)


def sigmoid(a: Tensor) -> Tensor:
    y = 0.5 * (1.0 + np.tanh(0.5 * a.data))      # overflow-free logistic

    def bw(g):
        a._accum(g * y * (1.0 - y))
    return _make(y, (a,), bw)


def relu(a: Tensor) -> Tensor:
    m = a.data > 0

    def bw(g):
        a._accum(g * m)
    return _make(a.data * m, (a,), bw)


def silu(a: Tensor) -> Tensor:
    s = 0.5 * (1.0 + np.tanh(0.5 * a.data))
    y = a.data * s

    def bw(g):
        a._accum(g * (s + a.data * s * (1.0 - s)))
    return _make(y, (a,), bw)


def softplus(a: Tensor) -> Tensor:
    x = a.data
    y = np.logaddexp(0.0, x).astype(x.dtype)

    def bw(g):
        a._accum(g * 0.5 * (1.0 + np.tanh(0.5 * x)))
    return _make(y, (a,), bw)


def exp(a: Tensor) -> Tensor:
    y = np.exp(a.data)

    def bw(g):
        a._accum(g * y)
    return _make(y, (a,), bw)


def log(a: Tensor) -> Tensor:
    def bw(g):
        a._accum(g / a.data)
    return _make(np.log(a.data), (a,), bw)


def square(a: Tensor) -> Tensor:
    def bw(g):
        a._accum(2.0 * g * a.data)
    return _make(a.data * a.data, (a,), bw)


# ------------------------------------------------------------------- reductions
def tsum(a: Tensor, axis=None, keepdims: bool = False) -> Tensor:
    def bw(g):
        if axis is not None and not keepdims:
            g = np.expand_dims(g, axis)
        a._accum(np.broadcast_to(g, a.data.shape))
    return _make(np.sum(a.data, axis=axis, keepdims=keepdims), (a,), bw)


def tmean(a: Tensor, axis=None, keepdims: bool = False) -> Tensor:
    n = a.data.size if axis is None else int(np.prod(
        [a.data.shape[i] for i in (axis if isinstance(axis, tuple) else (axis,))]))
    return tsum(a, axis=axis, keepdims=keepdims) / float(n)


def tmax_const(a: Tensor, axis=-1) -> np.ndarray:
    """Row max as a constant (for numerically stable fused ops)."""
    return np.max(a.data, axis=axis, keepdims=True)


# ---------------------------------------------------------------------- shapes
def reshape(a: Tensor, shape) -> Tensor:
    def bw(g):
        a._accum(g.reshape(a.data.shape))
    return _make(a.data.reshape(shape), (a,), bw)


def transpose(a: Tensor, axes=None) -> Tensor:
    y = np.transpose(a.data, axes)
    inv = None if axes is None else np.argsort(axes)

    def bw(g):
        a._accum(np.transpose(g, inv))
    return _make(y, (a,), bw)


def _is_basic_index(idx) -> bool:
    items = idx if isinstance(idx, tuple) else (idx,)
    return all(isinstance(i, (int, np.integer, slice)) or i is None or i is Ellipsis
               for i in items)


def getitem(a: Tensor, idx) -> Tensor:
    basic = _is_basic_index(idx)

    def bw(g):
        # accumulate straight into the parent's grad buffer: slicing a long sequence
        # once per time step must not allocate a full-size zero array per slice
        if a.grad is None:
            a.grad = np.zeros_like(a.data)
        if basic:
            a.grad[idx] += g
        else:
            np.add.at(a.grad, idx, g)
    return _make(a.data[idx], (a,), bw)


def concat(ts: Sequence[Tensor], axis: int = -1) -> Tensor:
    ts = [_t(t) for t in ts]
    sizes = [t.data.shape[axis] for t in ts]
    splits = np.cumsum(sizes)[:-1]

    def bw(g):
        for t, gi in zip(ts, np.split(g, splits, axis=axis)):
            if t.requires_grad:
                t._accum(gi)
    return _make(np.concatenate([t.data for t in ts], axis=axis), ts, bw)


def stack(ts: Sequence[Tensor], axis: int = 0) -> Tensor:
    ts = [_t(t) for t in ts]

    def bw(g):
        for i, t in enumerate(ts):
            if t.requires_grad:
                t._accum(np.take(g, i, axis=axis))
    return _make(np.stack([t.data for t in ts], axis=axis), ts, bw)


def matmul(a, b) -> Tensor:
    a, b = _t(a), _t(b)

    def bw(g):
        if a.requires_grad:
            a._accum(g @ np.swapaxes(b.data, -1, -2))
        if b.requires_grad:
            b._accum(np.swapaxes(a.data, -1, -2) @ g)
    return _make(a.data @ b.data, (a, b), bw)


# ------------------------------------------------------------------ fused ops
def softmax(a: Tensor, axis: int = -1) -> Tensor:
    z = a.data - np.max(a.data, axis=axis, keepdims=True)
    e = np.exp(z)
    y = e / e.sum(axis=axis, keepdims=True)

    def bw(g):
        a._accum(y * (g - (g * y).sum(axis=axis, keepdims=True)))
    return _make(y, (a,), bw)


def log_softmax(a: Tensor, axis: int = -1) -> Tensor:
    z = a.data - np.max(a.data, axis=axis, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=axis, keepdims=True))
    y = z - lse
    p = np.exp(y)

    def bw(g):
        a._accum(g - p * g.sum(axis=axis, keepdims=True))
    return _make(y, (a,), bw)


def cross_entropy(logits: Tensor, targets: np.ndarray,
                  weights: np.ndarray | None = None) -> Tensor:
    """Mean (optionally weighted) categorical cross-entropy over the last axis.

    ``logits`` has shape ``(..., C)``; ``targets`` the matching ``(...)`` integer
    labels; ``weights`` an optional ``(...)`` mask/weight (e.g. 0 on padding).
    """
    C = logits.data.shape[-1]
    L = logits.data.reshape(-1, C)
    t = np.asarray(targets, dtype=np.int64).reshape(-1)
    w = (np.ones(t.shape[0], dtype=L.dtype) if weights is None
         else np.asarray(weights, dtype=L.dtype).reshape(-1))
    W = float(w.sum()) or 1.0
    z = L - L.max(axis=1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=1))
    nll = lse - z[np.arange(t.shape[0]), t]
    loss = np.asarray(float((w * nll).sum() / W), dtype=L.dtype)

    def bw(g):
        p = np.exp(z - lse[:, None])
        p[np.arange(t.shape[0]), t] -= 1.0
        logits._accum((float(g) * p * (w / W)[:, None]).reshape(logits.data.shape))
    return _make(loss, (logits,), bw)


def mse(pred: Tensor, target: np.ndarray, weights: np.ndarray | None = None) -> Tensor:
    """Mean (optionally weighted) squared error."""
    d = pred - Tensor(np.asarray(target, dtype=pred.data.dtype))
    sq = square(d)
    if weights is not None:
        w = np.asarray(weights, dtype=pred.data.dtype)
        return tsum(sq * w) / float(max(w.sum(), 1e-12))
    return tmean(sq)


def huber(pred: Tensor, target: np.ndarray, delta: float = 1.0) -> Tensor:
    """Mean Huber (smooth-L1) loss, the DQN regression loss."""
    d = pred.data - np.asarray(target, dtype=pred.data.dtype)
    ad = np.abs(d)
    quad = np.minimum(ad, delta)
    loss = np.asarray(float(np.mean(0.5 * quad ** 2 + delta * (ad - quad))),
                      dtype=pred.data.dtype)

    def bw(g):
        pred._accum(float(g) * np.clip(d, -delta, delta) / d.size)
    return _make(loss, (pred,), bw)


def layer_norm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor:
    """Layer normalisation over the last axis, with learned scale and shift."""
    mu = x.data.mean(axis=-1, keepdims=True)
    xc = x.data - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xh = xc * inv
    y = xh * gamma.data + beta.data
    D = x.data.shape[-1]

    def bw(g):
        if gamma.requires_grad:
            gamma._accum((g * xh).reshape(-1, D).sum(axis=0))
        if beta.requires_grad:
            beta._accum(g.reshape(-1, D).sum(axis=0))
        if x.requires_grad:
            gxh = g * gamma.data
            x._accum(inv * (gxh - gxh.mean(axis=-1, keepdims=True)
                            - xh * (gxh * xh).mean(axis=-1, keepdims=True)))
    return _make(y, (x, gamma, beta), bw)


# ------------------------------------------------------------------- modules
class Module:
    """Base class: parameters are the ``Tensor(requires_grad=True)`` attributes."""

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Tensor]]:
        for name, v in vars(self).items():
            yield from _named(v, f"{prefix}{name}")

    def parameters(self) -> list[Tensor]:
        return [p for _, p in self.named_parameters()]

    def n_parameters(self) -> int:
        return int(sum(p.data.size for p in self.parameters()))

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def state_dict(self) -> dict[str, np.ndarray]:
        return {k: p.data.copy() for k, p in self.named_parameters()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        own = dict(self.named_parameters())
        missing = set(own) - set(state)
        if missing:
            raise KeyError(f"state dict is missing {sorted(missing)[:5]}")
        for k, p in own.items():
            v = np.asarray(state[k])
            if v.shape != p.data.shape:
                raise ValueError(f"shape mismatch for {k}: {v.shape} vs {p.data.shape}")
            p.data = v.astype(p.data.dtype).copy()

    def copy_from(self, other: "Module") -> None:
        self.load_state_dict(other.state_dict())

    def save(self, path) -> None:
        np.savez_compressed(path, **self.state_dict())

    def load(self, path) -> None:
        with np.load(path) as z:
            self.load_state_dict({k: z[k] for k in z.files})


def _named(v, name: str):
    if isinstance(v, Tensor):
        if v.requires_grad:
            yield name, v
    elif isinstance(v, Module):
        yield from v.named_parameters(prefix=f"{name}.")
    elif isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            yield from _named(x, f"{name}.{i}")


def param(shape, rng: np.random.Generator, scale: float | None = None,
          *, zero: bool = False, value: float | None = None) -> Tensor:
    """A trainable parameter: uniform(+-scale) by default, or zeros / a constant."""
    if zero:
        data = np.zeros(shape, dtype=DTYPE)
    elif value is not None:
        data = np.full(shape, value, dtype=DTYPE)
    else:
        fan_in = shape[0] if len(shape) > 1 else max(1, shape[0])
        s = (1.0 / np.sqrt(fan_in)) if scale is None else scale
        data = rng.uniform(-s, s, size=shape).astype(DTYPE)
    return Tensor(data, requires_grad=True)


class Linear(Module):
    """``y = x W + b`` over the last axis."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator, *,
                 bias: bool = True, scale: float | None = None):
        self.W = param((n_in, n_out), rng, scale)
        self.b = param((n_out,), rng, zero=True) if bias else None

    def __call__(self, x: Tensor) -> Tensor:
        y = matmul(x, self.W)
        return y + self.b if self.b is not None else y


class MLP(Module):
    """A plain ReLU multilayer perceptron."""

    def __init__(self, sizes: Sequence[int], rng: np.random.Generator, *,
                 act=relu, out_scale: float | None = None):
        self.layers = [Linear(a, b, rng) for a, b in zip(sizes[:-1], sizes[1:])]
        if out_scale is not None:
            self.layers[-1].W.data *= out_scale
        self._act = act

    def __call__(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self._act(x)
        return x


class Adam:
    """Adam with optional decoupled weight decay and global-norm gradient clipping."""

    def __init__(self, params: Iterable[Tensor], lr: float = 1e-3, *,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, clip_norm: float | None = 1.0):
        self.params = list(params)
        self.lr = float(lr)
        self.b1, self.b2 = betas
        self.eps = float(eps)
        self.wd = float(weight_decay)
        self.clip = clip_norm
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def grad_norm(self) -> float:
        return float(np.sqrt(sum(float((p.grad.astype(np.float64) ** 2).sum())
                                 for p in self.params if p.grad is not None)))

    def step(self) -> float:
        """Apply one update; returns the (pre-clip) global gradient norm."""
        self.t += 1
        gn = self.grad_norm()
        scale = 1.0
        if self.clip is not None and gn > self.clip:
            scale = self.clip / (gn + 1e-12)
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad * scale
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * g * g
            upd = (m / bc1) / (np.sqrt(v / bc2) + self.eps)
            if self.wd:
                upd = upd + self.wd * p.data
            p.data = (p.data - self.lr * upd).astype(p.data.dtype)
        return gn


def numerical_grad(f, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Central-difference gradient of scalar ``f`` at ``x`` (for gradient checks)."""
    g = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g

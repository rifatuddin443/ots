"""The neural next-hop predictor: a pretrained zero-shot expert for the mixture.

The Fixed-Share mixture's universal expert is training-free
(:class:`~fhew.experts.ContextMixingHypothesis`, a variable-order context mixer). The
obvious reviewer question is *"why not just train a network?"* -- and the LSTM in
``exp23`` answers it only as a straw man: trained per sensor on the in-bank families,
run on its own, never allowed into the mixture. This module builds the real
alternative so the question becomes an ablation:

* three small sequence models -- a **GRU** (the fallback), a causal **Transformer**,
  and a **Mamba-2**-style selective state-space model -- behind one interface
  (:class:`NextHopNet`);
* **pretrained once across the adversary library** with domain randomisation over the
  sensor (``P_d``, ``P_fa`` redrawn per sequence), so one network serves every
  operating point zero-shot instead of being retrained per sensor;
* entering the mixture as **one more expert** through the existing hypothesis
  interface (:class:`~fhew.experts.NeuralPredictorHypothesis`); the mixture code is
  untouched, so Fixed-Share's regret bound still says adding it cannot cost more
  than ``log N`` nats over the best expert.

**What the network reads.** Each slot's raw detection mask over the ``M`` channels
plus an empty-slot flag and the detection count -- the full lossy observation, not
the clean-channel subsequence the counting experts use -- so it can *learn* to read
through misses and false alarms rather than having the sensor model written in.
Inside the mixture the mask is recovered exactly from the reduced emission vector
(detected channels carry the larger of its two values), so the expert still
consumes only what every other expert consumes.

**What it never reads.** The true channel or the generator label: those are
pretraining targets only (simulation supplies them, as for the LSTM baseline), and
the three ``NEW_ALGORITHM_GENERATORS`` are held out of pretraining entirely so the
zero-shot claim is tested on families the network has never seen.

Every model exposes one stateful ``forward(x, state) -> (logits, state)``; training
runs it over whole sequences and inference runs it one slot at a time with the
carried state, so the deployed expert computes exactly what was trained (tested in
``tests/test_neural.py``). Pure numpy through :mod:`fhew.nn`; CPU, minutes.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from fhew import nn
from fhew.generators import make_generator

ARCHS = ("gru", "transformer", "mamba2")

#: the adversary library the network is pretrained on (truth-side families). The
#: held-out "new algorithm" generators are absent, and so is every family that
#: *contains* one of them as a parameter instance: ``linear_rec`` / ``nonlinear_rec`` /
#: ``hybrid_switch`` all include the order-2 rule ``c_t = c_{t-1} + c_{t-2}`` (the lag-2
#: ``lagged_fib``), so training on them would leak the held-out family. The held-out
#: quadratic generator is the *truncated* one (hidden 12-bit state): the full-state
#: ``quadratic_cg`` is a period-``M`` permutation cycle, i.e. a member of the
#: ``lookup_table`` family, so it cannot test generalisation.
PRETRAIN_FAMILIES = (
    "lfsr", "filtered_lfsr", "lcg", "lcg_full", "weak_seed", "markov",
    "logistic", "tent", "henon", "arithmetic", "polynomial",
    "lookup_table", "hybrid_sum", "noisy_rule",
    "entropy_max", "csprng",
)
HELD_OUT_FAMILIES = ("lagged_fib", "quadratic_cg_trunc", "sine_map")

N_EXTRA = 2     # per-slot features beyond the mask: empty flag, detection count / 4


# ------------------------------------------------------------------ features
def slot_features(mask: np.ndarray) -> np.ndarray:
    """Per-slot input vector ``[mask (M) | empty | n_det/4]``."""
    m = np.asarray(mask, dtype=nn.DTYPE)
    n = float(m.sum())
    return np.concatenate([m, np.array([n == 0.0, n / 4.0], dtype=nn.DTYPE)])


def batch_features(masks: np.ndarray) -> np.ndarray:
    """Vectorised :func:`slot_features` over a ``(B, T, M)`` batch of masks."""
    m = np.asarray(masks, dtype=nn.DTYPE)
    n = m.sum(axis=-1, keepdims=True)
    return np.concatenate([m, (n == 0).astype(nn.DTYPE), n / 4.0], axis=-1)


def mask_from_log_emission(log_e: np.ndarray) -> np.ndarray:
    """Recover the detection mask from a reduced emission vector.

    The sensor-aware emission is two-valued -- ``log(P_d/P_fa)`` on detected channels
    and ``log((1-P_d)/(1-P_fa))`` elsewhere (or ``log P_d`` vs a clipped floor when
    ``P_fa = 0``) -- so the detected channels are exactly those above the minimum.
    A constant vector is an empty slot.
    """
    log_e = np.asarray(log_e, dtype=np.float64)
    lo, hi = float(log_e.min()), float(log_e.max())
    if hi - lo <= 1e-9:
        return np.zeros(log_e.shape, dtype=bool)
    return log_e > lo + 1e-9 * max(1.0, abs(lo))


def sense_masks(true: np.ndarray, M: int, p_d, p_fa, rng: np.random.Generator) -> np.ndarray:
    """Vectorised twin of :meth:`fhew.sensor.SensorModel.observe` for a batch.

    ``p_d`` / ``p_fa`` may be scalars or per-sequence arrays of shape ``(B,)``.
    """
    true = np.asarray(true, dtype=np.int64)
    onehot = np.eye(M, dtype=bool)[true]                               # (B, T, M)
    pd = np.asarray(p_d, dtype=np.float64).reshape(-1, 1, 1) if np.ndim(p_d) else p_d
    pf = np.asarray(p_fa, dtype=np.float64).reshape(-1, 1, 1) if np.ndim(p_fa) else p_fa
    hit = rng.random(true.shape + (1,)) < pd
    fa = rng.random(true.shape + (M,)) < pf
    return (onehot & hit) | (fa & ~onehot)


# ------------------------------------------------------------------- models
class NextHopNet(nn.Module):
    """Interface: ``forward(x (B,T,F), state) -> (logits (B,T,M), state)``."""

    arch: str = "base"

    def __init__(self, n_channels: int):
        self.M = int(n_channels)
        self.F = self.M + N_EXTRA

    def forward(self, x: nn.Tensor, state=None):  # pragma: no cover - abstract
        raise NotImplementedError

    def init_state(self):
        return None

    def scale_state(self, state, retain: float):
        """Shrink the carried context toward the pre-engagement state (forget hook)."""
        return None if retain <= 0.0 else state

    def step(self, state, feat: np.ndarray):
        """One slot of inference: returns ``(new_state, next-hop logits (M,))``."""
        with nn.no_grad():
            logits, state = self.forward(nn.Tensor(feat.reshape(1, 1, -1)), state)
        return state, logits.data[0, -1].astype(np.float64)

    def config(self) -> dict:
        return {"arch": self.arch, "n_channels": self.M}


class GRUNet(NextHopNet):
    """A single-layer GRU over the per-slot features (the fallback encoder)."""

    arch = "gru"

    def __init__(self, n_channels: int, rng: np.random.Generator, *, hidden: int = 96):
        super().__init__(n_channels)
        self.H = int(hidden)
        self.inp = nn.Linear(self.F, 3 * self.H, rng)
        self.rec = nn.Linear(self.H, 3 * self.H, rng, bias=False)
        self.head = nn.Linear(self.H, self.M, rng)

    def config(self) -> dict:
        return {**super().config(), "hidden": self.H}

    def init_state(self):
        return np.zeros((1, self.H), dtype=nn.DTYPE)

    def scale_state(self, state, retain: float):
        if state is None or retain <= 0.0:
            return None
        return state * retain

    def forward(self, x: nn.Tensor, state=None):
        B, T, _ = x.shape
        H = self.H
        gx = self.inp(x)                                               # (B, T, 3H)
        h = nn.Tensor(np.zeros((B, H), dtype=nn.DTYPE) if state is None
                      else np.broadcast_to(state, (B, H)).astype(nn.DTYPE))
        outs = []
        for t in range(T):
            g = gx[:, t]
            gh = self.rec(h)
            z = nn.sigmoid(g[:, :H] + gh[:, :H])
            r = nn.sigmoid(g[:, H:2 * H] + gh[:, H:2 * H])
            n = nn.tanh(g[:, 2 * H:] + r * gh[:, 2 * H:])
            h = n + z * (h - n)                                        # (1-z) n + z h
            outs.append(h)
        hs = nn.stack(outs, axis=1)                                    # (B, T, H)
        return self.head(hs), h.data


class _AttnBlock(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, rng: np.random.Generator):
        self.d, self.h = d, heads
        self.ln1_g, self.ln1_b = nn.param((d,), rng, value=1.0), nn.param((d,), rng, zero=True)
        self.ln2_g, self.ln2_b = nn.param((d,), rng, value=1.0), nn.param((d,), rng, zero=True)
        self.qkv = nn.Linear(d, 3 * d, rng)
        self.proj = nn.Linear(d, d, rng, scale=0.5 / np.sqrt(d))
        self.ff1 = nn.Linear(d, ff, rng)
        self.ff2 = nn.Linear(ff, d, rng, scale=0.5 / np.sqrt(ff))

    def __call__(self, x: nn.Tensor, causal: np.ndarray) -> nn.Tensor:
        B, T, d = x.shape
        h, dh = self.h, d // self.h
        y = nn.layer_norm(x, self.ln1_g, self.ln1_b)
        qkv = self.qkv(y).reshape(B, T, 3, h, dh).transpose(2, 0, 3, 1, 4)   # (3,B,h,T,dh)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(dh)) + nn.Tensor(causal)
        a = nn.softmax(att, axis=-1) @ v                                      # (B,h,T,dh)
        x = x + self.proj(a.transpose(0, 2, 1, 3).reshape(B, T, d))
        y = nn.layer_norm(x, self.ln2_g, self.ln2_b)
        return x + self.ff2(nn.relu(self.ff1(y)))


class TransformerNet(NextHopNet):
    """A small causal Transformer over a sliding window of the last ``window`` slots.

    Learned absolute positions index the slot *within the window*; pretraining crops
    windows at random offsets, so position 0 never means "engagement start" and the
    window can slide at inference. The carried state is the feature buffer.

    Streaming keeps the last ``window - 1`` slots, not ``window``: next-hop training
    scores positions ``0 .. window-2`` only (the last position's target lies outside the
    crop), so the final position embedding is never trained and must not be the one
    every streaming prediction is read from.
    """

    arch = "transformer"

    def __init__(self, n_channels: int, rng: np.random.Generator, *, d_model: int = 64,
                 layers: int = 2, heads: int = 4, ff: int = 128, window: int = 64):
        super().__init__(n_channels)
        self.d, self.L, self.heads, self.ffd, self.window = d_model, layers, heads, ff, window
        self.embed = nn.Linear(self.F, d_model, rng)
        self.pos = nn.param((window, d_model), rng, scale=0.1)
        self.blocks = [_AttnBlock(d_model, heads, ff, rng) for _ in range(layers)]
        self.lnf_g, self.lnf_b = nn.param((d_model,), rng, value=1.0), nn.param((d_model,), rng, zero=True)
        self.head = nn.Linear(d_model, self.M, rng)

    def config(self) -> dict:
        return {**super().config(), "d_model": self.d, "layers": self.L,
                "heads": self.heads, "ff": self.ffd, "window": self.window}

    def init_state(self):
        return np.zeros((0, self.F), dtype=nn.DTYPE)

    def forward(self, x: nn.Tensor, state=None):
        # Inference: x is one new slot; prepend the buffered window and keep the
        # last position's logits. Training: x is a whole crop (state None).
        ctx = self.window - 1
        if state is not None and len(state):
            buf = np.concatenate([state, x.data[0]], axis=0)[-ctx:]
            x = nn.Tensor(buf[None])
        elif state is not None:
            buf = x.data[0][-ctx:]
        T = x.shape[1]
        if T > self.window:
            raise ValueError(f"sequence of {T} slots exceeds the window {self.window}")
        causal = np.triu(np.full((T, T), -1e9, dtype=nn.DTYPE), k=1)
        h = self.embed(x) + self.pos[:T]
        for blk in self.blocks:
            h = blk(h, causal)
        logits = self.head(nn.layer_norm(h, self.lnf_g, self.lnf_b))
        return logits, (None if state is None else buf)

    def scale_state(self, state, retain: float):
        if state is None or retain <= 0.0:
            return self.init_state()
        keep = int(round(retain * len(state)))
        return state[len(state) - keep:]


class _SSDBlock(nn.Module):
    """One Mamba-2 block: in-projection, causal depthwise conv, selective SSM (SSD
    with a scalar decay per head), gated output and a residual connection.

    For head ``j`` with state ``h in R^{P x N}``::

        dt_t = softplus(w_dt . u_t + b_dt)          (input-dependent step)
        h_t  = exp(dt_t * A_j) h_{t-1} + dt_t x_t B_t^T
        y_t  = h_t C_t + D_j x_t

    ``B_t``, ``C_t`` and ``dt_t`` are functions of the input -- the *selection*
    mechanism that lets the model decide per slot what to remember (e.g. hold its
    state through a missed hop, overwrite it on a clean detection).
    """

    def __init__(self, d: int, rng: np.random.Generator, *, expand: int = 2,
                 heads: int = 4, d_state: int = 16, conv: int = 3):
        self.d, self.di, self.H, self.N, self.K = d, expand * d, heads, d_state, conv
        self.P = self.di // heads
        self.ln_g, self.ln_b = nn.param((d,), rng, value=1.0), nn.param((d,), rng, zero=True)
        self.inp = nn.Linear(d, 2 * self.di + 2 * d_state + heads, rng)
        self.conv_w = nn.param((conv, self.di), rng, scale=1.0 / np.sqrt(conv))
        self.conv_b = nn.param((self.di,), rng, zero=True)
        self.dt_bias = nn.Tensor(np.log(np.expm1(
            np.exp(rng.uniform(np.log(1e-2), np.log(1e-1), heads)))).astype(nn.DTYPE),
            requires_grad=True)
        self.A_log = nn.Tensor(np.log(rng.uniform(1.0, 8.0, heads)).astype(nn.DTYPE),
                               requires_grad=True)
        self.Dskip = nn.param((heads,), rng, value=1.0)
        self.out = nn.Linear(self.di, d, rng, scale=0.5 / np.sqrt(self.di))

    def init_state(self, B: int = 1):
        return (np.zeros((B, self.H, self.P, self.N), dtype=nn.DTYPE),
                np.zeros((B, self.K - 1, self.di), dtype=nn.DTYPE))

    def __call__(self, x: nn.Tensor, state):
        B, T, _ = x.shape
        di, N, H, P, K = self.di, self.N, self.H, self.P, self.K
        hst, cbuf = state if state is not None else self.init_state(B)
        u = self.inp(nn.layer_norm(x, self.ln_g, self.ln_b))
        z = u[..., :di]
        xs = u[..., di:2 * di]
        Bm = u[..., 2 * di:2 * di + N]
        Cm = u[..., 2 * di + N:2 * di + 2 * N]
        dt = nn.softplus(u[..., 2 * di + 2 * N:] + self.dt_bias)            # (B,T,H)
        # causal depthwise conv over time, with the carried (K-1)-slot buffer
        xpad = nn.concat([nn.Tensor(np.broadcast_to(cbuf, (B, K - 1, di))), xs], axis=1)
        xc = self.conv_b + sum(xpad[:, k:k + T] * self.conv_w[K - 1 - k] for k in range(K))
        xc = nn.silu(xc)
        A = -nn.exp(self.A_log)                                                # (H,)
        dA = nn.exp(dt * A)                                                    # (B,T,H)
        xh = xc.reshape(B, T, H, P)
        h = nn.Tensor(np.broadcast_to(hst, (B, H, P, N)).astype(nn.DTYPE))
        ys = []
        for t in range(T):
            dBx = (xh[:, t] * dt[:, t].reshape(B, H, 1)).reshape(B, H, P, 1) \
                * Bm[:, t].reshape(B, 1, 1, N)
            h = h * dA[:, t].reshape(B, H, 1, 1) + dBx
            ys.append((h * Cm[:, t].reshape(B, 1, 1, N)).sum(axis=-1))         # (B,H,P)
        y = nn.stack(ys, axis=1) + xh * self.Dskip.reshape(1, 1, H, 1)        # (B,T,H,P)
        y = y.reshape(B, T, di) * nn.silu(z)
        new_cbuf = xpad.data[:, -(K - 1):] if K > 1 else cbuf
        return x + self.out(y), (h.data, new_cbuf)


class Mamba2Net(NextHopNet):
    """A small Mamba-2-style selective state-space model (linear-time recurrence)."""

    arch = "mamba2"

    def __init__(self, n_channels: int, rng: np.random.Generator, *, d_model: int = 64,
                 layers: int = 2, expand: int = 2, heads: int = 4, d_state: int = 16,
                 conv: int = 3):
        super().__init__(n_channels)
        self.d, self.L = d_model, layers
        self._kw = {"expand": expand, "heads": heads, "d_state": d_state, "conv": conv}
        self.embed = nn.Linear(self.F, d_model, rng)
        self.blocks = [_SSDBlock(d_model, rng, **self._kw) for _ in range(layers)]
        self.lnf_g, self.lnf_b = nn.param((d_model,), rng, value=1.0), nn.param((d_model,), rng, zero=True)
        self.head = nn.Linear(d_model, self.M, rng)

    def config(self) -> dict:
        return {**super().config(), "d_model": self.d, "layers": self.L, **self._kw}

    def init_state(self):
        return [b.init_state(1) for b in self.blocks]

    def scale_state(self, state, retain: float):
        if state is None or retain <= 0.0:
            return self.init_state()
        return [(h * retain, c) for h, c in state]

    def forward(self, x: nn.Tensor, state=None):
        h = self.embed(x)
        new_state = []
        for i, blk in enumerate(self.blocks):
            h, s = blk(h, None if state is None else state[i])
            new_state.append(s)
        return self.head(nn.layer_norm(h, self.lnf_g, self.lnf_b)), new_state


def build_net(arch: str, n_channels: int, *, seed: int = 0, **kw) -> NextHopNet:
    rng = np.random.default_rng(seed)
    if arch == "gru":
        return GRUNet(n_channels, rng, **kw)
    if arch == "transformer":
        return TransformerNet(n_channels, rng, **kw)
    if arch == "mamba2":
        return Mamba2Net(n_channels, rng, **kw)
    raise ValueError(f"unknown arch '{arch}'; choose from {ARCHS}")


# -------------------------------------------------------------- pretraining
@dataclass
class PretrainConfig:
    """How the neural expert is pretrained across the adversary library."""

    arch: str = "gru"
    n_channels: int = 16
    seq_len: int = 64               # crop length per training sequence
    gen_len: int = 160              # generated length; crops are drawn from it
    n_per_family: int = 96
    steps: int = 1200
    batch: int = 48
    lr: float = 3e-3
    p_d_range: tuple[float, float] = (0.6, 1.0)
    p_fa_range: tuple[float, float] = (0.0, 0.05)
    families: tuple[str, ...] = PRETRAIN_FAMILIES
    seed: int = 0
    model_kw: dict = field(default_factory=dict)

    def key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, default=list).encode()
        return hashlib.sha1(blob).hexdigest()[:12]


def library_sequences(families: Sequence[str], M: int, n_per_family: int, length: int,
                      seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``n_per_family`` true hop sequences per family (hidden params random)."""
    rng = np.random.default_rng(seed)
    seqs, fam_idx = [], []
    for j, fam in enumerate(families):
        for _ in range(n_per_family):
            g = make_generator(fam, M, rng=rng)
            seqs.append(g.sequence(length))
            fam_idx.append(j)
    return np.asarray(seqs, dtype=np.int64), np.asarray(fam_idx, dtype=np.int64)


def _batch(seqs: np.ndarray, cfg: PretrainConfig, rng: np.random.Generator):
    B, L = cfg.batch, cfg.seq_len
    idx = rng.integers(0, len(seqs), size=B)
    off = rng.integers(0, seqs.shape[1] - L + 1, size=B)
    true = np.stack([seqs[i, o:o + L] for i, o in zip(idx, off)])
    pd = rng.uniform(*cfg.p_d_range, size=B)
    pf = rng.uniform(*cfg.p_fa_range, size=B)
    x = batch_features(sense_masks(true, cfg.n_channels, pd, pf, rng))
    return x, true


def next_hop_loss(net: NextHopNet, x: np.ndarray, true: np.ndarray) -> nn.Tensor:
    logits, _ = net.forward(nn.Tensor(x))
    return nn.cross_entropy(logits[:, :-1], true[:, 1:])


def evaluate_logloss(net: NextHopNet, seqs: np.ndarray, M: int, *, p_d: float,
                     p_fa: float, seed: int = 1, warmup: int = 8,
                     seq_len: int | None = None) -> float:
    """Mean next-hop log-loss (nats) over ``seqs`` at one sensor operating point."""
    rng = np.random.default_rng(seed)
    if seq_len is not None:
        seqs = seqs[:, :seq_len]
    x = batch_features(sense_masks(seqs, M, p_d, p_fa, rng))
    tot, n = 0.0, 0
    with nn.no_grad():
        for i in range(0, len(seqs), 64):
            logits, _ = net.forward(nn.Tensor(x[i:i + 64]))
            lp = nn.log_softmax(logits).data[:, warmup:-1]
            tgt = seqs[i:i + 64, warmup + 1:]
            tot += -float(np.take_along_axis(lp, tgt[..., None], axis=-1).sum())
            n += tgt.size
    return tot / max(n, 1)


def pretrain(cfg: PretrainConfig, *, log_every: int = 0) -> tuple[NextHopNet, dict]:
    """Pretrain a next-hop network across the adversary library; returns (net, info)."""
    M = cfg.n_channels
    net = build_net(cfg.arch, M, seed=cfg.seed, **cfg.model_kw)
    seqs, _ = library_sequences(cfg.families, M, cfg.n_per_family, cfg.gen_len, cfg.seed)
    rng = np.random.default_rng(cfg.seed + 7)
    opt = nn.Adam(net.parameters(), lr=cfg.lr, clip_norm=1.0)
    hist = []
    t0 = time.perf_counter()
    for step in range(cfg.steps):
        lr_scale = 0.5 * (1.0 + np.cos(np.pi * step / max(1, cfg.steps)))   # cosine
        opt.lr = cfg.lr * (0.05 + 0.95 * lr_scale)
        x, true = _batch(seqs, cfg, rng)
        opt.zero_grad()
        loss = next_hop_loss(net, x, true)
        loss.backward()
        opt.step()
        hist.append(float(loss.data))
        if log_every and (step + 1) % log_every == 0:  # pragma: no cover - console
            print(f"  [{cfg.arch}] step {step + 1}/{cfg.steps} "
                  f"loss {np.mean(hist[-log_every:]):.3f}")
    info = {"arch": cfg.arch, "n_params": net.n_parameters(), "steps": cfg.steps,
            "train_seconds": time.perf_counter() - t0,
            "final_loss": float(np.mean(hist[-max(1, cfg.steps // 20):])),
            "uniform_loss": float(np.log(M)), "loss_curve": hist[::max(1, cfg.steps // 200)],
            "n_train_sequences": int(len(seqs)), "key": cfg.key(), "config": net.config()}
    return net, info


# ---------------------------------------------------------------- the cache
_CACHE: dict[str, tuple[NextHopNet, dict]] = {}


def model_dir() -> Path:
    """Where pretrained weights are cached (``$FHEW_MODEL_DIR``, else results/models)."""
    return Path(os.environ.get("FHEW_MODEL_DIR", "results/models"))


def pretrained(arch: str = "mamba2", n_channels: int = 16, *, disk: bool = True,
               **overrides) -> NextHopNet:
    """Return a pretrained network, training it once per config and caching it.

    The in-process cache means every mixture built in one run shares one network; the
    on-disk cache (``model_dir()``) means a re-run of an experiment does not retrain.
    """
    cfg = PretrainConfig(arch=arch, n_channels=n_channels, **overrides)
    return pretrained_with_info(cfg, disk=disk)[0]


def pretrained_with_info(cfg: PretrainConfig, *, disk: bool = True
                         ) -> tuple[NextHopNet, dict]:
    key = cfg.key()
    if key in _CACHE:
        return _CACHE[key]
    path = model_dir() / f"neural_{cfg.arch}_M{cfg.n_channels}_{key}.npz"
    meta = path.with_suffix(".json")
    if disk and path.exists() and meta.exists():
        net = build_net(cfg.arch, cfg.n_channels, seed=cfg.seed, **cfg.model_kw)
        net.load(path)
        info = json.loads(meta.read_text())
        _CACHE[key] = (net, info)
        return net, info
    net, info = pretrain(cfg)
    if disk:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            net.save(path)
            meta.write_text(json.dumps(info))
        except OSError:  # pragma: no cover - read-only checkout: keep it in memory
            pass
    _CACHE[key] = (net, info)
    return net, info


def per_slot_latency(net: NextHopNet, n_slots: int = 200, seed: int = 0) -> float:
    """Mean wall-clock seconds for one slot of streaming inference."""
    rng = np.random.default_rng(seed)
    feats = batch_features(rng.random((1, n_slots, net.M)) < 0.1)[0]
    state = net.init_state()
    t0 = time.perf_counter()
    for f in feats:
        state, _ = net.step(state, f)
    return (time.perf_counter() - t0) / n_slots

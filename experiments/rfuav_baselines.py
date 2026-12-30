"""Next-hop predictors from the frequency-hopping literature, for the RFUAV hop records.

exp44's own baselines are training-free counters. The published hop predictors are not:
they are trained on recordings of the emitter and then predict it. Six are
re-implemented here:

1. :class:`TCN` -- after Li et al., "UAV Frequency-Hopping Signal Prediction via
   Time-Frequency Feature Extraction and TCN" (ISAES 2026): hop time-frequency
   coordinates extracted from the STFT, then causal dilated convolutions. Here the
   coordinates are the per-slot detections on the recovered channel raster.
2. :class:`CNNAttention` -- after Li et al., "Short-Term Prediction of FHSS Signals via
   Temporal-Attention-Enhanced CNN with Hopping-Sequence Prior" (CNIOT 2026): a CNN over
   the recent spectrogram, plus the indices of the most recent hops fed through
   multi-head self-attention and concatenated with the CNN features before the dense
   head. Here the spectrogram is the per-slot, per-channel detection map.
3. :class:`BLERecovery` -- after Karoliny et al., "Predicting the Channel Access of
   Bluetooth Low Energy" (ICC 2023): listen, recover the link's hopping parameters, then
   compute the next channels. Bluetooth LE channel selection algorithm #1 hops
   ``u -> (u + h) mod N`` and remaps an unused channel onto the used ones; ``h`` and ``N``
   are recovered from consecutive observed channels and the event counter is advanced
   across missed slots. Training-free.
4. :class:`CNNLSTM` -- after Basak et al., "Spectrum Prediction for Protocol-Aware RF
   Jamming" (IEEE TCCN 2023): a CNN reads each time step of the spectrogram and an LSTM
   runs over the steps; trained on synthetic drone hopping signals and carried to unseen
   hop patterns by transfer learning. Here it is pretrained on hop sequences from the
   generator library (:func:`pretrain_synthetic`) and fine-tuned on the radio.
5. :class:`TCNGRU` -- after Zhong et al., "A Novel Frequency Hopping Prediction Model
   Based on TCN-GRU" (IEICE Trans. Fundamentals 2024): dilated causal convolutions, then
   a GRU, on the CFAR-detected hop sequence, with hyperparameters chosen by Bayesian
   optimisation. Here a small search over four configurations, picked on the held-out
   part of the training half, stands in for the Bayesian optimisation.
6. :class:`PSRTransformer` -- after Cao et al., "High-Accuracy Transformer-Based Procedure
   for Frequency Hopping Sequence Prediction" (2025): phase-space reconstruction of the
   hop sequence (delay vectors of the last ``m`` hop values), then a Transformer.

The full texts are behind publisher paywalls, so these follow each paper's abstract
(inputs and architecture), not its code or hyperparameters. The papers predict a
time-frequency occupancy picture or a frequency; to be scored like everything else in
exp44, every model here outputs a distribution over the channel raster and every
network is trained with cross-entropy on the next channel.

Protocol (the literature's: train on the emitter, then predict it). Each recording is
split in time: the networks train on the first half -- the detection maps of all three
sensor conditions as inputs, the reference channel as the label (the generous setting
exp23 uses for its LSTM) -- with the last 15% of it held out for early stopping, and
predict the second half. OTS and the training-free predictors run online over the whole
stream (never seeing a label) and are scored on the same second-half hops.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fhew import nn
from fhew.generators import make_generator
from fhew.neural import _AttnBlock, sense_masks

NONE = -1


# ------------------------------------------------------------------- inputs
def clean_channels(masks: np.ndarray) -> np.ndarray:
    """The detected channel of every slot with exactly one detection, else -1."""
    one = masks.sum(axis=1) == 1
    out = np.full(len(masks), NONE)
    out[one] = masks[one].argmax(axis=1)
    return out


def windows(masks: np.ndarray, ends: np.ndarray, W: int) -> np.ndarray:
    """``(len(ends), W, M+1)``: the detection map of the W slots up to each end slot,
    plus an "empty slot" flag, zero-padded before slot 0."""
    M = masks.shape[1]
    feat = np.concatenate([masks, (masks.sum(axis=1, keepdims=True) == 0)], axis=1)
    pad = np.concatenate([np.zeros((W - 1, M + 1)), feat]).astype(nn.DTYPE)
    idx = ends[:, None] + np.arange(W)[None, :]
    return pad[idx]


def hop_prior(masks: np.ndarray, ends: np.ndarray, K: int) -> np.ndarray:
    """``(len(ends), K)``: the last K clean channels up to each end slot (oldest first),
    padded with the "no hop" token M."""
    M = masks.shape[1]
    clean = clean_channels(masks)
    slots = np.nonzero(clean >= 0)[0]
    out = np.full((len(ends), K), M)
    for i, e in enumerate(ends):
        recent = clean[slots[: np.searchsorted(slots, e, side="right")][-K:]]
        if len(recent):
            out[i, K - len(recent):] = recent
    return out


# ------------------------------------------------------------------- layers
def causal_conv(x: nn.Tensor, lin: nn.Linear, k: int, dilation: int) -> nn.Tensor:
    """Causal dilated 1-D convolution over time: ``(B, T, C) -> (B, T, C_out)``."""
    B, T, C = x.shape
    pad = (k - 1) * dilation
    xp = nn.concat([nn.Tensor(np.zeros((B, pad, C), dtype=nn.DTYPE)), x], axis=1)
    cols = [xp[:, j * dilation: j * dilation + T, :] for j in range(k)]
    return lin(nn.concat(cols, axis=-1))


def conv2d_same(x: nn.Tensor, lin: nn.Linear) -> nn.Tensor:
    """3x3 convolution with zero padding: ``(B, H, W, C) -> (B, H, W, C_out)``."""
    B, H, W, C = x.shape
    zt = nn.Tensor(np.zeros((B, 1, W, C), dtype=nn.DTYPE))
    xp = nn.concat([zt, x, zt], axis=1)
    zf = nn.Tensor(np.zeros((B, H + 2, 1, C), dtype=nn.DTYPE))
    xp = nn.concat([zf, xp, zf], axis=2)
    cols = [xp[:, i:i + H, j:j + W, :] for i in range(3) for j in range(3)]
    return lin(nn.concat(cols, axis=-1))


def pool_time(x: nn.Tensor, f: int) -> nn.Tensor:
    """Average-pool the time axis of ``(B, H, W, C)`` by ``f``."""
    B, H, W, C = x.shape
    return nn.tmean(x.reshape(B, H // f, f, W, C), axis=2)


# ------------------------------------------------------------------- models
class TCN(nn.Module):
    """Causal dilated residual convolutions over the per-slot hop coordinates."""

    name = "tcn"

    def __init__(self, M: int, rng: np.random.Generator, *, width: int = 32,
                 dilations=(1, 2, 4, 8), k: int = 3):
        self.k, self.dil = k, tuple(dilations)
        self.inp = nn.Linear(M + 1, width, rng)
        self.convs = [nn.Linear(k * width, width, rng) for _ in self.dil]
        self.head = nn.Linear(width, M, rng)

    def __call__(self, win: np.ndarray, prior: np.ndarray) -> nn.Tensor:
        h = self.inp(nn.Tensor(win))
        for lin, d in zip(self.convs, self.dil):
            h = h + nn.relu(causal_conv(h, lin, self.k, d))
        return self.head(h[:, -1, :])


class CNNAttention(nn.Module):
    """CNN over the detection map + self-attention over the recent hop indices."""

    name = "cnn_attention"

    def __init__(self, M: int, rng: np.random.Generator, *, W: int = 32, K: int = 16,
                 ch: int = 8, d: int = 32, hidden: int = 64):
        self.M, self.W, self.K = M, W, K
        self.c1 = nn.Linear(9 * 1, ch, rng)
        self.c2 = nn.Linear(9 * ch, ch, rng)
        self.bottleneck = nn.Linear((W // 8) * M * ch, hidden, rng)
        self.embed = nn.Linear(M + 1, d, rng)
        self.pos = nn.param((K, d), rng, scale=0.1)
        self.attn = _AttnBlock(d, 4, 2 * d, rng)
        self.fc1 = nn.Linear(hidden + d, hidden, rng)
        self.out = nn.Linear(hidden, M, rng)

    def __call__(self, win: np.ndarray, prior: np.ndarray) -> nn.Tensor:
        B = len(win)
        x = nn.Tensor(win[:, :, : self.M, None])                    # (B, W, M, 1)
        x = pool_time(nn.relu(conv2d_same(x, self.c1)), 4)
        x = pool_time(nn.relu(conv2d_same(x, self.c2)), 2)
        z = nn.relu(self.bottleneck(x.reshape(B, -1)))
        tok = np.eye(self.M + 1, dtype=nn.DTYPE)[prior]               # (B, K, M+1)
        h = self.embed(nn.Tensor(tok)) + self.pos
        h = self.attn(h, np.zeros((self.K, self.K), dtype=nn.DTYPE))
        return self.out(nn.relu(self.fc1(nn.concat([z, h[:, -1, :]], axis=-1))))


class LSTMCell(nn.Module):
    def __init__(self, n_in: int, n_hid: int, rng: np.random.Generator):
        self.H = n_hid
        self.lin = nn.Linear(n_in + n_hid, 4 * n_hid, rng)
        self.lin.b.data[n_hid:2 * n_hid] = 1.0                      # forget-gate bias

    def __call__(self, x: nn.Tensor) -> nn.Tensor:
        """Run over ``(B, T, n_in)``; return the last hidden state ``(B, H)``."""
        B, T, _ = x.shape
        H = self.H
        h = nn.Tensor(np.zeros((B, H), dtype=nn.DTYPE))
        c = nn.Tensor(np.zeros((B, H), dtype=nn.DTYPE))
        for t in range(T):
            z = self.lin(nn.concat([x[:, t, :], h], axis=-1))
            i, f = nn.sigmoid(z[:, :H]), nn.sigmoid(z[:, H:2 * H])
            g, o = nn.tanh(z[:, 2 * H:3 * H]), nn.sigmoid(z[:, 3 * H:])
            c = f * c + i * g
            h = o * nn.tanh(c)
        return h


class GRUCell(nn.Module):
    def __init__(self, n_in: int, n_hid: int, rng: np.random.Generator):
        self.H = n_hid
        self.gates = nn.Linear(n_in + n_hid, 2 * n_hid, rng)
        self.cand_x = nn.Linear(n_in, n_hid, rng)
        self.cand_h = nn.Linear(n_hid, n_hid, rng, bias=False)

    def __call__(self, x: nn.Tensor) -> nn.Tensor:
        """Run over ``(B, T, n_in)``; return the last hidden state ``(B, H)``."""
        B, T, _ = x.shape
        H = self.H
        h = nn.Tensor(np.zeros((B, H), dtype=nn.DTYPE))
        for t in range(T):
            xt = x[:, t, :]
            zr = nn.sigmoid(self.gates(nn.concat([xt, h], axis=-1)))
            z, r = zr[:, :H], zr[:, H:]
            n = nn.tanh(self.cand_x(xt) + r * self.cand_h(h))
            h = h + z * (n - h)
        return h


class CNNLSTM(nn.Module):
    """A CNN over each slot's channel axis, then an LSTM over the slots."""

    name = "cnn_lstm"

    def __init__(self, M: int, rng: np.random.Generator, *, ch: int = 8, d: int = 32,
                 hidden: int = 48):
        self.M = M
        self.conv = nn.Linear(3, ch, rng)
        self.proj = nn.Linear(M * ch, d, rng)
        self.lstm = LSTMCell(d, hidden, rng)
        self.head = nn.Linear(hidden, M, rng)

    def __call__(self, win: np.ndarray, prior: np.ndarray) -> nn.Tensor:
        B, T = win.shape[:2]
        m = np.pad(win[:, :, : self.M], ((0, 0), (0, 0), (1, 1)))          # freq padding
        cols = np.stack([m[:, :, j:j + self.M] for j in range(3)], axis=-1)  # (B,T,M,3)
        x = nn.relu(self.conv(nn.Tensor(cols.astype(nn.DTYPE))))
        x = nn.relu(self.proj(x.reshape(B, T, -1)))
        return self.head(self.lstm(x))


class TCNGRU(nn.Module):
    """Causal dilated convolutions, then a GRU over their output."""

    name = "tcn_gru"

    def __init__(self, M: int, rng: np.random.Generator, *, width: int = 32,
                 hidden: int = 48, dilations=(1, 2, 4), k: int = 3):
        self.k, self.dil = k, tuple(dilations)
        self.inp = nn.Linear(M + 1, width, rng)
        self.convs = [nn.Linear(k * width, width, rng) for _ in self.dil]
        self.gru = GRUCell(width, hidden, rng)
        self.head = nn.Linear(hidden, M, rng)

    def __call__(self, win: np.ndarray, prior: np.ndarray) -> nn.Tensor:
        h = self.inp(nn.Tensor(win))
        for lin, d in zip(self.convs, self.dil):
            h = h + nn.relu(causal_conv(h, lin, self.k, d))
        return self.head(self.gru(h))


def delay_vectors(win: np.ndarray, M: int, m: int, tau: int) -> np.ndarray:
    """Phase-space reconstruction of the hop sequence in each window.

    Slot ``t`` becomes ``[x_t, x_{t-tau}, .., x_{t-(m-1)tau}]`` with ``x`` the clean
    channel scaled to [0, 1], each paired with a "seen" flag (0 where the slot had no
    single detection, or lies before the window). Shape ``(B, T, 2m)``.
    """
    masks = win[:, :, :M]
    one = masks.sum(-1) == 1
    x = np.where(one, masks.argmax(-1) / max(1, M - 1), 0.0)
    B, T = x.shape
    out = np.zeros((B, T, 2 * m), dtype=nn.DTYPE)
    for j in range(m):
        lag = j * tau
        out[:, lag:, 2 * j] = x[:, : T - lag]
        out[:, lag:, 2 * j + 1] = one[:, : T - lag]
    return out


class PSRTransformer(nn.Module):
    """A causal Transformer over delay vectors of the hop sequence."""

    name = "transformer"

    def __init__(self, M: int, rng: np.random.Generator, *, m: int = 4, tau: int = 1,
                 d: int = 32, layers: int = 2, heads: int = 4, W: int = 32):
        self.M, self.m, self.tau = M, m, tau
        self.embed = nn.Linear(2 * m, d, rng)
        self.pos = nn.param((W, d), rng, scale=0.1)
        self.blocks = [_AttnBlock(d, heads, 2 * d, rng) for _ in range(layers)]
        self.lnf_g, self.lnf_b = nn.param((d,), rng, value=1.0), nn.param((d,), rng, zero=True)
        self.head = nn.Linear(d, M, rng)

    def __call__(self, win: np.ndarray, prior: np.ndarray) -> nn.Tensor:
        T = win.shape[1]
        h = self.embed(nn.Tensor(delay_vectors(win, self.M, self.m, self.tau))) + self.pos[:T]
        causal = np.triu(np.full((T, T), -1e9, dtype=nn.DTYPE), k=1)
        for blk in self.blocks:
            h = blk(h, causal)
        return self.head(nn.layer_norm(h[:, -1, :], self.lnf_g, self.lnf_b))


MODELS = {"tcn": TCN, "cnn_attention": CNNAttention, "cnn_lstm": CNNLSTM,
          "tcn_gru": TCNGRU, "transformer": PSRTransformer}

#: TCN-GRU's hyperparameter search (stands in for the paper's Bayesian optimisation)
TCN_GRU_SEARCH = ({"width": 16, "hidden": 32, "lr": 3e-3}, {"width": 32, "hidden": 48, "lr": 3e-3},
                  {"width": 32, "hidden": 48, "lr": 1e-3}, {"width": 48, "hidden": 64, "lr": 1e-3})

#: generator families that make CNN-LSTM's synthetic pretraining set (any channel count)
SYNTH_FAMILIES = ("arithmetic", "polynomial", "linear_rec", "lookup_table", "markov",
                  "lcg_full", "weak_seed", "logistic", "tent", "hybrid_sum",
                  "permutation_frame", "welch_costas", "random_dwell", "noisy_rule")


# ----------------------------------------------------------------- training
@dataclass
class Split:
    """One radio's training and test samples (``ends`` index the input slot)."""

    M: int
    train: list            # [(masks, ends, targets)] per sensor condition
    val: list
    test: dict             # sensor -> (masks, ends, targets)


def make_split(masks_by_sensor: dict, true: np.ndarray, *, frac: float = 0.5,
               val_frac: float = 0.15) -> Split:
    n = len(true)
    s = int(n * frac)
    v = int(s * (1 - val_frac))
    t = np.arange(n - 1)
    ok = true[1:] >= 0
    tr, va, te = (t + 1 < v) & ok, (t + 1 >= v) & (t + 1 < s) & ok, (t + 1 >= s) & ok
    M = next(iter(masks_by_sensor.values())).shape[1]
    return Split(M, [(m, t[tr], true[1:][tr]) for m in masks_by_sensor.values()],
                 [(m, t[va], true[1:][va]) for m in masks_by_sensor.values()],
                 {k: (m, t[te], true[1:][te]) for k, m in masks_by_sensor.items()})


def _inputs(parts, W: int, K: int):
    win = np.concatenate([windows(m, e, W) for m, e, _ in parts])
    pri = np.concatenate([hop_prior(m, e, K) for m, e, _ in parts])
    y = np.concatenate([t for _, _, t in parts])
    return win, pri, y


def predict(model, win, pri, batch: int = 256) -> np.ndarray:
    out = []
    with nn.no_grad():
        for i in range(0, len(win), batch):
            out.append(model(win[i:i + batch], pri[i:i + batch]).data)
    return np.concatenate(out) if out else np.zeros((0, 1))


def train(name: str, split: Split, *, seed: int = 0, W: int = 32, K: int = 16,
          steps: int = 400, batch: int = 64, lr: float = 3e-3, every: int = 25,
          init: dict | None = None, model_kw: dict | None = None) -> tuple:
    """Fit one model (from ``init`` weights if given); keep the best held-out weights."""
    rng = np.random.default_rng(seed)
    model = MODELS[name](split.M, rng, **(model_kw or {}))
    if init is not None:
        model.load_state_dict(init)
    opt = nn.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    win, pri, y = _inputs(split.train, W, K)
    vwin, vpri, vy = _inputs(split.val, W, K)
    best, best_acc, curve = model.state_dict(), -1.0, []
    for step in range(1, steps + 1):
        i = rng.integers(0, len(y), size=min(batch, len(y)))
        opt.zero_grad()
        loss = nn.cross_entropy(model(win[i], pri[i]), y[i])
        loss.backward()
        opt.step()
        if step % every == 0 or step == steps:
            acc = float((predict(model, vwin, vpri).argmax(1) == vy).mean()) if len(vy) else 0.0
            curve.append((step, float(loss.data), acc))
            # ties go to the later checkpoint: when the held-out score never moves
            # (a short or shifted training half), the first one is barely trained
            if acc >= best_acc:
                best, best_acc = model.state_dict(), acc
    model.load_state_dict(best)
    return model, {"val_acc": best_acc, "n_train": int(len(y)), "n_val": int(len(vy)),
                   "n_params": model.n_parameters(), "curve": curve}


def scores(p: np.ndarray, targets: np.ndarray, prev: np.ndarray) -> dict:
    """top-1, top-3 and top-1 on the hops where the channel changes."""
    order = np.argsort(-p, axis=1, kind="stable")
    hit = order[:, 0] == targets
    change = (prev >= 0) & (prev != targets)
    return {"top1": float(hit.mean()), "top3": float((order[:, :3] == targets[:, None]).any(1).mean()),
            "change": float(hit[change].mean()) if change.any() else float("nan"),
            "n": int(len(targets))}


def pretrain_synthetic(name: str, M: int, *, seed: int = 0, W: int = 32, steps: int = 300,
                       batch: int = 64, lr: float = 3e-3, length: int = 96,
                       n_per_family: int = 8, p_d=(0.5, 1.0), p_fa=(0.0, 0.02)) -> tuple:
    """Train on simulated hoppers at ``M`` channels, sensed at random (P_d, P_fa).

    The source domain of the transfer: library families that run at any channel count,
    none of them fitted to a radio. Returns the weights and the families used.
    """
    rng = np.random.default_rng(10_000 + seed)
    seqs, fams = [], []
    for fam in SYNTH_FAMILIES:
        try:
            got = [make_generator(fam, M, rng=rng).sequence(length) for _ in range(n_per_family)]
        except Exception:                       # family needs another channel count
            continue
        if all(g.min() >= 0 and g.max() < M for g in got):
            seqs += got
            fams.append(fam)
    seqs = np.asarray(seqs)
    model = MODELS[name](M, rng)
    opt = nn.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        i = rng.integers(0, len(seqs), size=batch)
        o = rng.integers(0, length - W, size=batch)
        true = np.stack([seqs[a, b:b + W + 1] for a, b in zip(i, o)])
        masks = sense_masks(true[:, :W], M, rng.uniform(*p_d, size=batch),
                            rng.uniform(*p_fa, size=batch), rng).astype(nn.DTYPE)
        win = np.concatenate([masks, (masks.sum(-1, keepdims=True) == 0)], axis=-1)
        opt.zero_grad()
        nn.cross_entropy(model(win.astype(nn.DTYPE), None), true[:, W]).backward()
        opt.step()
    return model.state_dict(), fams


def fit(name: str, split: Split, *, seed: int = 0, **kw) -> tuple:
    """One trained model the way its paper trains it."""
    pretrain_steps = kw.pop("pretrain_steps", 300)
    if name == "cnn_lstm":                      # transfer: synthetic source, then the radio
        init, fams = pretrain_synthetic(name, split.M, seed=seed, steps=pretrain_steps)
        model, meta = train(name, split, seed=seed, init=init, lr=1e-3, **kw)
        meta["pretrain_families"] = fams
        return model, meta
    if name == "tcn_gru":                       # hyperparameter search on the held-out part
        cfg = kw.pop("config", None)
        if cfg is None:
            tried = []
            for c in TCN_GRU_SEARCH:
                c = dict(c)
                lr = c.pop("lr")
                model, meta = train(name, split, seed=seed, lr=lr, model_kw=c, **kw)
                tried.append((meta["val_acc"], model, meta, {**c, "lr": lr}))
            acc, model, meta, cfg = max(tried, key=lambda x: x[0])
            meta["config"] = cfg
            return model, meta
        c = dict(cfg)
        lr = c.pop("lr")
        model, meta = train(name, split, seed=seed, lr=lr, model_kw=c, **kw)
        meta["config"] = cfg
        return model, meta
    return train(name, split, seed=seed, **kw)


def evaluate_trained(name: str, split: Split, true: np.ndarray, *, seeds=(0, 1, 2),
                     **kw) -> dict:
    """Train ``len(seeds)`` models and score their mean on every sensor's test half.

    TCN-GRU searches its configuration with the first seed and reuses it for the rest.
    """
    out, info = {}, []
    probs = {s: [] for s in split.test}
    cfg = None
    for seed in seeds:
        extra = {"config": cfg} if name == "tcn_gru" and cfg is not None else {}
        model, meta = fit(name, split, seed=seed, **kw, **extra)
        cfg = meta.get("config", cfg)
        info.append({k: v for k, v in meta.items() if k != "curve"})
        for s, part in split.test.items():
            win, pri, _ = _inputs([part], kw.get("W", 32), kw.get("K", 16))
            probs[s].append(predict(model, win, pri))
    for s, (_, ends, targets) in split.test.items():
        runs = [scores(p, targets, true[ends]) for p in probs[s]]
        out[s] = {k: float(np.nanmean([r[k] for r in runs])) for k in runs[0]}
        out[s]["top1_seeds"] = [r["top1"] for r in runs]
    return {"sensors": out, "train": info}


# ---------------------------------------------------------- BLE recovery
class BLERecovery:
    """Bluetooth LE channel selection #1, recovered passively.

    The link hops ``u -> (u + h) mod N`` once per connection event; an unmapped channel
    the link does not use is remapped to ``used[u mod len(used)]``. Every pair of clean
    observations ``g`` slots apart votes for the ``(h, N)`` with
    ``c2 = c1 + g h (mod N)``; the best-supported pair predicts from the last clean
    channel, advancing the event counter over the slots missed since. Until one pair
    carries most of its modulus' votes, it predicts uniformly.
    """

    name = "ble_recovery"

    def __init__(self, M: int, *, extra_n: int = 2, max_gap: int = 4, share: float = 0.6,
                 min_votes: float = 2.0):
        self.M, self.Ns = M, list(range(M, M + extra_n + 1))
        self.max_gap, self.share, self.min_votes = max_gap, share, min_votes
        self.reset()

    def reset(self):
        self.votes = {N: np.zeros(N) for N in self.Ns}
        self.hist: list[tuple[int, int]] = []     # (slot, clean channel)
        self.used: set[int] = set()
        self.t = -1

    def observe(self, obs):
        self.t += 1
        c = obs.detections[0].channel if len(obs.detections) == 1 else None
        if c is None:
            return
        for s, c1 in reversed(self.hist):
            g = self.t - s
            if g > self.max_gap:
                break
            for N in self.Ns:
                inv = pow(g, -1, N) if np.gcd(g, N) == 1 else None
                if inv is not None:
                    self.votes[N][((c - c1) * inv) % N] += 1.0 / g
        self.hist = (self.hist + [(self.t, c)])[-self.max_gap - 1:]
        self.used.add(c)

    def params(self):
        """The ``(N, h)`` that explains most of the observed pairs, else None.

        A real channel-selection-#1 link agrees with one ``(N, h)`` on every pair, so the
        winner must carry at least ``share`` of its modulus' votes; on a sequence with no
        such rule every ``h`` carries about ``1/N`` of them.
        """
        best = None
        for N, v in self.votes.items():
            tot = float(v.sum())
            h = int(v.argmax())
            if tot >= self.min_votes and v[h] >= self.share * tot:
                if best is None or v[h] / tot > best[0]:
                    best = (float(v[h] / tot), N, h)
        return None if best is None else (best[1], best[2])

    def predict(self):
        p = np.full(self.M, 1.0 / self.M)
        par = self.params()
        if par is None or not self.hist:
            return p
        N, h = par
        s, c = self.hist[-1]
        u = (c + (self.t + 1 - s) * h) % N
        # Every channel on the raster counts as used (a sniffer reads the channel map from
        # the connection request; none is visible here); an index past the raster, which
        # a modulus N > M produces, is remapped onto the channels seen so far.
        used = sorted(self.used)
        ch = u if u < self.M else used[u % len(used)]
        p = np.full(self.M, 1e-3)
        p[ch] = 1.0
        return p / p.sum()

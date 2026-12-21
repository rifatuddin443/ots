"""Propose: a Transformer that reads detection masks and writes candidate programs.

This is the only part of Propose -> Verify -> Mix that needs ``torch`` (install it to run
the proposer; the DSL, the checker and the mixing are pure numpy and always available).
The model is a small seq2seq Transformer: a causal-free encoder over the per-slot
detection-mask features (:func:`fhew.pvm.data.mask_features`) and an autoregressive
decoder over program tokens (:class:`fhew.pvm.dsl.Vocab`). It is trained in two stages,
the point of the architecture:

* **supervised** -- teacher-forced cross-entropy against the program that generated each
  sensed stream (:meth:`Proposer.fit_supervised`). This learns the syntax and the easy
  cases but is mis-specified: many token sequences roll out the *same* channels, so it
  penalises a correct-but-differently-written program.
* **REINFORCE** -- sample a program from the decoder, run the non-differentiable checker
  (:func:`fhew.pvm.verify.verify`) for the reward, and do a policy-gradient step with a
  moving-average baseline and an entropy bonus (:meth:`Proposer.fit_reinforce`). The
  reward is the checked log-likelihood of the proposed program, so the gradient flows
  through *behaviour* the checker accepts, not through token identity -- the two reasons
  RL is needed rather than more supervision (d'Ascoli et al. 2022 do symbolic regression
  on clean integer sequences by supervised beam search; here the sequence is lossy and
  the target is defined only up to program equivalence).

At inference :meth:`Proposer.propose` samples several programs per stream, decodes each
(malformed samples are dropped), and returns the distinct candidates for the checker.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as tnn
    import torch.nn.functional as tfun
    _HAVE_TORCH = True
except Exception:                                      # pragma: no cover - torch optional
    _HAVE_TORCH = False

from fhew.pvm import dsl
from fhew.pvm.data import mask_features


def have_torch() -> bool:
    return _HAVE_TORCH


def _require_torch():
    if not _HAVE_TORCH:
        raise ImportError("the Propose stage needs torch; `pip install torch` to run it "
                          "(the Verify/Mix stages are numpy-only and always available)")


if _HAVE_TORCH:
    class _PosEnc(tnn.Module):
        def __init__(self, d_model: int, max_len: int = 512):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            pos = torch.arange(max_len).unsqueeze(1).float()
            div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0))

        def forward(self, x):
            return x + self.pe[:, : x.size(1)]

    class _Seq2Seq(tnn.Module):
        """Mask-stream encoder + autoregressive program-token decoder."""

        def __init__(self, feat_dim: int, vocab_size: int, *, d_model: int = 64,
                     nhead: int = 4, layers: int = 2, ff: int = 128, dropout: float = 0.1):
            super().__init__()
            self.in_proj = tnn.Linear(feat_dim, d_model)
            self.enc_pos = _PosEnc(d_model)
            enc_layer = tnn.TransformerEncoderLayer(d_model, nhead, ff, dropout,
                                                    batch_first=True)
            self.encoder = tnn.TransformerEncoder(enc_layer, layers,
                                                  enable_nested_tensor=False)
            self.tok_emb = tnn.Embedding(vocab_size, d_model)
            self.dec_pos = _PosEnc(d_model)
            dec_layer = tnn.TransformerDecoderLayer(d_model, nhead, ff, dropout,
                                                    batch_first=True)
            self.decoder = tnn.TransformerDecoder(dec_layer, layers)
            self.out = tnn.Linear(d_model, vocab_size)
            self.d_model = d_model

        def encode(self, feat, feat_mask):
            h = self.enc_pos(self.in_proj(feat))
            return self.encoder(h, src_key_padding_mask=feat_mask)

        def decode(self, memory, mem_mask, tgt_in):
            T = tgt_in.size(1)
            causal = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
            h = self.dec_pos(self.tok_emb(tgt_in))
            h = self.decoder(h, memory, tgt_mask=causal, memory_key_padding_mask=mem_mask)
            return self.out(h)


def _pad_feats(feats, device):
    """Stack variable-length (T, F) feature arrays into a padded batch + key-pad mask."""
    lengths = [f.shape[0] for f in feats]
    Tmax, F = max(lengths), feats[0].shape[1]
    x = np.zeros((len(feats), Tmax, F), dtype=np.float32)
    mask = np.ones((len(feats), Tmax), dtype=bool)        # True = pad (ignored)
    for i, f in enumerate(feats):
        x[i, : f.shape[0]] = f
        mask[i, : f.shape[0]] = False
    return (torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device))


def _pad_tokens(tok_lists, pad_id, bos_id, device):
    """Teacher-forcing tensors: decoder input is ``bos + tokens[:-1]``, target is ``tokens``."""
    Lmax = max(len(t) for t in tok_lists)
    inp = np.full((len(tok_lists), Lmax), pad_id, dtype=np.int64)
    tgt = np.full((len(tok_lists), Lmax), pad_id, dtype=np.int64)
    for i, t in enumerate(tok_lists):
        inp[i, 0] = bos_id
        inp[i, 1 : len(t)] = t[:-1]
        tgt[i, : len(t)] = t
    return torch.from_numpy(inp).to(device), torch.from_numpy(tgt).to(device)


class Proposer:
    """The trainable program proposer (supervised pretrain, then REINFORCE)."""

    def __init__(self, M: int, vocab: dsl.Vocab | None = None, *, seed: int = 0,
                 device: str = "cpu", max_tokens: int = 40, **model_kw):
        _require_torch()
        torch.manual_seed(seed)
        self.M = int(M)
        self.vocab = vocab or dsl.Vocab(M)
        self.device = torch.device(device)
        self.max_tokens = int(max_tokens)
        self.feat_dim = M + 2
        self.net = _Seq2Seq(self.feat_dim, len(self.vocab), **model_kw).to(self.device)
        self._baseline = 0.0

    # ----------------------------------------------------------------- supervised
    def fit_supervised(self, examples, *, epochs: int = 6, batch: int = 64, lr: float = 3e-3):
        """Teacher-forced cross-entropy on ``(features -> program tokens)`` pairs."""
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        rng = np.random.default_rng(0)
        hist = []
        self.net.train()
        for ep in range(epochs):
            order = rng.permutation(len(examples))
            tot = 0.0
            for b in range(0, len(order), batch):
                idx = order[b : b + batch]
                ex = [examples[i] for i in idx]
                feat, fmask = _pad_feats([e.feat.astype(np.float32) for e in ex], self.device)
                inp, tgt = _pad_tokens([e.tokens for e in ex], self.vocab.pad,
                                       self.vocab.bos, self.device)
                mem = self.net.encode(feat, fmask)
                logits = self.net.decode(mem, fmask, inp)
                loss = tfun.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                          tgt.reshape(-1), ignore_index=self.vocab.pad)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach()) * len(idx)
            hist.append(tot / len(examples))
        return hist

    # ------------------------------------------------------------------ sampling
    def _sample_batch(self, feat, fmask, *, greedy: bool = False, temperature: float = 1.0):
        """Autoregressively sample token ids; return (token lists, summed log-probs, entropy)."""
        B = feat.size(0)
        mem = self.net.encode(feat, fmask)
        seqs = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        cur = torch.full((B, 1), self.vocab.bos, dtype=torch.long, device=self.device)
        logp = torch.zeros(B, device=self.device)
        ent = torch.zeros(B, device=self.device)
        for _ in range(self.max_tokens):
            logits = self.net.decode(mem, fmask, cur)[:, -1, :] / temperature
            logprobs = tfun.log_softmax(logits, dim=-1)
            if greedy:
                nxt = logprobs.argmax(dim=-1)
            else:
                nxt = torch.distributions.Categorical(logits=logits).sample()
            step_lp = logprobs.gather(1, nxt.unsqueeze(1)).squeeze(1)
            p = logprobs.exp()
            step_ent = -(p * logprobs).sum(dim=-1)
            live = ~done
            logp = logp + step_lp * live
            ent = ent + step_ent * live
            for i in range(B):
                if not done[i]:
                    seqs[i].append(int(nxt[i]))
            done = done | (nxt == self.vocab.eos)
            cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
            if bool(done.all()):
                break
        return seqs, logp, ent

    def propose(self, log_e: np.ndarray, clean: dict, *, k: int = 8,
                temperature: float = 1.0):
        """Sample ``k`` candidate programs for one stream; return the distinct decodables."""
        self.net.eval()
        feat = mask_features(log_e).astype(np.float32)
        with torch.no_grad():
            fb, fm = _pad_feats([feat] * k, self.device)
            greedy, _, _ = self._sample_batch(fb[:1], fm[:1], greedy=True)
            seqs, _, _ = self._sample_batch(fb, fm, temperature=temperature)
            seqs = greedy + seqs
        progs, seen = [], set()
        for s in seqs:
            try:
                p = dsl.decode(s, self.vocab, self.M)
            except dsl.DecodeError:
                continue
            key = (p.kind, tuple(dsl.encode(p, self.vocab)))
            if key not in seen:
                seen.add(key)
                progs.append(p)
        return progs

    # ------------------------------------------------------------------ REINFORCE
    def fit_reinforce(self, examples=None, *, sampler=None, steps: int = 200, batch: int = 32,
                      lr: float = 3e-4, temperature: float = 1.0, entropy_coef: float = 0.03,
                      anchor_coef: float = 0.5, margin: float = 0.05, seed: int = 0):
        """Policy-gradient on the checked-likelihood reward (the checker is the environment).

        Each step samples one program per stream, scores it with :func:`fhew.pvm.verify.verify`,
        and ascends ``A * grad log pi + entropy_coef * grad H`` with the advantage ``A``
        standardised across the batch (zero mean, unit variance), which keeps the update
        well scaled when accepted programs are rare. ``anchor_coef`` mixes in a small
        teacher-forced cross-entropy on the same batch's ground-truth programs: it anchors
        the policy to valid syntax so RL improves the checked reward instead of collapsing
        onto a degenerate token sequence. Returns a per-step log of mean reward and
        acceptance rate.

        Pass ``sampler(n, rng) -> [Example]`` to draw **fresh** programs and streams each
        step instead of reusing a fixed ``examples`` list: the reward is then an estimate
        on the true grammar distribution, so RL improves held-out recovery rather than
        memorising specific streams (the recommended mode; see ``exp43``).
        """
        from fhew.pvm.verify import verify

        if sampler is None and examples is None:
            raise ValueError("pass either examples or a sampler")
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        rng = np.random.default_rng(seed)
        log = []
        for st in range(steps):
            if sampler is not None:
                ex = sampler(batch, rng)
            else:
                idx = rng.integers(0, len(examples), size=min(batch, len(examples)))
                ex = [examples[i] for i in idx]
            self.net.train()
            feat, fmask = _pad_feats([e.feat.astype(np.float32) for e in ex], self.device)
            seqs, logp, ent = self._sample_batch(feat, fmask, temperature=temperature)
            rewards = np.zeros(len(ex), dtype=np.float32)
            accepted = 0
            for i, (s, e) in enumerate(zip(seqs, ex)):
                try:
                    prog = dsl.decode(s, self.vocab, self.M)
                    res = verify(prog, e.log_e, e.clean, margin=margin)
                    rewards[i] = res.reward
                    accepted += int(res.passed)
                except dsl.DecodeError:
                    rewards[i] = 0.0
            r = torch.from_numpy(rewards).to(self.device)
            self._baseline = float(r.mean())
            adv = (r - r.mean()) / (r.std() + 1e-6)
            pg = -(adv.detach() * logp).mean() - entropy_coef * ent.mean()
            anchor = torch.tensor(0.0, device=self.device)
            if anchor_coef > 0:
                inp, tgt = _pad_tokens([e.tokens for e in ex], self.vocab.pad,
                                       self.vocab.bos, self.device)
                mem = self.net.encode(feat, fmask)
                logits = self.net.decode(mem, fmask, inp)
                anchor = tfun.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                            tgt.reshape(-1), ignore_index=self.vocab.pad)
            loss = pg + anchor_coef * anchor
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            log.append({"step": st, "mean_reward": float(r.mean()),
                        "accept_rate": accepted / len(ex), "baseline": self._baseline})
        return log

    # ------------------------------------------------------------------ persistence
    def state_dict(self):
        return self.net.state_dict()

    def load_state_dict(self, sd):
        self.net.load_state_dict(sd)
        return self

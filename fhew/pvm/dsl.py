"""The hop-program grammar: what the proposer writes and the checker runs.

A :class:`Program` is a *deterministic* next-channel generator described by a short
token sequence. Three families cover the structured adversaries of
:mod:`fhew.generators` and the program spaces too large to enumerate with the
rule-search expert (``fhew.experts.RuleSearchHypothesis``):

* :class:`Recurrence` -- ``c_t = (sum_j w_j * monomial_j(c_{t-1..t-W}) + b) mod M`` over a
  fixed, canonical monomial basis (constant, the ``W`` lags, the square of lag 1, and the
  lag1*lag2 product). Covers affine / polynomial / quadratic / bilinear recurrences and
  short lag rules -- ``arithmetic``, ``polynomial``, ``linear_rec``, ``nonlinear_rec``,
  ``lagged_fib``, the full-state ``quadratic_cg``.
* :class:`LFSR` -- a GF(2) linear recurrence on the ``b``-bit channel stream, length up to
  32. The enumeration / Berlekamp-Massey experts cover short registers; the point of the
  proposer is that an ``L``-bit tap mask is one of ``2^L`` programs, so length 32 is
  ``4 x 10^9`` candidates no bank enumerates.
* :class:`LCG` -- a full-state linear congruential map ``x <- (a x + c) mod M`` whose
  channel is the state (``lcg_full``).

Every program rolls forward deterministically from an initial state fixed by the first
few observed channels (:meth:`Program.rollout`), so the checker scores the whole lossy
stream through the exact sensor emission and the Mix step replays it as a point-mass
expert. The grammar is deliberately redundant -- a recurrence coefficient is read mod
``M``, LFSR taps beyond the register length are ignored, and distinct programs can
produce the same channel sequence -- which is exactly why the proposer is trained against
the *checked behaviour*, not token identity (REINFORCE, not teacher forcing alone).

Tokenisation is a flat vocabulary (:class:`Vocab`); :func:`encode` / :func:`decode` move
between a :class:`Program` and a token-id list, and :func:`sample_program` draws from the
grammar prior used to build the proposer's supervised and RL training streams.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# canonical monomials of a width-W recurrence, in a fixed order. Each maps a channel
# history (c1 = c_{t-1}, c2 = c_{t-2}, ...) to an integer; the program carries one
# coefficient per monomial plus a constant. Keeping the basis fixed makes a recurrence a
# fixed-length vector of coefficients, which is what the proposer emits.
_MONOMIALS = (
    ("c1", lambda h: h[-1]),
    ("c2", lambda h: h[-2] if len(h) >= 2 else 0),
    ("c3", lambda h: h[-3] if len(h) >= 3 else 0),
    ("c1sq", lambda h: h[-1] * h[-1]),
    ("c1c2", lambda h: h[-1] * (h[-2] if len(h) >= 2 else 0)),
)
MONOMIAL_NAMES = tuple(n for n, _ in _MONOMIALS)
REC_WIDTH = 3                         # deepest lag a recurrence monomial reads

#: register lengths the LFSR family ranges over (3..32); the default primitive taps of
#: :mod:`fhew.generators` cover the short end, the proposer the rest.
LFSR_LENGTHS = tuple(range(3, 33))


def _bits_per_channel(M: int) -> int:
    b = int(round(math.log2(M)))
    if 2 ** b != M:
        raise ValueError(f"LFSR/LCG programs need a power-of-two M; got {M}")
    return b


@dataclass(frozen=True)
class Program:
    """Base class: a deterministic channel generator with a fixed initial-state need."""

    M: int

    @property
    def warmup(self) -> int:
        """Clean channels needed to pin the initial state before it rolls forward."""
        raise NotImplementedError

    @property
    def kind(self) -> str:
        raise NotImplementedError

    def rollout(self, seed_channels, length: int) -> np.ndarray:
        """Deterministic channel sequence of ``length`` slots.

        ``seed_channels`` supplies the first :attr:`warmup` channels (the hidden initial
        state); the program fills the rest. The returned array starts at slot 0 and
        includes the seed slots, so it aligns with the observed stream.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class Recurrence(Program):
    coeffs: tuple = field(default_factory=tuple)      # one per _MONOMIALS entry, mod M
    const: int = 0

    @property
    def kind(self) -> str:
        return "rec"

    @property
    def warmup(self) -> int:
        return REC_WIDTH

    def _next(self, hist) -> int:
        v = self.const
        for coef, (_, fn) in zip(self.coeffs, _MONOMIALS):
            if coef:
                v += coef * fn(hist)
        return v % self.M

    def rollout(self, seed_channels, length: int) -> np.ndarray:
        hist = [int(c) % self.M for c in seed_channels[:REC_WIDTH]]
        if len(hist) < REC_WIDTH:                      # pad short seeds with zeros
            hist = [0] * (REC_WIDTH - len(hist)) + hist
        out = list(hist[-self.warmup:])
        while len(out) < length:
            out.append(self._next(out[-REC_WIDTH:] if len(out) >= REC_WIDTH
                                  else [0] * (REC_WIDTH - len(out)) + out))
        return np.asarray(out[:length], dtype=np.int64)


@dataclass(frozen=True)
class LFSR(Program):
    length: int = 7
    taps: int = 0                                      # feedback mask, bit i -> position i

    @property
    def kind(self) -> str:
        return "lfsr"

    @property
    def _b(self) -> int:
        return _bits_per_channel(self.M)

    @property
    def warmup(self) -> int:
        # enough clean channels to fill the register with observed bits
        return max(1, math.ceil(self.length / self._b))

    def _bits_from_channels(self, chans) -> list:
        b = self._b
        bits = []
        for c in chans:
            c = int(c) % self.M
            bits.extend((c >> (b - 1 - k)) & 1 for k in range(b))
        return bits

    def rollout(self, seed_channels, length: int) -> np.ndarray:
        b, L = self._b, self.length
        taps = self.taps & ((1 << L) - 1)
        bits = self._bits_from_channels(seed_channels)
        need = length * b
        if len(bits) < L:                              # not enough to fill the register
            bits = bits + [1] * (L - len(bits))
        # Fibonacci LFSR: state is the last L generated bits; new bit = parity(state & taps)
        state = 0
        for bit in bits[:L]:
            state = ((state << 1) | bit) & ((1 << L) - 1)
        stream = list(bits[:L])
        while len(stream) < need:
            fb = bin(state & taps).count("1") & 1
            stream.append(fb)
            state = ((state << 1) | fb) & ((1 << L) - 1)
        out = []
        for i in range(length):
            v = 0
            for k in range(b):
                v = (v << 1) | stream[i * b + k]
            out.append(v % self.M)
        return np.asarray(out, dtype=np.int64)


@dataclass(frozen=True)
class LCG(Program):
    mult: int = 5
    incr: int = 3

    @property
    def kind(self) -> str:
        return "lcg"

    @property
    def warmup(self) -> int:
        return 1

    def rollout(self, seed_channels, length: int) -> np.ndarray:
        a, c, M = self.mult % self.M, self.incr % self.M, self.M
        x = int(seed_channels[0]) % M if len(seed_channels) else 0
        out = [x]
        while len(out) < length:
            x = (a * x + c) % M
            out.append(x)
        return np.asarray(out[:length], dtype=np.int64)


# --------------------------------------------------------------------- tokenizer
_SPECIAL = ("<pad>", "<bos>", "<eos>")
_KINDS = ("rec", "lfsr", "lcg")


class Vocab:
    """Flat token vocabulary for programs over a fixed ``M`` (and LFSR length range)."""

    def __init__(self, M: int):
        self.M = int(M)
        self.b = _bits_per_channel(M)
        toks = list(_SPECIAL)
        toks += [f"kind={k}" for k in _KINDS]
        toks += [f"coef={i}" for i in range(M)]        # recurrence coefficients + const
        toks += ["bit=0", "bit=1"]                     # LFSR tap bits
        toks += [f"len={L}" for L in LFSR_LENGTHS]     # LFSR register length
        self.itos = toks
        self.stoi = {t: i for i, t in enumerate(toks)}

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def pad(self) -> int:
        return self.stoi["<pad>"]

    @property
    def bos(self) -> int:
        return self.stoi["<bos>"]

    @property
    def eos(self) -> int:
        return self.stoi["<eos>"]


def encode(prog: Program, vocab: Vocab) -> list:
    """Program -> token-id list (without BOS; EOS appended)."""
    s = vocab.stoi
    out = [s[f"kind={prog.kind}"]]
    if isinstance(prog, Recurrence):
        for coef in prog.coeffs:
            out.append(s[f"coef={int(coef) % vocab.M}"])
        out.append(s[f"coef={int(prog.const) % vocab.M}"])
    elif isinstance(prog, LFSR):
        out.append(s[f"len={prog.length}"])
        for k in range(prog.length):                   # LSB-first tap bits
            out.append(s[f"bit={(prog.taps >> k) & 1}"])
    elif isinstance(prog, LCG):
        out.append(s[f"coef={int(prog.mult) % vocab.M}"])
        out.append(s[f"coef={int(prog.incr) % vocab.M}"])
    else:
        raise TypeError(f"cannot encode {type(prog).__name__}")
    out.append(vocab.eos)
    return out


class DecodeError(ValueError):
    """The token sequence is not a well-formed program (a malformed RL sample)."""


def decode(tokens, vocab: Vocab, M: int) -> Program:
    """Token-id list -> Program. Raises :class:`DecodeError` on a malformed sequence.

    Tolerant of a leading BOS and of a missing/early EOS, so an RL rollout that stops
    short still decodes when it has the parameters it needs; a sequence that names a
    parameter token where a coefficient is required raises, and the caller scores it as a
    rejected proposal (reward 0).
    """
    it = iter(tokens)
    toks = [vocab.itos[t] for t in it if 0 <= t < len(vocab.itos)]
    toks = [t for t in toks if t not in ("<bos>", "<pad>")]
    if not toks:
        raise DecodeError("empty")
    if not toks[0].startswith("kind="):
        raise DecodeError(f"expected kind, got {toks[0]}")
    kind = toks[0].split("=", 1)[1]
    body = [t for t in toks[1:] if t != "<eos>"]

    def coef(t):
        if not t.startswith("coef="):
            raise DecodeError(f"expected coef, got {t}")
        return int(t.split("=", 1)[1])

    if kind == "rec":
        if len(body) < len(_MONOMIALS) + 1:
            raise DecodeError("recurrence needs all coefficients")
        coeffs = tuple(coef(t) for t in body[:len(_MONOMIALS)])
        const = coef(body[len(_MONOMIALS)])
        return Recurrence(M=M, coeffs=coeffs, const=const)
    if kind == "lfsr":
        if not body or not body[0].startswith("len="):
            raise DecodeError("LFSR needs a length")
        L = int(body[0].split("=", 1)[1])
        bits = body[1:1 + L]
        if len(bits) < L:
            raise DecodeError("LFSR needs L tap bits")
        taps = 0
        for k, t in enumerate(bits):
            if not t.startswith("bit="):
                raise DecodeError(f"expected tap bit, got {t}")
            taps |= int(t.split("=", 1)[1]) << k
        return LFSR(M=M, length=L, taps=taps)
    if kind == "lcg":
        if len(body) < 2:
            raise DecodeError("LCG needs mult and incr")
        return LCG(M=M, mult=coef(body[0]), incr=coef(body[1]))
    raise DecodeError(f"unknown kind {kind}")


# --------------------------------------------------------------------- prior / sampler
def sample_program(M: int, rng: np.random.Generator, *, kind: str | None = None,
                   lfsr_max_len: int = 16, max_monomial: int = len(_MONOMIALS)) -> Program:
    """Draw a program from the grammar prior (the proposer's training distribution).

    Equal mass on the three kinds unless ``kind`` is given. Recurrence coefficients are
    uniform mod ``M`` but biased toward sparsity (most monomials zero), so the stream is
    a *structured* recurrence rather than a dense scramble; ``max_monomial`` caps which
    monomials may be active (``3`` keeps the three linear lags, i.e. affine recurrences,
    the learnable sub-family the trained demo uses). LFSR length is uniform up to
    ``lfsr_max_len`` with a random non-degenerate tap mask; LCG draws a full-period
    ``(a, c)`` when ``M`` is a power of two.
    """
    kind = kind or rng.choice(_KINDS)
    if kind == "rec":
        n = len(_MONOMIALS)
        cap = int(np.clip(max_monomial, 1, n))
        active = rng.random(n) < rng.choice([0.3, 0.5, 0.8])     # sparsity level
        active[cap:] = False                                     # disable higher monomials
        coeffs = tuple(int(rng.integers(0, M)) if active[i] else 0 for i in range(n))
        if not any(coeffs):                                      # avoid a pure constant
            coeffs = (1,) + coeffs[1:]
        return Recurrence(M=M, coeffs=coeffs, const=int(rng.integers(0, M)))
    if kind == "lfsr":
        L = int(rng.integers(3, lfsr_max_len + 1))
        taps = int(rng.integers(1, 1 << L)) | (1 << (L - 1))     # ensure top tap set
        return LFSR(M=M, length=L, taps=taps)
    # full-period LCG on a power-of-two modulus: a = 1 (mod 4), c odd (Hull-Dobell)
    a = (int(rng.integers(0, M // 4)) * 4 + 1) % M
    c = (int(rng.integers(0, M // 2)) * 2 + 1) % M
    return LCG(M=M, mult=a or 1, incr=c)

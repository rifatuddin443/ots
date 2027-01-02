"""Hop-generator library + registry (LFSR, filtered-LFSR, LCG, weak-seed, Markov, CSPRNG).

This module merges what used to be the fhew/generators/ subpackage; the public
names are unchanged, so `from fhew.generators import X` still works.
"""

from __future__ import annotations

# ---- merged from fhew/generators/base.py ----
import abc
from typing import Callable, Dict, Iterable

import numpy as np


class Generator(abc.ABC):
    """A frequency-hopping channel generator (the truth side).

    Subclasses implement :meth:`next_channel`; the base class turns that into a
    reproducible sequence. ``name`` is the registry key and the ground-truth
    label used only for scoring, never exposed to the bank.
    """

    #: registry key; set by @register
    name: str = "base"

    def __init__(self, n_channels: int):
        if n_channels <= 0:
            raise ValueError("n_channels must be positive")
        self.n_channels = int(n_channels)

    @abc.abstractmethod
    def next_channel(self) -> int:
        """Advance the internal state by one slot and return the channel index."""

    def reset(self) -> None:  # pragma: no cover - optional override
        """Reset internal state to the configured seed, if meaningful."""

    def sequence(self, length: int) -> np.ndarray:
        """Produce ``length`` channel indices, advancing the state each slot."""
        out = np.empty(length, dtype=np.int64)
        for i in range(length):
            c = int(self.next_channel())
            if not 0 <= c < self.n_channels:
                raise ValueError(f"generator {self.name} produced out-of-range channel {c}")
            out[i] = c
        return out

    def describe(self) -> dict:  # pragma: no cover - cosmetic / logging
        return {"name": self.name, "n_channels": self.n_channels}


# --------------------------------------------------------------------- registry
_REGISTRY: Dict[str, type[Generator]] = {}


def register(name: str) -> Callable[[type[Generator]], type[Generator]]:
    """Class decorator registering a generator family under ``name``."""

    def deco(cls: type[Generator]) -> type[Generator]:
        if name in _REGISTRY:
            raise KeyError(f"generator '{name}' already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


#: Generators that live in optional submodules and register on first import. The
#: lookup imports the owning module lazily so ``make_generator("rl_hopper")`` works
#: without the caller importing ``fhew.rl`` first (and without a circular import at
#: ``fhew.generators`` load time).
_LAZY_MODULES = {"rl_hopper": "fhew.rl.hopper", "rl_dqn_hopper": "fhew.rl.dqn",
                 "rl_ppo_hopper": "fhew.rl.dqn", "rl_reactive_hopper": "fhew.rl.dqn"}


def get_generator_cls(name: str) -> type[Generator]:
    try:
        return _REGISTRY[name]
    except KeyError:
        pass
    mod = _LAZY_MODULES.get(name)
    if mod is not None:
        import importlib

        importlib.import_module(mod)        # registers the class as a side effect
        if name in _REGISTRY:
            return _REGISTRY[name]
    raise KeyError(f"unknown generator '{name}'; registered: {sorted(_REGISTRY)}")


def make_generator(name: str, n_channels: int, rng: np.random.Generator | None = None,
                   **params) -> Generator:
    """Instantiate a registered generator.

    ``rng`` is used to draw any unspecified hidden parameters (seed, register
    state, taps), so the *truth* can be randomised across seeds while the
    hypothesis side only knows the ranges.
    """
    cls = get_generator_cls(name)
    return cls.create(n_channels=n_channels, rng=rng, **params)  # type: ignore[attr-defined]


def registered_names() -> list[str]:
    return sorted(_REGISTRY)


def iter_registry() -> Iterable[tuple[str, type[Generator]]]:
    return _REGISTRY.items()

# ---- merged from fhew/generators/lfsr.py ----
import math

import numpy as np



def _bits_per_channel(n_channels: int) -> int:
    b = int(round(math.log2(n_channels)))
    if 2 ** b != n_channels:
        raise ValueError(
            f"LFSR generators need a power-of-two channel count; got M={n_channels}"
        )
    return b


def _parity(x: int) -> int:
    return bin(x).count("1") & 1


# Default maximal-length feedback polynomials (tap masks) by register length.
# Bit i set means register position i feeds back. These are standard primitive
# polynomials, so the LFSR has maximal period 2**L - 1.
_PRIMITIVE_TAPS = {
    3: 0b101,
    4: 0b1001,
    5: 0b10010,
    6: 0b100001,
    7: 0b1000001,
    8: 0b10001110,
    9: 0b100010000,
    10: 0b1000000100,
    11: 0b10000000010,
    12: 0b100000101001,
    16: 0b110100000000001,
}


@register("lfsr")
class LFSRGenerator(Generator):
    """Fibonacci LFSR hop generator.

    Parameters
    ----------
    length:
        Register length ``L``.
    taps:
        Feedback tap mask. Defaults to a primitive polynomial for ``length``.
    state:
        Initial non-zero register state. Defaults to a random non-zero state.
    """

    def __init__(self, n_channels: int, length: int, taps: int, state: int):
        super().__init__(n_channels)
        self.b = _bits_per_channel(n_channels)
        self.length = int(length)
        self.taps = int(taps)
        self.mask = (1 << self.length) - 1
        if state == 0:
            raise ValueError("LFSR initial state must be non-zero")
        self._init_state = int(state) & self.mask
        self.state = self._init_state

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               length: int = 7, taps: int | None = None, state: int | None = None):
        rng = rng or np.random.default_rng()
        if taps is None:
            taps = _PRIMITIVE_TAPS.get(int(length))
            if taps is None:
                raise ValueError(f"no default primitive taps for L={length}; pass taps=")
        if state is None:
            state = int(rng.integers(1, 1 << int(length)))
        return cls(n_channels=n_channels, length=length, taps=taps, state=state)

    def reset(self) -> None:
        self.state = self._init_state

    def _step_bit(self) -> int:
        out = self.state & 1
        fb = _parity(self.state & self.taps)
        self.state = (self.state >> 1) | (fb << (self.length - 1))
        return out

    def _step_bit_filtered(self) -> int:  # overridden by filtered variant
        return self._step_bit()

    def next_channel(self) -> int:
        c = 0
        for _ in range(self.b):
            c = (c << 1) | self._step_bit_filtered()
        return c

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "length": self.length, "taps": self.taps}


@register("filtered_lfsr")
class FilteredLFSRGenerator(LFSRGenerator):
    """LFSR driven through a nonlinear boolean combiner.

    The output bit is a nonlinear function of several register positions, so the
    *channel* bit stream no longer obeys a low-degree linear recurrence. A plain
    LFSR likelihood / Berlekamp-Massey should fail here (its linear complexity
    stays near ``n/2``); the point of the generator is to be an LFSR underneath
    that algebraic recovery cannot see.

    ``filter_taps`` selects which register positions feed the combiner. The
    combiner is a fixed, well-studied correlation-immune-ish function: a
    majority of three taps XORed with the product of two others.
    """

    N_FILTER_TAPS = 7  # degree-3 combiner below needs 7 distinct tap positions

    def __init__(self, n_channels: int, length: int, taps: int, state: int,
                 filter_taps: tuple[int, ...]):
        super().__init__(n_channels, length, taps, state)
        if len(filter_taps) < self.N_FILTER_TAPS:
            raise ValueError(
                f"filtered LFSR combiner needs at least {self.N_FILTER_TAPS} tap positions"
            )
        for p in filter_taps:
            if not 0 <= p < length:
                raise ValueError("filter tap position out of range")
        self.filter_taps = tuple(int(p) for p in filter_taps)

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               length: int = 11, taps: int | None = None, state: int | None = None,
               filter_taps: tuple[int, ...] | None = None):
        rng = rng or np.random.default_rng()
        if taps is None:
            taps = _PRIMITIVE_TAPS.get(int(length))
            if taps is None:
                raise ValueError(f"no default primitive taps for L={length}; pass taps=")
        if state is None:
            state = int(rng.integers(1, 1 << int(length)))
        if filter_taps is None:
            filter_taps = tuple(
                sorted(rng.choice(int(length), size=cls.N_FILTER_TAPS, replace=False).tolist())
            )
        return cls(n_channels=n_channels, length=length, taps=taps, state=state,
                   filter_taps=filter_taps)

    def _combine(self) -> int:
        # Algebraic-degree-3 Boolean combiner. A degree-d filter on a length-L
        # m-sequence raises the linear complexity up to sum_{i<=d} C(L,i), which
        # for L=11, d=3 is 231 -- far beyond what a short clean window can fit,
        # so Berlekamp-Massey cannot recover it (paper Section 5, "strong filter
        # hides the linear structure").
        p = self.filter_taps
        bit = lambda i: (self.state >> i) & 1  # noqa: E731
        a, b, c, d, e, f, g = (bit(p[i]) for i in range(7))
        return (a & b) ^ (c & d) ^ (e & f & g) ^ a ^ g

    def _step_bit_filtered(self) -> int:
        out = self._combine()
        # advance the underlying register one clock
        self._step_bit()
        return out

    def describe(self) -> dict:
        d = super().describe()
        d["filter_taps"] = self.filter_taps
        return d

# ---- merged from fhew/generators/lcg.py ----
import numpy as np



@register("lcg")
class LCGGenerator(Generator):
    """Linear congruential generator: ``x <- (a*x + c) mod m``.

    The channel is the high bits of the state (``x >> shift) mod M``), which is
    the usual way LCG output is consumed and avoids the well-known low-bit
    periodicity. Hidden parameters are ``(m, a, c, seed)``; the hypothesis side
    searches over configured ranges.
    """

    def __init__(self, n_channels: int, modulus: int, mult: int, incr: int, seed: int):
        super().__init__(n_channels)
        self.m = int(modulus)
        self.a = int(mult)
        self.c = int(incr)
        self._seed = int(seed) % self.m
        self.x = self._seed
        # Use the top bits for channel selection.
        self.shift = max(0, self.m.bit_length() - n_channels.bit_length() - 1)

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               modulus: int = 2 ** 16, mult: int = 25214903917 & (2 ** 16 - 1),
               incr: int = 11, seed: int | None = None):
        rng = rng or np.random.default_rng()
        # A small, well-known-style LCG (glibc/POSIX-like constants, reduced).
        if modulus == 2 ** 16:
            mult, incr = 1103515245 % modulus, 12345 % modulus
        if seed is None:
            seed = int(rng.integers(0, modulus))
        return cls(n_channels=n_channels, modulus=modulus, mult=mult, incr=incr, seed=seed)

    def reset(self) -> None:
        self.x = self._seed

    def next_channel(self) -> int:
        self.x = (self.a * self.x + self.c) % self.m
        return (self.x >> self.shift) % self.n_channels

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "modulus": self.m, "mult": self.a, "incr": self.c}


def _splitmix64(x: int) -> int:
    """SplitMix64 finalizer -- a good avalanche mix for a small-seed generator."""
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


@register("weak_seed")
class WeakSeedGenerator(Generator):
    """A well-mixed PRNG whose *keyspace* (seed range) is small.

    The per-slot output looks random, but because the seed lives in a small set
    ``[0, keyspace)`` the whole future is determined by a short search. This is
    the most realistic route to a genuine break: results are graded by key
    strength (``keyspace``). The hypothesis-side seed search enumerates the same
    range -- information parity holds because the *range* is a recce prior while
    the actual seed is never exposed.
    """

    def __init__(self, n_channels: int, seed: int, keyspace: int):
        super().__init__(n_channels)
        self.keyspace = int(keyspace)
        self._seed = int(seed) % self.keyspace
        self.counter = 0

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               keyspace: int = 256, seed: int | None = None):
        rng = rng or np.random.default_rng()
        if seed is None:
            seed = int(rng.integers(0, keyspace))
        return cls(n_channels=n_channels, seed=seed, keyspace=keyspace)

    def reset(self) -> None:
        self.counter = 0

    def next_channel(self) -> int:
        val = _splitmix64((self._seed << 20) ^ self.counter)
        self.counter += 1
        return val % self.n_channels

    @staticmethod
    def channel_for(seed: int, counter: int, n_channels: int) -> int:
        """Deterministic channel for a hypothesised seed -- used by seed search."""
        return _splitmix64((int(seed) << 20) ^ int(counter)) % n_channels

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "keyspace": self.keyspace}

# ---- merged from fhew/generators/markov.py ----
import numpy as np



@register("markov")
class MarkovGenerator(Generator):
    """First-order Markov hopper: ``c_t ~ P(. | c_{t-1})``.

    The transition matrix is drawn Dirichlet with concentration ``alpha``.
    Small ``alpha`` makes transitions peaky (predictable); large ``alpha`` makes
    them near-uniform (which should pin the predictability low and route the
    posterior toward H_0). A ``blacklist`` can forbid channels (AFH-style).
    """

    def __init__(self, n_channels: int, transition: np.ndarray, start: int):
        super().__init__(n_channels)
        T = np.asarray(transition, dtype=np.float64)
        if T.shape != (n_channels, n_channels):
            raise ValueError("transition matrix shape mismatch")
        self.T = T / T.sum(axis=1, keepdims=True)
        self._start = int(start)
        self.state = self._start
        self._rng = np.random.default_rng()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               alpha: float = 0.3, start: int | None = None,
               blacklist: tuple[int, ...] = ()):
        rng = rng or np.random.default_rng()
        T = rng.dirichlet(np.full(n_channels, alpha), size=n_channels)
        if blacklist:
            T[:, list(blacklist)] = 0.0
            T = T / T.sum(axis=1, keepdims=True)
        if start is None:
            start = int(rng.integers(0, n_channels))
        gen = cls(n_channels=n_channels, transition=T, start=start)
        gen._rng = rng
        return gen

    def reset(self) -> None:
        self.state = self._start

    def next_channel(self) -> int:
        self.state = int(self._rng.choice(self.n_channels, p=self.T[self.state]))
        return self.state

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "alpha_effective": float(np.mean(self.T.max(axis=1)))}

# ---- merged from fhew/generators/csprng.py ----
import hashlib

import numpy as np



@register("csprng")
class CSPRNGGenerator(Generator):
    """SHA-256 counter-mode keyed generator."""

    def __init__(self, n_channels: int, key: bytes):
        super().__init__(n_channels)
        self.key = bytes(key)
        self.counter = 0

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               key: bytes | None = None, key_bytes: int = 16):
        rng = rng or np.random.default_rng()
        if key is None:
            key = bytes(int(x) for x in rng.integers(0, 256, size=key_bytes))
        return cls(n_channels=n_channels, key=key)

    def reset(self) -> None:
        self.counter = 0

    def next_channel(self) -> int:
        h = hashlib.sha256(self.key + self.counter.to_bytes(8, "big")).digest()
        self.counter += 1
        val = int.from_bytes(h[:8], "big")
        return val % self.n_channels

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "keyed": True}


@register("entropy_max")
class EntropyMaxGenerator(Generator):
    """Entropy-maximising hopper (red-team adversary, thesis Section 11).

    Draws each hop uniformly at random over the effective channel set, so its
    next-hop distribution is as flat as possible. This is the adversary that
    *should* defeat prediction: it pins the predictability score kappa near
    zero and forces the barrage floor. Combined with a short dwell (see
    ``fhew.scenarios.with_dwell``) it is the corner that defeats the reactive /
    follower jammer too -- the thesis' true predictability boundary.

    Statistically indistinguishable from a keyed CSPRNG for prediction, but
    cheap and seed-reproducible, and it exposes an explicit ``blacklist`` so the
    spread can be confined to a channel plan.
    """

    def __init__(self, n_channels: int, seed: int, blacklist: tuple[int, ...] = ()):
        super().__init__(n_channels)
        self._seed = int(seed)
        self.blacklist = tuple(int(b) for b in blacklist)
        self._allowed = np.array([c for c in range(n_channels) if c not in set(self.blacklist)],
                                 dtype=np.int64)
        if self._allowed.size == 0:
            raise ValueError("entropy_max blacklist removed every channel")
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               seed: int | None = None, blacklist: tuple[int, ...] = ()):
        rng = rng or np.random.default_rng()
        if seed is None:
            seed = int(rng.integers(0, 2 ** 31 - 1))
        return cls(n_channels=n_channels, seed=seed, blacklist=blacklist)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)

    def next_channel(self) -> int:
        return int(self._rng.choice(self._allowed))

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "effective_channels": int(self._allowed.size)}

# ---- chaotic map generators (for the parametric-chaos-ID and phase-space experts) ----


def _chaos_channel(x: float, n_channels: int) -> int:
    """Quantise a map state ``x in [0,1)`` to a channel index (symbolic dynamics)."""
    c = int(x * n_channels)
    if c < 0:
        return 0
    if c >= n_channels:
        return n_channels - 1
    return c


@register("logistic")
class LogisticMapGenerator(Generator):
    """Logistic map ``x <- r x (1 - x)`` quantised to channels.

    Chaotic for ``r`` in roughly ``[3.57, 4]`` (fully chaotic at ``r = 4``). The
    hidden parameters are the map parameter ``r`` and the initial condition
    ``x0``. The parametric-chaos-ID expert recovers ``r``; the phase-space
    predictor forecasts short-horizon without knowing the family.
    """

    def __init__(self, n_channels: int, r: float, x0: float, burn_in: int = 64):
        super().__init__(n_channels)
        self.r = float(r)
        self._x0 = float(x0)
        self.burn_in = int(burn_in)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               r: float = 3.95, x0: float | None = None, burn_in: int = 64):
        rng = rng or np.random.default_rng()
        if x0 is None:
            x0 = float(rng.uniform(0.05, 0.95))
        return cls(n_channels=n_channels, r=r, x0=x0, burn_in=burn_in)

    def reset(self) -> None:
        x = self._x0
        for _ in range(self.burn_in):  # discard the transient
            x = self.r * x * (1.0 - x)
        self.x = x

    def next_channel(self) -> int:
        self.x = self.r * self.x * (1.0 - self.x)
        return _chaos_channel(self.x, self.n_channels)

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "r": self.r}


@register("tent")
class TentMapGenerator(Generator):
    """Tent map ``x <- mu * min(x, 1 - x)`` quantised to channels.

    Chaotic for ``mu`` near 2 (fully chaotic at ``mu = 2``). Parameter ``mu``.
    """

    def __init__(self, n_channels: int, mu: float, x0: float, burn_in: int = 64):
        super().__init__(n_channels)
        self.mu = float(mu)
        self._x0 = float(x0)
        self.burn_in = int(burn_in)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               mu: float = 1.99, x0: float | None = None, burn_in: int = 64):
        rng = rng or np.random.default_rng()
        if x0 is None:
            x0 = float(rng.uniform(0.05, 0.95))
        return cls(n_channels=n_channels, mu=mu, x0=x0, burn_in=burn_in)

    def _map(self, x: float) -> float:
        return self.mu * (x if x < 0.5 else 1.0 - x)

    def reset(self) -> None:
        x = self._x0
        for _ in range(self.burn_in):
            x = self._map(x)
        self.x = min(max(x, 0.0), 1.0 - 1e-12)

    def next_channel(self) -> int:
        self.x = min(max(self._map(self.x), 0.0), 1.0 - 1e-12)
        return _chaos_channel(self.x, self.n_channels)

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "mu": self.mu}


@register("henon")
class HenonMapGenerator(Generator):
    """Hénon map ``x <- 1 - a x^2 + y, y <- b x`` with the x-coordinate quantised.

    Chaotic at the classic ``a = 1.4, b = 0.3``. The x-coordinate (roughly in
    ``[-1.5, 1.5]``) is affinely mapped to ``[0, 1)`` before quantisation.
    """

    X_LO, X_HI = -1.5, 1.5

    def __init__(self, n_channels: int, a: float, b: float, x0: float, y0: float,
                 burn_in: int = 64):
        super().__init__(n_channels)
        self.a = float(a)
        self.b = float(b)
        self._x0 = float(x0)
        self._y0 = float(y0)
        self.burn_in = int(burn_in)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               a: float = 1.4, b: float = 0.3, x0: float | None = None,
               y0: float | None = None, burn_in: int = 64):
        rng = rng or np.random.default_rng()
        if x0 is None:
            x0 = float(rng.uniform(-0.3, 0.3))
        if y0 is None:
            y0 = float(rng.uniform(-0.3, 0.3))
        return cls(n_channels=n_channels, a=a, b=b, x0=x0, y0=y0, burn_in=burn_in)

    def reset(self) -> None:
        x, y = self._x0, self._y0
        for _ in range(self.burn_in):
            x, y = 1.0 - self.a * x * x + y, self.b * x
        self.x, self.y = x, y

    def next_channel(self) -> int:
        self.x, self.y = 1.0 - self.a * self.x * self.x + self.y, self.b * self.x
        u = (self.x - self.X_LO) / (self.X_HI - self.X_LO)
        return _chaos_channel(min(max(u, 0.0), 1.0 - 1e-12), self.n_channels)

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "a": self.a, "b": self.b}

# ---- full-state LCG (for the algebraic LCG-cryptanalysis expert) ----


@register("lcg_full")
class FullStateLCGGenerator(Generator):
    """LCG whose modulus equals the channel count, so the channel IS the state.

    ``x <- (a x + c) mod M`` with the channel reported as ``x`` itself. Because
    the full state is observed, the algebraic LCG-cryptanalysis expert can
    recover ``(a, c)`` from a few consecutive clean outputs (unlike the
    high-bit-truncated :class:`LCGGenerator`, which hides the low bits and is
    attacked by seed search instead). Defaults give a full-period generator for a
    power-of-two ``M`` (Hull-Dobell: ``a = 1 mod 4``, ``c`` odd).
    """

    def __init__(self, n_channels: int, mult: int, incr: int, seed: int):
        super().__init__(n_channels)
        self.m = int(n_channels)
        self.a = int(mult) % self.m
        self.c = int(incr) % self.m
        self._seed = int(seed) % self.m
        self.x = self._seed

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               mult: int = 5, incr: int = 3, seed: int | None = None):
        rng = rng or np.random.default_rng()
        if seed is None:
            seed = int(rng.integers(0, n_channels))
        return cls(n_channels=n_channels, mult=mult, incr=incr, seed=seed)

    def reset(self) -> None:
        self.x = self._seed

    def next_channel(self) -> int:
        self.x = (self.a * self.x + self.c) % self.m
        return self.x

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "modulus": self.m, "mult": self.a, "incr": self.c}

# ---- "new algorithm" generators: no DEDICATED expert ------------------------
# These exist to test the *prediction* claim rather than the identification claim:
# the system has no per-family identification expert for any of them. Two caveats
# the revision makes explicit (see docs/IMPLEMENTATION_LOG.md):
#   * the rule-search expert can still represent some of them (`lagged_fib` is a
#     special case of its order-3 affine and bilinear families), so credit for
#     predicting them must distinguish rule search from the universal context
#     model (see the `prediction_expert_specs(..., structured=False)` ablation and
#     `universal_only_expert_specs`).
#   * `pcg` and `xoshiro` (below) are held out of EVERYTHING: hidden state far
#     wider than the channel and a nonlinear output map, so neither rule search,
#     Berlekamp-Massey, nor a variable-order context model over recent channels
#     can represent them. A training-free online predictor therefore cannot crack
#     them within an episode (contrast a *trained* in-context transformer, Tao &
#     Barkeshli 2025); they are the honest limit of the universal path.
# They are never added to a bank's hypothesis list; the prediction benchmark
# (experiments/exp14) draws them as unseen adversaries.


@register("lagged_fib")
class LaggedFibonacciGenerator(Generator):
    """Additive lagged generator ``c_t = (c_{t-1} + c_{t-k}) mod M``.

    The flagship "new algorithm". With the default lag ``k = 2`` the next channel
    is a deterministic function of the *last two* channels, so a first-order
    Markov expert sees it as near-uniform (for a fixed ``c_{t-1}`` the output
    still ranges over all ``c_{t-2}``) and cannot predict it. A variable-order
    (context-mixing) predictor recovers the order-``k`` rule in-context, which is
    exactly the capability the limited bank lacks. Deterministic and gap-robust:
    once the predictor has the rule it rolls forward across missed detections.
    """

    def __init__(self, n_channels: int, lag: int, seed_state: tuple[int, ...]):
        super().__init__(n_channels)
        self.lag = int(lag)
        if len(seed_state) != self.lag:
            raise ValueError("seed_state length must equal lag")
        self._seed = tuple(int(s) % n_channels for s in seed_state)
        self.hist = list(self._seed)

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               lag: int = 2, seed_state: tuple[int, ...] | None = None):
        rng = rng or np.random.default_rng()
        if seed_state is None:
            seed_state = tuple(int(rng.integers(0, n_channels)) for _ in range(int(lag)))
            if all(s == 0 for s in seed_state):  # avoid the all-zero fixed point
                seed_state = (1,) + seed_state[1:]
        return cls(n_channels=n_channels, lag=int(lag), seed_state=seed_state)

    def reset(self) -> None:
        self.hist = list(self._seed)

    def next_channel(self) -> int:
        c = (self.hist[-1] + self.hist[-self.lag]) % self.n_channels
        self.hist.append(c)
        return c

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "lag": self.lag}


@register("quadratic_cg")
class QuadraticCongruentialGenerator(Generator):
    """Nonlinear (quadratic) congruential generator ``x <- (a x^2 + b x + c) mod m``.

    ``state_bits=None`` (default): ``m = M`` and the channel is the full state -- a
    deterministic order-1 map (a period-``M`` permutation cycle) that a strong predictor
    learns after one period. ``state_bits=s``: a hidden ``s``-bit state (``m = 2^s``)
    whose top bits are the channel, ``floor(x M / 2^s)`` -- no longer a function of the
    previous channel, with period ``2^s``: the harder, truncated variant.

    The coefficients are drawn at random per instance (unless given) from the
    full-period set -- for a power-of-two modulus ``a`` even, ``b = a + 1 (mod 4)``, ``c``
    odd (Knuth, TAOCP 2, 3.2.2 ex. 8); otherwise by rejection on the period -- minus the
    ``a`` with ``2 a = 0 (mod m)``, for which the map is an LCG (:meth:`is_affine`). (An
    earlier version also drew ``a = 0`` and ``a = m / 2``, so about one instance in eight
    at ``M = 16`` was literally an LCG and the bank's "lcg" answer on it was scored as a
    false identification. An earlier
    version fixed ``a, b, c = 14, 15, 5``, so every instance was the *same* 16-cycle up
    to phase -- a single period-16 lookup table, i.e. a member of the ``lookup_table``
    family the neural expert is pretrained on, which made it no test of a held-out
    family.)
    """

    def __init__(self, n_channels: int, a: int, b: int, c: int, seed: int,
                 state_bits: int | None = None):
        super().__init__(n_channels)
        self.state_bits = None if state_bits is None else int(state_bits)
        self.m = n_channels if self.state_bits is None else 1 << self.state_bits
        self.a = int(a) % self.m; self.b = int(b) % self.m; self.c = int(c) % self.m
        self._seed = int(seed) % self.m
        self.x = self._seed

    @staticmethod
    def _period(a: int, b: int, c: int, m: int) -> int:
        x0 = x = 0
        for k in range(1, m + 1):
            x = (a * x * x + b * x + c) % m
            if x == x0:
                return k
        return m + 1                      # not a pure cycle through 0

    @staticmethod
    def is_affine(a: int, m: int) -> bool:
        """Whether ``a x^2 (mod m)`` is affine in ``x``, i.e. the map is really an LCG.

        ``a x^2 - a x = a x (x - 1)`` and the values of ``x (x - 1)`` have gcd 2, so
        ``a x^2 = a x (mod m)`` for every ``x`` exactly when ``2 a = 0 (mod m)``; the
        recurrence is then the LCG ``x <- (a + b) x + c``. (Any affine identity
        ``a x^2 = alpha x + beta`` forces ``beta = 0`` at ``x = 0`` and ``alpha = a`` at
        ``x = 1``, so this is the only case.)
        """
        return (2 * int(a)) % int(m) == 0

    @classmethod
    def full_period_params(cls, m: int, rng: np.random.Generator) -> tuple[int, int, int]:
        """Random full-period ``(a, b, c)`` with a genuinely quadratic term.

        ``a`` with ``2 a = 0 (mod m)`` is excluded: there the generator collapses to an
        LCG (``a = 0``; or ``a = m / 2``, since ``x (x - 1)`` is always even), so such an
        instance is a member of the ``lcg`` family, not a held-out new algorithm.
        """
        if m & (m - 1) == 0 and m >= 8:
            a_set = [a for a in range(2, m, 2) if not cls.is_affine(a, m)]
            a = a_set[int(rng.integers(0, len(a_set)))]
            b = (a + 1 + 4 * int(rng.integers(0, m // 4))) % m
            c = 2 * int(rng.integers(0, m // 2)) + 1
            return a, b, c
        for _ in range(500):
            a, b, c = (int(v) for v in rng.integers(0, m, size=3))
            if not cls.is_affine(a, m) and cls._period(a, b, c, m) == m:
                return a, b, c
        return 14 % m, 15 % m, 5 % m

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               a: int | None = None, b: int | None = None, c: int | None = None,
               seed: int | None = None, state_bits: int | None = None):
        rng = rng or np.random.default_rng()
        m = n_channels if state_bits is None else 1 << int(state_bits)
        if a is None or b is None or c is None:
            ra, rb, rc = cls.full_period_params(m, rng)
            a = ra if a is None else a
            b = rb if b is None else b
            c = rc if c is None else c
        if seed is None:
            seed = int(rng.integers(0, m))
        return cls(n_channels=n_channels, a=a, b=b, c=c, seed=seed, state_bits=state_bits)

    def reset(self) -> None:
        self.x = self._seed

    def next_channel(self) -> int:
        self.x = (self.a * self.x * self.x + self.b * self.x + self.c) % self.m
        if self.state_bits is None:
            return self.x
        return (self.x * self.n_channels) >> self.state_bits

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "a": self.a, "b": self.b, "c": self.c, "state_bits": self.state_bits}


@register("quadratic_cg_trunc")
class TruncatedQuadraticCGGenerator(QuadraticCongruentialGenerator):
    """Quadratic congruential generator with a hidden state; channel = its top bits.

    The truncated variant (default 12-bit state at ``M = 16``, period 4096): the next
    channel is not a function of the last one, so neither a lookup table nor an order-1
    model captures it. The held-out "new algorithm" of the neural-expert ablation.
    """

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               state_bits: int | None = None, **kw):
        if state_bits is None:
            state_bits = max(12, int(np.ceil(np.log2(max(n_channels, 2)))) + 8)
        return super().create(n_channels, rng, state_bits=state_bits, **kw)


@register("sine_map")
class SineMapGenerator(Generator):
    """Chaotic sine map ``x <- r * sin(pi * x)`` quantised to channels.

    A chaotic family deliberately *not* in the parametric-chaos-ID grid (which
    knows only logistic/tent/Hénon), so there is no expert tuned to it. Its
    next channel is predictable above chance only through the model-free
    predictors (phase-space / context-mixing), showing the universal path
    generalises to unseen chaotic dynamics too.
    """

    def __init__(self, n_channels: int, r: float, x0: float, burn_in: int = 64):
        super().__init__(n_channels)
        self.r = float(r)
        self._x0 = float(x0)
        self.burn_in = int(burn_in)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               r: float = 0.99, x0: float | None = None, burn_in: int = 64):
        rng = rng or np.random.default_rng()
        if x0 is None:
            x0 = float(rng.uniform(0.05, 0.95))
        return cls(n_channels=n_channels, r=r, x0=x0, burn_in=burn_in)

    def reset(self) -> None:
        import math as _m
        x = self._x0
        for _ in range(self.burn_in):
            x = self.r * _m.sin(_m.pi * x)
        self.x = x

    def next_channel(self) -> int:
        import math as _m
        self.x = self.r * _m.sin(_m.pi * self.x)
        u = min(max(self.x, 0.0), 1.0 - 1e-12)
        return _chaos_channel(u, self.n_channels)

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "r": self.r}


_MASK64 = (1 << 64) - 1
_MASK32 = (1 << 32) - 1


@register("xoshiro")
class XoshiroGenerator(Generator):
    """xoshiro128** : a 128-bit xorshift-rotate state with a nonlinear scrambler.

    State is four 32-bit words advanced by shifts/rotations; the output is
    ``rotl(s1 * 5, 7) * 9`` folded to the channel. Like :class:`PCGGenerator`
    this is held out of every expert (128-bit hidden state, nonlinear output), a
    second out-of-everything control whose core is a xorshift rather than an LCG.
    Expected to predict near the 1/M floor under a training-free bank.
    """

    def __init__(self, n_channels: int, s: tuple[int, int, int, int]):
        super().__init__(n_channels)
        self._seed = tuple(int(w) & _MASK32 for w in s)
        if all(w == 0 for w in self._seed):            # all-zero state is a fixed point
            self._seed = (1, self._seed[1], self._seed[2], self._seed[3])
        self.s = list(self._seed)

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               s: tuple[int, int, int, int] | None = None):
        rng = rng or np.random.default_rng()
        if s is None:
            s = tuple(int(rng.integers(1, 1 << 32)) for _ in range(4))
        return cls(n_channels=n_channels, s=s)

    def reset(self) -> None:
        self.s = list(self._seed)

    @staticmethod
    def _rotl(x: int, k: int) -> int:
        x &= _MASK32
        return ((x << k) | (x >> (32 - k))) & _MASK32

    def next_channel(self) -> int:
        s0, s1, s2, s3 = self.s
        result = (self._rotl((s1 * 5) & _MASK32, 7) * 9) & _MASK32
        t = (s1 << 9) & _MASK32
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = self._rotl(s3, 11)
        self.s = [s0 & _MASK32, s1 & _MASK32, s2 & _MASK32, s3 & _MASK32]
        return int(result % self.n_channels)

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels}


@register("mersenne")
class MersenneTwisterGenerator(Generator):
    """Mersenne Twister (MT19937) hop generator, folded to the channel by ``mod M``.

    MT19937 keeps a 19937-bit state advanced by a linear recurrence over GF(2)
    and then *tempers* the output with shifts/ands/xors. Like :class:`PCGGenerator`
    and :class:`XoshiroGenerator` this is held out of *every* OTS expert: the
    hidden state is vastly wider than the channel (so the next channel is not a
    function of recent channels), and recovering the state from folded outputs
    within a short episode is infeasible for a training-free bank. It is the
    reviewer-requested third out-of-everything control (a standard library PRNG,
    not a hand-rolled one). Expected to predict near the ``1/M`` floor.
    """

    def __init__(self, n_channels: int, seed: int):
        super().__init__(n_channels)
        import random as _random
        self._seed = int(seed)
        self._rng = _random.Random(self._seed)

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               seed: int | None = None):
        rng = rng or np.random.default_rng()
        if seed is None:
            seed = int(rng.integers(0, 1 << 63))
        return cls(n_channels=n_channels, seed=seed)

    def reset(self) -> None:
        import random as _random
        self._rng = _random.Random(self._seed)

    def next_channel(self) -> int:
        # 32 fresh bits per hop, folded to the channel.
        return int(self._rng.getrandbits(32) % self.n_channels)

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels}


@register("minstd")
class ParkMillerGenerator(Generator):
    """Park-Miller / MINSTD LCG: ``state <- 16807 * state mod (2^31 - 1)``.

    A classical full-period multiplicative congruential generator with a *prime*
    modulus of ``2^31 - 1``, folded to the channel by ``mod M``. It is a
    congruential generator with a modulus *unseen* by the bank: the channel-space
    rule search enumerates affine maps ``c_t = (a c_{t-1} + b) mod M`` over the
    channels, but folding a modulo-``(2^31-1)`` state down to ``M`` channels is
    not such an affine map, so the structure is not recoverable within an episode
    even though the generator is simple. This is the reviewer-requested
    ``LCG with an unseen modulus`` held-out case, distinct from ``lcg_full``
    (power-of-two state). Expected to predict near the ``1/M`` floor.
    """

    _MULT = 16807
    _MOD = (1 << 31) - 1

    def __init__(self, n_channels: int, seed: int):
        super().__init__(n_channels)
        self._seed = (int(seed) % (self._MOD - 1)) + 1   # keep state in [1, MOD-1]
        self.state = self._seed

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               seed: int | None = None):
        rng = rng or np.random.default_rng()
        if seed is None:
            seed = int(rng.integers(1, cls._MOD))
        return cls(n_channels=n_channels, seed=seed)

    def reset(self) -> None:
        self.state = self._seed

    def next_channel(self) -> int:
        self.state = (self._MULT * self.state) % self._MOD
        return int(self.state % self.n_channels)

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels}


# ---- structured sequence families (arithmetic, polynomial, recurrences, tables, hybrids) ----
#
# Each family below is a textbook way to build a hop sequence that the original
# bank had no dedicated expert for. They are the test set for the rule-search
# predictor (`fhew.experts.RuleSearchHypothesis`).


def _lively(seq, n_channels: int, min_distinct: int = 4) -> bool:
    """True if a drawn sequence visits enough channels to be a real hopper.

    Random affine / bilinear coefficients sometimes collapse onto a fixed point
    or a 2-cycle; such draws are rejected so the test set is not trivially easy.
    """
    return len(set(int(c) for c in seq)) >= min(min_distinct, n_channels)


@register("arithmetic")
class ArithmeticProgressionGenerator(Generator):
    """Arithmetic progression ``c_t = (c_0 + d*t) mod M``.

    The simplest structured hopper (constant channel step). It is an order-1
    affine recurrence ``c_t = c_{t-1} + d``, so two clean hops pin it down.
    """

    def __init__(self, n_channels: int, start: int, step: int):
        super().__init__(n_channels)
        self._start = int(start) % n_channels
        self.step = int(step) % n_channels
        self.c = self._start

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               start: int | None = None, step: int | None = None):
        rng = rng or np.random.default_rng()
        if start is None:
            start = int(rng.integers(0, n_channels))
        if step is None:
            step = int(rng.integers(1, n_channels))
        return cls(n_channels=n_channels, start=start, step=step)

    def reset(self) -> None:
        self.c = self._start

    def next_channel(self) -> int:
        self.c = (self.c + self.step) % self.n_channels
        return self.c

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "step": self.step}


@register("polynomial")
class PolynomialGenerator(Generator):
    """Polynomial sequence ``c_t = p(t + t_0) mod M`` of a given degree.

    A degree-``d`` polynomial has a vanishing ``(d+1)``-th finite difference, so
    it obeys the fixed linear recurrence
    ``c_t = sum_{i=1}^{d+1} (-1)^{i+1} C(d+1, i) c_{t-i}`` whatever its
    coefficients: ``d + 2`` clean hops are enough to predict it.
    """

    def __init__(self, n_channels: int, coeffs: tuple[int, ...], t0: int):
        super().__init__(n_channels)
        self.coeffs = tuple(int(a) % n_channels for a in coeffs)
        self._t0 = int(t0)
        self.t = self._t0

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               degree: int = 2, coeffs: tuple[int, ...] | None = None, t0: int | None = None):
        rng = rng or np.random.default_rng()
        if t0 is None:
            t0 = int(rng.integers(0, 10_000))
        if coeffs is None:
            for _ in range(64):
                coeffs = tuple(int(rng.integers(0, n_channels)) for _ in range(int(degree) + 1))
                if coeffs[-1] == 0:
                    continue
                if _lively(cls(n_channels, coeffs, t0).sequence(48), n_channels):
                    break
        return cls(n_channels=n_channels, coeffs=coeffs, t0=t0)

    def reset(self) -> None:
        self.t = self._t0

    def next_channel(self) -> int:
        self.t += 1
        v = 0
        for a in reversed(self.coeffs):      # Horner; coeffs[k] multiplies t**k
            v = (v * self.t + a) % self.n_channels
        return v

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "degree": len(self.coeffs) - 1}


class _RecurrenceGenerator(Generator):
    """Shared state handling for generators driven by the last few channels."""

    order = 1

    def __init__(self, n_channels: int, seed_state: tuple[int, ...]):
        super().__init__(n_channels)
        if len(seed_state) != self.order:
            raise ValueError(f"seed_state needs {self.order} channels")
        self._seed = tuple(int(s) % n_channels for s in seed_state)
        self.hist = list(self._seed)

    def reset(self) -> None:
        self.hist = list(self._seed)

    def _rule(self, hist: list[int]) -> int:  # pragma: no cover - overridden
        raise NotImplementedError

    def next_channel(self) -> int:
        c = int(self._rule(self.hist)) % self.n_channels
        self.hist = (self.hist + [c])[-self.order:]
        return c

    @staticmethod
    def _draw_lively(n_channels, make):
        """Redraw ``make()`` until the generator is not a short degenerate cycle."""
        g = make()
        for _ in range(200):
            if _lively(g.sequence(64), n_channels, min_distinct=6):
                break
            g = make()
        g.reset()
        return g


@register("linear_rec")
class LinearRecurrenceGenerator(_RecurrenceGenerator):
    """Affine linear recurrence ``c_t = a_1 c_{t-1} + .. + a_k c_{t-k} + b (mod M)``.

    The default order 3 (a "tribonacci-style" generator) is beyond the order-2
    rules of the original recurrence expert and needs order-3 contexts that the
    context-mixing learner sees only rarely in a short window.
    """

    def __init__(self, n_channels: int, coeffs: tuple[int, ...], offset: int,
                 seed_state: tuple[int, ...]):
        self.order = len(coeffs)
        super().__init__(n_channels, seed_state)
        self.coeffs = tuple(int(a) % n_channels for a in coeffs)
        self.offset = int(offset) % n_channels

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               order: int = 3, coeffs: tuple[int, ...] | None = None,
               offset: int | None = None, seed_state: tuple[int, ...] | None = None):
        rng = rng or np.random.default_rng()
        k = len(coeffs) if coeffs is not None else int(order)

        def make():
            a = coeffs if coeffs is not None else tuple(int(rng.integers(0, n_channels)) for _ in range(k))
            b = offset if offset is not None else int(rng.integers(0, n_channels))
            s = seed_state if seed_state is not None else tuple(int(rng.integers(0, n_channels)) for _ in range(k))
            return cls(n_channels, a, b, s)

        return cls._draw_lively(n_channels, make)

    def _rule(self, hist):
        # hist[-1] is c_{t-1}; coeffs[0] multiplies it
        return sum(a * hist[-1 - i] for i, a in enumerate(self.coeffs)) + self.offset

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "order": self.order}


@register("nonlinear_rec")
class NonlinearRecurrenceGenerator(_RecurrenceGenerator):
    """Bilinear order-2 recurrence ``c_t = a c_{t-1} c_{t-2} + b c_{t-1} + e c_{t-2} + d (mod M)``.

    A genuinely nonlinear rule over two past channels (the product term), the
    order-2 analogue of the quadratic congruential generator.
    """

    order = 2

    def __init__(self, n_channels: int, a: int, b: int, e: int, d: int,
                 seed_state: tuple[int, int]):
        super().__init__(n_channels, seed_state)
        self.a, self.b, self.e, self.d = (int(v) % n_channels for v in (a, b, e, d))

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               params: tuple[int, int, int, int] | None = None,
               seed_state: tuple[int, int] | None = None):
        rng = rng or np.random.default_rng()

        def make():
            if params is not None:
                a, b, e, d = params
            else:
                a = int(rng.integers(1, n_channels))          # keep the product term
                b, e, d = (int(rng.integers(0, n_channels)) for _ in range(3))
            s = seed_state if seed_state is not None else tuple(int(rng.integers(0, n_channels)) for _ in range(2))
            return cls(n_channels, a, b, e, d, s)

        return cls._draw_lively(n_channels, make)

    def _rule(self, hist):
        c1, c2 = hist[-1], hist[-2]
        return self.a * c1 * c2 + self.b * c1 + self.e * c2 + self.d

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels}


@register("lookup_table")
class LookupTableGenerator(Generator):
    """Periodic lookup table ``c_t = T[(t + phase) mod P]`` (with an optional drift).

    The commonest hopper in fielded systems: a stored hop table cycled by a slot
    counter (e.g. TSCH-style ``table[(ASN + offset) mod N]``). Channels may
    repeat inside the table, so a short context does not identify the position;
    the sequence is pinned by ``c_t = c_{t-P}``. With ``drift != 0`` the table
    is also shifted by ``drift`` per slot (see :class:`HybridSumGenerator`),
    which obeys ``c_t = c_{t-P} + P*drift``.
    """

    def __init__(self, n_channels: int, table: tuple[int, ...], phase: int, drift: int = 0):
        super().__init__(n_channels)
        self.table = tuple(int(c) % n_channels for c in table)
        self.period = len(self.table)
        self._phase = int(phase) % self.period
        self.drift = int(drift) % n_channels
        self.t = self._phase

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               period: int | None = None, table: tuple[int, ...] | None = None,
               phase: int | None = None, drift: int = 0):
        rng = rng or np.random.default_rng()
        if table is None:
            P = int(period) if period is not None else int(rng.integers(8, 33))
            table = tuple(int(c) for c in rng.integers(0, n_channels, size=P))
        if phase is None:
            phase = int(rng.integers(0, len(table)))
        return cls(n_channels=n_channels, table=table, phase=phase, drift=drift)

    def reset(self) -> None:
        self.t = self._phase

    def next_channel(self) -> int:
        c = (self.table[self.t % self.period] + self.drift * self.t) % self.n_channels
        self.t += 1
        return c

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "period": self.period, "drift": self.drift}


@register("hybrid_sum")
class HybridSumGenerator(LookupTableGenerator):
    """Hybrid of a periodic table and an arithmetic drift: ``T[t mod P] + d*t``."""

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               period: int | None = None, table: tuple[int, ...] | None = None,
               phase: int | None = None, drift: int | None = None):
        rng = rng or np.random.default_rng()
        if drift is None:
            drift = int(rng.integers(1, n_channels))
        return super().create(n_channels, rng, period=period, table=table,
                              phase=phase, drift=drift)


@register("hybrid_switch")
class HybridSwitchGenerator(Generator):
    """Piecewise hopper that changes its rule every ``segment`` slots.

    Each segment draws a fresh rule -- an arithmetic step, an order-2 affine
    recurrence, or a short lookup table -- and continues from the current
    channels. It models emitters that re-key or change mode on a schedule; the
    predictor has to notice the switch and re-lock quickly.
    """

    def __init__(self, n_channels: int, segment: int, seed: int):
        super().__init__(n_channels)
        self.segment = int(segment)
        self._seed = int(seed)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               segment: int = 40, seed: int | None = None):
        rng = rng or np.random.default_rng()
        if seed is None:
            seed = int(rng.integers(0, 2 ** 31))
        return cls(n_channels=n_channels, segment=segment, seed=seed)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.t = 0
        self.hist = [int(c) for c in self._rng.integers(0, self.n_channels, size=2)]
        self._new_rule()

    def _new_rule(self) -> None:
        M = self.n_channels
        kind = ("step", "affine2", "table")[int(self._rng.integers(0, 3))]
        if kind == "step":
            self.rule = ("step", int(self._rng.integers(1, M)))
        elif kind == "affine2":
            for _ in range(200):
                a1, a2, b = (int(v) for v in self._rng.integers(0, M, size=3))
                h = list(self.hist)
                for _ in range(48):
                    h.append((a1 * h[-1] + a2 * h[-2] + b) % M)
                if _lively(h[2:], M, min_distinct=6):
                    break
            self.rule = ("affine2", a1, a2, b)
        else:
            P = int(self._rng.integers(5, 13))
            self.rule = ("table", tuple(int(c) for c in self._rng.integers(0, M, size=P)))

    def next_channel(self) -> int:
        if self.t > 0 and self.t % self.segment == 0:
            self._new_rule()
        M = self.n_channels
        r = self.rule
        if r[0] == "step":
            c = (self.hist[-1] + r[1]) % M
        elif r[0] == "affine2":
            c = (r[1] * self.hist[-1] + r[2] * self.hist[-2] + r[3]) % M
        else:
            c = r[1][self.t % len(r[1])]
        self.hist = [self.hist[-1], c]
        self.t += 1
        return c

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "segment": self.segment}


@register("noisy_rule")
class NoisyRuleGenerator(Generator):
    """Stochastic hopper with structure: an affine rule plus random jumps.

    ``c_t = a c_{t-1} + b`` with probability ``1 - eps``, otherwise a uniformly
    random channel. The best achievable top-1 is about ``1 - eps + eps/M``: the
    jumps are pure entropy no predictor can beat, the rule part is learnable.
    """

    def __init__(self, n_channels: int, a: int, b: int, eps: float, start: int, seed: int):
        super().__init__(n_channels)
        self.a, self.b = int(a) % n_channels, int(b) % n_channels
        self.eps = float(eps)
        self._start, self._seed = int(start) % n_channels, int(seed)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               eps: float = 0.1, a: int | None = None, b: int | None = None,
               start: int | None = None):
        rng = rng or np.random.default_rng()
        if a is None:   # a unit multiplier permutes the channels, so no collapse
            a = int(rng.choice([x for x in range(1, n_channels) if math.gcd(x, n_channels) == 1]))
        if b is None:
            b = int(rng.integers(1, n_channels))
        if start is None:
            start = int(rng.integers(0, n_channels))
        return cls(n_channels, a, b, eps, start, int(rng.integers(0, 2 ** 31)))

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.c = self._start

    def next_channel(self) -> int:
        if self._rng.random() < self.eps:
            self.c = int(self._rng.integers(0, self.n_channels))
        else:
            self.c = (self.a * self.c + self.b) % self.n_channels
        return self.c

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "eps": self.eps}


# =====================================================================
# Extended hop families (added for the "other frequency-hopping algorithms"
# survey). Three groups:
#
#   A. Classic coding-theory FH sequence families (Welch-Costas exponential,
#      Reed-Solomon / geometric, p-ary Lempel-Greenberger m-sequences).
#   B. Keyed generators built to resist the *current* cryptanalysis experts
#      (Geffe combiner, irregularly clocked LFSRs, xorshift128, PCG,
#      inversive-congruential, multiply-with-carry, Blum-Blum-Shub).
#   C. Hopping *schemes* that change the mechanism rather than the PRNG
#      (per-frame permutation, adaptive remapping, message-driven/differential,
#      uncoordinated, two-level sub-band, pseudo-random dwell timing).
#
# None of these has a dedicated identification expert, so a correct bank routes
# them to "unknown" (H_0); they exist to stress *next-channel prediction* and
# the cryptanalysis experts, exactly like the existing "new algorithm" set.
# =====================================================================


def _is_prime(n: int) -> bool:
    n = int(n)
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def _largest_prime_leq(n: int) -> int:
    n = int(n)
    while n >= 2:
        if _is_prime(n):
            return n
        n -= 1
    raise ValueError(f"no prime <= {n}")


def _smallest_prime_geq(n: int) -> int:
    n = max(2, int(n))
    while not _is_prime(n):
        n += 1
    return n


def _prime_factors(m: int) -> set:
    m = int(m)
    factors = set()
    d = 2
    while d * d <= m:
        if m % d == 0:
            factors.add(d)
            while m % d == 0:
                m //= d
        d += 1 if d == 2 else 2
    if m > 1:
        factors.add(m)
    return factors


def _primitive_root(p: int) -> int:
    """Smallest primitive root modulo a prime ``p``."""
    if p == 2:
        return 1
    phi = p - 1
    factors = _prime_factors(phi)
    for g in range(2, p):
        if all(pow(g, phi // f, p) != 1 for f in factors):
            return g
    raise ValueError(f"no primitive root for {p}")  # pragma: no cover


class _BitLFSR:
    """Minimal Fibonacci LFSR over GF(2): one output bit (lsb) per clock.

    Same convention as :class:`LFSRGenerator` (output = low bit, feedback =
    parity of ``state & taps`` shifted into the high bit), factored out so the
    combination / clock-controlled generators can drive several registers.
    """

    def __init__(self, length: int, taps: int, state: int):
        self.length = int(length)
        self.taps = int(taps)
        self.mask = (1 << self.length) - 1
        self._init = (int(state) & self.mask) or 1
        self.state = self._init

    def reset(self) -> None:
        self.state = self._init

    def clock(self) -> int:
        out = self.state & 1
        fb = _parity(self.state & self.taps)
        self.state = (self.state >> 1) | (fb << (self.length - 1))
        return out


# --------------------------------------------- A. coding-theory FH families ----
@register("welch_costas")
class WelchCostasGenerator(Generator):
    """Welch construction (exponential) Costas array: ``c_t = g^t mod p`` - 1.

    For a prime ``p`` and primitive root ``g``, the exponentials ``g^t mod p``
    run through every residue ``1..p-1`` exactly once per period ``p-1`` -- a
    full-band permutation with the Costas (one-coincidence) autocorrelation that
    makes it a textbook FH code. With ``M = 16`` the prime is ``p = 17`` so the
    pattern is a clean length-16 permutation of all channels. It has no dedicated
    expert; the universal / rule-search predictor sees it as a period-``(p-1)``
    permutation.
    """

    def __init__(self, n_channels: int, prime: int, root: int, phase: int):
        super().__init__(n_channels)
        self.p = int(prime)
        self.g = int(root) % self.p
        self._phase = int(phase) % (self.p - 1)
        self.t = self._phase

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               prime: int | None = None, root: int | None = None, phase: int | None = None):
        rng = rng or np.random.default_rng()
        p = int(prime) if prime is not None else _largest_prime_leq(n_channels + 1)
        g = int(root) if root is not None else _primitive_root(p)
        if phase is None:
            phase = int(rng.integers(0, p - 1))
        return cls(n_channels=n_channels, prime=p, root=g, phase=phase)

    def reset(self) -> None:
        self.t = self._phase

    def next_channel(self) -> int:
        self.t += 1
        e = pow(self.g, self.t, self.p)          # in 1..p-1
        return (e - 1) % self.n_channels

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "prime": self.p, "root": self.g, "period": self.p - 1}


@register("reed_solomon")
class ReedSolomonFHGenerator(Generator):
    """Reed-Solomon / geometric FH: ``c_t = sum_j a_j (alpha^t)^j mod p``.

    A polynomial evaluated at *powers of a primitive element* ``alpha^t`` (a
    geometric argument), unlike :class:`PolynomialGenerator`, which evaluates a
    polynomial in ``t`` itself. Degree 1 (the default) is the classic RS coset
    ``k*alpha^t + b``; higher degrees give the general RS hop codeword. The
    rule-search library (which knows finite-difference rules in ``t``) does not
    match the geometric recurrence, so it is a genuine out-of-library target.
    """

    def __init__(self, n_channels: int, prime: int, root: int,
                 coeffs: tuple[int, ...], phase: int):
        super().__init__(n_channels)
        self.p = int(prime)
        self.g = int(root) % self.p
        self.coeffs = tuple(int(a) % self.p for a in coeffs)
        self._phase = int(phase) % (self.p - 1)
        self.t = self._phase

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               degree: int = 1, prime: int | None = None, root: int | None = None,
               coeffs: tuple[int, ...] | None = None, phase: int | None = None):
        rng = rng or np.random.default_rng()
        p = int(prime) if prime is not None else _largest_prime_leq(n_channels)
        g = int(root) if root is not None else _primitive_root(p)
        if coeffs is None:
            d = int(degree)
            coeffs = [int(rng.integers(0, p)) for _ in range(d + 1)]
            coeffs[-1] = int(rng.integers(1, p))        # leading coefficient nonzero
        if phase is None:
            phase = int(rng.integers(0, p - 1))
        return cls(n_channels=n_channels, prime=p, root=g, coeffs=tuple(coeffs), phase=phase)

    def reset(self) -> None:
        self.t = self._phase

    def next_channel(self) -> int:
        x = pow(self.g, self.t, self.p)
        self.t += 1
        c, xp = 0, 1
        for a in self.coeffs:
            c = (c + a * xp) % self.p
            xp = (xp * x) % self.p
        return c % self.n_channels

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "prime": self.p, "degree": len(self.coeffs) - 1}


@register("lempel_greenberger")
class LempelGreenbergerGenerator(Generator):
    """p-ary Lempel-Greenberger m-sequence: a linear recurrence over GF(p).

    The p-ary generalisation of the binary :class:`LFSRGenerator`:
    ``s_t = (sum_i c_i s_{t-i}) mod p`` with a *primitive* connection, so the
    symbol stream has maximal period ``p^n - 1`` and flat (ideal) hit
    autocorrelation -- the standard way to build many-user FH sets. Defaults use
    the largest prime ``<= M`` and order 2; the channel is the output symbol in
    ``[0, p)``. Binary Berlekamp-Massey (GF(2)) cannot recover a GF(p) recurrence.
    """

    def __init__(self, n_channels: int, prime: int, coeffs: tuple[int, ...],
                 state: tuple[int, ...]):
        super().__init__(n_channels)
        self.p = int(prime)
        self.coeffs = tuple(int(c) % self.p for c in coeffs)      # c_1 .. c_n
        self.order = len(self.coeffs)
        self._init = tuple(int(s) % self.p for s in state)
        if len(self._init) != self.order:
            raise ValueError("state length must equal recurrence order")
        self.hist = list(self._init)

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               order: int = 2, prime: int | None = None,
               coeffs: tuple[int, ...] | None = None, state: tuple[int, ...] | None = None):
        rng = rng or np.random.default_rng()
        p = int(prime) if prime is not None else _largest_prime_leq(n_channels)
        n = len(coeffs) if coeffs is not None else int(order)

        def period_ok(cf: tuple[int, ...]) -> bool:
            target = p ** n - 1
            start = tuple([0] * (n - 1) + [1])
            cur = list(start)
            for k in range(1, target + 1):
                nxt = sum(cf[i] * cur[-1 - i] for i in range(n)) % p
                cur = (cur + [nxt])[-n:]
                if tuple(cur) == start:
                    return k == target
            return False

        if coeffs is None:
            for _ in range(5000):
                cf = tuple(int(rng.integers(0, p)) for _ in range(n))
                if cf[-1] == 0:                               # c_n must be nonzero
                    continue
                if period_ok(cf):
                    coeffs = cf
                    break
            if coeffs is None:                                # pragma: no cover
                raise ValueError("could not find a primitive p-ary recurrence")
        if state is None:
            state = tuple(int(rng.integers(0, p)) for _ in range(n))
            if all(s == 0 for s in state):
                state = (1,) + state[1:]
        return cls(n_channels=n_channels, prime=p, coeffs=tuple(coeffs), state=tuple(state))

    def reset(self) -> None:
        self.hist = list(self._init)

    def next_channel(self) -> int:
        c = sum(self.coeffs[i] * self.hist[-1 - i] for i in range(self.order)) % self.p
        self.hist.append(c)
        if len(self.hist) > self.order:
            self.hist = self.hist[-self.order:]
        return c % self.n_channels

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "prime": self.p, "order": self.order}


# ------------------------------------- B. keyed generators that resist experts --
@register("geffe")
class GeffeGenerator(Generator):
    """Geffe combination generator: three LFSRs through a selecting combiner.

    ``z = x1 if x2 else x3`` (a multiplexer on the middle register). The output
    is nonlinear, so the single-register correlation attack built for
    :class:`FilteredLFSRGenerator` does not apply; ``b = log2(M)`` output bits
    form each channel. Register lengths default to ``(5, 7, 9)`` (coprime
    periods). (Geffe is correlation-weak against a dedicated per-register attack
    -- which this bank does not have -- so it is a "breakable in principle"
    target, not an unbreakable one.)
    """

    def __init__(self, n_channels: int, lengths: tuple[int, ...],
                 taps: tuple[int, ...], states: tuple[int, ...]):
        super().__init__(n_channels)
        self.b = _bits_per_channel(n_channels)
        self.lengths = tuple(int(x) for x in lengths)
        self.taps = tuple(int(x) for x in taps)
        self.states = tuple(int(x) for x in states)
        self.regs = [_BitLFSR(L, t, s) for L, t, s in zip(self.lengths, self.taps, self.states)]

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               lengths: tuple[int, ...] = (5, 7, 9), taps: tuple[int, ...] | None = None,
               states: tuple[int, ...] | None = None):
        rng = rng or np.random.default_rng()
        lengths = tuple(int(L) for L in lengths)
        if taps is None:
            taps = tuple(_PRIMITIVE_TAPS[L] for L in lengths)
        if states is None:
            states = tuple(int(rng.integers(1, 1 << L)) for L in lengths)
        return cls(n_channels=n_channels, lengths=lengths, taps=taps, states=states)

    def reset(self) -> None:
        for r in self.regs:
            r.reset()

    def _bit(self) -> int:
        x1, x2, x3 = (r.clock() for r in self.regs)
        return x1 if x2 else x3

    def next_channel(self) -> int:
        c = 0
        for _ in range(self.b):
            c = (c << 1) | self._bit()
        return c

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "lengths": self.lengths}


@register("clock_controlled")
class ClockControlledGenerator(Generator):
    """Irregularly clocked LFSR pair: shrinking / stop-and-go / self-shrinking.

    Irregular decimation destroys the fixed linear recurrence that plain
    Berlekamp-Massey (and the gap-robust state-filtered variant) assume, so the
    channel bit stream has no low, fixed linear complexity.

    * ``shrink`` (default): clock a control and a data register together; output
      the data bit only when the control bit is 1 (bits are deleted irregularly).
    * ``stop_go``: the data register is clocked only when the control bit is 1;
      the last data bit is repeated otherwise.
    * ``self_shrink``: a single register clocked in pairs ``(a, s)``; emit ``s``
      only when ``a == 1``.
    """

    def __init__(self, n_channels: int, mode: str, ctrl: _BitLFSR,
                 data: _BitLFSR | None):
        super().__init__(n_channels)
        self.b = _bits_per_channel(n_channels)
        self.mode = str(mode)
        self.ctrl = ctrl
        self.data = data
        self._last = 0

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               mode: str = "shrink", ctrl_len: int = 7, data_len: int = 9,
               ctrl_state: int | None = None, data_state: int | None = None):
        rng = rng or np.random.default_rng()
        if mode == "self_shrink":
            cl = int(ctrl_len) if ctrl_len else 11
            cs = ctrl_state if ctrl_state is not None else int(rng.integers(1, 1 << cl))
            return cls(n_channels, mode, _BitLFSR(cl, _PRIMITIVE_TAPS[cl], cs), None)
        cs = ctrl_state if ctrl_state is not None else int(rng.integers(1, 1 << ctrl_len))
        ds = data_state if data_state is not None else int(rng.integers(1, 1 << data_len))
        ctrl = _BitLFSR(ctrl_len, _PRIMITIVE_TAPS[ctrl_len], cs)
        data = _BitLFSR(data_len, _PRIMITIVE_TAPS[data_len], ds)
        return cls(n_channels, mode, ctrl, data)

    def reset(self) -> None:
        self.ctrl.reset()
        if self.data is not None:
            self.data.reset()
        self._last = 0

    def _bit(self) -> int:
        if self.mode == "shrink":
            for _ in range(1024):
                a = self.ctrl.clock()
                s = self.data.clock()
                if a == 1:
                    return s
            return s                                           # pragma: no cover
        if self.mode == "stop_go":
            a = self.ctrl.clock()
            if a == 1:
                self._last = self.data.clock()
            return self._last
        if self.mode == "self_shrink":
            for _ in range(1024):
                a = self.ctrl.clock()
                s = self.ctrl.clock()
                if a == 1:
                    return s
            return 0                                           # pragma: no cover
        raise ValueError(f"unknown clock-control mode {self.mode!r}")

    def next_channel(self) -> int:
        c = 0
        for _ in range(self.b):
            c = (c << 1) | self._bit()
        return c

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "mode": self.mode}


@register("xorshift")
class XorshiftGenerator(Generator):
    """xorshift128 (Marsaglia): a 128-bit GF(2)-linear PRNG; channel = top bits.

    Linear over GF(2) like an LFSR, but with a 128-bit state its linear
    complexity exceeds the ``bm_wide`` expert's 32-bit reach, so the GF(2)
    recovery cannot fit it in a short window. The channel is the top
    ``log2(M)`` bits of each 32-bit word.
    """

    MASK = (1 << 32) - 1

    def __init__(self, n_channels: int, state: tuple[int, ...]):
        super().__init__(n_channels)
        self.b = _bits_per_channel(n_channels)
        self._init = tuple(int(s) & self.MASK for s in state)
        if all(s == 0 for s in self._init):
            self._init = (1, 0, 0, 0)
        self.s = list(self._init)

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               state: tuple[int, ...] | None = None):
        rng = rng or np.random.default_rng()
        if state is None:
            state = tuple(int(rng.integers(1, 1 << 32)) for _ in range(4))
        return cls(n_channels=n_channels, state=state)

    def reset(self) -> None:
        self.s = list(self._init)

    def _u32(self) -> int:
        t = self.s[3] & self.MASK
        s0 = self.s[0]
        t ^= (t << 11) & self.MASK
        t ^= t >> 8
        self.s[3] = self.s[2]
        self.s[2] = self.s[1]
        self.s[1] = self.s[0]
        s0 ^= s0 >> 19
        self.s[0] = (s0 ^ t) & self.MASK
        return self.s[0]

    def next_channel(self) -> int:
        v = self._u32()
        return (v >> (32 - self.b)) % self.n_channels

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "state_bits": 128}


@register("pcg")
class PCGGenerator(Generator):
    """PCG-XSH-RR: a 64-bit LCG with a permuted (xorshift + random-rotate) output.

    The underlying state advances by an LCG, but the emitted word is a nonlinear
    permutation of the high bits (xorshift then a data-dependent rotation). That
    output permutation is exactly what defeats both LCG experts in the bank (seed
    search and the algebraic full-state cryptanalysis), which assume the channel
    is a linear window of the state.
    """

    MASK64 = (1 << 64) - 1
    MULT = 6364136223846793005

    def __init__(self, n_channels: int, state: int, inc: int):
        super().__init__(n_channels)
        self._init_state = int(state) & self.MASK64
        self.inc = (int(inc) | 1) & self.MASK64           # increment must be odd
        self.state = self._init_state

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               state: int | None = None, inc: int | None = None):
        rng = rng or np.random.default_rng()
        if state is None:
            state = int(rng.integers(0, 1 << 63)) * 2 + 1
        if inc is None:
            inc = int(rng.integers(0, 1 << 63)) * 2 + 1
        return cls(n_channels=n_channels, state=state, inc=inc)

    def reset(self) -> None:
        self.state = self._init_state

    def _u32(self) -> int:
        old = self.state
        self.state = (old * self.MULT + self.inc) & self.MASK64
        xorshifted = (((old >> 18) ^ old) >> 27) & 0xFFFFFFFF
        rot = old >> 59
        return ((xorshifted >> rot) | (xorshifted << ((-rot) & 31))) & 0xFFFFFFFF

    def next_channel(self) -> int:
        return self._u32() % self.n_channels

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "permuted_output": True}


@register("inversive_cg")
class InversiveCongruentialGenerator(Generator):
    """Inversive congruential generator: ``x <- (a * x^{-1} + c) mod p``.

    The modular inverse makes this strongly nonlinear over the field (with
    ``0^{-1} := 0``), so none of the linear / quadratic congruential experts
    apply. The channel is ``x mod M``; the prime ``p`` defaults to a few thousand
    so the full state carries high per-step entropy.
    """

    def __init__(self, n_channels: int, prime: int, a: int, c: int, seed: int):
        super().__init__(n_channels)
        self.p = int(prime)
        self.a = int(a) % self.p
        self.c = int(c) % self.p
        self._seed = int(seed) % self.p
        self.x = self._seed

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               prime: int | None = None, a: int | None = None, c: int | None = None,
               seed: int | None = None):
        rng = rng or np.random.default_rng()
        p = int(prime) if prime is not None else _smallest_prime_geq(max(257, n_channels * 16))
        if a is None:
            a = int(rng.integers(1, p))
        if c is None:
            c = int(rng.integers(1, p))
        if seed is None:
            seed = int(rng.integers(0, p))
        return cls(n_channels=n_channels, prime=p, a=a, c=c, seed=seed)

    def reset(self) -> None:
        self.x = self._seed

    def next_channel(self) -> int:
        inv = pow(self.x, -1, self.p) if self.x != 0 else 0
        self.x = (self.a * inv + self.c) % self.p
        return self.x % self.n_channels

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "prime": self.p}


@register("mwc")
class MultiplyWithCarryGenerator(Generator):
    """Marsaglia multiply-with-carry: ``t = a*x + carry; x = t mod 2^32; carry = t >> 32``.

    A long-period base-2^32 generator whose state is the ``(x, carry)`` pair. The
    carry feedback is not a plain LCG recurrence on the output window, so the LCG
    experts do not fit it; the channel is the top ``log2(M)`` bits of ``x``.
    """

    MASK32 = (1 << 32) - 1

    def __init__(self, n_channels: int, a: int, x: int, carry: int):
        super().__init__(n_channels)
        self.b = _bits_per_channel(n_channels)
        self.a = int(a)
        self._x0 = int(x) & self.MASK32
        self._c0 = int(carry) & self.MASK32
        self.x = self._x0
        self.carry = self._c0

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               a: int = 4294957665, x: int | None = None, carry: int | None = None):
        rng = rng or np.random.default_rng()
        if x is None:
            x = int(rng.integers(1, 1 << 32))
        if carry is None:
            carry = int(rng.integers(1, a))
        return cls(n_channels=n_channels, a=a, x=x, carry=carry)

    def reset(self) -> None:
        self.x = self._x0
        self.carry = self._c0

    def next_channel(self) -> int:
        t = self.a * self.x + self.carry
        self.x = t & self.MASK32
        self.carry = t >> 32
        return (self.x >> (32 - self.b)) % self.n_channels

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "a": self.a}


@register("bbs")
class BlumBlumShubGenerator(Generator):
    """Blum-Blum-Shub: ``x <- x^2 mod n`` (``n = p*q``, Blum primes); low bit per clock.

    Cryptographically strong under the quadratic-residuosity assumption, so -- like
    the keyed CSPRNG control -- its next channel is unpredictable and a correct
    bank must route it to "unknown". It is a second provably-hard control that is
    *not* a block-cipher counter mode, to show the "unknown" verdict is about the
    mechanism's hardness, not one particular construction.
    """

    def __init__(self, n_channels: int, n_mod: int, seed: int):
        super().__init__(n_channels)
        self.b = _bits_per_channel(n_channels)
        self.n = int(n_mod)
        self._seed = int(seed) % self.n
        self.x = self._seed

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               n_mod: int | None = None, seed: int | None = None,
               p: int | None = None, q: int | None = None):
        rng = rng or np.random.default_rng()
        if n_mod is None:
            def blum_prime() -> int:
                while True:
                    cand = int(rng.integers(1 << 15, 1 << 16)) | 1
                    if cand % 4 == 3 and _is_prime(cand):
                        return cand
            p = p or blum_prime()
            q = q or blum_prime()
            while q == p:
                q = blum_prime()
            n_mod = p * q
        if seed is None:
            s = int(rng.integers(2, n_mod))
            while math.gcd(s, n_mod) != 1:
                s = int(rng.integers(2, n_mod))
            seed = (s * s) % n_mod
        return cls(n_channels=n_channels, n_mod=n_mod, seed=seed)

    def reset(self) -> None:
        self.x = self._seed

    def next_channel(self) -> int:
        c = 0
        for _ in range(self.b):
            self.x = (self.x * self.x) % self.n
            c = (c << 1) | (self.x & 1)
        return c % self.n_channels

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "keyed": True}


# ------------------------------------------ C. alternative hopping schemes ------
@register("permutation_frame")
class PermutationFrameGenerator(Generator):
    """Keyed per-frame permutation: each frame visits every channel once (no repeats).

    A keyed Fisher-Yates shuffle per frame (the Bluetooth-/TSCH-style "visit each
    channel once per cycle" scheme). Even with a perfect keyed shuffle the
    *end of each frame leaks*: once the first ``M-1`` hops are seen the last one
    is certain, and the second-to-last is a coin flip -- a secure generator that
    is still partly predictable because it draws *without replacement*.
    """

    def __init__(self, n_channels: int, key: int, frame: int | None = None):
        super().__init__(n_channels)
        self.key = int(key)
        self.frame = int(frame) if frame else n_channels
        if not 1 <= self.frame <= n_channels:
            raise ValueError("frame must be in 1..n_channels")
        self._reset_state()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               key: int | None = None, frame: int | None = None):
        rng = rng or np.random.default_rng()
        if key is None:
            key = int(rng.integers(0, 1 << 31))
        return cls(n_channels=n_channels, key=key, frame=frame)

    def _make_perm(self, frame_idx: int) -> list:
        M = self.n_channels
        perm = list(range(M))
        ctr = (self.key << 20) ^ (frame_idx & 0xFFFFF)
        for i in range(M - 1, 0, -1):
            ctr += 1
            r = _splitmix64((ctr << 16) ^ i)
            j = r % (i + 1)
            perm[i], perm[j] = perm[j], perm[i]
        return perm[: self.frame]

    def _reset_state(self) -> None:
        self._frame_idx = 0
        self._pos = 0
        self._perm = self._make_perm(0)

    def reset(self) -> None:
        self._reset_state()

    def next_channel(self) -> int:
        if self._pos >= len(self._perm):
            self._frame_idx += 1
            self._pos = 0
            self._perm = self._make_perm(self._frame_idx)
        c = self._perm[self._pos]
        self._pos += 1
        return c

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "frame": self.frame}


@register("afh_remap")
class AFHRemapGenerator(Generator):
    """Adaptive FH with channel remapping (Bluetooth AFH / BLE CSA#1 style).

    The running counter is an arithmetic step ``u <- (u + hop) mod M`` (BLE
    channel-selection algorithm #1); if the landed channel is on the adaptive
    *blacklist* (a "bad" channel) it is remapped onto the used-channel subset by
    ``used[u mod numUsed]``. This is the real-world cousin of the ad-hoc evasion
    in ``fhew/evasion.py``: jammed channels get blacklisted and the remap moves
    hops onto the survivors.
    """

    def __init__(self, n_channels: int, hop: int, start: int, blacklist: tuple[int, ...]):
        super().__init__(n_channels)
        self.hop = int(hop)
        self._start = int(start) % n_channels
        self._bad_set = set(int(b) % n_channels for b in blacklist)
        self.used = [c for c in range(n_channels) if c not in self._bad_set]
        if not self.used:
            raise ValueError("afh_remap: blacklist removed every channel")
        self.cur = self._start

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               hop: int | None = None, start: int | None = None,
               blacklist: tuple[int, ...] | None = None, n_bad: int | None = None):
        rng = rng or np.random.default_rng()
        if hop is None:
            hop = int(rng.integers(1, n_channels))
            while math.gcd(hop, n_channels) != 1:
                hop = int(rng.integers(1, n_channels))
        if blacklist is None:
            k = int(n_bad) if n_bad is not None else int(rng.integers(1, max(2, n_channels // 3)))
            k = min(k, n_channels - 1)
            blacklist = tuple(int(x) for x in rng.choice(n_channels, size=k, replace=False))
        if start is None:
            start = int(rng.integers(0, n_channels))
        return cls(n_channels=n_channels, hop=hop, start=start, blacklist=tuple(blacklist))

    def reset(self) -> None:
        self.cur = self._start

    def next_channel(self) -> int:
        self.cur = (self.cur + self.hop) % self.n_channels      # unmapped counter
        nxt = self.cur
        if nxt in self._bad_set:
            nxt = self.used[nxt % len(self.used)]               # CSA#1 remap
        return nxt

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "hop": self.hop, "n_bad": len(self._bad_set)}


@register("differential_fh")
class DifferentialFHGenerator(Generator):
    """Message-driven / differential FH (CHESS-style): the data picks the next hop.

    Each channel has ``2^b_data`` keyed successors; the transmitted data bits
    select which one, so ``c_t = succ[c_{t-1}][data_t]``. To a first-order Markov
    predictor the next hop is uniform over a known set of size ``2^b_data`` -- a
    perfect fit for the bank's *set* prediction (conformal / barrage): the exact
    top-1 is ``2^{-b_data}`` but a size-``2^b_data`` set covers it with certainty.
    The default ``b_data = 1`` gives two successors per channel.
    """

    def __init__(self, n_channels: int, key: int, b_data: int, start: int, msg_seed: int):
        super().__init__(n_channels)
        self.key = int(key)
        self.b_data = int(b_data)
        self.k = 1 << self.b_data
        self._start = int(start) % n_channels
        self._msg_seed = int(msg_seed)
        self._build_succ()
        self.reset()

    def _build_succ(self) -> None:
        M = self.n_channels
        self.succ = []
        for c in range(M):
            self.succ.append([_splitmix64((self.key << 24) ^ (c << 8) ^ j) % M
                              for j in range(self.k)])

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               key: int | None = None, b_data: int = 1, start: int | None = None,
               msg_seed: int | None = None):
        rng = rng or np.random.default_rng()
        if key is None:
            key = int(rng.integers(0, 1 << 31))
        if start is None:
            start = int(rng.integers(0, n_channels))
        if msg_seed is None:
            msg_seed = int(rng.integers(0, 1 << 31))
        return cls(n_channels=n_channels, key=key, b_data=int(b_data), start=start,
                   msg_seed=msg_seed)

    def reset(self) -> None:
        self.c = self._start
        self._msg = np.random.default_rng(self._msg_seed)

    def next_channel(self) -> int:
        idx = int(self._msg.integers(0, self.k))
        self.c = self.succ[self.c][idx]
        return self.c

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "successors_per_channel": self.k}


@register("uncoordinated_fh")
class UncoordinatedFHGenerator(Generator):
    """Uncoordinated FH: every hop drawn uniformly at random, no shared key.

    Behaviourally at the barrage floor like :class:`EntropyMaxGenerator`, but a
    distinct threat model (no coordinating key between the two radios at all, as
    in uncoordinated-FH rendezvous schemes), so it is kept as its own family. A
    correct system reports "unknown" and predicts at chance.
    """

    def __init__(self, n_channels: int, seed: int):
        super().__init__(n_channels)
        self._seed = int(seed)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               seed: int | None = None):
        rng = rng or np.random.default_rng()
        if seed is None:
            seed = int(rng.integers(0, 1 << 31))
        return cls(n_channels=n_channels, seed=seed)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)

    def next_channel(self) -> int:
        return int(self._rng.integers(0, self.n_channels))

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels}


@register("subband_hop")
class SubbandHopGenerator(Generator):
    """Two-level (sub-band) hopping: a slow sequence picks the band, a fast one the channel.

    The band walks by an arithmetic step every ``band_dwell`` slots (predictable);
    the channel within the band is pseudo-random (unpredictable). So the system
    can call the *band* -- a size-``band_size`` set that always covers the true
    hop -- long before, or without ever, pinning the exact channel. Partial
    predictability that a flat predictor misses.
    """

    def __init__(self, n_channels: int, n_bands: int, band_dwell: int,
                 band_step: int, band_start: int, seed: int):
        super().__init__(n_channels)
        if n_channels % int(n_bands) != 0:
            raise ValueError("n_bands must divide n_channels")
        self.n_bands = int(n_bands)
        self.band_size = n_channels // self.n_bands
        self.band_dwell = max(1, int(band_dwell))
        self.band_step = int(band_step)
        self._band_start = int(band_start) % self.n_bands
        self._seed = int(seed)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               n_bands: int = 4, band_dwell: int = 5, band_step: int | None = None,
               band_start: int | None = None, seed: int | None = None):
        rng = rng or np.random.default_rng()
        n_bands = int(n_bands)
        while n_bands > 1 and n_channels % n_bands != 0:
            n_bands -= 1
        if band_step is None:
            band_step = int(rng.integers(1, max(2, n_bands)))
        if band_start is None:
            band_start = int(rng.integers(0, n_bands))
        if seed is None:
            seed = int(rng.integers(0, 1 << 31))
        return cls(n_channels=n_channels, n_bands=n_bands, band_dwell=band_dwell,
                   band_step=band_step, band_start=band_start, seed=seed)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.t = 0
        self.band = self._band_start

    def next_channel(self) -> int:
        if self.t > 0 and self.t % self.band_dwell == 0:
            self.band = (self.band + self.band_step) % self.n_bands
        within = int(self._rng.integers(0, self.band_size))
        self.t += 1
        return self.band * self.band_size + within

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "n_bands": self.n_bands, "band_size": self.band_size,
                "band_dwell": self.band_dwell}


@register("random_dwell")
class RandomDwellGenerator(Generator):
    """Pseudo-random hop *timing*: a base hopper held for a random run length.

    Each base channel is held for a pseudo-random number of slots in
    ``[dmin, dmax]`` before the base generator advances, so the dwell time is
    itself keyed (not just the channel). This is the target for the dwell
    estimator (``fhew/dwell.py``): a long dwell is both a predictability feature
    and a reactive-jam opening, and here that dwell varies hop to hop.
    """

    def __init__(self, n_channels: int, base_name: str, base_params: dict | None,
                 dmin: int, dmax: int, seed: int):
        super().__init__(n_channels)
        self.base_name = str(base_name)
        self.base_params = dict(base_params or {})
        self.dmin = max(1, int(dmin))
        self.dmax = max(self.dmin, int(dmax))
        self._seed = int(seed)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               base: str = "weak_seed", base_params: dict | None = None,
               dmin: int = 1, dmax: int = 6, seed: int | None = None):
        rng = rng or np.random.default_rng()
        if seed is None:
            seed = int(rng.integers(0, 1 << 31))
        return cls(n_channels=n_channels, base_name=base, base_params=base_params,
                   dmin=dmin, dmax=dmax, seed=seed)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self._base = make_generator(self.base_name, self.n_channels,
                                    rng=np.random.default_rng(self._seed ^ 0x5),
                                    **self.base_params)
        self._held = 0
        self._cur = 0

    def next_channel(self) -> int:
        if self._held <= 0:
            self._cur = int(self._base.next_channel())
            self._held = int(self._rng.integers(self.dmin, self.dmax + 1))
        self._held -= 1
        return self._cur

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "base": self.base_name, "dwell_range": [self.dmin, self.dmax]}


# ---------------------------------------------------------------------------
# Recent-literature FH families (added 2027-01): the hop-sequence constructions
# the current FH literature proposes, so OTS can be scored on them directly.
#   * lorenz        -- 3-D continuous-time chaotic FH (Deng et al., VTC2025-Fall,
#                      HT-HMM nonlinear hop prediction). The phase-space / context
#                      experts must predict it; there is no parametric-chaos-ID
#                      expert for Lorenz (the grid knows only logistic/tent/Henon).
#   * widegap_rsr   -- narrow-sense wide-gap FHS built by the Random-Shift-Replace
#                      method (Song et al., "Wide-Gap FH Against Smart Tracking
#                      Jamming via Constant-Sum Game", IEEE TVT 75(10) 2026; also
#                      the permutation-matrix / NHZ line, TVT 75(8)/75(10) 2026).
#                      A gap-constrained Markov chain with the "frequency
#                      concentration effect": the next-hop set is a strict subset,
#                      so the Markov expert predicts above chance but never pins it.
#   * nhz_fhs       -- deterministic no-hit-zone / low-hit-zone FHS (Song et al.,
#                      TVT 75(10) 2026; Chen et al., AMC 2027; Wen et al., IEICE
#                      2025): a base sequence with position-dependent offsets,
#                      periodic and wide-gap, so cycle / rule-search lock once a
#                      period has been seen -- predictable in effect, not random.


@register("lorenz")
class LorenzMapGenerator(Generator):
    """Lorenz 3-D continuous-time chaotic FH, x-coordinate quantised.

    ``dx=sigma(y-x); dy=x(rho-z)-y; dz=xy-beta z`` integrated by RK4 at step
    ``dt`` and sampled every ``stride`` steps; the classic ``sigma=10, rho=28,
    beta=8/3`` is chaotic. Unlike the 1-2D maps already in the library
    (logistic/tent/Henon/sine), Lorenz has a 3-D hidden state, so a context
    model over recent channels cannot represent it; only the delay-embedding
    phase-space expert (Takens reconstruction) predicts it above chance. This is
    the generator the HT-HMM navigation-confrontation work targets.
    """

    X_LO, X_HI = -20.0, 20.0

    def __init__(self, n_channels: int, sigma: float, rho: float, beta: float,
                 x0: float, y0: float, z0: float, dt: float = 0.01,
                 stride: int = 8, burn_in: int = 500):
        super().__init__(n_channels)
        self.sigma = float(sigma)
        self.rho = float(rho)
        self.beta = float(beta)
        self._s0 = (float(x0), float(y0), float(z0))
        self.dt = float(dt)
        self.stride = max(1, int(stride))
        self.burn_in = int(burn_in)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0,
               x0: float | None = None, y0: float | None = None,
               z0: float | None = None, dt: float = 0.01, stride: int = 8,
               burn_in: int = 500):
        rng = rng or np.random.default_rng()
        if x0 is None:
            x0 = float(rng.uniform(-10.0, 10.0))
        if y0 is None:
            y0 = float(rng.uniform(-10.0, 10.0))
        if z0 is None:
            z0 = float(rng.uniform(5.0, 35.0))
        return cls(n_channels=n_channels, sigma=sigma, rho=rho, beta=beta,
                   x0=x0, y0=y0, z0=z0, dt=dt, stride=stride, burn_in=burn_in)

    def _deriv(self, s):
        x, y, z = s
        return (self.sigma * (y - x), x * (self.rho - z) - y, x * y - self.beta * z)

    def _rk4(self, s):
        dt = self.dt
        k1 = self._deriv(s)
        s2 = tuple(s[i] + 0.5 * dt * k1[i] for i in range(3))
        k2 = self._deriv(s2)
        s3 = tuple(s[i] + 0.5 * dt * k2[i] for i in range(3))
        k3 = self._deriv(s3)
        s4 = tuple(s[i] + dt * k3[i] for i in range(3))
        k4 = self._deriv(s4)
        return tuple(s[i] + dt / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])
                     for i in range(3))

    def reset(self) -> None:
        s = self._s0
        for _ in range(self.burn_in):
            s = self._rk4(s)
        self._s = s

    def next_channel(self) -> int:
        s = self._s
        for _ in range(self.stride):
            s = self._rk4(s)
        self._s = s
        u = (s[0] - self.X_LO) / (self.X_HI - self.X_LO)
        return _chaos_channel(min(max(u, 0.0), 1.0 - 1e-12), self.n_channels)

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "sigma": self.sigma, "rho": self.rho, "beta": self.beta}


@register("widegap_rsr")
class WideGapRSRGenerator(Generator):
    """Narrow-sense wide-gap FHS via the Random-Shift-Replace (RSR) method.

    Each slot draws a candidate uniformly; if the circular distance to the
    previous hop is below the minimum gap ``d+1`` the candidate is replaced by
    ``s = (prev + d + 1 + r) mod M`` with ``r`` uniform on ``[0, M-2d-2]``
    (Song et al., TVT 2026, eq. 5). The result is a gap-constrained Markov chain
    whose next-hop distribution is a non-uniform subset -- the "frequency
    concentration effect" -- so the first-order Markov expert predicts it above
    chance while a flat/barrage predictor cannot, and the exact hop stays partly
    random (no exact-recovery expert applies).
    """

    def __init__(self, n_channels: int, min_gap: int, start: int, seed: int):
        super().__init__(n_channels)
        q = n_channels
        dmax = (q - 2) // 2
        self.d = int(min(max(1, int(min_gap)), max(1, dmax)))
        self._start = int(start) % q
        self._seed = int(seed)
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               min_gap: int | None = None, start: int | None = None,
               seed: int | None = None):
        rng = rng or np.random.default_rng()
        if min_gap is None:
            min_gap = max(1, n_channels // 4)
        if start is None:
            start = int(rng.integers(0, n_channels))
        if seed is None:
            seed = int(rng.integers(0, 1 << 31))
        return cls(n_channels=n_channels, min_gap=int(min_gap), start=start, seed=seed)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.prev = self._start

    def _circ_dist(self, a: int, b: int) -> int:
        diff = abs(a - b) % self.n_channels
        return min(diff, self.n_channels - diff)

    def next_channel(self) -> int:
        q = self.n_channels
        cand = int(self._rng.integers(0, q))
        if self._circ_dist(cand, self.prev) < self.d + 1:
            span = q - 2 * self.d - 2
            r = int(self._rng.integers(0, span + 1)) if span > 0 else 0
            cand = (self.prev + self.d + 1 + r) % q
        self.prev = cand
        return cand

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels, "min_gap": self.d}


@register("nhz_fhs")
class NoHitZoneFHGenerator(Generator):
    """Deterministic no-hit-zone / low-hit-zone wide-gap FHS (interleaved base).

    A base arithmetic step is combined with a slow, position-dependent offset
    that advances every ``block`` slots
    ``c_t = (step*t + off*(t // block)) mod M`` -- the position-offset /
    interleaving construction behind optimal NHZ-FHS sets (Song et al., TVT 2026;
    Chen et al., AMC 2027). The no-hit-zone is a *set* correlation property; for a
    single emitter the operative fact is that the sequence is deterministic and
    periodic (period = lcm of the two sub-periods), so it is predictable once a
    period has been observed: OTS locks it with the cycle / rule-search experts
    but has no family that *names* it as NHZ-FHS (it reports lookup/cycle). A wide
    base ``step`` (near M/2) also gives it a broad typical adjacent gap.
    """

    def __init__(self, n_channels: int, step: int, off: int, block: int,
                 start: int):
        super().__init__(n_channels)
        self.step = int(step) % n_channels
        self.off = int(off) % n_channels
        self.block = max(1, int(block))
        self._start = int(start) % n_channels
        self.reset()

    @classmethod
    def create(cls, n_channels: int, rng: np.random.Generator | None = None,
               step: int | None = None, off: int | None = None,
               block: int | None = None, start: int | None = None):
        rng = rng or np.random.default_rng()
        half = max(1, n_channels // 2)
        if step is None:                                   # wide step -> wide gap
            step = int(rng.integers(half - max(1, n_channels // 8), half + 1))
            while math.gcd(step, n_channels) != 1 and step > 1:
                step -= 1
        if off is None:
            off = int(rng.integers(1, n_channels))
        if block is None:
            block = int(rng.integers(3, 8))
        if start is None:
            start = int(rng.integers(0, n_channels))
        return cls(n_channels=n_channels, step=step, off=off, block=block, start=start)

    def reset(self) -> None:
        self.t = 0

    def next_channel(self) -> int:
        M = self.n_channels
        c = (self._start + self.step * self.t + self.off * (self.t // self.block)) % M
        self.t += 1
        return c

    def describe(self) -> dict:
        return {"name": self.name, "n_channels": self.n_channels,
                "step": self.step, "off": self.off, "block": self.block}

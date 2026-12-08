"""The empirical game: payoff oracle, meta-Nash, PSRO and the exploitability certificate.

This is the tool thesis Sections 9 and 13 ask for: not a tuned jammer, but a
*worst-case certificate* for an FH-EW policy. The question a reviewer raises --
"have you only tested against adversaries you wrote?" -- is answered by growing a
population of adversaries and systems, each a best response to the other's current
mixture, and reporting **exploitability**: how much a *fresh* best-response adversary
can still gain over the system's meta-strategy. A low, decreasing exploitability
curve is the certificate.

The pieces:

* :class:`EmpiricalGame` -- holds the two populations (hoppers and jammers) and the
  payoff matrix ``U[i, j]`` = mean denial of jammer ``j`` against hopper ``i``,
  filled by the rollout oracle and extended one row/column at a time.
* :func:`solve_zero_sum` -- the exact meta-Nash of the (zero-sum in denial) matrix
  game by linear programming (:func:`lp_nash`), with fictitious play as the fallback:
  the hopper minimises ``U``, the jammer maximises it.
* :func:`best_response` -- the **best-response oracle**: a freshly trained RL policy
  *and* a library of hand-built strong strategies (reactive evasion hoppers, the EXP3
  bandit hopper, the pretrained DQN hopper; the OTS conformal / reactive / kappa-rule
  jammers and the history-independent random barrage), each scored against the
  opponent's meta-mixture with the game's own payoff oracle; the best one is the
  response.
* :func:`exploitability` -- the residual gain of those best responses over the meta,
  ``(jammer-side gain) + (hopper-side gain)``, re-measured on held-out seeds.
* :func:`run_psro` -- the double-oracle loop: certify the current meta, add the
  measured best responses (the *same* policies the certificate measured -- nothing is
  trained twice or discarded), repeat; the final meta is certified too.

**What the certificate is.** Exploitability measured this way is a **lower bound** on
the true exploitability of the meta: it is the gain of the best response *this oracle
finds*, and a stronger oracle could only find more. A small number certifies the meta
against everything the oracle can construct -- here, PPO-trained linear policies plus
every hand-built adversary in the library -- not against all strategies. (An earlier
version used only a PPO best response from a zero, i.e. uniform, initialisation; it
barely moved from uniform and missed hand-built hoppers that beat the meta by ~0.05,
so its near-zero curve overstated the certificate. The next version missed the same
thing on the jammer side: every jammer the oracle could build was a deterministic
function of the sensor history, so reactive hoppers steered around all of them and
the meta-Nash denial settled at 0.074 -- *below* the ~0.125 that a jammer drawing its
channels at random guarantees against every hopper. The oracle now includes that
random barrage, so the game value is bounded below by the uniform-ceiling rate as
Theorem 3's jammer-side mirror says it must be.)

The populations are seeded with the scripted and pipeline strategies the rest of the
codebase already defines (:class:`fhew.duel.OTSJammer`, the scripted jammers), and
every scripted hopper draws a **fresh key per episode** (common across opponents on the
same seed), so no learner can score by memorising one channel tape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from fhew.allocator import EffectModel
from fhew.channels import ChannelSet
from fhew.experts import HypothesisSpec
from fhew.rl.agents import PPOConfig
from fhew.rl.env import (
    EngagementEnv,
    GeneratorHopper,
    JammerPolicy,
    OTSJammerPolicy,
    RandomBarrageJammer,
    ScriptedJammer,
    HopperPolicy,
    run_engagement,
)


def fast_ots_specs() -> list[HypothesisSpec]:
    """A light but structure-capable predictor for the OTS strategies in the game.

    The full prediction bank is ~15x slower per slot (the seed-beam and rule-search
    experts enumerate large keyspaces), which is too slow to sit inside a PSRO
    best-response training loop. This keeps the universal context-mixing predictor,
    the online Markov expert, an adaptive Berlekamp-Massey expert (so an LFSR is
    still heavily jammed) and the barrage floor -- enough for the OTS pipeline to be
    a strong, structure-aware jammer at a few tens of ms per episode.
    """
    return [
        HypothesisSpec("context_mixing", "markov", "context_mixing", options={"max_order": 3}),
        HypothesisSpec("markov_live", "markov", "markov"),
        HypothesisSpec("bm_wide", "lfsr", "bm_adaptive", options={"max_length": 16}),
        HypothesisSpec("barrage", "none", "barrage"),
    ]


@dataclass
class Strategy:
    """A reusable policy in a population (reset by the rollout, never rebuilt)."""

    label: str
    policy: object                      # a HopperPolicy or JammerPolicy (reset()-able)
    kind: str                           # "hopper" | "jammer"
    learned: bool = False


# --------------------------------------------------------------------- the game
class EmpiricalGame:
    """Two growing populations and the denial payoff matrix between them."""

    def __init__(self, env: EngagementEnv, *, n_seeds: int = 6, seed0: int = 10_000):
        self.env = env
        self.n_seeds = int(n_seeds)
        self.seed0 = int(seed0)
        self.hoppers: list[Strategy] = []
        self.jammers: list[Strategy] = []
        self.U = np.zeros((0, 0), dtype=np.float64)   # U[i, j] = denial(jammer j, hopper i)

    # ------------------------------------------------------------------ payoff
    def _payoff(self, hopper: HopperPolicy, jammer: JammerPolicy) -> float:
        vals = []
        for s in range(self.n_seeds):
            rng = np.random.default_rng(self.seed0 + s)
            rec = run_engagement(hopper, jammer, self.env, rng)
            vals.append(rec.jammer_payoff(self.env.warmup))
        return float(np.mean(vals))

    def add_hopper(self, strat: Strategy) -> int:
        self.hoppers.append(strat)
        row = np.array([[self._payoff(strat.policy, j.policy) for j in self.jammers]])
        self.U = np.vstack([self.U, row]) if self.U.size else row.reshape(1, -1)
        if not self.jammers:
            self.U = np.zeros((len(self.hoppers), 0))
        return len(self.hoppers) - 1

    def add_jammer(self, strat: Strategy) -> int:
        self.jammers.append(strat)
        col = np.array([[self._payoff(h.policy, strat.policy)] for h in self.hoppers])
        if self.U.size:
            self.U = np.hstack([self.U, col])
        else:
            self.U = col.reshape(-1, 1) if self.hoppers else np.zeros((0, 1))
        return len(self.jammers) - 1

    # ------------------------------------------------------------------ labels
    def hopper_labels(self) -> list[str]:
        return [h.label for h in self.hoppers]

    def jammer_labels(self) -> list[str]:
        return [j.label for j in self.jammers]


# --------------------------------------------------------------- meta solver
def lp_nash(U: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Nash of the zero-sum matrix game by linear programming.

    The jammer (columns) maximises ``min_i (U q)_i``; the hopper (rows) minimises
    ``max_j (p^T U)_j``. Returns ``(p, q, value)``. Raises if the LP solver fails.
    """
    from scipy.optimize import linprog

    U = np.asarray(U, dtype=np.float64)
    P, Q = U.shape
    # jammer: max v  s.t.  U q >= v 1,  1^T q = 1,  q >= 0    (vars [q, v])
    rj = linprog(np.r_[np.zeros(Q), -1.0],
                 A_ub=np.c_[-U, np.ones(P)], b_ub=np.zeros(P),
                 A_eq=np.r_[np.ones(Q), 0.0][None, :], b_eq=[1.0],
                 bounds=[(0, None)] * Q + [(None, None)], method="highs")
    # hopper: min w  s.t.  U^T p <= w 1,  1^T p = 1,  p >= 0  (vars [p, w])
    rh = linprog(np.r_[np.zeros(P), 1.0],
                 A_ub=np.c_[U.T, -np.ones(Q)], b_ub=np.zeros(Q),
                 A_eq=np.r_[np.ones(P), 0.0][None, :], b_eq=[1.0],
                 bounds=[(0, None)] * P + [(None, None)], method="highs")
    if not (rj.success and rh.success):
        raise RuntimeError("LP meta-solver failed")
    q = np.clip(rj.x[:Q], 0.0, None)
    p = np.clip(rh.x[:P], 0.0, None)
    return p / p.sum(), q / q.sum(), float(-rj.fun)


def fictitious_play(U: np.ndarray, iters: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Fictitious play for the meta-Nash (time-averaged play; slow, approximate)."""
    P, Q = U.shape
    row_counts = np.zeros(P)
    col_counts = np.zeros(Q)
    row_counts[0] = 1.0
    col_counts[0] = 1.0
    for _ in range(iters):
        row_mix = row_counts / row_counts.sum()
        col_br = int(np.argmax(row_mix @ U))         # jammer maximises
        col_counts[col_br] += 1.0
        col_mix = col_counts / col_counts.sum()
        row_br = int(np.argmin(U @ col_mix))         # hopper minimises
        row_counts[row_br] += 1.0
    return row_counts / row_counts.sum(), col_counts / col_counts.sum()


def solve_zero_sum(U: np.ndarray, iters: int = 4000, *, method: str = "lp"
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Meta-Nash ``(sigma_hopper, sigma_jammer)`` of a zero-sum matrix game.

    ``U[i, j]`` is the column player's (jammer, maximiser) payoff when the row player
    (hopper, minimiser) plays ``i``. ``method="lp"`` (default) solves it exactly by
    :func:`lp_nash` and falls back to :func:`fictitious_play` if the LP fails;
    ``method="fp"`` forces fictitious play.
    """
    U = np.asarray(U, dtype=np.float64)
    P, Q = U.shape
    if P == 0 or Q == 0:
        return np.ones(max(P, 1)) / max(P, 1), np.ones(max(Q, 1)) / max(Q, 1)
    if method == "lp":
        try:
            p, q, _v = lp_nash(U)
            return p, q
        except Exception:  # pragma: no cover - solver failure
            pass
    return fictitious_play(U, iters)


def meta_value(U: np.ndarray, sigma_h: np.ndarray, sigma_j: np.ndarray) -> float:
    return float(sigma_h @ U @ sigma_j)


# --------------------------------------------------------- best-response oracles
def _sample_factory(strats: list[Strategy], sigma: np.ndarray,
                    rng: np.random.Generator) -> Callable[[], object]:
    """A factory that draws a population member according to the meta-mixture."""
    def factory():
        i = int(rng.choice(len(strats), p=sigma))
        return strats[i].policy
    return factory


def train_hopper_br(game: EmpiricalGame, sigma_j: np.ndarray, channels: ChannelSet, *,
                    br: dict | None = None, rng: np.random.Generator | None = None):
    """Train an RL hopper best response to the jammer meta-mixture.

    Starts from the reactive-avoidance prior (``br["prior_beta"]``, default 2.0) plus a
    small random initialisation (``br["init_scale"]``), not from the uniform policy a
    zero initialisation gives.
    """
    from fhew.rl.hopper import train_hopper

    br = br or {}
    rng = rng or np.random.default_rng(0)
    opp = _sample_factory(game.jammers, sigma_j, rng)
    agent = train_hopper(opp, channels, game.env, rng=rng,
                         n_iters=br.get("n_iters", 18),
                         episodes_per_iter=br.get("episodes_per_iter", 12),
                         cfg=br.get("cfg", PPOConfig()),
                         prior_beta=br.get("prior_beta", 2.0),
                         init_scale=br.get("init_scale", 0.05))
    return agent.freeze()


def train_jammer_br(game: EmpiricalGame, sigma_h: np.ndarray, channels: ChannelSet,
                    effect: EffectModel, budget: float, *, max_tones: int = 4,
                    br: dict | None = None, rng: np.random.Generator | None = None):
    """Train an RL jammer best response to the hopper meta-mixture."""
    from fhew.rl.jammer import train_jammer

    br = br or {}
    rng = rng or np.random.default_rng(0)
    opp = _sample_factory(game.hoppers, sigma_h, rng)
    agent = train_jammer(opp, channels, effect, game.env, budget=budget,
                         max_tones=max_tones, rng=rng,
                         n_iters=br.get("n_iters", 18),
                         episodes_per_iter=br.get("episodes_per_iter", 12),
                         cfg=br.get("cfg", PPOConfig()))
    return agent.freeze()


def hopper_library(channels: ChannelSet, *, include_unpredictable: bool = True,
                   include_dqn: bool = True) -> list[Strategy]:
    """Hand-built strong hoppers the best-response oracle also searches.

    Reactive evasion radios (spectrum feedback) over an LFSR and a Markov base, the
    EXP3 online-bandit hopper and (``include_dqn``) the DQN hopper pretrained against a
    scripted jammer mix. ``include_unpredictable`` adds the keyed CSPRNG and an evading
    CSPRNG -- the escapes the structured adversary class leaves out. Every scripted
    member draws a fresh key per episode.
    """
    from fhew.evasion import AdaptiveEvasionGenerator, EvasionConfig
    from fhew.rl.env import family_factory
    from fhew.rl.hopper import OnlineBanditHopper

    M = channels.size

    def evasion(base: str, **params):
        def build(key_rng):
            return AdaptiveEvasionGenerator.from_family(base, channels, key_rng,
                                                        base_params=params,
                                                        config=EvasionConfig())
        return build

    lib = [
        Strategy("lib_evasion_lfsr", GeneratorHopper(factory=evasion("lfsr", length=7),
                                                     label="lib_evasion_lfsr"), "hopper"),
        Strategy("lib_evasion_markov", GeneratorHopper(factory=evasion("markov", alpha=0.1),
                                                       label="lib_evasion_markov"), "hopper"),
        Strategy("lib_exp3_bandit", OnlineBanditHopper(channels, rng=np.random.default_rng(7),
                                                       label="lib_exp3_bandit"), "hopper"),
    ]
    if include_dqn:
        from fhew.rl.dqn import pretrained_hopper
        dqn = pretrained_hopper("dqn", M)
        dqn.label = "lib_dqn"
        lib.append(Strategy("lib_dqn", dqn, "hopper"))
    if include_unpredictable:
        lib += [
            Strategy("lib_csprng", GeneratorHopper(factory=family_factory("csprng", M),
                                                   label="lib_csprng"), "hopper"),
            Strategy("lib_evasion_csprng", GeneratorHopper(factory=evasion("csprng"),
                                                           label="lib_evasion_csprng"),
                     "hopper"),
        ]
    return lib


def jammer_library(channels: ChannelSet, sensor, effect: EffectModel, budget: float, *,
                   max_tones: int = 4, ots_specs: list | None = None) -> list[Strategy]:
    """Hand-built jammers the best-response oracle also searches: the other OTS plans
    (conformal set, reactive follower, the uncalibrated kappa tone rule) and the
    history-independent random barrage.

    The random barrage (:class:`~fhew.rl.env.RandomBarrageJammer`) is the jammer's
    safe strategy: no hopper can steer away from tones drawn after it commits, so it
    denies every hopper at the uniform-ceiling rate and bounds the game value from
    below. Every other jammer here is a deterministic function of the sensor history,
    which an adaptive hopper that senses the jammed band can learn to avoid; without
    the random barrage the oracle could not find that floor, and the meta-Nash value
    (and with it the certificate) sat below it.
    """
    from fhew.duel import OTSJammer

    specs = ots_specs or fast_ots_specs()

    def ots(label, **kw):
        return Strategy(label, OTSJammerPolicy(OTSJammer(channels, sensor, effect,
                                                         budget=budget, max_tones=max_tones,
                                                         specs=specs, **kw), label=label),
                        "jammer")
    return [ots("lib_ots_conformal", plan="conformal"),
            ots("lib_ots_reactive", plan="reactive"),
            ots("lib_ots_kappa_rule", tone_rule="kappa"),
            Strategy("lib_random_barrage",
                     RandomBarrageJammer(channels, effect, budget, max_tones=max_tones,
                                         label="lib_random_barrage"), "jammer")]


def _value_vs_mix(policy, strats: list[Strategy], sigma: np.ndarray,
                  game: EmpiricalGame, *, policy_is_jammer: bool,
                  seed0: int | None = None) -> float:
    """Mean denial of ``policy`` against a meta-mixture of the opposing population."""
    saved = game.seed0
    if seed0 is not None:
        game.seed0 = int(seed0)
    try:
        v = 0.0
        for w, s in zip(sigma, strats):
            if w <= 1e-9:
                continue
            if policy_is_jammer:
                v += w * game._payoff(s.policy, policy)
            else:
                v += w * game._payoff(policy, s.policy)
    finally:
        game.seed0 = saved
    return float(v)


def best_response(game: EmpiricalGame, side: str, sigma_opp: np.ndarray,
                  candidates: list[Strategy]) -> tuple[Strategy | None, float, dict]:
    """Score every candidate against the opponent meta-mixture; return the best.

    ``side`` is ``"jammer"`` (maximise denial vs the hopper meta) or ``"hopper"``
    (minimise it vs the jammer meta). Returns ``(best, value, {label: value})``.
    """
    is_j = side == "jammer"
    opp = game.hoppers if is_j else game.jammers
    vals = {c.label: _value_vs_mix(c.policy, opp, sigma_opp, game, policy_is_jammer=is_j)
            for c in candidates}
    if not vals:
        return None, float("nan"), {}
    pick = max if is_j else min
    best_label = pick(vals, key=vals.get)
    best = next(c for c in candidates if c.label == best_label)
    return best, vals[best_label], vals


@dataclass
class ExploitabilityReport:
    meta_value: float
    jammer_br_value: float               # best a fresh jammer does vs hopper meta
    hopper_br_value: float               # best a fresh hopper does vs jammer meta (low=good for hopper)
    jammer_gain: float                   # jammer_br_value - meta_value  (>=0)
    hopper_gain: float                   # meta_value - hopper_br_value  (>=0)
    exploitability: float                # jammer_gain + hopper_gain  (a LOWER bound)
    jammer_br_label: str = ""
    hopper_br_label: str = ""
    jammer_candidates: dict = field(default_factory=dict)
    hopper_candidates: dict = field(default_factory=dict)
    # the same quantities re-measured on held-out seeds (free of the max-over-candidates
    # selection bias of the in-sample numbers)
    heldout_meta_value: float = float("nan")
    heldout_jammer_gain: float = float("nan")
    heldout_hopper_gain: float = float("nan")
    heldout_exploitability: float = float("nan")
    lower_bound: bool = True
    jammer_br: object = None             # the measured best-response strategies
    hopper_br: object = None

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d.pop("jammer_br", None)
        d.pop("hopper_br", None)
        return d


def exploitability(game: EmpiricalGame, channels: ChannelSet, effect: EffectModel,
                   budget: float, *, max_tones: int = 4, br: dict | None = None,
                   rng: np.random.Generator | None = None,
                   hopper_lib: list[Strategy] | None = None,
                   jammer_lib: list[Strategy] | None = None,
                   heldout_seed0: int | None = 50_000) -> ExploitabilityReport:
    """Best responses to the current meta (RL + library) and their residual gain.

    The gain of each side is ``max(0, ...)`` of the best candidate the oracle finds, so
    the total is a **lower bound** on the meta's true exploitability. With
    ``heldout_seed0`` the meta value and both best responses are re-measured on fresh
    episode seeds (reported as ``heldout_*``).
    """
    rng = rng or np.random.default_rng(0)
    sigma_h, sigma_j = solve_zero_sum(game.U)
    v = meta_value(game.U, sigma_h, sigma_j)

    j_rl = Strategy("rl_jammer", train_jammer_br(
        game, sigma_h, channels, effect, budget, max_tones=max_tones, br=br,
        rng=np.random.default_rng(rng.integers(1 << 30))), "jammer", learned=True)
    h_rl = Strategy("rl_hopper", train_hopper_br(
        game, sigma_j, channels, br=br, rng=np.random.default_rng(rng.integers(1 << 30))),
        "hopper", learned=True)
    in_pop_h = set(game.hopper_labels())
    in_pop_j = set(game.jammer_labels())
    j_cands = [j_rl] + [s for s in (jammer_lib or []) if s.label not in in_pop_j]
    h_cands = [h_rl] + [s for s in (hopper_lib or []) if s.label not in in_pop_h]
    j_best, jbr_val, j_table = best_response(game, "jammer", sigma_h, j_cands)
    h_best, hbr_val, h_table = best_response(game, "hopper", sigma_j, h_cands)

    jgain = max(0.0, jbr_val - v)
    hgain = max(0.0, v - hbr_val)
    rep = ExploitabilityReport(meta_value=v, jammer_br_value=jbr_val,
                               hopper_br_value=hbr_val, jammer_gain=jgain,
                               hopper_gain=hgain, exploitability=jgain + hgain,
                               jammer_br_label=j_best.label, hopper_br_label=h_best.label,
                               jammer_candidates=j_table, hopper_candidates=h_table,
                               jammer_br=j_best, hopper_br=h_best)
    if heldout_seed0 is not None:
        vh = sum(wh * wj * _payoff_at(game, game.hoppers[i].policy, game.jammers[j].policy,
                                      heldout_seed0)
                 for i, wh in enumerate(sigma_h) if wh > 1e-9
                 for j, wj in enumerate(sigma_j) if wj > 1e-9)
        jv = _value_vs_mix(j_best.policy, game.hoppers, sigma_h, game, policy_is_jammer=True,
                           seed0=heldout_seed0)
        hv = _value_vs_mix(h_best.policy, game.jammers, sigma_j, game,
                           policy_is_jammer=False, seed0=heldout_seed0)
        rep.heldout_meta_value = float(vh)
        rep.heldout_jammer_gain = max(0.0, jv - vh)
        rep.heldout_hopper_gain = max(0.0, vh - hv)
        rep.heldout_exploitability = rep.heldout_jammer_gain + rep.heldout_hopper_gain
    return rep


def _payoff_at(game: EmpiricalGame, hopper, jammer, seed0: int) -> float:
    saved = game.seed0
    game.seed0 = int(seed0)
    try:
        return game._payoff(hopper, jammer)
    finally:
        game.seed0 = saved


# ------------------------------------------------------------------- the PSRO loop
def initial_populations(channels: ChannelSet, sensor, effect: EffectModel, budget: float,
                        *, max_tones: int = 4, ots_specs: list | None = None,
                        include_unpredictable: bool = True,
                        rng: np.random.Generator | None = None
                        ) -> tuple[list[Strategy], list[Strategy]]:
    """Seed the two populations with scripted + pipeline strategies.

    Hoppers: oblivious LFSR and peaky Markov families (a fresh key per episode) and --
    when ``include_unpredictable`` -- a keyed CSPRNG. Jammers: scripted spot and
    barrage, and the OTS predict-then-allocate pipeline (the system under test).

    The populations are seeded *minimally and exploitably*; the strong reactive
    escapers (evasion radios, the bandit / DQN hoppers) and the other OTS plans live in
    the best-response library (:func:`hopper_library`, :func:`jammer_library`), so PSRO
    has to *discover* them -- which is what makes the exploitability curve start high.
    Earlier versions left them out of the oracle entirely, so the certificate never
    tested them.

    The CSPRNG is a *dominant escape*: a hopper that plays it is unpredictable by
    design, so the game value collapses to the barrage floor. ``include_unpredictable``
    adds it so the boundary (the floor) can be read off; dropping it restricts the
    game to the structured / reactive adversary class.
    """
    from fhew.duel import OTSJammer
    from fhew.rl.env import family_factory

    ots_specs = ots_specs or fast_ots_specs()
    M = channels.size
    hoppers = [
        Strategy("lfsr", GeneratorHopper(factory=family_factory("lfsr", M, length=7),
                                         label="lfsr"), "hopper"),
        Strategy("markov", GeneratorHopper(factory=family_factory("markov", M, alpha=0.1),
                                           label="markov"), "hopper"),
    ]
    if include_unpredictable:
        hoppers.append(Strategy("csprng", GeneratorHopper(
            factory=family_factory("csprng", M), label="csprng"), "hopper"))
    jammers = [
        Strategy("spot", ScriptedJammer(channels, effect, budget, mode="spot"), "jammer"),
        Strategy("barrage", ScriptedJammer(channels, effect, budget, mode="barrage",
                 n_tones=max_tones), "jammer"),
        Strategy("ots_knapsack", OTSJammerPolicy(OTSJammer(channels, sensor, effect,
                 budget=budget, max_tones=max_tones, specs=ots_specs), label="ots_knapsack"),
                 "jammer"),
    ]
    return hoppers, jammers


@dataclass
class PSROResult:
    iterations: list[int] = field(default_factory=list)
    exploitability: list[float] = field(default_factory=list)
    jammer_gain: list[float] = field(default_factory=list)
    hopper_gain: list[float] = field(default_factory=list)
    meta_value: list[float] = field(default_factory=list)
    heldout_exploitability: list[float] = field(default_factory=list)
    heldout_meta_value: list[float] = field(default_factory=list)
    jammer_br_label: list[str] = field(default_factory=list)
    hopper_br_label: list[str] = field(default_factory=list)
    hopper_candidates: list[dict] = field(default_factory=list)
    jammer_candidates: list[dict] = field(default_factory=list)
    ots_vs_meta_hopper: list[float] = field(default_factory=list)
    payoff_matrix: list = field(default_factory=list)
    hopper_labels: list[str] = field(default_factory=list)
    jammer_labels: list[str] = field(default_factory=list)
    final_sigma_hopper: list[float] = field(default_factory=list)
    final_sigma_jammer: list[float] = field(default_factory=list)
    converged: bool = False
    meta: dict = field(default_factory=dict)
    game: object = None                 # the final EmpiricalGame (not serialised)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d.pop("game", None)
        return d


def run_psro(channels: ChannelSet, sensor, effect: EffectModel, *, budget: float = 3.0,
             max_tones: int = 4, window: int = 80, n_iters: int = 4, n_seeds: int = 6,
             br: dict | None = None, ots_specs: list | None = None,
             include_unpredictable: bool = True, use_library: bool = True,
             include_dqn: bool = True, tol: float = 0.005,
             feedback_mode: str = "spectrum", seed: int = 0,
             progress: bool = False) -> PSROResult:
    """Run the double-oracle PSRO loop and return the exploitability certificate.

    Iteration ``k = 0..n_iters``: solve the meta-Nash of the current payoff matrix,
    find the best responses to it (RL + library, :func:`exploitability`) and record
    their gain -- the certificate of meta ``k``; then, unless ``k == n_iters``, add the
    measured best responses that beat the meta by more than ``tol`` to the
    populations. If neither side's best response beats the meta, the loop stops early
    (``converged``: the meta is an equilibrium *with respect to this oracle*).
    """
    rng = np.random.default_rng(seed)
    env = EngagementEnv(channels, sensor, effect, window=window, feedback_mode=feedback_mode)
    game = EmpiricalGame(env, n_seeds=n_seeds)
    hoppers, jammers = initial_populations(channels, sensor, effect, budget,
                                           max_tones=max_tones, ots_specs=ots_specs,
                                           include_unpredictable=include_unpredictable, rng=rng)
    hlib = (hopper_library(channels, include_unpredictable=include_unpredictable,
                           include_dqn=include_dqn) if use_library else [])
    jlib = (jammer_library(channels, sensor, effect, budget, max_tones=max_tones,
                           ots_specs=ots_specs) if use_library else [])
    # add jammers first so the hopper rows get full columns
    for j in jammers:
        game.jammers.append(j)
    game.U = np.zeros((0, len(game.jammers)))
    for h in hoppers:
        game.add_hopper(h)

    res = PSROResult(meta={"budget": budget, "max_tones": max_tones, "window": window,
                           "n_seeds": n_seeds, "feedback_mode": feedback_mode,
                           "n_init_hoppers": len(hoppers), "n_init_jammers": len(jammers),
                           "library_hoppers": [s.label for s in hlib],
                           "library_jammers": [s.label for s in jlib],
                           "meta_solver": "lp", "tol": tol,
                           "certificate": "lower bound (best response found by the oracle)"})
    ots_idx = next((k for k, j in enumerate(game.jammers) if j.label == "ots_knapsack"), None)

    for it in range(n_iters + 1):
        rep = exploitability(game, channels, effect, budget, max_tones=max_tones, br=br,
                             rng=np.random.default_rng(rng.integers(1 << 30)),
                             hopper_lib=hlib, jammer_lib=jlib)
        sigma_h, sigma_j = solve_zero_sum(game.U)
        res.iterations.append(it)
        res.exploitability.append(rep.exploitability)
        res.jammer_gain.append(rep.jammer_gain)
        res.hopper_gain.append(rep.hopper_gain)
        res.meta_value.append(rep.meta_value)
        res.heldout_exploitability.append(float(rep.heldout_exploitability))
        res.heldout_meta_value.append(rep.heldout_meta_value)
        res.jammer_br_label.append(rep.jammer_br_label)
        res.hopper_br_label.append(rep.hopper_br_label)
        res.hopper_candidates.append(rep.hopper_candidates)
        res.jammer_candidates.append(rep.jammer_candidates)
        if ots_idx is not None:
            res.ots_vs_meta_hopper.append(float(game.U[:, ots_idx] @ sigma_h))
        if progress:
            print(f"[psro] iter {it}: expl>={rep.exploitability:.3f} "
                  f"(J+{rep.jammer_gain:.3f} {rep.jammer_br_label} / "
                  f"H+{rep.hopper_gain:.3f} {rep.hopper_br_label}) "
                  f"held-out {rep.heldout_exploitability:.3f} "
                  f"meta_denial={rep.meta_value:.3f} "
                  f"|H|={len(game.hoppers)} |J|={len(game.jammers)}")
        if it == n_iters:
            break
        added = False
        if rep.hopper_gain > tol:
            hb = rep.hopper_br
            lab = f"{hb.label}_{it}" if hb.learned else hb.label
            game.add_hopper(Strategy(lab, hb.policy, "hopper", learned=hb.learned))
            added = True
        if rep.jammer_gain > tol:
            jb = rep.jammer_br
            lab = f"{jb.label}_{it}" if jb.learned else jb.label
            game.add_jammer(Strategy(lab, jb.policy, "jammer", learned=jb.learned))
            added = True
        if not added:
            res.converged = True
            break

    sigma_h, sigma_j = solve_zero_sum(game.U)
    res.payoff_matrix = game.U.tolist()
    res.hopper_labels = game.hopper_labels()
    res.jammer_labels = game.jammer_labels()
    res.final_sigma_hopper = sigma_h.tolist()
    res.final_sigma_jammer = sigma_j.tolist()
    res.game = game
    return res

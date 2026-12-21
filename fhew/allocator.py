"""Layer 4: threshold-aware multi-tone power allocation (thesis Section 7).

A single next-channel prediction is not enough to act on: under any real
predictor the mass is spread over several channels, and jamming is a *threshold*
effect -- below a J/S threshold ``tau`` a channel is not denied at all, and power
beyond ``tau`` is wasted. So the action is a power *vector* over channels (a
multi-tone / multiple-frequency jam), and the real question per channel is
whether it is worth paying the power ``c_i`` needed to cross ``tau`` there. That
makes the allocation a knapsack, not a water-filling, problem -- the main change
of Layer 4.

The behaviour the thesis wants falls out of one allocator plus one calibrated
knob ``lambda`` (no operator-selected mode):

    * **Confident prediction** -> a few channels hold the mass, the budget
      denies them fully: *spot* jamming.
    * **Uncertain prediction** -> the mass is spread, the budget denies as many
      channels as it can afford at ``tau``: *barrage*-like.

``lambda`` (the conservatism knob, calibrated online by :class:`CDTController`,
Section 6.3) slides between the two as a *coverage-mass target*: fund channels in
value-density order until they hold a ``lambda`` share of the predictive mass. The
funded set is nested in ``lambda``, so the effect forgone is monotone in it and the
CDT controller has a real lever. This module also carries the **reactive / follower** allocation
(Section 7 and the feasibility map): when the emitter dwells longer than the
reaction latency, jam the *observed* channel directly -- no prediction needed,
whatever kappa says.

On top of ``lambda`` there is an explicit **multiple-transmit-frequency** cap:
``max_tones`` bounds how many channels (tones) the predictive allocator may light
up in one slot. The *active* count is what the mass target needs -- a sharp
prediction reaches ``lambda`` with a single spot tone, an unsure one opens out to
``max_tones`` -- so the tone count scales with confidence and is calibrated to the
loss target. (The earlier fixed linear map :func:`tones_from_confidence` is kept as
the ``tone_rule="kappa"`` ablation.) ``max_tones`` is the operator control ("how
many frequencies may we transmit on at once when we are not sure?"); a real jammer
has a finite number of tone generators, and this is that limit.

Everything here is pure numpy over the predictive distribution and a shared
effect model; the same ``g`` and ``tau`` drive the conformal loss, so the risk
guarantee and the allocation agree (the "one thing to check", Section 15).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fhew.channels import ChannelSet


@dataclass
class EffectModel:
    """The jamming effect function ``g`` and the denial threshold ``tau``.

    ``gain`` is the per-channel power-to-J/S gain (geometry + the hopper's signal
    strength); a channel's cost to cross ``tau`` is ``c_i = tau / gain_i``. The
    effect of placing power ``p`` on a channel is a steep logistic around
    ``tau`` (``sharpness`` controls how step-like), clipped to ``[0, 1]`` -- so
    below ``tau`` the effect is ~0 and at/above it the channel is ~denied. The
    *same* instance is read by the allocator and by the conformal loss, which is
    what keeps the risk guarantee describing the allocation (Section 15).
    """

    channels: ChannelSet
    tau: float = 1.0
    sharpness: float = 8.0
    gain: np.ndarray | None = None
    cost_margin: float = 1.3        # fund a little above tau so crossing ~denies

    def __post_init__(self) -> None:
        M = self.channels.size
        if self.gain is None:
            self.gain = np.ones(M, dtype=np.float64)
        else:
            self.gain = np.asarray(self.gain, dtype=np.float64)
            if self.gain.shape != (M,):
                raise ValueError("gain must have one entry per channel")
        if self.tau <= 0:
            raise ValueError("tau must be positive")

    def costs(self) -> np.ndarray:
        """Power needed to cross ``tau`` (to ~denial) on each channel.

        ``tau`` is the half-effect point; funding ``cost_margin * tau`` of J/S
        places the channel on the denied side of the knee, so a funded channel
        is effectively (not just marginally) jammed.
        """
        return self.cost_margin * self.tau / self.gain

    def effect(self, power: np.ndarray) -> np.ndarray:
        """Per-channel effect ``g(power)`` in ``[0, 1]``."""
        js = np.asarray(power, dtype=np.float64) * self.gain
        return 1.0 / (1.0 + np.exp(-self.sharpness * (js - self.tau) / self.tau))

    def effect_on(self, power: np.ndarray, channel: int) -> float:
        """Realised effect on the channel the adversary actually used."""
        return float(self.effect(power)[int(channel)])


def _effective_mask(channels: ChannelSet) -> np.ndarray:
    mask = np.zeros(channels.size, dtype=bool)
    mask[channels.effective_indices()] = True
    return mask


def predictability(p: np.ndarray, channels: ChannelSet | None = None) -> float:
    """Confidence score ``kappa = 1 - H(p)/log M`` of a predictive vector.

    Matches :meth:`fhew.mixture.FixedShareMixture.predictability` (Section 4.7):
    ``kappa = 1`` means the next channel is pinned down (sharp prediction),
    ``kappa = 0`` means the mass is uniform (we are *not sure* at all). The
    multi-tone cap below reads this to decide how many frequencies to light up.
    """
    p = np.asarray(p, dtype=np.float64)
    s = p.sum()
    if s <= 0:
        return 0.0
    p = p / s
    nz = p[p > 0]
    H = float(-(nz * np.log(nz)).sum())
    M = p.size if channels is None else channels.size
    return float(np.clip(1.0 - H / np.log(M), 0.0, 1.0))


def tones_from_confidence(kappa: float, max_tones: int, *, min_tones: int = 1) -> int:
    """How many transmit frequencies to light up given prediction confidence.

    This is the "multiple transmit frequency" rule: **when we are not too sure
    about the prediction, spread across more frequencies, up to an operator-set
    maximum.** The count grows linearly as confidence falls --

        n = round(min_tones + (max_tones - min_tones) * (1 - kappa))

    so a sharp prediction (``kappa -> 1``) collapses to ``min_tones`` (a single
    spot tone) and a flat one (``kappa -> 0``) opens all ``max_tones`` tones. The
    result is clamped to ``[min_tones, max_tones]``. ``max_tones`` is the knob
    exposed in the controls; raising it lets the system hedge across more
    channels when it is uncertain, at the cost of less power per tone.
    """
    max_tones = max(int(max_tones), int(min_tones))
    kappa = float(np.clip(kappa, 0.0, 1.0))
    n = min_tones + (max_tones - min_tones) * (1.0 - kappa)
    return int(np.clip(round(n), min_tones, max_tones))


def greedy_knapsack(p: np.ndarray, effect: EffectModel, budget: float, *,
                    lam: float = 1.0, channels: ChannelSet | None = None,
                    max_tones: int | None = None) -> np.ndarray:
    """Greedy threshold-aware knapsack allocation (main method, Section 7.2).

    1. Rank channels by value density ``p_i / c_i`` (``c_i`` = cost to cross ``tau``).
    2. Fully fund channels in that order until the **funded share of the
       predictive mass reaches ``lam``** (always at least one channel), the budget
       runs out, or ``max_tones`` channels are lit; a budget remainder is spent
       partially on the last channel reached.

    ``lam`` in ``[0, 1]`` is the conservatism knob of Section 6.3, read as a
    *coverage-mass target*: ``lam = 0`` is a single spot tone on the top channel,
    ``lam = 1`` funds as many channels as the budget and tone cap allow (the
    uncalibrated, spend-everything plan and the default). In between, a sharp
    predictive reaches ``lam`` with one tone and a flat one needs many, so spot vs
    barrage falls out of ``lam`` *and* the predictive. The funded set is a prefix of a
    fixed order, so it is **nested in ``lam``**: per-channel power, hence ``g``, is
    non-decreasing in ``lam`` and the effect forgone ``1 - g_c(x(lam))`` is
    non-increasing for every channel ``c`` -- the monotonicity that makes ``lam`` a
    controllable risk knob for :class:`CDTController` (``docs/theory.md``, Prop. 7).

    (An earlier version flattened the predictive, ``p' = (1-lam) p + lam u``, before
    ranking. With equal costs that is an order-preserving map for every ``lam < 1``,
    so the knob changed nothing, and at ``lam = 1`` every channel tied and a fixed set
    was jammed regardless of the prediction.)

    ``max_tones`` caps the number of channels (transmit frequencies) that may be
    funded in one slot. ``None`` (default) leaves the count bounded only by the
    budget. A finite cap models a jammer with a fixed number of tone generators:
    no more than ``max_tones`` channels are ever lit, and any budget left after the
    cap is reached goes unspent (power beyond ``tau`` on a funded channel is wasted).
    """
    p = np.asarray(p, dtype=np.float64)
    M = p.size
    channels = channels or effect.channels
    costs = effect.costs()
    eff_mask = _effective_mask(channels)
    p_eff = np.where(eff_mask, np.clip(p, 0.0, None), 0.0)
    target = float(np.clip(lam, 0.0, 1.0)) * float(p_eff.sum())

    density = np.where(costs > 0, p_eff / costs, 0.0)
    order = np.argsort(density)[::-1]
    power = np.zeros(M, dtype=np.float64)
    remaining = float(budget)
    cap = M if max_tones is None else max(1, int(max_tones))
    funded, covered = 0, 0.0
    for i in order:
        if remaining <= 0 or p_eff[i] <= 0 or funded >= cap:
            break
        if funded >= 1 and covered >= target - 1e-12:
            break
        pay = min(costs[i], remaining)
        power[i] = pay
        remaining -= pay
        funded += 1
        covered += p_eff[i]
    return power


def tones_for_mass(p: np.ndarray, lam: float, *, max_tones: int | None = None,
                   channels: ChannelSet | None = None) -> int:
    """How many tones the mass target ``lam`` asks for (before the budget binds).

    The smallest number of top-ranked channels whose predictive mass reaches ``lam``
    (at least one, at most ``max_tones``). Equal-cost version of the count
    :func:`greedy_knapsack` funds; reported as the CDT-driven tone count.
    """
    p = np.asarray(p, dtype=np.float64)
    if channels is not None:
        p = np.where(_effective_mask(channels), p, 0.0)
    s = p.sum()
    if s <= 0:
        return 1
    cum = np.cumsum(np.sort(p / s)[::-1])
    k = int(np.searchsorted(cum, float(np.clip(lam, 0.0, 1.0)) - 1e-12, side="left")) + 1
    hi = p.size if max_tones is None else max(1, int(max_tones))
    return int(np.clip(k, 1, hi))


def water_filling(p: np.ndarray, effect: EffectModel, budget: float, *,
                  weighted: bool = False, channels: ChannelSet | None = None) -> np.ndarray:
    """Concave-``g`` water-filling baseline (Section 7.3).

    Allocates proportionally to the predictive (``weighted`` also folds in the
    per-channel gain), ignoring the threshold. It over-spreads below ``tau`` and
    is the baseline the knapsack is meant to beat when the prediction is sharp.
    """
    p = np.asarray(p, dtype=np.float64)
    channels = channels or effect.channels
    eff_mask = _effective_mask(channels)
    w = np.where(eff_mask, p, 0.0)
    if weighted:
        w = w * effect.gain
    s = w.sum()
    if s <= 0:
        w = eff_mask.astype(np.float64)
        s = w.sum()
    return budget * w / s


def equal_power(effect: EffectModel, budget: float, support: np.ndarray | None = None,
                *, channels: ChannelSet | None = None) -> np.ndarray:
    """Equal power across a support set (simple baseline, Section 7.3)."""
    channels = channels or effect.channels
    if support is None:
        support = channels.effective_indices()
    support = np.asarray(support, dtype=np.int64)
    power = np.zeros(channels.size, dtype=np.float64)
    if support.size:
        power[support] = budget / support.size
    return power


def spot(p: np.ndarray, effect: EffectModel, budget: float) -> np.ndarray:
    """Put the whole budget on the single most-likely channel (fixed-spot)."""
    power = np.zeros_like(p, dtype=np.float64)
    power[int(np.argmax(p))] = budget
    return power


def reactive_follower(observed_channel: int, effect: EffectModel, budget: float, *,
                      p: np.ndarray | None = None, lam: float = 1.0,
                      channels: ChannelSet | None = None) -> np.ndarray:
    """Reactive / follower allocation (Section 7, the feasibility floor).

    Jam the channel the emitter is *currently* sitting on: fund it to ``tau``
    first (detect-and-follow, no prediction), then spend any remaining budget via
    the knapsack over the predictive (with mass target ``lam`` over the residual
    mass; ``lam = 1`` spends it all). This is the mode that works whenever the
    reaction latency is shorter than the dwell, and it is the floor against a
    slow keyed hopper that prediction can never beat.
    """
    channels = channels or effect.channels
    costs = effect.costs()
    power = np.zeros(channels.size, dtype=np.float64)
    c = int(observed_channel)
    pay = min(costs[c], float(budget))
    power[c] = pay
    remaining = float(budget) - pay
    if remaining > 1e-12 and p is not None:
        resid = np.asarray(p, dtype=np.float64).copy()
        resid[c] = 0.0                       # already funded
        power = power + greedy_knapsack(resid, effect, remaining, lam=lam, channels=channels)
    return power


def expected_effect(p: np.ndarray, power: np.ndarray, effect: EffectModel) -> float:
    """The allocation objective ``J = sum_i p_i g_i(power_i)`` (expected denial).

    This is the quantity every allocator is trying to maximise and the one the
    exact DP optimises: the predictive-weighted jamming effect, i.e. the expected
    effect on the channel the adversary will actually use (Section 7.5).
    """
    return float(np.dot(np.asarray(p, dtype=np.float64), effect.effect(power)))


def exact_dp(p: np.ndarray, effect: EffectModel, budget: float, *,
             max_tones: int | None = None, grid: int = 120,
             channels: ChannelSet | None = None) -> np.ndarray:
    """Exact optimal allocation on a power grid (the Section 7.3 reference).

    Maximises ``J = sum_i p_i g_i(x_i)`` subject to ``sum_i x_i <= budget`` and, if
    ``max_tones`` is set, at most ``max_tones`` channels lit (``x_i > 0``), with each
    ``x_i`` restricted to multiples of ``budget / grid``. That is a multiple-choice
    knapsack, solved exactly by dynamic programming over (channels, budget units,
    tones used) in ``O(M * grid^2 * max_tones)`` -- milliseconds at ``M = 16``. It is
    exact for the discretised problem and converges to the continuous optimum as
    ``grid`` grows, so it certifies how far the greedy knapsack (and any learned
    head) is from optimal. Unlike the greedy it may fund a channel *partially* or
    *beyond* its crossing cost when the logistic ``g`` makes that worth it.
    """
    p = np.asarray(p, dtype=np.float64)
    channels = channels or effect.channels
    M = p.size
    Q = int(grid)
    unit = float(budget) / Q
    eff_mask = _effective_mask(channels)
    T = M if max_tones is None else max(1, min(int(max_tones), M))
    q = np.arange(Q + 1)
    # value table v[i, q]: effect gained on channel i from q units (q=0 -> unlit)
    js = np.outer(effect.gain, q * unit)                                 # (M, Q+1)
    g = 1.0 / (1.0 + np.exp(-effect.sharpness * (js - effect.tau) / effect.tau))
    v = np.where(eff_mask[:, None], p[:, None] * g, p[:, None] * g[:, :1])
    v = v - v[:, :1]                     # gain over leaving the channel unlit
    NEG = -1e18
    F = np.full((T + 1, Q + 1), NEG)
    F[0, :] = 0.0                        # F[k, b]: best gain with k lit, <= b units
    choice = np.zeros((M, T + 1, Q + 1), dtype=np.int32)
    b_idx = np.arange(Q + 1)[:, None]
    q_idx = np.arange(Q + 1)[None, :]
    valid = q_idx <= b_idx                                                 # (Q+1, Q+1)
    shift = np.where(valid, b_idx - q_idx, 0)
    for i in range(M):
        if not eff_mask[i] or p[i] <= 0:
            continue                     # never worth lighting: choice stays 0
        newF = F.copy()
        vi = v[i]
        for k in range(1, T + 1):
            prev = F[k - 1][shift]                                         # (b, q)
            cand = np.where(valid & (q_idx >= 1), prev + vi[None, :], NEG)
            best_q = np.argmax(cand, axis=1)
            best = cand[np.arange(Q + 1), best_q]
            take = best > newF[k]
            newF[k] = np.where(take, best, newF[k])
            choice[i, k] = np.where(take, best_q, 0)
        F = newF
    # backtrack from the best (k, b)
    k, b = np.unravel_index(int(np.argmax(F)), F.shape)
    power = np.zeros(M, dtype=np.float64)
    for i in range(M - 1, -1, -1):
        qi = int(choice[i, k, b])
        if qi > 0:
            power[i] = qi * unit
            k -= 1
            b -= qi
    return power


# ------------------------------------------------------------- learned head
#: per-channel input features of the MLP allocator head
_MLP_CH_FEATS = 6
#: global (instance-level) features broadcast to every channel
_MLP_GLOBAL_FEATS = 4


def _mlp_features(p: np.ndarray, costs: np.ndarray, budget: float, max_tones: int | None,
                  eff_mask: np.ndarray) -> np.ndarray:
    """Permutation-equivariant per-channel features for one allocation instance."""
    p = np.where(eff_mask, np.asarray(p, dtype=np.float64), 0.0)
    s = p.sum()
    p = p / s if s > 0 else eff_mask / max(1, eff_mask.sum())
    M = p.size
    afford = budget / costs                          # how many times the budget covers c_i
    dens = p * afford
    rank = np.empty(M)
    rank[np.argsort(-dens)] = np.arange(M) / max(1, M - 1)
    cum_cost = np.empty(M)                           # budget used if funded greedily
    order = np.argsort(-dens)
    cum_cost[order] = np.cumsum(costs[order]) / max(budget, 1e-9)
    kappa = predictability(p)
    tones = (M if max_tones is None else max_tones) / M
    ch = np.stack([p * M, np.log(afford + 1e-9), dens, rank, np.minimum(cum_cost, 4.0),
                   eff_mask.astype(np.float64)], axis=1)
    glob = np.array([kappa, np.log(budget / costs.mean() + 1e-9), tones,
                     float(np.sort(p)[::-1][:3].sum())])
    return np.concatenate([ch, np.broadcast_to(glob, (M, _MLP_GLOBAL_FEATS))], axis=1)


class MLPAllocator:
    """A small learned allocator head trained on the simulator's effect model.

    Section 7.3's optional "fast approximation of the knapsack, reported with its
    speedup and its gap to the exact solution". The network is a DeepSets-style
    per-channel MLP (shared weights, so it is permutation-equivariant and works for
    any channel count) with a mean-pooled context, ending in a softmax over the ``M``
    channels plus one *unspent* slot: the output is a split of the budget, so the
    budget constraint holds by construction. It is trained in two stages on random
    instances (predictive sharpness, channel gains, budget and tone cap all drawn at
    random): first by imitation of the exact DP solution (soft-label cross-entropy
    on the budget split), then directly on the effect model's expected denial
    ``J = sum p_i g_i(x_i)``, which is differentiable through the logistic ``g``.
    A tone cap, when set, is enforced at inference by keeping the ``max_tones``
    largest shares (renormalised onto those channels).
    """

    def __init__(self, *, hidden: int = 64, seed: int = 0):
        from fhew import nn
        rng = np.random.default_rng(seed)
        d_in = _MLP_CH_FEATS + _MLP_GLOBAL_FEATS
        self.phi = nn.MLP([d_in, hidden, hidden], rng)
        self.rho = nn.MLP([2 * hidden, hidden, 1], rng)
        self.unspent = nn.MLP([hidden, hidden, 1], rng)
        self.hidden = hidden
        self.info: dict = {}

    # ------------------------------------------------------------------ model
    def _modules(self):
        return [self.phi, self.rho, self.unspent]

    def parameters(self):
        return [p for m in self._modules() for p in m.parameters()]

    def _logits(self, X):
        """``X`` (B, M, d) -> logits over M channels + 1 unspent slot, (B, M+1)."""
        from fhew import nn
        h = nn.relu(self.phi(X))                                         # (B, M, H)
        ctx = h.mean(axis=1, keepdims=True)                               # (B, 1, H)
        B, M, H = h.shape
        hc = nn.concat([h, ctx + nn.Tensor(np.zeros((B, M, H), dtype=nn.DTYPE))], axis=-1)
        ch_logit = self.rho(hc).reshape(B, M)
        un_logit = self.unspent(ctx.reshape(B, H))                         # (B, 1)
        return nn.concat([ch_logit, un_logit], axis=1)

    def shares(self, p, costs, budget, max_tones=None, eff_mask=None) -> np.ndarray:
        from fhew import nn
        M = len(p)
        eff_mask = np.ones(M, dtype=bool) if eff_mask is None else eff_mask
        X = _mlp_features(p, costs, budget, max_tones, eff_mask)[None].astype(nn.DTYPE)
        with nn.no_grad():
            z = self._logits(nn.Tensor(X)).data[0].astype(np.float64)
        z[:M] = np.where(eff_mask, z[:M], -1e30)
        e = np.exp(z - z.max())
        return e / e.sum()

    def __call__(self, p: np.ndarray, effect: EffectModel, budget: float, *,
                 max_tones: int | None = None, channels: ChannelSet | None = None
                 ) -> np.ndarray:
        channels = channels or effect.channels
        eff_mask = _effective_mask(channels)
        M = len(p)
        s = self.shares(p, effect.costs(), budget, max_tones, eff_mask)[:M]
        if max_tones is not None and int(max_tones) < M:
            keep = np.argsort(s)[::-1][:int(max_tones)]
            tot = s.sum()
            s2 = np.zeros(M)
            s2[keep] = s[keep]
            s = s2 * (tot / s2.sum()) if s2.sum() > 0 else s2
        s = np.where(s >= 0.02, s, 0.0)        # drop dust tones (power below ~2%)
        return budget * s

    # ------------------------------------------------------------------ data
    @staticmethod
    def random_instance(rng: np.random.Generator, M: int = 16):
        """A random allocation instance: (p, gain, budget, max_tones)."""
        conc = float(np.exp(rng.uniform(np.log(0.05), np.log(3.0))))
        p = rng.dirichlet(np.full(M, conc))
        gain = np.exp(rng.normal(0.0, 0.35, M))
        budget = float(rng.uniform(0.8, 6.0))
        max_tones = None if rng.random() < 0.4 else int(rng.integers(1, 6))
        return p, gain, budget, max_tones

    def fit(self, *, n_instances: int = 6000, M: int = 16, imitation_steps: int = 1500,
            effect_steps: int = 1500, batch: int = 128, lr: float = 2e-3,
            tau: float = 1.0, sharpness: float = 8.0, cost_margin: float = 1.3,
            grid: int = 60, seed: int = 0) -> dict:
        """Train on random instances: DP imitation, then the effect objective."""
        import time
        from fhew import nn
        rng = np.random.default_rng(seed)
        ch = ChannelSet.of_size(M)
        X, P, Gn, Bud, Tgt, Jdp, Caps = [], [], [], [], [], [], []
        t0 = time.perf_counter()
        for _ in range(n_instances):
            p, gain, budget, mt = self.random_instance(rng, M)
            eff = EffectModel(ch, tau=tau, sharpness=sharpness, gain=gain,
                              cost_margin=cost_margin)
            x_dp = exact_dp(p, eff, budget, max_tones=mt, grid=grid)
            X.append(_mlp_features(p, eff.costs(), budget, mt, np.ones(M, bool)))
            P.append(p)
            Gn.append(gain)
            Bud.append(budget)
            Tgt.append(np.append(x_dp / budget, max(0.0, 1.0 - x_dp.sum() / budget)))
            Jdp.append(expected_effect(p, x_dp, eff))
            Caps.append(M if mt is None else int(mt))
        X = np.asarray(X, dtype=nn.DTYPE)
        P, Gn, Bud = np.asarray(P), np.asarray(Gn), np.asarray(Bud)
        Tgt, Jdp = np.asarray(Tgt, dtype=nn.DTYPE), np.asarray(Jdp)
        data_s = time.perf_counter() - t0
        opt = nn.Adam(self.parameters(), lr=lr)
        hist = {"imitation": [], "effect": []}
        t1 = time.perf_counter()
        for step in range(imitation_steps + effect_steps):
            idx = rng.integers(0, n_instances, size=batch)
            opt.zero_grad()
            logits = self._logits(nn.Tensor(X[idx]))
            if step < imitation_steps:
                loss = -(nn.log_softmax(logits) * nn.Tensor(Tgt[idx])).sum() / float(batch)
                hist["imitation"].append(float(loss.data))
            else:
                share = nn.softmax(logits)[:, :M]                           # (B, M)
                # train under the same tone cap the head applies at inference: keep
                # each instance's top-k shares and rescale them to the same total
                keep = np.ones((batch, M), dtype=nn.DTYPE)
                for r, i in enumerate(idx):
                    k = Caps[i]
                    if k < M:
                        keep[r] = 0.0
                        keep[r, np.argsort(share.data[r])[::-1][:k]] = 1.0
                kept = share * nn.Tensor(keep)
                share = kept * (share.sum(axis=1, keepdims=True)
                                / (kept.sum(axis=1, keepdims=True) + 1e-9))
                js = share * nn.Tensor((Bud[idx][:, None] * Gn[idx]).astype(nn.DTYPE))
                g = nn.sigmoid((js - tau) * (sharpness / tau))
                J = (g * nn.Tensor(P[idx].astype(nn.DTYPE))).sum(axis=1)
                loss = -(J * nn.Tensor((1.0 / np.maximum(Jdp[idx], 1e-3)).astype(nn.DTYPE))
                         ).mean()
                hist["effect"].append(float(loss.data))
            loss.backward()
            opt.step()
        self.info = {"n_instances": n_instances, "data_seconds": data_s,
                     "train_seconds": time.perf_counter() - t1,
                     "imitation_final": float(np.mean(hist["imitation"][-50:]))
                     if hist["imitation"] else None,
                     "effect_final_ratio": float(-np.mean(hist["effect"][-50:]))
                     if hist["effect"] else None,
                     "n_params": int(sum(p.data.size for p in self.parameters()))}
        return self.info

    def state_dict(self) -> dict:
        out = {}
        for name, m in zip(("phi", "rho", "unspent"), self._modules()):
            out.update({f"{name}.{k}": v for k, v in m.state_dict().items()})
        return out

    def load_state_dict(self, sd: dict) -> None:
        for name, m in zip(("phi", "rho", "unspent"), self._modules()):
            pre = f"{name}."
            m.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)})


_MLP_CACHE: dict = {}


def pretrained_mlp_allocator(**fit_kw) -> MLPAllocator:
    """A trained :class:`MLPAllocator`, fitted once per process per config."""
    key = tuple(sorted(fit_kw.items()))
    if key not in _MLP_CACHE:
        m = MLPAllocator(seed=fit_kw.get("seed", 0))
        m.fit(**fit_kw)
        _MLP_CACHE[key] = m
    return _MLP_CACHE[key]


class CDTController:
    """Conformal Decision Theory controller on the conservatism knob ``lambda``
    (thesis Section 6.3).

    Updates ``lambda_{t+1} = clip(lambda_t + eta (L_t - alpha), [lam_min, lam_max])``
    where ``L_t`` in ``[0, 1]`` is the realised *effect forgone* and ``alpha`` the
    target. With the mass-target knapsack ``lambda`` rising lights more tones (more
    barrage) and falling concentrates (more spot); the loss is non-increasing in
    ``lambda`` channel-by-channel.

    **What is guaranteed** (``docs/theory.md``, Proposition 7). Telescoping the
    clipped update gives, for *any* loss sequence,

        (1/T) sum L_t  <=  alpha + (lam_max - lambda_1) / (eta T) + S_T / T,

    where the *saturation term* ``S_T = (1/eta) sum_t (overshoot clipped at
    lam_max)`` is at most ``sum over saturated steps of (L_t - alpha)``. It is zero
    whenever a *safe band* exists (``L_t <= alpha`` for every ``lambda`` within
    ``eta (1 - alpha)`` of ``lam_max``), which recovers the textbook
    ``alpha + O(1/T)``. When the budget cannot reach ``alpha`` even at
    ``lam_max`` -- an unpredictable hopper -- ``lambda`` pins at ``lam_max``, ``S_T``
    grows linearly and the controller *reports* the infeasibility rather than
    silently missing the target: see :meth:`summary`. (Earlier docs claimed
    ``alpha + O(1/T)`` for any sequence; that is false once the clip binds.)
    """

    def __init__(self, alpha: float = 0.2, eta: float = 0.05, *, lam0: float = 0.3,
                 lam_min: float = 0.0, lam_max: float = 1.0):
        self.alpha = float(alpha)
        self.eta = float(eta)
        self.lam = float(np.clip(lam0, lam_min, lam_max))
        self.lam0 = self.lam
        self.lam_min = float(lam_min)
        self.lam_max = float(lam_max)
        self.losses: list[float] = []
        self.lams: list[float] = []          # lambda in force when each loss was booked
        self.clip_top = 0.0                   # sum of overshoot removed at lam_max
        self.clip_bottom = 0.0                # sum of undershoot removed at lam_min
        self.n_saturated = 0                  # steps clipped at lam_max

    def update(self, loss_forgone: float) -> float:
        L = float(np.clip(loss_forgone, 0.0, 1.0))
        self.losses.append(L)
        self.lams.append(self.lam)
        raw = self.lam + self.eta * (L - self.alpha)
        if raw > self.lam_max:
            self.clip_top += raw - self.lam_max
            self.n_saturated += 1
        elif raw < self.lam_min:
            self.clip_bottom += self.lam_min - raw
        self.lam = float(np.clip(raw, self.lam_min, self.lam_max))
        return self.lam

    @property
    def mean_loss(self) -> float:
        return float(np.mean(self.losses)) if self.losses else float("nan")

    def bound(self) -> float:
        """Proposition 7's right-hand side for the losses booked so far."""
        T = len(self.losses)
        if T == 0 or self.eta <= 0:
            return float("nan")
        return (self.alpha + (self.lam_max - self.lam0) / (self.eta * T)
                + self.clip_top / (self.eta * T))

    def summary(self) -> dict:
        """Mean loss vs target, the Prop.-5 bound and its saturation diagnostics."""
        T = len(self.losses)
        if T == 0:
            return {"n_updates": 0}
        return {"n_updates": T, "alpha": self.alpha, "eta": self.eta,
                "mean_loss": self.mean_loss, "bound": self.bound(),
                "saturation_term": self.clip_top / (self.eta * T) if self.eta > 0 else 0.0,
                "frac_saturated": self.n_saturated / T,
                "lam_mean": float(np.mean(self.lams)), "lam_final": self.lam,
                "target_met": bool(self.mean_loss <= self.alpha + 1e-9)}


@dataclass
class AllocationStep:
    """One slot's allocation output."""

    power: np.ndarray
    mode: str                  # 'predictive' | 'reactive'
    lam: float
    effect_on_true: float      # realised jamming effect on the true next channel
    loss_forgone: float        # 1 - effect_on_true, in [0, 1]
    n_tones: int = 0           # transmit frequencies actually lit this slot
    kappa: float = float("nan")  # prediction confidence of the predictive


class AllocationController:
    """Picks the allocation mode and drives the CDT knob (Sections 6.3 / 7).

    Mode selection is the explicit second weapon of Section 7: if the emitter
    has dwelt longer than the reaction latency, use reactive / follower jamming
    on the observed channel *regardless of kappa*; otherwise allocate from the
    predictive with the greedy knapsack, with ``lambda`` (the coverage-mass target)
    deciding spot vs barrage. The controller is online: once the realised channel
    of the slot is known (:meth:`book`, from a clean *observed* label in the duel;
    :meth:`step` for a fixed-tape run) it books the effect-forgone loss of the
    power it committed and steps ``lambda``.

    ``tone_rule`` picks how many transmit frequencies the knapsack may light:

    * ``"cdt"`` (default) -- as many as the calibrated mass target ``lambda`` needs,
      capped by the hardware limit ``max_tones``. Sharp predictive -> one tone; flat
      -> up to ``max_tones``; the threshold is calibrated online to the loss target.
    * ``"kappa"`` -- the earlier fixed rule: ``lambda`` pinned at 1 and the count
      capped by :func:`tones_from_confidence` (a linear map of ``kappa``), not
      calibrated to any loss target. Kept as the ablation.
    """

    def __init__(self, effect: EffectModel, budget: float, *,
                 reaction_latency: float = 1.0, cdt: CDTController | None = None,
                 allocator: str = "greedy_knapsack", max_tones: int | None = None,
                 tone_rule: str = "cdt"):
        if tone_rule not in ("cdt", "kappa"):
            raise ValueError("tone_rule must be 'cdt' or 'kappa'")
        self.effect = effect
        self.channels = effect.channels
        self.budget = float(budget)
        self.reaction_latency = float(reaction_latency)
        self.cdt = cdt or CDTController()
        self.allocator = allocator
        self.tone_rule = tone_rule
        # Maximum number of transmit frequencies (tones) the predictive allocator
        # may light up in one slot (the hardware limit). ``None`` leaves the count
        # budget-bounded. Under ``tone_rule="cdt"`` the active count is what the
        # calibrated mass target needs (sharp -> 1 tone, unsure -> up to the cap);
        # under ``"kappa"`` it is :func:`tones_from_confidence`.
        self.max_tones = None if max_tones is None else max(1, int(max_tones))
        self.last_n_tones = 0
        self.last_kappa = float("nan")
        self._mlp: MLPAllocator | None = None

    def allocate(self, p: np.ndarray, *, observed_channel: int | None = None,
                 dwell_estimate: float = 1.0, current_run: int = 0) -> tuple[np.ndarray, str]:
        """Return ``(power_vector, mode)`` for this slot's action.

        Reactive / follower mode is chosen when the emitter's estimated dwell
        exceeds the reaction latency (the feasibility condition, independent of
        kappa) and a current channel has been observed to follow.

        In predictive mode the number of frequencies lit is set by ``tone_rule``
        (class docstring): a confident prediction concentrates to a single tone, an
        unsure one spreads across up to ``max_tones`` tones.
        """
        self.last_kappa = predictability(p, self.channels)
        reactive = (observed_channel is not None
                    and dwell_estimate > self.reaction_latency
                    and current_run >= self.reaction_latency)
        if reactive:
            power = reactive_follower(observed_channel, self.effect, self.budget,
                                      p=p, lam=self.cdt.lam, channels=self.channels)
            self.last_n_tones = int((power > 1e-12).sum())
            return power, "reactive"
        if self.allocator == "water_filling":
            power = water_filling(p, self.effect, self.budget, channels=self.channels)
        elif self.allocator == "weighted_water_filling":
            power = water_filling(p, self.effect, self.budget, weighted=True,
                                  channels=self.channels)
        elif self.allocator == "equal":
            power = equal_power(self.effect, self.budget, channels=self.channels)
        elif self.allocator == "spot":
            power = spot(p, self.effect, self.budget)
        elif self.allocator in ("exact_dp", "mlp"):
            cap = (None if self.max_tones is None
                   else tones_from_confidence(self.last_kappa, self.max_tones))
            if self.allocator == "exact_dp":
                power = exact_dp(p, self.effect, self.budget, max_tones=cap,
                                 channels=self.channels)
            else:
                if self._mlp is None:
                    self._mlp = pretrained_mlp_allocator()
                power = self._mlp(p, self.effect, self.budget, max_tones=cap,
                                  channels=self.channels)
        elif self.tone_rule == "kappa":
            cap = (None if self.max_tones is None
                   else tones_from_confidence(self.last_kappa, self.max_tones))
            power = greedy_knapsack(p, self.effect, self.budget, lam=1.0,
                                    channels=self.channels, max_tones=cap)
        else:
            power = greedy_knapsack(p, self.effect, self.budget, lam=self.cdt.lam,
                                    channels=self.channels, max_tones=self.max_tones)
        self.last_n_tones = int((power > 1e-12).sum())
        return power, "predictive"

    def book(self, power: np.ndarray, realised_channel: int) -> float:
        """Book the effect forgone by ``power`` on ``realised_channel``; step ``lambda``.

        In an engagement ``realised_channel`` is the clean *observed* label of the
        slot the power was committed for (erasure feedback: call only on a single
        detection), so no ground truth enters the controller.
        """
        loss = 1.0 - self.effect.effect_on(power, int(realised_channel))
        self.cdt.update(loss)
        return loss

    def step(self, p: np.ndarray, true_next: int | None, *, observed_channel: int | None = None,
             dwell_estimate: float = 1.0, current_run: int = 0) -> AllocationStep:
        """Allocate, score against the revealed next channel, and update lambda.

        The fixed-tape convenience used by ``exp16``: allocate and book in one call.
        ``true_next`` is the label the loss is booked against; pass ``None`` to score
        the slot without stepping ``lambda`` (an erased slot).
        """
        power, mode = self.allocate(p, observed_channel=observed_channel,
                                    dwell_estimate=dwell_estimate, current_run=current_run)
        if true_next is None:
            return AllocationStep(power=power, mode=mode, lam=self.cdt.lam,
                                  effect_on_true=float("nan"), loss_forgone=float("nan"),
                                  n_tones=self.last_n_tones, kappa=self.last_kappa)
        eff = self.effect.effect_on(power, int(true_next))
        loss = 1.0 - eff
        self.cdt.update(loss)
        return AllocationStep(power=power, mode=mode, lam=self.cdt.lam,
                              effect_on_true=eff, loss_forgone=loss,
                              n_tones=self.last_n_tones, kappa=self.last_kappa)

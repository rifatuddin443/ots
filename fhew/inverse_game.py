"""Inverse game: recover the adversary's latent utility / cost from its observed play (B8).

Identifying the emitter's *learning rule* (:mod:`fhew.learners`) says *how* it updates;
this module recovers *what it is optimising* -- the latent weights it places on avoiding
jamming, on throughput / stickiness, and on reconnaissance preference -- from its observed
hops alone, with finite-sample guarantees. It is the rigorous, inverse-game form of
adversary characterisation: given play, recover the objective.

Forward model. Each slot the emitter faces a per-channel feature matrix ``Phi_t`` (row ``i``
= attributes of channel ``i``: minus its sensed jam exposure, its stickiness to the
nominal plan, its reconnaissance prior, ...). It plays an **entropy-regularised best
response** to the linear utility ``U_theta(p) = <theta, Phi_t^T p> + tau H(p)`` -- the
quantal / logit response ``p_t = softmax(Phi_t theta / tau)``. The latent ``theta >= 0`` is
what we recover.

Three recovery routes, matching the B8 brief:

* **Quantal-response MLE** (:func:`recover_qre_mle`). The convex inverse: minimise the
  negative log-likelihood of the observed hops, a multinomial logistic regression in
  ``theta``. Globally optimal, with the finite-sample guarantee below.
* **Monotone inverse variational inequality** (:func:`recover_monotone_ivi`). The general
  equilibrium form with a quadratic channel-interaction term ``-1/2 p^T Q p`` (the emitter
  dislikes correlated channels -- a spreading preference). The observed play solves a VI
  whose operator ``F(p) = -Phi theta + Q p + tau(1+log p)`` must be **monotone** for the VI
  to be well-posed, i.e. ``Q`` positive semidefinite -- a **linear matrix inequality**.
  Recovering ``(theta, Q)`` by minimising the VI residual subject to the LMI is a
  semidefinite program; we solve it by projected gradient onto the PSD cone (no external
  SDP solver).
* **Receding-horizon Tikhonov** (:func:`recover_receding_horizon`). Solve on a sliding
  window with a Tikhonov tie ``mu ||theta - theta_prev||^2`` to the previous estimate, so
  a *drifting* objective is tracked stably rather than fit globally.

Guarantee. :func:`rademacher_bound` is the generalisation bound for the logit class: with
probability ``1-delta`` the population log-loss of a recovered ``theta`` exceeds its
empirical log-loss by at most ``2 L R B sqrt(2 ln M / n) + (L R B + log M) sqrt(ln(1/delta)/(2n))``
(``R`` the feature radius, ``B`` the ``||theta||`` bound, ``L`` the logit Lipschitz
constant), so recovery from ``n`` observed slots predicts future play to within a bound that
shrinks like ``1/sqrt(n)``. ``exp40`` checks held-out log-loss against it.

Pure numpy + scipy; CPU, seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fhew.channels import ChannelSet
from fhew.evasion import JammingFeedback
from fhew.generators import Generator


# ------------------------------------------------------------------ utilities
def softmax_rows(S: np.ndarray, axis: int = -1) -> np.ndarray:
    z = S - np.max(S, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def logit_probs(Phi: np.ndarray, theta: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """``p = softmax(Phi theta / tau)`` for one slot (``Phi`` is ``M x d``)."""
    return softmax_rows(Phi @ theta / tau)


# ------------------------------------------------------ quantal-response MLE
def _nll_and_grad(theta, Phi_list, actions, tau, l2):
    nll = 0.0
    grad = np.zeros_like(theta)
    for Phi, a in zip(Phi_list, actions):
        s = Phi @ theta / tau
        s -= s.max()
        p = np.exp(s)
        p /= p.sum()
        nll -= float(s[a] - np.log(np.exp(s).sum()))
        grad -= (Phi[a] - p @ Phi) / tau
    nll += 0.5 * l2 * float(theta @ theta)
    grad += l2 * theta
    return nll, grad


def recover_qre_mle(Phi_list, actions, *, tau: float = 1.0, l2: float = 1e-3,
                    nonneg: bool = True, theta0=None, maxiter: int = 500) -> np.ndarray:
    """Recover ``theta`` by the convex quantal-response MLE (multinomial logistic).

    ``Phi_list`` is a list of ``(M, d)`` feature matrices, ``actions`` the observed channel
    per slot. ``nonneg`` constrains the weights to be non-negative (utility weights are
    costs / benefits with known sign). Globally optimal (the objective is convex).
    """
    from scipy.optimize import minimize

    d = Phi_list[0].shape[1]
    x0 = np.zeros(d) if theta0 is None else np.asarray(theta0, dtype=float)
    bounds = [(0.0, None)] * d if nonneg else None
    res = minimize(lambda th: _nll_and_grad(th, Phi_list, actions, tau, l2), x0,
                   jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": maxiter})
    return res.x


# ---------------------------------------------------- monotone inverse VI / SDP
def project_psd(Q: np.ndarray) -> np.ndarray:
    """Euclidean projection of a symmetric matrix onto the PSD cone (eigenvalue clip)."""
    Q = 0.5 * (Q + Q.T)
    w, V = np.linalg.eigh(Q)
    return (V * np.maximum(w, 0.0)) @ V.T


def vi_residual(Phi: np.ndarray, p: np.ndarray, theta: np.ndarray, Q: np.ndarray,
                tau: float) -> np.ndarray:
    """VI operator residual at an interior simplex solution.

    ``F(p) = -Phi theta + Q p + tau (1 + log p)``; at a regularised best response ``F(p)`` is
    constant across channels (equal to the simplex multiplier), so the residual is
    ``F(p) - mean(F(p))``. Zero residual means ``p`` exactly solves the VI for ``(theta, Q)``.
    """
    F = -Phi @ theta + Q @ p + tau * (1.0 + np.log(np.clip(p, 1e-12, None)))
    return F - F.mean()


def recover_monotone_ivi(Phi_list, p_list, *, tau: float = 1.0, lr: float = 0.05,
                         iters: int = 400, l2: float = 1e-3, theta0=None, Q0=None,
                         nonneg: bool = True, seed: int = 0):
    """Recover ``(theta, Q)`` by minimising the VI residual subject to the LMI ``Q >= 0``.

    Projected-gradient semidefinite program: gradient steps on
    ``sum_t ||vi_residual(Phi_t, p_t; theta, Q)||^2 + l2(||theta||^2 + ||Q||_F^2)`` with ``Q``
    projected onto the PSD cone each step (and ``theta`` onto the non-negative orthant when
    ``nonneg``). ``p_list`` is the observed (or empirical) play per slot. Returns
    ``(theta, Q, info)``; the LMI makes the recovered game monotone, so its forward VI has a
    unique solution.
    """
    d = Phi_list[0].shape[1]
    M = Phi_list[0].shape[0]
    theta = np.zeros(d) if theta0 is None else np.asarray(theta0, float).copy()
    Q = np.zeros((M, M)) if Q0 is None else project_psd(np.asarray(Q0, float))
    hist = []
    for it in range(iters):
        g_theta = l2 * theta
        g_Q = l2 * Q
        loss = 0.0
        for Phi, p in zip(Phi_list, p_list):
            r = vi_residual(Phi, p, theta, Q, tau)
            loss += float(r @ r)
            # d r / d theta = -(Phi - mean(Phi)) ;  d r / d Q = (p - mean) outer contributions
            Phi_c = Phi - Phi.mean(axis=0, keepdims=True)
            g_theta += 2.0 * (-(Phi_c.T @ r))
            Qp = np.outer(r, p)
            g_Q += 2.0 * (Qp - Qp.mean(axis=0, keepdims=True))
        theta = theta - lr * g_theta / len(Phi_list)
        Q = Q - lr * g_Q / len(Phi_list)
        if nonneg:
            theta = np.maximum(theta, 0.0)
        Q = project_psd(Q)                          # the LMI projection
        hist.append(loss / len(Phi_list))
    return theta, Q, {"residual": hist[-1], "residual_curve": hist[::max(1, iters // 50)],
                      "psd_eigmin": float(np.linalg.eigvalsh(Q).min())}


# ------------------------------------------------------ receding-horizon Tikhonov
def recover_receding_horizon(Phi_list, actions, *, window: int = 40, tau: float = 1.0,
                             l2: float = 1e-3, tikhonov: float = 1.0, nonneg: bool = True):
    """Track a drifting ``theta`` by solving on a sliding window with a Tikhonov tie.

    At each step ``t >= window`` solve the QRE MLE over the last ``window`` slots with an
    extra ``tikhonov/2 ||theta - theta_prev||^2`` anchoring to the previous estimate (warm
    start), so the estimate follows a slowly changing objective instead of jumping.
    Returns the list of ``(t, theta_t)``.
    """
    from scipy.optimize import minimize

    d = Phi_list[0].shape[1]
    theta_prev = np.zeros(d)
    out = []
    bounds = [(0.0, None)] * d if nonneg else None
    for t in range(window, len(Phi_list) + 1):
        Phi_w = Phi_list[t - window:t]
        act_w = actions[t - window:t]

        def obj(th):
            nll, g = _nll_and_grad(th, Phi_w, act_w, tau, l2)
            nll += 0.5 * tikhonov * float((th - theta_prev) @ (th - theta_prev))
            g += tikhonov * (th - theta_prev)
            return nll, g

        res = minimize(obj, theta_prev, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 200})
        theta_prev = res.x
        out.append((t - 1, res.x.copy()))
    return out


# ------------------------------------------------------------- guarantee
def mean_logloss(Phi_list, actions, theta, tau: float = 1.0) -> float:
    """Mean per-slot negative log-likelihood of ``actions`` under the logit model."""
    tot = 0.0
    for Phi, a in zip(Phi_list, actions):
        p = logit_probs(Phi, theta, tau)
        tot -= float(np.log(max(p[a], 1e-300)))
    return tot / max(len(actions), 1)


def rademacher_bound(Phi_list, theta, *, delta: float = 0.05, tau: float = 1.0,
                     theta_radius: float | None = None) -> dict:
    """Generalisation bound for the logit class (B8's finite-sample guarantee).

    With probability ``1 - delta``, the population mean log-loss exceeds the empirical mean
    log-loss by at most the Rademacher term plus a McDiarmid confidence term. The logit
    log-loss is ``L``-Lipschitz in the score with ``L = 1``; the score class
    ``{x -> <theta, x> : ||theta|| <= B}`` over features of radius ``R`` has empirical
    Rademacher complexity ``<= B R / sqrt(n)``; the log-loss is bounded by
    ``b = L R B + log M``. Returns the bound and its pieces.
    """
    M = Phi_list[0].shape[0]
    n = len(Phi_list)
    R = max(float(np.linalg.norm(Phi, axis=1).max()) for Phi in Phi_list)
    B = float(np.linalg.norm(theta)) if theta_radius is None else float(theta_radius)
    L = 1.0 / tau
    rad = 2.0 * L * R * B / np.sqrt(n)
    b = L * R * B + np.log(M)
    conf = b * np.sqrt(np.log(1.0 / delta) / (2.0 * n))
    return {"rademacher": float(rad), "confidence": float(conf),
            "gap_bound": float(rad + conf), "feature_radius": R, "theta_norm": B, "n": n}


# ------------------------------------------------------- forward emitter (truth)
class QuantalResponseEmitter(Generator):
    """Truth-side emitter that plays the entropy-regularised best response to a latent utility.

    Each slot it builds the feature matrix from the engagement state (sensed jam exposure,
    stickiness to its last channel, a fixed reconnaissance prior) and samples
    ``c ~ softmax(Phi theta_true / tau)``. Recovering ``theta_true`` from its hops is the
    inverse game. Reacts to :class:`~fhew.evasion.JammingFeedback` through the jam-exposure
    feature, so a reactive jammer makes the weights identifiable (varied play).
    """

    name = "quantal_emitter"

    def __init__(self, n_channels: int, *, theta: np.ndarray, tau: float = 1.0,
                 memory: float = 0.6, recon_prior: np.ndarray | None = None, seed: int = 0):
        super().__init__(n_channels)
        self.theta = np.asarray(theta, dtype=float)
        self.tau = float(tau)
        self.memory = float(memory)
        self._ch = ChannelSet.of_size(n_channels)
        self._mask = np.zeros(n_channels, dtype=bool)
        self._mask[self._ch.effective_indices()] = True
        if recon_prior is not None:
            self.recon = np.asarray(recon_prior, float)
        else:
            # a non-uniform reconnaissance preference (a Gaussian bump over a sub-band),
            # so this feature varies across channels and its weight is identifiable (a
            # flat prior is a constant in the softmax and cancels).
            idx = np.arange(n_channels)
            self.recon = np.exp(-0.5 * ((idx - n_channels * 0.35) / (n_channels * 0.12)) ** 2)
            self.recon = self.recon / self.recon.max()
        self._seed = int(seed)
        self.reset()

    @classmethod
    def create(cls, n_channels, rng=None, theta=(1.5, 0.8, 0.5), tau: float = 1.0,
               seed=None, **kw):
        rng = rng or np.random.default_rng()
        if seed is None:
            seed = int(rng.integers(0, 2 ** 31 - 1))
        return cls(n_channels, theta=np.asarray(theta, float), tau=tau, seed=seed, **kw)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self.hot = np.zeros(self.n_channels)       # sensed jam exposure (EWMA)
        self._last = None

    def features(self) -> np.ndarray:
        """The ``M x 3`` feature matrix: [avoid jam, stickiness, recon prior]."""
        avoid = -self.hot
        stick = np.zeros(self.n_channels)
        if self._last is not None:
            stick[self._last] = 1.0
        Phi = np.stack([avoid, stick, self.recon], axis=1)
        Phi[~self._mask] = -1e9                      # mask ineffective channels out
        return Phi

    def distribution(self) -> np.ndarray:
        return logit_probs(self.features(), self.theta, self.tau)

    def observe(self, feedback: JammingFeedback | None) -> None:
        """Fold jamming feedback into the sensed-exposure feature (before acting)."""
        if feedback is None:
            return
        if feedback.jammed_mask is not None:
            self.hot = (1 - self.memory) * self.hot + self.memory * np.asarray(
                feedback.jammed_mask, dtype=float)
        elif self._last is not None:
            self.hot *= (1 - self.memory)
            self.hot[self._last] += self.memory * float(feedback.effect_on_self)

    def act(self) -> int:
        """Sample the next channel from the current quantal-response distribution."""
        c = int(self._rng.choice(self.n_channels, p=self.distribution()))
        self._last = c
        return c

    def next_channel(self, feedback: JammingFeedback | None = None) -> int:
        self.observe(feedback)
        return self.act()

    def describe(self) -> dict:
        return {"name": self.name, "theta": self.theta.tolist(), "tau": self.tau}


@dataclass
class InverseGameTrace:
    """Features, observed play distributions and realised hops from one engagement."""

    Phi: list = field(default_factory=list)       # per-slot M x d feature matrices
    p_true: list = field(default_factory=list)    # the emitter's own play distribution
    actions: list = field(default_factory=list)   # realised (sensed) channel per slot
    clean: list = field(default_factory=list)     # was the slot a clean single detection?


def collect_inverse_game_trace(emitter: QuantalResponseEmitter, jammer, sensor,
                               channels: ChannelSet, effect, rng, *, window: int = 160,
                               feedback_mode: str = "spectrum") -> InverseGameTrace:
    """Run a closed loop and record the features, play and observed hops for recovery.

    The jammer excites the emitter (so its play varies and the weights are identifiable);
    the features are built from the *same* engagement state the emitter uses, which an EW
    node reconstructs from the observed jammed band and the observed hops.
    """
    emitter.reset()
    jammer.reset()
    tr = InverseGameTrace()
    power = np.zeros(channels.size)
    fb = None
    for t in range(window):
        emitter.observe(fb)                       # fold in the previous slot's jamming
        Phi = emitter.features()                  # the features that drive THIS hop
        p = emitter.distribution()
        c = emitter.act()                         # sample c_t from exactly those features
        tr.Phi.append(Phi)
        tr.p_true.append(p)
        eff = float(effect.effect_on(power, c))
        obs = sensor.observe([c], channels, rng, start_slot=t)[0]
        clean = obs.detections[0].channel if len(obs.detections) == 1 else None
        tr.clean.append(clean is not None)
        tr.actions.append(clean if clean is not None else c)
        power = np.asarray(jammer.plan(obs, rng), dtype=float)
        mask = (power > 1e-12) if feedback_mode == "spectrum" else None
        fb = JammingFeedback(slot=t, effect_on_self=eff, denied=eff >= 0.5, jammed_mask=mask)
    return tr


def clean_subset(tr: "InverseGameTrace"):
    """The (features, actions) of the clean single-detection slots only (erasure-safe)."""
    Phi = [p for p, ok in zip(tr.Phi, tr.clean) if ok]
    act = [a for a, ok in zip(tr.actions, tr.clean) if ok]
    return Phi, act

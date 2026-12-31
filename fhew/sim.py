"""The FH-EW gym core: episodes and the end-to-end slot loop.

This module merges what used to be the fhew/sim/ subpackage; the public
names are unchanged, so `from fhew.sim import X` still works.
"""

from __future__ import annotations

# ---- merged from fhew/sim/episode.py ----
from dataclasses import dataclass, field

import numpy as np

from fhew.align import AlignmentModel
from fhew.channels import ChannelSet
from fhew.generators import Generator, make_generator
from fhew.sensor import Observation, SensorModel

UNKNOWN_LABEL = "unknown"


@dataclass(frozen=True)
class JitterModel:
    """Dwell-time jitter: the emitter's hop clock drifts against the sensor's slot clock.

    Every hop lasts a random dwell with mean one slot and standard deviation
    ``sigma`` (a Gamma law, so dwells are positive); hop boundaries accumulate, and
    slot ``j`` samples whichever hop is on air at time ``j``. Early and late hops
    therefore appear as

    * a **duplicate-detection slot** (an insertion): a long dwell spans two samples,
      so the same hop is seen twice, and
    * a **dropped hop** (a deletion): a short dwell falls between two samples, so one
      hop is never seen and every later hop shifts by one slot.

    The timing error is a random walk, so the offset between hop index and slot
    index drifts; ``phase_max`` adds the unknown start phase (the observer joins the
    emitter ``0..phase_max`` hops into its sequence, at a random point in a dwell).
    ``sigma`` is the jitter-strength knob; ``sigma = 0`` with ``phase_max = 0`` is the
    clean slot-synchronous path.
    """

    sigma: float = 0.0
    phase_max: int = 0

    def __post_init__(self) -> None:
        if self.sigma < 0.0:
            raise ValueError("sigma must be >= 0")
        if self.phase_max < 0:
            raise ValueError("phase_max must be >= 0")

    @property
    def is_clean(self) -> bool:
        return self.sigma <= 0.0 and self.phase_max == 0

    def hop_indices(self, n_slots: int, rng: np.random.Generator) -> np.ndarray:
        """Generator hop index shown in each of ``n_slots`` consecutive slots."""
        phase = int(rng.integers(0, self.phase_max + 1)) if self.phase_max else 0
        if self.sigma <= 0.0:
            return phase + np.arange(n_slots, dtype=np.int64)
        shape, scale = 1.0 / self.sigma ** 2, self.sigma ** 2     # mean 1, std sigma
        u = float(rng.random())                 # fraction of the first dwell already elapsed
        ends: list[float] = []
        t_end = None
        while t_end is None or t_end <= n_slots:
            dwell = rng.gamma(shape, scale, size=n_slots + 16)
            if t_end is None:
                dwell[0] *= (1.0 - u)           # the hop on air at slot 0 is part-way through
                t_end = 0.0
            cum = t_end + np.cumsum(dwell)
            ends.extend(cum.tolist())
            t_end = float(cum[-1])
        # slot j sits in hop (phase + number of hop-ends at or before j)
        return phase + np.searchsorted(np.asarray(ends), np.arange(n_slots), side="right")

    def nominal_alignment(self, band: int = 6, *, n_mc: int = 40000, seed: int = 0,
                          min_prob: float = 1e-3) -> AlignmentModel:
        """The lattice transition law this jitter induces, estimated by simulation.

        Like ``P_d`` / ``P_fa`` the jitter strength is a reconnaissance parameter the
        analyst is given, not something read off the truth of one episode. The
        increments of the hop index are not independent (the timing error has memory),
        so this first-order law is an *approximation* of the generating process: the
        aligned bank is deliberately run mismatched.
        """
        phase_max = min(self.phase_max, band)
        if self.sigma <= 0.0:
            return AlignmentModel(kernel=((0, 1.0),), band=band, phase_max=phase_max)
        idx = self.__class__(sigma=self.sigma).hop_indices(n_mc, np.random.default_rng(seed))
        shifts, counts = np.unique(np.diff(idx) - 1, return_counts=True)
        probs = counts / counts.sum()
        kernel = tuple((int(s), float(p)) for s, p in zip(shifts, probs) if p >= min_prob)
        return AlignmentModel(kernel=kernel, band=band, phase_max=phase_max)


@dataclass
class Episode:
    true_label: str                     # the generator family that produced it
    true_channels: np.ndarray           # hidden ground-truth channel sequence
    observations: list[Observation]     # the lossy stream (all the bank sees)
    window: int
    channels: ChannelSet
    p_d: float
    p_fa: float
    seed: int
    gen_params: dict = field(default_factory=dict)
    target_label: str = ""              # what a correct system should output
    # --- jitter bookkeeping (None on the clean slot-synchronous path) ---
    # With jitter, ``true_channels`` is what is on air in each slot (so next-channel
    # scoring is unchanged); the generator's own hop sequence and the true alignment
    # are kept here for diagnostics only -- the bank never sees them.
    hop_index: np.ndarray | None = None          # generator hop index shown in each slot
    generator_channels: np.ndarray | None = None  # the generator's own sequence

    @property
    def drift(self) -> np.ndarray | None:
        """True hop-index minus slot-index per slot (``None`` when clean)."""
        if self.hop_index is None:
            return None
        return self.hop_index - np.arange(len(self.hop_index))

    def set_target(self, in_bank_labels: set[str]) -> "Episode":
        self.target_label = self.true_label if self.true_label in in_bank_labels else UNKNOWN_LABEL
        return self


def make_episode(
    gen_name: str,
    channels: ChannelSet,
    sensor: SensorModel,
    window: int,
    rng: np.random.Generator,
    *,
    gen_params: dict | None = None,
    seed: int | None = None,
    label: str | None = None,
    jitter: JitterModel | None = None,
    hop_index: np.ndarray | None = None,
) -> Episode:
    """Draw a generator, run it for ``window`` slots, and sense it.

    By default the emitter is slot-synchronous (slot ``j`` shows hop ``j``). Pass a
    :class:`JitterModel` for dwell jitter and an unknown start phase, or an explicit
    ``hop_index`` (the hop shown in each slot) to impose a fixed insertion/deletion
    pattern. A clean ``JitterModel`` is the default path, draw for draw.
    """
    gen_params = dict(gen_params or {})
    g: Generator = make_generator(gen_name, channels.size, rng=rng, **gen_params)
    own = None
    if hop_index is None and (jitter is None or jitter.is_clean):
        true = g.sequence(window)
    else:
        if hop_index is None:
            hop_index = jitter.hop_indices(window, rng)
        hop_index = np.asarray(hop_index, dtype=np.int64)
        if hop_index.shape != (window,) or hop_index.min() < 0:
            raise ValueError("hop_index must be a non-negative array of length `window`")
        own = g.sequence(int(hop_index.max()) + 1)
        true = own[hop_index]
    obs = sensor.observe(true, channels, rng)
    return Episode(
        true_label=label or gen_name,
        true_channels=true,
        observations=obs,
        window=window,
        channels=channels,
        p_d=sensor.p_d,
        p_fa=sensor.p_fa,
        seed=int(seed) if seed is not None else -1,
        gen_params=gen_params,
        hop_index=hop_index if own is not None else None,
        generator_channels=own,
    )

# ---- merged from fhew/sim/engine.py ----
from dataclasses import dataclass, field

import numpy as np

from fhew.baselines import FixedLengthTest
from fhew.baselines import LearnedClassifier
from fhew.baselines import PairwiseSPRT
from fhew.experts import UNKNOWN_LABEL, HypothesisBank
from fhew.logging_utils import RunLogger


@dataclass
class EpisodeResult:
    method: str
    true_label: str
    target_label: str
    decision_label: str            # label used for accuracy (declared, else MAP at window end)
    declared: bool                 # did the stop rule fire before the window ended?
    tau_stop: int                  # slot of declaration, else the window length
    correct: bool                  # decision_label == target_label
    false_id: bool                 # named a specific *wrong* generator
    kappa_final: float = 0.0
    posterior_final: dict = field(default_factory=dict)
    nexthop_logloss: float = float("nan")
    nexthop_top1: float = float("nan")
    nexthop_top3: float = float("nan")
    per_slot: list = field(default_factory=list)


def decide_outcome(method: str, episode: Episode, decision_label: str, declared: bool,
                   tau_stop: int, **extra) -> EpisodeResult:
    target = episode.target_label
    correct = decision_label == target
    false_id = (decision_label != target) and (decision_label != UNKNOWN_LABEL)
    return EpisodeResult(
        method=method, true_label=episode.true_label, target_label=target,
        decision_label=decision_label, declared=declared,
        tau_stop=tau_stop, correct=correct, false_id=false_id, **extra,
    )


def _nexthop_eval(p_hat: np.ndarray, true_next: int) -> tuple[float, bool, bool]:
    ll = -float(np.log(max(float(p_hat[true_next]), 1e-12)))
    order = np.argsort(p_hat)[::-1]
    return ll, bool(true_next == order[0]), bool(true_next in order[:3])


# --------------------------------------------------------------------- the bank
def run_bank(bank: HypothesisBank, episode: Episode, *, stop_early: bool = True,
             record_perslot: bool = False, logger: RunLogger | None = None,
             eval_nexthop: bool = True) -> EpisodeResult:
    bank.reset()
    true = episode.true_channels
    window = episode.window
    ll, t1, t3 = [], [], []
    per_slot: list[dict] = []
    declared_label = None
    tau = None

    for t, o in enumerate(episode.observations):
        bank.update(o)
        if eval_nexthop and t < window - 1:
            p_hat = bank.predict()
            a, b, c = _nexthop_eval(p_hat, int(true[t + 1]))
            ll.append(a); t1.append(b); t3.append(c)
        if record_perslot or logger is not None:
            out = bank.output()
            rec = {
                "slot": t + 1, "method": bank.label,
                "true_label": episode.true_label,
                "posterior": {lab: float(p) for lab, p in zip(out.labels, out.posterior)},
                "kappa": out.kappa, "stop_score": out.stop_score,
                "declared": out.declared, "declared_label": out.declared_label,
            }
            if record_perslot:
                per_slot.append(rec)
            if logger is not None:
                logger.log(rec)
        if bank.declared and declared_label is None:
            declared_label = bank.declared_identity()
            tau = bank.tau_stop
            if stop_early:
                break

    out = bank.output()
    declared = declared_label is not None
    if declared:
        decision_label = declared_label
        tau_stop = int(tau)
    else:
        top = out.top_index
        decision_label = UNKNOWN_LABEL if top == 0 else out.labels[top]
        tau_stop = window
    return decide_outcome(
        bank.label, episode, decision_label, declared, tau_stop,
        kappa_final=out.kappa,
        posterior_final={lab: float(p) for lab, p in zip(out.labels, out.posterior)},
        nexthop_logloss=float(np.mean(ll)) if ll else float("nan"),
        nexthop_top1=float(np.mean(t1)) if t1 else float("nan"),
        nexthop_top3=float(np.mean(t3)) if t3 else float("nan"),
        per_slot=per_slot,
    )


# ------------------------------------------------------------------- baselines
def run_sprt(sprt: PairwiseSPRT, episode: Episode, *, stop_early: bool = True) -> EpisodeResult:
    sprt.reset()
    for o in episode.observations:
        sprt.update(o)
        if sprt.declared and stop_early:
            break
    if sprt.declared:
        decision_label = sprt.declared_identity()
        tau_stop = int(sprt.tau_stop)
        declared = True
    else:
        decision_label = sprt.map_identity()   # forced MAP; no unknown class
        tau_stop = episode.window
        declared = False
    return decide_outcome(sprt.label, episode, decision_label, declared, tau_stop)


def run_fixed_length(fl: FixedLengthTest, episode: Episode) -> EpisodeResult:
    fl.reset()
    for o in episode.observations:
        fl.update(o)
    decision_label = fl.declared_identity() or fl.labels[fl.tracker.map_index()]
    return decide_outcome(fl.label, episode, decision_label, fl.declared,
                          int(fl.tau_stop or episode.window))


def run_learned(clf: LearnedClassifier, episode: Episode, *, threshold: float = 0.95,
                step: int = 1) -> EpisodeResult:
    label, tau, final_proba = clf.declare_over_stream(
        episode.observations, episode.channels, threshold=threshold, step=step)
    if label is not None:
        decision_label, tau_stop, declared = label, int(tau), True
    else:
        decision_label = clf.classes[int(np.argmax(final_proba))]
        tau_stop, declared = episode.window, False
    return decide_outcome(clf.label, episode, decision_label, declared, tau_stop,
                          posterior_final={c: float(p) for c, p in zip(clf.classes, final_proba)})

"""Verify: the exact ``(P_d, P_fa)`` likelihood that checks a proposed program, and the
point-mass expert that carries a survivor into the Fixed-Share mixture.

The proposer is cheap and wrong often; the checker is the guarantee. Given a candidate
:class:`~fhew.pvm.dsl.Program` and the lossy observation stream, :func:`verify` seeds the
program from the longest run of consecutive clean detections, rolls it forward
deterministically across gaps, and scores *every* slot through the sensor-aware emission
(the same emission the bank uses). The program passes only if it beats uniform hopping by
a per-slot log-likelihood margin and actually predicts the post-seed clean channels. That
check is non-differentiable (integer program execution, argmax decoding, a run-length
search) and it is invariant to how the program was written -- two token sequences that
roll out the same channels get the same reward -- which is why the proposer is trained
against it with REINFORCE rather than by token-level teacher forcing alone.

A survivor becomes a :class:`ProgramHypothesis`: a gap-robust point-mass expert that
plugs into :class:`fhew.experts.HypothesisBank` / :class:`fhew.experts.FixedShareMixture`
through the ordinary hypothesis interface, so Fixed-Share's ``log N`` regret bound still
bounds the cost of adding it (:mod:`fhew.pvm.pipeline`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fhew.channels import ChannelSet
from fhew.likelihood import StepResult
from fhew.pvm.dsl import Program


def _longest_clean_run(clean: dict):
    """``(start_slot, [channels])`` of the longest consecutive clean run, or ``None``."""
    if not clean:
        return None
    slots = sorted(clean)
    best_s, best = slots[0], [clean[slots[0]]]
    cur_s, cur = slots[0], [clean[slots[0]]]
    for prev, s in zip(slots, slots[1:]):
        if s == prev + 1:
            cur.append(clean[s])
        else:
            if len(cur) > len(best):
                best_s, best = cur_s, cur
            cur_s, cur = s, [clean[s]]
    if len(cur) > len(best):
        best_s, best = cur_s, cur
    return best_s, best


@dataclass
class VerifyResult:
    passed: bool
    mean_llr: float          # mean per-slot log-likelihood ratio vs uniform (nats)
    agree: float             # fraction of post-seed clean slots the program predicts
    n_scored: int            # slots scored (after the seed)
    reward: float            # the RL reward (clamped mean_llr, 0 if rejected)
    reason: str = ""


def verify(prog: Program, log_e: np.ndarray, clean: dict, *, margin: float = 0.05,
           min_agree: float = 0.6, clamp: float = 3.0) -> VerifyResult:
    """Check ``prog`` against a stream. ``log_e`` is ``(T, M)``; ``clean`` maps slot->channel.

    Scores from the start of the longest clean run (its first :attr:`Program.warmup`
    channels seed the program). Passes iff the mean per-slot log-likelihood ratio over
    uniform exceeds ``margin`` and the program predicts at least ``min_agree`` of the
    clean slots after the seed. The reward returned for RL is the mean LLR clamped to
    ``[0, clamp]``, and ``0`` for any rejected proposal.
    """
    T, M = log_e.shape
    run = _longest_clean_run(clean)
    if run is None or len(run[1]) < prog.warmup:
        return VerifyResult(False, 0.0, 0.0, 0, 0.0, "no clean seed")
    s, chans = run
    try:
        roll = prog.rollout(chans[:prog.warmup], T - s)
    except Exception as exc:                                       # malformed program
        return VerifyResult(False, 0.0, 0.0, 0, 0.0, f"rollout failed: {exc}")
    # exact per-slot emission at the program's channel, and the uniform baseline
    uni = np.logaddexp.reduce(log_e[s:], axis=1) - np.log(M)       # log(mean_c e_t(c))
    prog_ll = log_e[s:][np.arange(T - s), roll]
    llr = prog_ll - uni
    n = T - s - prog.warmup
    if n <= 0:
        return VerifyResult(False, 0.0, 0.0, 0, 0.0, "stream too short")
    mean_llr = float(np.mean(llr[prog.warmup:]))
    # agreement on the clean slots strictly after the seed window
    hits = tot = 0
    for slot, ch in clean.items():
        if slot >= s + prog.warmup:
            tot += 1
            hits += int(roll[slot - s] == ch)
    agree = hits / tot if tot else 0.0
    passed = bool(mean_llr > margin and (tot == 0 or agree >= min_agree))
    reward = float(np.clip(mean_llr, 0.0, clamp)) if passed else 0.0
    return VerifyResult(passed, mean_llr, agree, n, reward,
                        "ok" if passed else "below margin")


class ProgramHypothesis:
    """A verified :class:`Program` as a gap-robust point-mass bank/mixture expert.

    Mirrors :class:`fhew.experts.AlgebraicLFSRHypothesis`: it collects clean channels,
    seeds the program once it has a consecutive run of :attr:`Program.warmup` of them,
    then rolls forward and predicts a point mass. A clean channel that contradicts the
    rolled-out prediction twice in a row drops the lock and re-seeds, so a program that
    was verified on an earlier segment goes dormant (uniform) rather than hurting the
    mixture when the emitter changes.
    """

    def __init__(self, label: str, channels: ChannelSet, program: Program):
        self.label = label
        self.channels = channels
        self.M = channels.size
        self.program = program
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self._clean: dict = {}
        self._locked = False
        self._seed_slot = None
        self._seed_channels = None
        self._miss = 0
        self._last_predict = self.channels.uniform()

    def _channel_at(self, slot: int) -> int:
        i = slot - self._seed_slot
        roll = self.program.rollout(self._seed_channels, i + 1)
        return int(roll[i])

    def step(self, log_emission: np.ndarray) -> StepResult:
        if self._locked:
            ch = self._channel_at(self.t)
            loglik = float(log_emission[ch])
            pred = np.zeros(self.M)
            pred[self._channel_at(self.t + 1)] = 1.0
        else:
            pred = self.channels.uniform()
            m = float(np.max(log_emission))
            e = np.exp(log_emission - m)
            loglik = m + float(np.log(float((pred * e).sum())))
        self._last_predict = pred
        self.t += 1
        return StepResult(loglik=loglik, predict_next=pred)

    def observe_clean(self, channel: int | None) -> None:
        slot = self.t - 1
        if channel is not None:
            ch = int(channel)
            self._clean[slot] = ch
            if self._locked:
                if self._channel_at(slot) == ch:
                    self._miss = 0
                else:
                    self._miss += 1
                    if self._miss >= 2:
                        self._locked = False
                        self._miss = 0
            if not self._locked:
                run = _longest_clean_run(self._clean)
                if run is not None and len(run[1]) >= self.program.warmup:
                    self._seed_slot = run[0]
                    self._seed_channels = run[1][:self.program.warmup]
                    self._locked = True
                    self._miss = 0
        self._sync_predict()

    def _sync_predict(self) -> None:
        if self._locked:
            pred = np.zeros(self.M)
            pred[self._channel_at(self.t)] = 1.0
            self._last_predict = pred
        else:
            self._last_predict = self.channels.uniform()

    def predict_next(self) -> np.ndarray:
        return self._last_predict

    def forget(self, retain: float = 0.0) -> None:
        if retain < 1.0:
            self.reset()

    @property
    def n_particles(self) -> int:
        return 1

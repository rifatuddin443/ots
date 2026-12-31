"""Published-protocol experts for the Fixed-Share predictor, and the leave-one-out apparatus.

The honest answer to "isn't a rule-aware expert cheating?". A protocol expert is given
the *published algorithm* of a standard (Bluetooth BR/EDR hop selection; Semtech
LoRaMac-node's channel choice), never the answer: it recovers the hidden state (the
master clock, the PRNG seed) from the observed hops by exhaustive search, exactly as an
analyst with the spec could. The algorithm set is fixed from the standards up front, not
after seeing which devices appear, and there are only a handful of public protocols in a
band.

:class:`ProtocolExpert` is a :class:`fhew.experts._PredictorHypothesis`, so it drops into
the Fixed-Share mixture next to the universal predictor and the bank. It stays uniform
until it has seen ``fit_n`` clean hops, runs its one search, and then predicts the rolled
-forward channel, narrowing its surviving states as more hops arrive (the same online
filter as exp53/exp54's rule reference). On an emitter the protocol does not match, the
search finds nothing and the expert stays uniform, so Fixed-Share simply down-weights it:
including it is safe, and removing it is a clean ablation.

:func:`leave_one_out` runs the predictor with and without the protocol expert on the same
stream. The gap is the leave-one-protocol-out test: with the expert, prediction reaches
the protocol ceiling; without it, prediction falls back to the rule-blind universal number
and the identification bank (which never carries a protocol expert) abstains. Passing it is
what earns the right to report the protocol row as an oracle rather than as OTS's own score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from fhew.channels import ChannelSet
from fhew.experts import _PredictorHypothesis

#: a recovered-rule forecast puts this little mass off its predicted channel (near-exact)
EPS = 0.005


class ProtocolExpert(_PredictorHypothesis):
    """A published hop rule as a mixture expert: recover the hidden state, then predict.

    ``recover(slots, chans) -> list`` returns every hidden state consistent with the
    observed ``(slot, channel)`` pairs (empty if the rule does not fit). ``channels_at(
    states, slots) -> (len(states), len(slots))`` gives each state's channel at those hop
    slots. Both are the protocol's public algorithm; the expert supplies no ground truth.
    """

    def __init__(self, label: str, channels: ChannelSet,
                 recover: Callable[[np.ndarray, np.ndarray], list],
                 channels_at: Callable[[list, np.ndarray], np.ndarray],
                 *, fit_n: int = 32, max_states: int = 64):
        self.recover = recover
        self.channels_at = channels_at
        self.fit_n = int(fit_n)
        self.max_states = int(max_states)
        super().__init__(label, channels)

    def _reset_model(self) -> None:
        self._t = -1                       # slot index, advanced once per observed slot
        self._slots: list[int] = []        # hop index of every clean detection seen
        self._chans: list[int] = []
        self._states: list | None = None   # recovered candidates (None until the search)
        self._failed = False               # the search ran and the rule did not fit

    def observe_clean(self, channel: int | None) -> None:
        self._t += 1
        if channel is not None:
            self._slots.append(self._t)
            self._chans.append(int(channel))
            if self._states is None and not self._failed and len(self._slots) >= self.fit_n:
                self._try_recover()
            elif self._states:
                self._filter(self._t, int(channel))
        self.prior = self._predict_next_dist()
        self._last_predict = self.prior.copy()

    def _try_recover(self) -> None:
        slots = np.asarray(self._slots[: self.fit_n], dtype=np.int64)
        chans = np.asarray(self._chans[: self.fit_n], dtype=np.int64)
        states = self.recover(slots - slots[0], chans)
        if states:
            self._states = list(states)[: self.max_states]
            self._anchor = int(slots[0])
        else:
            self._failed = True

    def _filter(self, slot: int, channel: int) -> None:
        """Drop surviving states the new hop contradicts; keep all if the rule broke."""
        pred = self.channels_at(self._states, np.array([slot - self._anchor]))[:, 0]
        ok = [s for s, p in zip(self._states, pred) if p == channel]
        if ok:
            self._states = ok

    def _predict_next_dist(self) -> np.ndarray:
        if not self._states:
            return self.channels.uniform()
        votes = self.channels_at(self._states, np.array([self._t + 1 - self._anchor]))[:, 0]
        ch = int(np.bincount(votes, minlength=self.M).argmax())
        p = np.full(self.M, EPS / (self.M - 1))
        p[ch] = 1.0 - EPS
        return p

    def _forget_model(self, retain: float) -> None:
        if retain <= 0.0:
            self._reset_model()


# ----------------------------------------------------- the two published protocols
def loramac_expert(channels: ChannelSet, *, fit_n: int = 40, draws: int = 1) -> ProtocolExpert:
    """Semtech LoRaMac-node's ``rand1() % n`` channel choice (exp53's device stacks)."""
    from experiments import lorawan_loed as L

    M = channels.size

    def recover(slots, chans):
        return L.recover_state(slots * draws, chans, M)

    def channels_at(states, slots):
        return np.stack([L.loramac_sequence(s, M, np.asarray(slots) * draws) for s in states])

    return ProtocolExpert("loramac_rule", channels, recover, channels_at, fit_n=fit_n)


def bredr_expert(channels: ChannelSet, address: str, *, same_channel: bool = False,
                 fit_n: int = 16, tol: int = 1) -> ProtocolExpert:
    """The Bluetooth BR/EDR basic hop kernel keyed by the master address (exp54)."""
    from experiments import bt_rusins as B

    A = B.address28(address)

    def recover(slots, chans):
        return B.find_clock(slots, chans, A, same_channel=same_channel, tol=tol, max_keep=64)

    def channels_at(states, slots):
        slots = np.asarray(slots)
        return np.stack([B.hop_basic((c + 2 * slots) & 0xFFFFFFF, A, same_channel=same_channel)
                         for c in states])

    return ProtocolExpert("bredr_rule", channels, recover, channels_at, fit_n=fit_n)


# ------------------------------------------------------------- leave-one-out
@dataclass
class LeaveOneOut:
    with_expert: float          # prediction top-1 with the protocol expert in the mixture
    without_expert: float       # ... without it (the rule-blind universal number)
    protocol_weight: float      # Fixed-Share weight the protocol expert ended on
    bank_declared: bool         # did the protocol-free identification bank declare a family?
    bank_label: str | None
    n_scored: int


def _predict_top1(predictor, true, obs, half) -> tuple[float, object]:
    predictor.reset()
    hits, slots = [], []
    for t in range(len(obs) - 1):
        predictor.observe(obs[t])
        if true[t + 1] < 0:
            continue
        hits.append(int(int(np.argmax(predictor.predict_next())) == true[t + 1]))
        slots.append(t + 1)
    hits, slots = np.asarray(hits), np.asarray(slots)
    late = slots >= half
    return (float(hits[late].mean()) if late.any() else float("nan")), predictor


def leave_one_out(channels: ChannelSet, sensor, specs, protocol_expert, true, obs, *,
                  bank=None) -> LeaveOneOut:
    """Prediction with vs without the protocol expert, plus the protocol-free bank's call."""
    from fhew.predict import ChannelPredictor

    W = len(obs)
    half = W // 2
    base = ChannelPredictor(channels, sensor, specs=specs, horizon=W + 8)
    without, _ = _predict_top1(base, true, obs, half)
    withp = ChannelPredictor(channels, sensor, specs=specs, horizon=W + 8,
                             extra_experts=[protocol_expert])
    with_val, pred = _predict_top1(withp, true, obs, half)
    try:
        w = pred.expert_weights().get(protocol_expert.label, float("nan"))
    except Exception:
        w = float("nan")
    declared, label = False, None
    if bank is not None:
        bank.reset()
        from fhew.sensor import Observation
        for o in obs:
            bank.update(o)
        label = bank.declared_identity() if bank.declared else None
        declared = bool(bank.declared) and label not in (None, "unknown")
    n = int((true[half:] >= 0).sum())
    return LeaveOneOut(with_val, without, float(w), declared, label, n)

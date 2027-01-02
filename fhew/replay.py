"""Recorded hop sequences in the closed loop: a tape emitter and a recorded receiver.

:func:`fhew.duel.run_duel` plays the OTS jammer against an emitter object. The
emitters of :mod:`fhew.evasion` draw their hops from :mod:`fhew.generators`; this
module puts a *recording* in their place, so the jam plan, the self-blanking and the
calibrators run on hops a real radio made.

* :class:`TapeEmitter` replays a recorded channel sequence. It is non-reactive (a
  recording cannot answer the jam), which is a special case of the adversaries
  CaM's guarantee covers, since that guarantee holds for every hop sequence. A slot
  whose recorded hop fell outside the band the jammer senses is
  :data:`OUT_OF_BAND`: it cannot be jammed or covered, and the sensor sees only its
  false alarms there.
* :class:`RecordedReceiver` feeds the jammer the detection mask the recording's own
  detector produced (real misses, real interference, real false alarms), and removes
  the detections on the channels the jammer is transmitting on (binary
  self-blanking, as :meth:`fhew.selfint.SelfInterferenceModel.binary`). It stands in
  for a :class:`~fhew.selfint.SelfInterferenceModel` in ``run_duel``.

Only the *hypothetical* part is simulated: the jammer never transmitted during the
recording, so what its own transmission does to its receiver comes from the blanking
model, not from the air.

**What CaM measures on an out-of-band hop.** Under binary blanking with a non-empty
funded set ``S``, CaM's constant is ``K = 0`` (the miss bit on ``S``), and a hop outside
the band leaves every observable channel at its false-alarm rate, so
``E[e_hat | out of band] = K = 0``: it reads exactly like a covered hop. This is
Proposition O with one more unobservable "channel": a covered hop and an out-of-band
hop have the same observation law, so no estimator can separate them on a blanked
slot. CaM is therefore unbiased for the *in-band* miss bit
``1[c in band and c not in S]``, and biased low by one on every out-of-band slot for
the full-stream miss bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fhew.evasion import NO_EVASION_CFG
from fhew.selfint import SelfInterferenceModel
from fhew.sensor import Detection, Observation

#: a recorded hop outside the band the jammer senses and jams
OUT_OF_BAND = -1


class TapeEmitter:
    """Replay a recorded channel sequence as a non-reactive emitter.

    ``tape[t]`` is the channel of slot ``t`` (``OUT_OF_BAND`` where the hop left the
    band). It has the interface :func:`fhew.duel.run_duel` needs from an
    :class:`~fhew.evasion.AdaptiveEvasionGenerator` and ignores the feedback.
    """

    def __init__(self, tape, *, name: str = "tape"):
        t = np.asarray(tape, dtype=np.int64)
        if t.ndim != 1 or t.size == 0:
            raise ValueError("tape must be a non-empty 1-D channel sequence")
        self.tape = np.where(t < 0, OUT_OF_BAND, t)
        self.name = name
        self.cfg = NO_EVASION_CFG
        self.pressure = 0.0
        self.rekeys = 0
        self.reset()

    def __len__(self) -> int:
        return int(self.tape.size)

    def reset(self) -> None:
        self._t = 0

    def next_channel(self, feedback=None) -> int:
        if self._t >= self.tape.size:
            raise IndexError(f"tape {self.name!r} has only {self.tape.size} slots")
        c = int(self.tape[self._t])
        self._t += 1
        return c


@dataclass
class RecordedReceiver:
    """The recording's own detections, with the jammer's transmit channels blanked.

    ``mask`` is ``(slots, channels)``: what the receiver detected in each slot with the
    jammer silent. ``observe`` returns slot ``slot``'s row with the channels carrying
    power removed (``blank=False`` keeps them: a receiver without self-interference,
    the *ideal* arm) and attaches the believed per-channel parameters of the binary
    blanking model at ``(p_d, p_fa)``, which the likelihood and CaM then use.
    """

    mask: np.ndarray
    p_d: float
    p_fa: float
    blank: bool = True

    def __post_init__(self):
        self.mask = np.asarray(self.mask, dtype=bool)
        if self.mask.ndim != 2:
            raise ValueError("mask must be (slots, channels)")
        self._believed = SelfInterferenceModel.binary(self.p_d, self.p_fa)

    @property
    def M(self) -> int:  # noqa: N802
        return int(self.mask.shape[1])

    def reset(self) -> None:
        pass

    def memoryless(self) -> "RecordedReceiver":
        return self

    def channel_state(self, power: np.ndarray):
        return self._believed.channel_state(power)

    def observe(self, true_channel: int, power: np.ndarray, rng: np.random.Generator, *,
                slot: int = 0, believed=None, emitter_id: int | None = 0) -> Observation:
        """Slot ``slot``'s recorded detections (``true_channel`` and ``rng`` unused)."""
        row = self.mask[int(slot)].copy()
        power = np.asarray(power, dtype=np.float64)
        on = power > 1e-12
        if self.blank:
            row[on] = False
            bel = (believed if believed is not None else self._believed
                   ).channel_state(power)
            blanked = frozenset(int(j) for j in np.flatnonzero(bel.gated))
            pd_, pfa_ = tuple(float(v) for v in bel.d), tuple(float(v) for v in bel.f)
        else:
            blanked, pd_, pfa_ = frozenset(), None, None
        dets = tuple(Detection(slot=slot, channel=int(j), emitter_id=emitter_id)
                     for j in np.flatnonzero(row))
        return Observation(slot=slot, detections=dets, n_channels=self.M, blanked=blanked,
                           channel_pd=pd_, channel_pfa=pfa_)

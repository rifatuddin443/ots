"""Self-interference: a power- and frequency-separation-dependent sensor.

:func:`fhew.duel.blank_jammed` models a jammer's own transmission as *binary*
blanking: every channel carrying power loses all its detections, every other channel
keeps the nominal ``(P_d, P_fa)``. Real receivers desensitise gradually. A strong
tone saturates the front end on its own channel, leaks into the adjacent ones
through finite adjacent-channel rejection, and -- with a fixed detection threshold --
raises the false-alarm rate where the leaked energy lifts the noise floor.

:class:`SelfInterferenceModel` is a deliberately simple, *memoryless* model of that,
calibrated by a few receiver-spec numbers rather than a full RF simulation:

    coupling   L(n) = isolation_db                              n = 0 (own channel)
               L(n) = isolation_db + acr_db + acr_slope_db (n-1)  n >= 1 channels away
    leak       z_j  = sum_k (x_k / x_ref) 10^{-L(|j-k|)/10}       (interference-to-reference)
    sensitivity s_j = 1 / (1 + z_j^beta)                           in (0, 1]
    false alarm f_j = P_fa + fa_rise (1 - s_j)                      (fixed-threshold rise)
    detection   d_j = f_j + (P_d - P_fa) s_j

so the per-channel separation ``Delta_j = d_j - f_j = (P_d - P_fa) s_j`` falls from the
nominal value to ``0`` as the leaked power grows. ``fa_rise = 0`` is a CFAR receiver
(false alarms held, detection lost); ``fa_rise > 0`` a fixed-threshold one. A channel
whose sensitivity drops below ``gate`` is *gated*: the receiver discards it (it
reports no detection there, ``d = f = 0``), which is what a jammer with look-through
logic does on its own transmit channels.

**Binary blanking is the limiting case** ``gate -> 1`` on transmit channels with
infinite adjacent-channel rejection: :meth:`SelfInterferenceModel.binary` builds it,
and its observations coincide with :func:`fhew.duel.blank_jammed`'s.

``recovery`` (``rho`` in ``[0, 1)``) adds receiver memory: a fraction ``rho`` of last
slot's leak persists (saturation recovery). That breaks the per-slot independence
the CaM estimator and its guarantees assume, so it is offered only as a
mis-specification stress test: the *true* model can carry ``rho > 0`` while the
jammer's *believed* model is memoryless.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fhew.sensor import Detection, Observation


@dataclass
class ChannelState:
    """Per-channel sensor parameters for one slot."""

    d: np.ndarray          # detection probability if the hop is on channel j
    f: np.ndarray          # false-alarm probability on channel j otherwise
    gated: np.ndarray      # bool: the receiver discards channel j this slot
    leak: np.ndarray       # interference-to-reference ratio z_j (after recovery)

    @property
    def separation(self) -> np.ndarray:
        return self.d - self.f


class SelfInterferenceModel:
    """Memoryless power/separation-dependent detection model (see module docstring)."""

    def __init__(self, p_d: float, p_fa: float, *, isolation_db: float = 0.0,
                 acr_db: float = 25.0, acr_slope_db: float = 15.0, x_ref: float = 0.05,
                 beta: float = 2.0, fa_rise: float = 0.0, gate: float = 0.0,
                 recovery: float = 0.0, binary: bool = False, gate_tx: bool = False):
        if not 0.0 < p_d <= 1.0 or not 0.0 <= p_fa < p_d:
            raise ValueError("need 0 <= p_fa < p_d <= 1")
        if not 0.0 <= recovery < 1.0:
            raise ValueError("recovery must be in [0, 1)")
        if not 0.0 <= fa_rise <= 1.0 - p_fa:
            raise ValueError("fa_rise must keep f_j <= 1")
        self.p_d, self.p_fa = float(p_d), float(p_fa)
        self.isolation_db = float(isolation_db)
        self.acr_db, self.acr_slope_db = float(acr_db), float(acr_slope_db)
        self.x_ref, self.beta = float(x_ref), float(beta)
        self.fa_rise, self.gate = float(fa_rise), float(gate)
        self.recovery = float(recovery)
        self.is_binary = bool(binary)
        self.gate_tx = bool(gate_tx)   # always discard the channels we transmit on
        self._prev_leak: np.ndarray | None = None

    @classmethod
    def binary(cls, p_d: float, p_fa: float) -> "SelfInterferenceModel":
        """The binary-blanking limit: transmit channels gated, all others nominal."""
        return cls(p_d, p_fa, binary=True)


    def memoryless(self) -> "SelfInterferenceModel":
        """The same model without receiver recovery (what a jammer would *believe*)."""
        return SelfInterferenceModel(
            self.p_d, self.p_fa, isolation_db=self.isolation_db, acr_db=self.acr_db,
            acr_slope_db=self.acr_slope_db, x_ref=self.x_ref, beta=self.beta,
            fa_rise=self.fa_rise, gate=self.gate, recovery=0.0, binary=self.is_binary,
            gate_tx=self.gate_tx)

    def reset(self) -> None:
        self._prev_leak = None

    # -------------------------------------------------------------- parameters
    def coupling(self, M: int) -> np.ndarray:
        """``10^{-L(n)/10}`` for channel offsets ``n = 0..M-1``."""
        n = np.arange(M, dtype=np.float64)
        L = np.where(n == 0, self.isolation_db,
                     self.isolation_db + self.acr_db + self.acr_slope_db * (n - 1))
        return 10.0 ** (-L / 10.0)

    def leak(self, power: np.ndarray) -> np.ndarray:
        x = np.asarray(power, dtype=np.float64) / self.x_ref
        M = x.size
        cpl = self.coupling(M)
        idx = np.arange(M)
        K = cpl[np.abs(idx[:, None] - idx[None, :])]
        return K @ x

    def channel_state(self, power: np.ndarray, *, advance: bool = False) -> ChannelState:
        """Per-channel ``(d, f, gated)`` given the transmitted power vector.

        ``advance=True`` commits this slot's leak to the recovery memory (call it once
        per simulated slot, on the *true* model only).
        """
        power = np.asarray(power, dtype=np.float64)
        M = power.size
        if self.is_binary:
            on = power > 1e-12
            d = np.where(on, 0.0, self.p_d)
            f = np.where(on, 0.0, self.p_fa)
            return ChannelState(d=d, f=f, gated=on, leak=on.astype(float))
        z = self.leak(power)
        if self.recovery > 0.0 and self._prev_leak is not None:
            z = z + self.recovery * self._prev_leak
        if advance:
            self._prev_leak = z.copy()
        s = 1.0 / (1.0 + np.power(np.maximum(z, 0.0), self.beta))
        f = self.p_fa + self.fa_rise * (1.0 - s)
        d = f + (self.p_d - self.p_fa) * s
        gated = s < self.gate
        if self.gate_tx:
            gated = gated | (power > 1e-12)
        d = np.where(gated, 0.0, d)
        f = np.where(gated, 0.0, f)
        return ChannelState(d=d, f=f, gated=gated, leak=z)

    # -------------------------------------------------------------- generation
    def observe(self, true_channel: int, power: np.ndarray, rng: np.random.Generator, *,
                slot: int = 0, believed: "SelfInterferenceModel | None" = None,
                emitter_id: int | None = 0) -> Observation:
        """Draw one slot's observation and attach the *believed* per-channel params.

        Detections are drawn from this (true) model; the observation records the
        parameters of ``believed`` (default: this model, made memoryless), which is
        what the jammer's likelihood and CaM estimator then use. A negative
        ``true_channel`` is a hop outside the sensed band: false alarms only.
        """
        st = self.channel_state(power, advance=True)
        M = st.d.size
        u = rng.random(M)
        prob = st.f.copy()
        if int(true_channel) >= 0:
            prob[int(true_channel)] = st.d[int(true_channel)]
        hit = u < prob
        dets = tuple(Detection(slot=slot, channel=int(j), emitter_id=emitter_id)
                     for j in np.flatnonzero(hit))
        bel = (believed if believed is not None else self.memoryless()).channel_state(power)
        return Observation(slot=slot, detections=dets, n_channels=M,
                           blanked=frozenset(int(j) for j in np.flatnonzero(bel.gated)),
                           channel_pd=tuple(float(v) for v in bel.d),
                           channel_pfa=tuple(float(v) for v in bel.f))

    def with_operating_point(self, p_d: float, p_fa: float) -> "SelfInterferenceModel":
        """The same receiver at another nominal ``(P_d, P_fa)`` (for sensor boxes)."""
        kw = self.as_dict()
        kw.update(p_d=p_d, p_fa=p_fa)
        return SelfInterferenceModel(**kw)

    def as_dict(self) -> dict:
        return {"p_d": self.p_d, "p_fa": self.p_fa, "isolation_db": self.isolation_db,
                "acr_db": self.acr_db, "acr_slope_db": self.acr_slope_db,
                "x_ref": self.x_ref, "beta": self.beta, "fa_rise": self.fa_rise,
                "gate": self.gate, "recovery": self.recovery, "binary": self.is_binary,
                "gate_tx": self.gate_tx}


class SensorFamily:
    """Picklable ``(p_d, p_fa) -> SelfInterferenceModel`` built from a template."""

    def __init__(self, template: "SelfInterferenceModel"):
        self.template = template.memoryless()

    def __call__(self, p_d: float, p_fa: float) -> "SelfInterferenceModel":
        return self.template.with_operating_point(p_d, p_fa)

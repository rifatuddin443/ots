r"""Reweighting baselines for calibration under self-blanking (Paper A, task A2).

The standard answer to missing labels is to reweight the observed ones: inverse
propensity weighting (IPW) or the doubly-robust (augmented IPW) estimator. Both need
the labels to be missing *at random* given observed covariates ``X``: the probability
of seeing the label may depend on ``X`` but not on the label itself. Under binary
self-blanking the label is seen only when the hop lands *outside* the funded set, so
the propensity is a function of the miss bit itself and MAR fails by construction
(Proposition 10 (i)). These calibrators make that failure measurable: each turns one
slot into a measurement ``e_hat`` of the miss bit and is driven through the same ACI
step as CaM (:meth:`fhew.conformal.ConformalChannelPredictor.calibrate_estimate`).

* ``"ipw"`` -- propensity ``pi(k) = P(clean label | set size k)`` estimated online
  from past slots (Laplace-smoothed bin frequencies, the nonparametric MAR
  propensity); ``e_hat = R Y / pi``.
* ``"dr"`` -- the doubly-robust form ``m(k) + R (Y - m(k)) / pi(k)`` with the outcome
  model ``m(k)`` the running miss rate among observed labels of set size ``k``.
* ``"ipw_sensor"`` -- the best a reweighting method can do with the *known* sensor:
  the propensity of a clean, correct label on a miss slot,
  ``pi(c) = d_c prod_{j != c} (1 - f_j)``, evaluated at the observed label. It is still
  biased because a lone false alarm outside the set on a *hit* slot also produces a
  clean label that reads as a miss; CaM uses every detection instead of a clean label
  and has no such term.

Here ``R`` is 1 when the slot yields a clean label (exactly one detection) and ``Y``
is 1 when that label lies outside the set. The propensity used at slot ``t`` is
computed from slots ``< t`` only.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

MODES = ("ipw", "dr", "ipw_sensor")


class ReweightCalibrator:
    """Drop-in for :class:`fhew.cam.CaMCalibrator` in :class:`fhew.duel.OTSJammer`
    (same ``measure`` / ``book`` / ``reset`` interface; no confidence sequence)."""

    def __init__(self, M: int, mode: str, theta0: tuple[float, float] | None = None, *,
                 family=None, pi_floor: float = 0.05):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "ipw_sensor" and (theta0 is None or family is None):
            raise ValueError("ipw_sensor needs the believed sensor (theta0, family)")
        self.M = int(M)
        self.mode = mode
        self.pi_floor = float(pi_floor)
        self.model = family(*theta0) if mode == "ipw_sensor" else None
        self.reset()

    def reset(self) -> None:
        self.n = np.zeros(self.M + 1)     # slots seen, by set size
        self.r = np.zeros(self.M + 1)     # clean labels, by set size
        self.y = np.zeros(self.M + 1)     # clean labels outside the set, by set size
        if self.model is not None and hasattr(self.model, "reset"):
            self.model.reset()

    def measure(self, detected: np.ndarray, power: np.ndarray, S: Sequence[int] | None
                ) -> dict:
        det = np.asarray(detected, dtype=bool)
        S = set(int(j) for j in (S or ()))
        k = len(S)
        R = int(det.sum() == 1)
        c_hat = int(np.flatnonzero(det)[0]) if R else -1
        Y = int(R and c_hat not in S)
        if k >= self.M:
            e_hat = 0.0                   # the whole band cannot miss (known to every arm)
        elif self.mode == "ipw_sensor":
            if R and Y:
                st = self.model.channel_state(np.asarray(power, dtype=np.float64))
                others = np.ones(self.M, dtype=bool)
                others[c_hat] = False
                pi = float(st.d[c_hat] * np.prod(1.0 - st.f[others]))
                e_hat = 1.0 / max(pi, self.pi_floor)
            else:
                e_hat = 0.0
        else:
            pi = max((self.r[k] + 1.0) / (self.n[k] + 2.0), self.pi_floor)
            if self.mode == "ipw":
                e_hat = R * Y / pi
            else:
                m = (self.y[k] + 0.5) / (self.r[k] + 1.0)
                e_hat = m + R * (Y - m) / pi
        # update the propensity / outcome models only after measuring (predictable)
        self.n[k] += 1
        self.r[k] += R
        self.y[k] += Y
        nan = float("nan")
        return {"ok": True, "e_hat": float(e_hat), "u": float(e_hat), "beta": 0.0,
                "v": nan, "b": nan, "lo": nan, "v_hit": nan, "v_miss": nan}

    def book(self, m: dict) -> float:
        return float("nan")

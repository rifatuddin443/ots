"""Theorem 11: (i) deterministic telescoping bound and (ii) anytime CS validity under
adaptive/adversarial emitters, binary blanking (vectorised), plus a cross-check of the
vectorised CS against fhew.cam.CaMConfidenceSequence and a self-interference run
through fhew.cam.CaMCalibrator."""
import math
import numpy as np
from fhew.cam import CaMConfidenceSequence, bennett_psi, DEFAULT_LAMBDAS, CaMCalibrator
from fhew.selfint import SensorFamily, SelfInterferenceModel

M, PD, PFA = 8, 0.8, 0.02
DL = PD - PFA
ALPHA, GAMMA, DELTA = 0.1, 0.05, 0.1
LAM = DEFAULT_LAMBDAS
LOGW = -math.log(LAM.size)


def set_size(alpha_t):
    k = np.ceil((1 - alpha_t) * M).astype(int)
    k = np.clip(k, 1, M)
    return np.where(alpha_t <= 0, M, k)


def run(strategy, R=4000, T=1500, seed=0):
    rng = np.random.default_rng(seed)
    a = np.full(R, ALPHA)
    sum_e = np.zeros(R); sum_eh = np.zeros(R); Psi = np.zeros((R, LAM.size))
    violated = np.zeros(R, bool)
    last_eh = np.zeros(R)
    emax = M * (1 - PFA) / DL
    max_excess = -np.inf
    for t in range(1, T + 1):
        k = set_size(a); A = M - k
        if strategy == "always_miss":
            miss = A > 0
        elif strategy == "react_to_past_ehat":
            miss = (A > 0) & (last_eh > ALPHA)
        elif strategy == "react_to_alpha":      # sees the jammer's state (hence S_t)
            miss = (A > 0) & (a > ALPHA)
        elif strategy == "coin":
            miss = (A > 0) & (rng.random(R) < 0.5)
        elif strategy == "late_burst":
            miss = (A > 0) & (t > T // 2)
        else:
            raise ValueError(strategy)
        # detections on the A observable channels: N = #false alarms (+ Bern(d) if miss)
        N = rng.binomial(np.maximum(A - miss, 0), PFA) + (miss & (rng.random(R) < PD))
        eh = (N - A * PFA) / DL
        v = np.where(A > 0, (PD * (1 - PD) + np.maximum(A - 1, 0) * PFA * (1 - PFA)) / DL ** 2, 0.0)
        ell = -A * PFA / DL
        b = np.where(A > 0, 1 - ell, 0.0)
        psi = np.array([bennett_psi(LAM, float(bb)) for bb in b]) if t < 3 else None
        if psi is None:   # vectorised Bennett psi
            x = np.minimum(LAM[None, :] * b[:, None], 700.0)
            bb = np.maximum(b[:, None], 1e-12)
            psi = np.where(b[:, None] <= 1e-12, 0.5 * LAM[None, :] ** 2,
                           (np.expm1(x) - x) / bb ** 2)
        Psi += v[:, None] * psi
        sum_e += miss; sum_eh += eh
        margin = np.min((-LOGW + math.log(1 / DELTA) + Psi) / LAM[None, :], axis=1)
        upper = np.minimum(1.0, (sum_eh + margin) / t)
        violated |= sum_e / t > upper + 1e-12
        a = np.minimum(a + GAMMA * (ALPHA - eh), 1.0)
        last_eh = eh
    bound_i = ALPHA + (ALPHA + GAMMA * max(emax - ALPHA, 0)) / (GAMMA * T)
    excess_i = float((sum_eh / T - bound_i).max())
    return violated.mean(), excess_i, float((sum_e / T).mean()), float(upper.mean()), float(a.min())


print(f"M={M}, (P_d,P_fa)=({PD},{PFA}), alpha={ALPHA}, gamma={GAMMA}, delta={DELTA}")
print("strategy              CS-violation-rate(anytime)  max[(1/T)sum e_hat - bound(i)]  mean miss  mean CS bound  min alpha_t(end)")
for s in ("always_miss", "react_to_past_ehat", "react_to_alpha", "coin", "late_burst"):
    viol, exc, mm, ub, amin = run(s)
    print(f"{s:22s} {viol:10.4f}  (delta={DELTA})   {exc:+.4f} (<=0 required)        {mm:.4f}    {ub:.4f}    {amin:+.3f}")

# cross-check vectorised CS against the library class on one stream
rng = np.random.default_rng(5)
cs = CaMConfidenceSequence(DELTA)
Psi = np.zeros(LAM.size); su = 0.0
for t in range(1, 301):
    u = rng.normal(); v = rng.uniform(0, 2); b = rng.uniform(0, 3)
    up = cs.update(u, v, b)
    su += u; Psi += v * bennett_psi(LAM, b)
    mine = min(1.0, (su + np.min((-LOGW + math.log(1 / DELTA) + Psi) / LAM)) / t)
    assert abs(up - mine) < 1e-12
print("vectorised CS == CaMConfidenceSequence on 300 random updates: OK")

# Bennett mgf inequality check: E exp(lam X) <= exp(v psi(lam,b)) for the exact law of X = e - e_hat
from math import comb
worst = -np.inf
for A in range(1, 9):
    for miss in (0, 1):
        # law of N
        ns = np.arange(A + 1)
        if miss:
            base = np.array([comb(A - 1, n) * PFA ** n * (1 - PFA) ** (A - 1 - n) if n <= A - 1 else 0 for n in ns])
            pN = (1 - PD) * base + PD * np.r_[0, base[:-1]]
        else:
            pN = np.array([comb(A, n) * PFA ** n * (1 - PFA) ** (A - n) for n in ns])
        eh = (ns - A * PFA) / DL
        X = miss - eh
        vmax = (PD * (1 - PD) + (A - 1) * PFA * (1 - PFA)) / DL ** 2
        b = 1 + A * PFA / DL
        assert X.max() <= b + 1e-12 and abs(pN @ X) < 1e-12
        for lam in LAM:
            lhs = math.log(pN @ np.exp(lam * X)); rhs = vmax * bennett_psi(np.array([lam]), b)[0]
            worst = max(worst, lhs - rhs)
print(f"max over (A, class, lambda) of log E e^(lam X) - v psi(lam,b): {worst:.3e} (<=0 required)")

# self-interference sensor through the library calibrator (nominal design), adaptive emitter
fam = SensorFamily(SelfInterferenceModel(PD, PFA, fa_rise=0.1, acr_db=10.0, gate=0.0))
R, T = 300, 400
viol = 0; rng = np.random.default_rng(11); skipped = 0
for r in range(R):
    cal = CaMCalibrator(M, (PD, PFA), family=fam, delta=DELTA)
    a = ALPHA; se = 0.0
    true = fam(PD, PFA)
    bad = False
    for t in range(1, T + 1):
        k = int(set_size(np.array([a]))[0])
        S = list(range(k))
        power = np.zeros(M); power[S] = 0.2
        c = k if (k < M and a > ALPHA) else int(rng.integers(0, k))  # adaptive: miss when it can cheaply
        st = true.channel_state(power)
        q = st.f.copy(); q[c] = st.d[c]
        D = rng.random(M) < q
        m = cal.measure(D, power, S)
        if not m["ok"]:
            skipped += 1; continue
        se += float(c not in S)
        ub = cal.book(m)
        bad |= se / cal.cs.t > ub + 1e-12
        a = min(a + GAMMA * (ALPHA - m["e_hat"]), 1.0)
    viol += bad
print(f"self-interference (fa_rise=0.1, acr=10dB), adaptive emitter: CS violation rate "
      f"{viol / R:.3f} over {R} runs (delta={DELTA}); skipped non-identifiable slots {skipped}")

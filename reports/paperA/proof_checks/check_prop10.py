"""Proposition 10: exact (enumeration) check of unbiasedness, the variance formula, the
range [lo, hi], and non-identifiability when phi is not constant on Z."""
import numpy as np
from common import patterns, law_matrix
from fhew.cam import (unbiased_weights, variance_by_hop, cam_estimate, miss_target)
from fhew.selfint import SelfInterferenceModel

rng = np.random.default_rng(0)
M = 6
X = patterns(M)
worst_bias = worst_var = worst_rng = 0.0
n_id = n_nonid = 0
nonid_resid_min = np.inf
neg_ehat_seen = False
for trial in range(400):
    kind = trial % 3
    k = int(rng.integers(1, M))
    S = sorted(rng.choice(M, k, replace=False).tolist())
    pd = float(rng.uniform(0.05, 0.99)); pfa = float(rng.uniform(0.0, pd - 1e-3))
    power = np.zeros(M)
    power[S] = rng.uniform(0.01, 1.0, k)
    if kind == 0:
        st = SelfInterferenceModel.binary(pd, pfa).channel_state(power)
    else:
        m = SelfInterferenceModel(pd, pfa, fa_rise=float(rng.uniform(0, 1 - pfa)),
                                  gate=float(rng.choice([0.0, 0.3, 0.9])),
                                  acr_db=float(rng.uniform(0, 30)),
                                  gate_tx=bool(kind == 2))
        st = m.channel_state(power)
    d, f = st.d, st.f
    phi = miss_target(S, M)
    P = law_matrix(d, f, X)
    res = unbiased_weights(phi, d, f)
    if res is None:
        n_nonid += 1
        # (i): no function h of the pattern has E_c h = phi(c) for all c
        h, *_ = np.linalg.lstsq(P, phi, rcond=None)
        nonid_resid_min = min(nonid_resid_min, float(np.linalg.norm(P @ h - phi)))
        continue
    n_id += 1
    K, w = res
    est = K + (X - f) @ w
    neg_ehat_seen |= bool(est.min() < 0)
    mean = P @ est
    var = P @ est ** 2 - mean ** 2
    worst_bias = max(worst_bias, float(np.abs(mean - phi).max()))
    worst_var = max(worst_var, float(np.abs(var - variance_by_hop(w, d, f)).max()))
    ce = cam_estimate(X[0] > 0.5, phi, d, f)
    worst_rng = max(worst_rng, abs(ce.lo - est.min()), abs(ce.hi - est.max()))

print(f"identifiable cases {n_id}, non-identifiable {n_nonid}")
print(f"max |E[e_hat|c]-phi(c)| (exact)          = {worst_bias:.2e}")
print(f"max |Var exact - variance_by_hop|         = {worst_var:.2e}")
print(f"max |lo/hi - exact min/max over patterns| = {worst_rng:.2e}")
print(f"min residual of best 'unbiased' h in non-identifiable cases = {nonid_resid_min:.3f} (>0 => none exists)")
print(f"e_hat takes negative values: {neg_ehat_seen}")
# binary blanking, all-silent pattern on a hit slot: e_hat = -A f / Delta
d = np.r_[np.zeros(4), np.full(12, 0.8)]; f = np.r_[np.zeros(4), np.full(12, 0.02)]
K, w = unbiased_weights(miss_target(range(4), 16), d, f)
print("M=16,|S|=4,(0.8,0.02): min e_hat =", K - float(w @ f), " (= -A f/Delta =", -12 * 0.02 / 0.78, ")")

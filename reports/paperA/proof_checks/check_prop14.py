"""Proposition 14: affinity of the sensor map in (P_d, P_fa) (incl. fa_rise, gating),
corner argument for beta (vs a dense grid), robust conservativeness / variance / range
bounds under every theta in the box (exact), the corner design's beta = 0 claim
(binary vs self-interference), and whether the Bennett range 1 - l_t survives
('Theorem 11 verbatim')."""
import numpy as np
from common import patterns, law_matrix
from fhew.cam import CaMCalibrator, miss_target, mean_by_hop
from fhew.selfint import SelfInterferenceModel, SensorFamily

rng = np.random.default_rng(2)
M = 6
X = patterns(M)

# (a) affinity: channel_state at a convex combination of corners = same combination
worst_aff = 0.0
for _ in range(300):
    tmpl = SelfInterferenceModel(0.9, 0.05, fa_rise=float(rng.uniform(0, 0.3)),
                                 gate=float(rng.choice([0, 0.2, 0.5])), acr_db=float(rng.uniform(0, 30)),
                                 gate_tx=bool(rng.random() < 0.3))
    fam = SensorFamily(tmpl)
    box = ((0.6, 0.9), (0.01, 0.08))
    power = np.zeros(M); S = sorted(rng.choice(M, int(rng.integers(1, M)), replace=False))
    power[S] = rng.uniform(0.01, 1, len(S))
    C = {(a, b): fam(a, b).channel_state(power) for a in box[0] for b in box[1]}
    s, r = rng.random(2)
    th = (box[0][0] + s * (box[0][1] - box[0][0]), box[1][0] + r * (box[1][1] - box[1][0]))
    st = fam(*th).channel_state(power)
    for attr in ("d", "f"):
        bil = ((1 - s) * (1 - r) * getattr(C[(0.6, 0.01)], attr) + (1 - s) * r * getattr(C[(0.6, 0.08)], attr)
               + s * (1 - r) * getattr(C[(0.9, 0.01)], attr) + s * r * getattr(C[(0.9, 0.08)], attr))
        worst_aff = max(worst_aff, float(np.abs(bil - getattr(st, attr)).max()))
    # affine (not just bilinear): the mixed second difference vanishes
    for attr in ("d", "f"):
        sd = (getattr(C[(0.9, 0.08)], attr) - getattr(C[(0.9, 0.01)], attr)
              - getattr(C[(0.6, 0.08)], attr) + getattr(C[(0.6, 0.01)], attr))
        worst_aff = max(worst_aff, float(np.abs(sd).max()))
print(f"(a) sensor map affine in (P_d,P_fa): max deviation = {worst_aff:.2e}")

# (b)-(e) robust calibrator, exact enumeration under random theta in the box
stats = dict(beta_grid_gap=0.0, min_cons=np.inf, var_viol=-np.inf, range_viol=-np.inf,
             corner_binary_beta_max=0.0, corner_si_beta_max=0.0, mean_sup_max=-np.inf,
             b_minus_1ml_max=-np.inf)
for trial in range(240):
    binary = trial % 2 == 0
    design = "corner" if trial % 4 < 2 else "nominal"
    tmpl = (SelfInterferenceModel.binary(0.8, 0.02) if binary else
            SelfInterferenceModel(0.8, 0.02, fa_rise=float(rng.uniform(0, 0.2)), acr_db=10.0))
    fam = SensorFamily(tmpl)
    box = ((float(rng.uniform(0.5, 0.75)), float(rng.uniform(0.8, 0.95))),
           (float(rng.uniform(0.0, 0.02)), float(rng.uniform(0.03, 0.1))))
    th0 = (0.5 * sum(box[0]), 0.5 * sum(box[1]))
    cal = CaMCalibrator(M, th0, family=fam, box=box, design=design)
    k = int(rng.integers(1, M)); S = list(range(k))
    power = np.zeros(M); power[S] = float(rng.uniform(0.05, 0.5))
    phi = miss_target(S, M)
    des = cal._design(phi, power)
    if des is None:
        continue
    K, w, centre, st = des
    m = cal.measure(np.zeros(M, bool), power, S)
    beta, v, b, lo = m["beta"], m["v"], m["b"], m["lo"]
    u_vals = K + (X - centre) @ w + beta
    # dense grid over the box for beta
    gmin = np.inf
    for a in np.linspace(*box[0], 21):
        for bb in np.linspace(*box[1], 21):
            ct = fam(a, bb).channel_state(power)
            mu = mean_by_hop(K, w, st.d, centre, ct.d, ct.f)
            gmin = min(gmin, float((mu - phi).min()))
    stats["beta_grid_gap"] = max(stats["beta_grid_gap"], abs(max(0.0, -gmin) - beta))
    for _ in range(10):
        th = (float(rng.uniform(*box[0])), float(rng.uniform(*box[1])))
        ct = fam(*th).channel_state(power)
        P = law_matrix(ct.d, ct.f, X)
        mean = P @ u_vals
        var = P @ u_vals ** 2 - mean ** 2
        stats["min_cons"] = min(stats["min_cons"], float((mean - phi).min()))
        stats["var_viol"] = max(stats["var_viol"], float((var - v).max()))
        stats["range_viol"] = max(stats["range_viol"], float((mean[:, None] - u_vals[None, :]).max() - b))
    stats["mean_sup_max"] = max(stats["mean_sup_max"], b + lo)
    stats["b_minus_1ml_max"] = max(stats["b_minus_1ml_max"], b - (1 - lo))
    if design == "corner":
        key = "corner_binary_beta_max" if binary else "corner_si_beta_max"
        stats[key] = max(stats[key], beta)
for kk, vv in stats.items():
    print(f"  {kk:24s} {vv:+.4g}")
print("""  legend: beta_grid_gap  = |beta(corners) - beta(21x21 grid)| (0 => corner argument exact)
          min_cons       = min_theta,c E_theta[u|c]-phi(c) (>=0 required)
          var_viol       = max_theta,c Var_theta(u|c) - v_t (<=0 required)
          range_viol     = max_theta,c,x (E[u|c] - u(x)) - b_t (<=0 required)
          mean_sup_max   = max over slots of sup_{theta,c} E[e_hat|c] (>1 => 1 - l_t is NOT a valid range)
          b_minus_1ml    = max over slots of b_t - (1 - l_t)""")

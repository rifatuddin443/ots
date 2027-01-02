"""Theorem 12: brute-force HCR (exact enumeration of detection patterns) vs
fhew.cam.hcr_lower_bound vs the closed forms; exact locally-minimum-variance unbiased
(Barankin) variance and exact minimax unbiased variance; the 'factor 2' claim over a
wide parameter grid (incl. d < f and d + f > 1); Fisher efficiency; look-through caveat."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from common import patterns, law_matrix
from fhew.cam import (hcr_lower_bound, binary_blanking_bounds, miss_target,
                      unbiased_weights, variance_by_hop, fisher_coverage_rate)


def simplex_min_quad(G):
    n = G.shape[0]
    x0 = np.full(n, 1.0 / n)
    r = minimize(lambda p: p @ G @ p, x0, jac=lambda p: 2 * G @ p, method="SLSQP",
                 bounds=[(0, 1)] * n,
                 constraints=[{"type": "eq", "fun": lambda p: p.sum() - 1}],
                 options={"ftol": 1e-14, "maxiter": 500})
    return float(r.fun)


def sensor(M, S, d0, f0, blank=True):
    d = np.full(M, d0); f = np.full(M, f0)
    if blank:
        d[S] = 0.0; f[S] = 0.0
    return d, f


def restrict(P, X, S):
    keep = np.all(X[:, S] < 0.5, axis=1) if len(S) else np.ones(len(X), bool)
    return P[:, keep]


def brute_hcr(P, phi, c):
    alts = np.flatnonzero(np.abs(phi - phi[c]) > 0.5)
    pc = P[c]
    G = (P[alts] / pc) @ P[alts].T
    return 1.0 / (simplex_min_quad(G) - 1.0)


def lmvu(P, phi, c):
    """min Var_c(h) over ALL functions h with E_a h = phi(a) for every a (Barankin)."""
    Gram = (P / P[c]) @ P.T
    return float(phi @ np.linalg.pinv(Gram, rcond=1e-12, hermitian=True) @ phi - phi[c] ** 2)


def minimax_unbiased(P, phi, S):
    """min_h max_c Var_c(h) s.t. unbiased; = max over mu (class-symmetric by symmetry)."""
    M = P.shape[0]
    inS = np.zeros(M, bool); inS[S] = True

    def val(a):
        mu = np.where(inS, a / max(inS.sum(), 1), (1 - a) / max((~inS).sum(), 1))
        if not inS.any():
            mu = np.full(M, 1.0 / M)
        pm = mu @ P
        Gram = (P / pm) @ P.T
        return float(phi @ np.linalg.pinv(Gram, rcond=1e-12, hermitian=True) @ phi - mu @ phi ** 2)

    r = minimize_scalar(lambda a: -val(a), bounds=(1e-9, 1 - 1e-9), method="bounded",
                        options={"xatol": 1e-10})
    grid = max(val(a) for a in np.linspace(1e-6, 1 - 1e-6, 201))
    return max(-r.fun, grid)


print("== (a) HCR: code vs brute force vs closed form; LMVU; minimax; factor 2 ==")
worst = dict(code_vs_brute=0.0, closed_vs_brute=0.0, hit_attained=0.0, ratio_cam_floor=0.0,
             ratio_cam_minimax=0.0, miss_floor_gap=0.0, cam_miss_over_lmvu_max=0.0, cam_miss_over_lmvu_min=np.inf)
rows = []
for M in (4, 5, 6):
    X = patterns(M)
    for k in range(1, M):
        S = list(range(k))
        for d0 in (0.05, 0.3, 0.6, 0.9, 0.99):
            for f0 in (0.01, 0.2, 0.5, 0.8, 0.95):
                if abs(d0 - f0) < 1e-6:
                    continue
                d, f = sensor(M, S, d0, f0)
                phi = miss_target(S, M)
                P = restrict(law_matrix(d, f, X), X, S)
                b = binary_blanking_bounds(M, k, d0, f0)
                ch, cm = 0, M - 1
                code_h, code_m = hcr_lower_bound(phi, d, f, ch), hcr_lower_bound(phi, d, f, cm)
                br_h, br_m = brute_hcr(P, phi, ch), brute_hcr(P, phi, cm)
                lv_h, lv_m = lmvu(P, phi, ch), lmvu(P, phi, cm)
                mm = minimax_unbiased(P, phi, S)
                K, w = unbiased_weights(phi, d, f)
                vc = variance_by_hop(w, d, f)
                worst["code_vs_brute"] = max(worst["code_vs_brute"],
                                             abs(code_h / br_h - 1), abs(code_m / br_m - 1))
                worst["closed_vs_brute"] = max(worst["closed_vs_brute"],
                                               abs(b["floor_hit"] / br_h - 1),
                                               abs(b["floor_miss"] / br_m - 1))
                worst["hit_attained"] = max(worst["hit_attained"], abs(vc[ch] / lv_h - 1))
                worst["ratio_cam_floor"] = max(worst["ratio_cam_floor"], b["ratio_sup"])
                worst["ratio_cam_minimax"] = max(worst["ratio_cam_minimax"], vc.max() / mm)
                worst["miss_floor_gap"] = max(worst["miss_floor_gap"], lv_m / br_m)
                worst["cam_miss_over_lmvu_max"] = max(worst["cam_miss_over_lmvu_max"], vc[cm] / lv_m)
                worst["cam_miss_over_lmvu_min"] = min(worst["cam_miss_over_lmvu_min"], vc[cm] / lv_m)
                rows.append((M, k, d0, f0, b["ratio_sup"], vc.max() / mm, lv_m / br_m))
for kk, v in worst.items():
    print(f"  {kk:20s} {v:.6g}")
rows.sort(key=lambda r: -r[4])
print("  largest CaM/floor ratios (M,k,d,f, cam/floor, cam/minimax, LMVU_miss/HCR_miss):")
for r in rows[:5]:
    print("   ", r)
print("  largest LMVU_miss/HCR_miss gaps:")
for r in sorted(rows, key=lambda r: -r[6])[:4]:
    print("   ", r)
print("  largest CaM/true-minimax ratios:")
for r in sorted(rows, key=lambda r: -r[5])[:5]:
    print("   ", r)

print("\n== (b) Fisher efficiency at M=16,|S|=4,(P_d,P_fa)=(0.8,0.02) ==")
for p in (0.5, 0.8, 0.9, 0.95):
    r = fisher_coverage_rate(16, 4, 0.8, 0.02, p)
    print(f"  p={p}: I={r['fisher']:.4f} CRLB={r['crlb']:.4f} CaM={r['cam_var']:.4f} eff={r['efficiency']:.4f}")
# brute-force Fisher info for small M from the full pattern law (checks sufficiency of N)
M, k, d0, f0 = 6, 2, 0.8, 0.02
X = patterns(M); S = list(range(k))
d, f = sensor(M, S, d0, f0)
P = law_matrix(d, f, X)
Pin, Pout = P[:k].mean(0), P[k:].mean(0)
for p in (0.5, 0.9):
    mix = p * Pin + (1 - p) * Pout
    m = mix > 0
    Ib = float(((Pin[m] - Pout[m]) ** 2 / mix[m]).sum())
    print(f"  M=6,k=2,p={p}: full-pattern Fisher {Ib:.6f} vs count-N Fisher "
          f"{fisher_coverage_rate(M, k, d0, f0, p)['fisher']:.6f}")

print("\n== (c) look-through caveat: M=16, |S|=4, no blanking, (0.8,0.02) ==")
M, k = 16, 4
S = list(range(k))
d, f = sensor(M, S, 0.8, 0.02, blank=False)
phi = miss_target(S, M)
K, w = unbiased_weights(phi, d, f)
print("  linear minimax K =", round(K, 4), " worst-case var =", round(float(variance_by_hop(w, d, f).max()), 4))
hc = [hcr_lower_bound(phi, d, f, c) for c in (0, M - 1)]
print("  HCR floors (hit, miss) =", [round(x, 4) for x in hc])
X = patterns(M)
P = law_matrix(d, f, X)
print("  exact LMVU (hit, miss) =", round(lmvu(P, phi, 0), 4), round(lmvu(P, phi, M - 1), 4))
print("  exact minimax unbiased variance =", round(minimax_unbiased(P, phi, S), 4))

"""Theorem 13 with |S|>=1: exact-average form (P(miss) = eps) for all eps, and the
upper-bound form (P(miss) <= eps) up to M/(M+1). Also the conditioning repair's
monotonicity condition G(y) = h_b(y) + y log M + log(1-y) nondecreasing on [0,1/2] iff M >= 8."""
import math, numpy as np
from scipy.optimize import linprog
def hb(x): return 0.0 if x <= 0 or x >= 1 else -x*math.log(x)-(1-x)*math.log(1-x)
def H(p): p = p[p > 0]; return float(-(p*np.log(p)).sum())
def opt(p, eps, eq):
    p = np.sort(p)[::-1]; M = p.size; ks = np.arange(1, M+1)
    miss = np.array([1-p[:k].sum() for k in ks])
    kw = dict(A_eq=[np.ones(M), miss], b_eq=[1, eps]) if eq else dict(A_ub=[miss], b_ub=[eps], A_eq=[np.ones(M)], b_eq=[1])
    r = linprog(c=ks.astype(float), bounds=[(0, None)]*M, method="highs", **kw)
    return r.fun if r.status == 0 else None
rng = np.random.default_rng(3)
for eq, lab in ((True, "exact eps, any eps in [0,1)"), (False, "eps upper bound, eps <= M/(M+1)")):
    worst = np.inf
    for _ in range(6000):
        M = int(rng.integers(2, 17)); p = rng.dirichlet(np.full(M, rng.choice([0.1, 0.5, 1, 5, 50])))
        eps = float(rng.uniform(0, 1 if eq else M/(M+1)))
        v = opt(p, eps, eq)
        if v is None: continue
        worst = min(worst, v / math.exp(H(p) - hb(eps) - eps*math.log(M)))
    print(f"|S|>=1, {lab:34s}: min OPT/floor = {worst:.4f}")
for M in range(2, 12):
    print(f"M={M}: G'(1/2) = log M - 2 = {math.log(M)-2:+.3f}")

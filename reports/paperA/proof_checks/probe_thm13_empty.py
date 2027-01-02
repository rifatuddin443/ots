"""Theorem 13 with empty sets allowed: where does the floor first fail? (exact LP)"""
import math, numpy as np
"""Theorem 13: exact optimum (LP over randomised prefix sets) of the expected set size at
miss probability eps, for random hop laws, vs the floor exp(H - h_b(eps) - eps log M).
Tests: the Lemma, the theorem with empty sets allowed, eps beyond 1/2, the entropy
function's monotone range, and the achievability factor."""
import math
import numpy as np
from scipy.optimize import linprog


def hb(x):
    return 0.0 if x <= 0 or x >= 1 else -x * math.log(x) - (1 - x) * math.log(1 - x)


def H(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def opt_size(p, eps, allow_empty=True):
    """min E|S| over randomised sets with P(c not in S) <= eps (c ~ p independent of S)."""
    p = np.sort(p)[::-1]
    M = p.size
    ks = np.arange(0 if allow_empty else 1, M + 1)
    miss = np.array([1 - p[:k].sum() for k in ks])
    r = linprog(c=ks.astype(float), A_ub=[miss], b_ub=[eps], A_eq=[np.ones(ks.size)], b_eq=[1],
                bounds=[(0, None)] * ks.size, method="highs")
    return r.fun if r.status == 0 else math.inf


rng = np.random.default_rng(7)
for M in (2, 3, 4, 8, 16, 32):
    first_fail = None; worst_le_half = np.inf
    for eps in np.linspace(0.02, 0.98, 49):
        w = np.inf
        cands = [np.full(M, 1 / M)] + [rng.dirichlet(np.full(M, a)) for a in (0.1, 0.3, 1, 3, 30) for _ in range(12)]
        for p in cands:
            w = min(w, opt_size(p, eps, True) / math.exp(H(p) - hb(eps) - eps * math.log(M)))
        if eps <= 0.5: worst_le_half = min(worst_le_half, w)
        if w < 1 - 1e-9 and first_fail is None: first_fail = round(float(eps), 3)
    print(f"M={M}: min OPT/floor for eps<=1/2 = {worst_le_half:.4f}; first failing eps (empty sets allowed) = {first_fail}")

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


rng = np.random.default_rng(1)
# Lemma: H <= h_b(eps) + (1-eps) log k + eps log(M-k) for every set of size k
worst_lemma = -np.inf
for _ in range(20000):
    M = int(rng.integers(2, 10)); p = rng.dirichlet(np.full(M, rng.choice([0.2, 1, 5])))
    k = int(rng.integers(1, M)); idx = rng.permutation(M)[:k]
    eps = 1 - p[idx].sum()
    rhs = hb(eps) + (1 - eps) * math.log(k) + (eps * math.log(M - k) if eps > 0 else 0)
    worst_lemma = max(worst_lemma, H(p) - rhs)
print(f"Lemma: max [H - bound] over 20000 random cases = {worst_lemma:.2e} (<=0 required)")

for label, allow_empty, eps_hi in (("eps<=1/2, empty allowed", True, 0.5),
                                   ("eps<=1/2, |S|>=1", False, 0.5),
                                   ("1/2<eps<=M/(M+1), empty allowed", True, None),
                                   ("eps in (M/(M+1),1), empty allowed", True, 1.0)):
    worst = np.inf; arg = None
    for _ in range(6000):
        M = int(rng.integers(2, 9))
        p = rng.dirichlet(np.full(M, rng.choice([0.1, 0.5, 1, 5, 50])))
        if label.startswith("1/2<"):
            eps = float(rng.uniform(0.5, M / (M + 1)))
        elif label.startswith("eps in"):
            eps = float(rng.uniform(M / (M + 1), 1.0))
        else:
            eps = float(rng.uniform(0, eps_hi))
        val = opt_size(p, eps, allow_empty)
        floor = math.exp(H(p) - hb(eps) - eps * math.log(M))
        if val / floor < worst:
            worst, arg = val / floor, (M, round(eps, 3), np.round(np.sort(p)[::-1], 3))
    print(f"{label:38s}: min over cases of OPT/floor = {worst:.4f} (>=1 required)  at {arg[:2]}")

# per-realisation step log|S| >= h - h_b(eps) - eps log M fails when |S| = 0 (eps = 1):
M = 4; print("empty-set step: log 0 = -inf vs h - h_b(1) - log M =", math.log(M) - 0 - math.log(M))

# monotonicity of g(x) = h_b(x) + x log M: g'(x) = log((1-x)/x) + log M > 0 iff x < M/(M+1)
for M in (2, 16, 32):
    xs = np.linspace(1e-4, 1 - 1e-4, 100001)
    g = np.array([hb(x) for x in xs]) + xs * math.log(M)
    print(f"M={M}: argmax g = {xs[np.argmax(g)]:.4f}, M/(M+1) = {M / (M + 1):.4f}")

# achievability: uniform on L known to the jammer; OPT = (1-eps)L; ratio (1-eps) e^{h_b} M^eps
for (eps, M, L) in ((0.1, 32, 8), (0.1, 32, 32), (0.3, 32, 16)):
    p = np.r_[np.full(L, 1 / L), np.zeros(M - L)]
    val = opt_size(p, eps)
    floor = math.exp(math.log(L) - hb(eps) - eps * math.log(M))
    print(f"eps={eps}, M={M}, L={L}: OPT={val:.4f} (=(1-eps)L={(1 - eps) * L:.4f}), "
          f"OPT/floor={val / floor:.4f}, formula={(1 - eps) * math.exp(hb(eps)) * M ** eps:.4f}")

"""Shared helpers for the Paper A proof audit (exact enumeration over detection patterns)."""
import itertools
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/user/ots")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def qvec(d, f, c):
    q = np.array(f, dtype=float).copy()
    q[int(c)] = d[int(c)]
    return q


def patterns(M):
    return np.array(list(itertools.product([0, 1], repeat=M)), dtype=float)


def pattern_probs(d, f, c, X=None):
    """P_c(x) for every pattern x in {0,1}^M (product Bernoulli)."""
    M = len(d)
    X = patterns(M) if X is None else X
    q = qvec(d, f, c)
    return np.prod(np.where(X > 0.5, q, 1 - q), axis=1)


def law_matrix(d, f, X=None):
    M = len(d)
    X = patterns(M) if X is None else X
    return np.array([pattern_probs(d, f, c, X) for c in range(M)])  # M x 2^M

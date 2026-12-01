"""Statistics for headline claims: CIs, paired tests and family-wise correction.

Every headline comparison in the paper is *paired*: both methods see the identical
episode (same seed, same hidden sequence, same sensor draws), so the right test is on
the per-episode difference, not on two independent means. This module gives:

* :func:`paired_test` -- the paired bootstrap of the mean difference (95% CI and a
  two-sided bootstrap p-value) together with the Wilcoxon signed-rank p-value;
* :func:`wilson_ci` -- a binomial CI for rates estimated from pooled trials;
* :func:`holm` -- Holm-Bonferroni adjusted p-values across a family of comparisons, so
  "significant" means significant after accounting for how many claims are made;
* :func:`mean_ci` -- bootstrap CI of a mean (re-exported for convenience).
"""

from __future__ import annotations

import numpy as np

from fhew.metrics import bootstrap_ci


def mean_ci(values, alpha: float = 0.05, n_boot: int = 4000, seed: int = 0) -> dict:
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return {"mean": float("nan"), "ci": [float("nan"), float("nan")], "n": 0}
    lo, hi = bootstrap_ci(v, n_boot=n_boot, alpha=alpha, seed=seed)
    return {"mean": float(v.mean()), "ci": [float(lo), float(hi)], "n": int(v.size)}


def paired_test(a, b, *, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Paired comparison of per-episode scores ``a`` and ``b`` (same episodes).

    Returns the mean of ``a - b`` with a bootstrap CI, a two-sided bootstrap p-value for
    ``H0: E[a - b] = 0`` (from the centred bootstrap distribution), and the Wilcoxon
    signed-rank p-value (``nan`` when every difference is zero).
    """
    from scipy import stats

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have equal length")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    centred = boots - d.mean()
    p_boot = float(np.mean(np.abs(centred) >= abs(d.mean()) - 1e-15)) if d.any() else 1.0
    p_boot = max(p_boot, 1.0 / n_boot) if d.any() else 1.0
    if np.any(d != 0):
        try:
            p_w = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
        except ValueError:
            p_w = float("nan")
    else:
        p_w = float("nan")
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(d.mean()),
            "ci": [float(lo), float(hi)], "p_bootstrap": p_boot, "p_wilcoxon": p_w,
            "n": int(d.size)}


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> list[float]:
    """Wilson score interval for a binomial rate."""
    from scipy import stats

    if n == 0:
        return [float("nan"), float("nan")]
    z = stats.norm.ppf(1 - alpha / 2)
    p = successes / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def holm(pvalues) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        running = max(running, val)
        adj[i] = running
    return adj.tolist()

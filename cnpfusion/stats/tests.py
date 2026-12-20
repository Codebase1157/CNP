"""Wilcoxon signed-rank, Holm-Bonferroni correction, bootstrap CI."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.stats import wilcoxon


def wilcoxon_signed_rank(a: np.ndarray, b: np.ndarray, alternative: str = "two-sided") -> float:
    """Paired one- or two-sided Wilcoxon test. Returns the p-value."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or b.size < 2:
        return 1.0
    try:
        stat, p = wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
    except ValueError:
        return 1.0
    return float(p)


def holm_correction(p_values: List[float]) -> np.ndarray:
    """Holm-Bonferroni step-down multiple-testing correction."""
    p = np.asarray(p_values, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        v = (n - rank) * p[i]
        running = max(running, v)
        adj[i] = min(1.0, running)
    return adj


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float]:
    """Nonparametric percentile bootstrap CI for the mean."""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = x.size
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = x[idx].mean()
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return lo, hi

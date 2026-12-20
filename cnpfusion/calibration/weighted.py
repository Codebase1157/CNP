"""Weighted conformal risk control (Eq. 26) with a KDE weight."""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import gaussian_kde


def kde_weights(
    cal_features: np.ndarray,
    test_features: np.ndarray,
    bandwidth: Optional[float] = None,
) -> np.ndarray:
    """Likelihood ratio w_i = p_test(x_i) / p_cal(x_i) by two KDEs."""
    cal_features = np.asarray(cal_features)
    test_features = np.asarray(test_features)
    if cal_features.ndim == 1:
        cal_features = cal_features[:, None]
        test_features = test_features[:, None]
    kde_cal = gaussian_kde(cal_features.T, bw_method=bandwidth)
    kde_test = gaussian_kde(test_features.T, bw_method=bandwidth)
    pc = kde_cal(cal_features.T)
    pt = kde_test(cal_features.T)
    w = pt / (pc + 1e-12)
    w = np.clip(w, 1e-6, 1e3)
    return w / (w.sum() + 1e-12)


def weighted_conformal(
    nonconformity: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Weighted quantile per Eq. 26."""
    nonconformity = np.asarray(nonconformity, dtype=np.float64).ravel()
    weights = np.asarray(weights, dtype=np.float64).ravel()
    order = np.argsort(nonconformity)
    s = nonconformity[order]
    w = weights[order]
    cum = np.cumsum(w) / (w.sum() + 1e-12)
    idx = int(np.searchsorted(cum, 1 - alpha))
    idx = min(idx, s.size - 1)
    return float(s[idx])

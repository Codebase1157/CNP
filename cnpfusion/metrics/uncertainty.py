"""Uncertainty metrics: Eq. 20 sample std, sparsification / AUSE, Spearman rho."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.stats import spearmanr


def sample_std(samples: np.ndarray, axis: int = 0) -> np.ndarray:
    """Per-pixel standard deviation of the K posterior samples (Eq. 20)."""
    return np.std(samples, axis=axis, ddof=1)


def sparsification_curve(err: np.ndarray, uncert: np.ndarray, n_steps: int = 20) -> np.ndarray:
    """Sparsification: remove pixels in order of highest uncertainty and
    report mean error. Lower is better; an oracle sorts by true error."""
    err = np.asarray(err).ravel()
    uncert = np.asarray(uncert).ravel()
    order_un = np.argsort(-uncert)  # largest uncertainty first
    curve = []
    for k in range(n_steps):
        frac = k / n_steps
        keep = int((1 - frac) * err.size)
        if keep <= 0:
            curve.append(0.0)
        else:
            curve.append(float(err[order_un[-keep:]].mean()))
    return np.asarray(curve)


def ause(err: np.ndarray, uncert: np.ndarray, n_steps: int = 20) -> float:
    """Area Under the Sparsification Error curve."""
    err = np.asarray(err).ravel()
    uncert = np.asarray(uncert).ravel()
    s_un = sparsification_curve(err, uncert, n_steps=n_steps)
    s_or = sparsification_curve(err, err, n_steps=n_steps)
    return float(np.trapz(s_un - s_or) / n_steps)


def spearman_rho(uncert: np.ndarray, err: np.ndarray) -> float:
    """Spearman's rho between per-pixel uncertainty and true error."""
    r, _ = spearmanr(np.asarray(uncert).ravel(), np.asarray(err).ravel())
    return float(r)

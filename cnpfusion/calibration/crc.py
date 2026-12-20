"""Split conformal prediction: pick lambda-hat (Eq. 23), coverage, MIW."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def split_conformal(
    nonconformity: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Return the empirical (1 - alpha)-quantile lambda-hat.

    For n calibration scores, lambda-hat = s_{ceil((n+1)(1-alpha))}.
    """
    nonconformity = np.asarray(nonconformity, dtype=np.float64).ravel()
    n = nonconformity.size
    if n == 0:
        raise ValueError("empty calibration set")
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(max(q_level, 0.0), 1.0)
    return float(np.quantile(nonconformity, q_level, method="higher"))


def coverage(residuals: np.ndarray, lam_hat: float) -> float:
    """Empirical coverage of the lambda-hat ball."""
    r = np.asarray(residuals).ravel()
    return float((r <= lam_hat).mean())


def mean_interval_width(lam_hat: float, per_unit_scale: np.ndarray) -> float:
    """MIW: the average width of the conformal interval on the test units.

    per_unit_scale : (n_test,) a per-unit scale, e.g. sample std averaged over
    the pixel grid.
    """
    return float((lam_hat * per_unit_scale).mean())

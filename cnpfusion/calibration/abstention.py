"""Selective prediction: tau(c) threshold and the risk-coverage curve (Eq. 27).

Important: Sec. V-K keeps a fraction c of pixels, rejecting those *above*
tau(c), so tau(c) is the c-quantile of the heuristic score, not (1 - c).
"""
from __future__ import annotations

from typing import Callable, Tuple

import numpy as np


def tau_of_c(scores: np.ndarray, c: float) -> float:
    """Return the c-quantile of the score (keep pixels with score <= tau)."""
    s = np.asarray(scores).ravel()
    c = float(np.clip(c, 1e-6, 1.0 - 1e-6))
    return float(np.quantile(s, c, method="linear"))


def risk_coverage_curve(
    scores: np.ndarray,
    losses: np.ndarray,
    coverages: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a risk-coverage curve.

    scores   : per-pixel abstention heuristic (lower = more confident).
    losses   : per-pixel error (0 if correct, 1 if wrong), or any scalar loss.
    coverages : the coverage grid to sweep over.
    """
    s = np.asarray(scores).ravel()
    l = np.asarray(losses).ravel()
    if coverages is None:
        coverages = np.linspace(0.05, 1.0, 20)
    risks = []
    for c in coverages:
        tau = tau_of_c(s, c)
        keep = s <= tau
        if keep.sum() == 0:
            risks.append(float("nan"))
        else:
            risks.append(float(l[keep].mean()))
    return coverages, np.asarray(risks)

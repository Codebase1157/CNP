"""Eq. 23 coverage: empirical coverage >= 1 - alpha with high probability."""
from __future__ import annotations

import numpy as np

from cnpfusion.calibration import split_conformal, coverage


def test_split_conformal_marginal_coverage() -> None:
    rng = np.random.default_rng(0)
    scores = np.abs(rng.normal(size=2000))
    cal, test = scores[:1000], scores[1000:]
    for alpha in [0.05, 0.10, 0.20]:
        lam = split_conformal(cal, alpha=alpha)
        c = coverage(test, lam)
        # with n=1000 the empirical coverage stays within a few % of 1-alpha
        assert c >= 1 - alpha - 0.03, (alpha, c)

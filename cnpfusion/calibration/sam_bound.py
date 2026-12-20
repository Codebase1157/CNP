"""SAM-angle conformal bound (Eq. 25)."""
from __future__ import annotations

import numpy as np


def sam_angle_bound(
    cal_sam: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """lambda-hat for the SAM nonconformity score (upper bound on the angle)."""
    cal = np.asarray(cal_sam, dtype=np.float64).ravel()
    n = cal.size
    q = np.ceil((n + 1) * (1 - alpha)) / n
    q = min(max(q, 0.0), 1.0)
    return float(np.quantile(cal, q, method="higher"))

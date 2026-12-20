"""No-reference quality metrics: D_lambda, D_S, QNR (Wald 2000)."""
from __future__ import annotations

import numpy as np

from .reference import sam as _sam


def _quality_q(x: np.ndarray, y: np.ndarray) -> float:
    """Universal image quality index Q."""
    x = x.astype(np.float64).ravel()
    y = y.astype(np.float64).ravel()
    mx, my = x.mean(), y.mean()
    sx, sy = x.var(), y.var()
    cov = ((x - mx) * (y - my)).mean()
    num = 4 * cov * mx * my
    den = (sx + sy) * (mx ** 2 + my ** 2) + 1e-12
    return float(num / den)


def d_lambda(fused: np.ndarray, ms: np.ndarray, p: int = 1) -> float:
    """Spectral distortion D_lambda."""
    L = fused.shape[-1]
    inner = 0.0
    for a in range(L):
        for b in range(L):
            if a == b:
                continue
            qf = _quality_q(fused[..., a], fused[..., b])
            qm = _quality_q(ms[..., a], ms[..., b])
            inner += abs(qf - qm) ** p
    val = (inner / (L * (L - 1))) ** (1.0 / p)
    return float(val)


def d_s(fused: np.ndarray, ms: np.ndarray, pan: np.ndarray, q: int = 1) -> float:
    """Spatial distortion D_S."""
    L = fused.shape[-1]
    inner = 0.0
    for c in range(L):
        qf = _quality_q(fused[..., c], pan)
        qm = _quality_q(ms[..., c], pan)
        inner += abs(qf - qm) ** q
    return float((inner / L) ** (1.0 / q))


def qnr(fused: np.ndarray, ms: np.ndarray, pan: np.ndarray, alpha: int = 1, beta: int = 1) -> float:
    return float((1 - d_lambda(fused, ms)) ** alpha * (1 - d_s(fused, ms, pan)) ** beta)

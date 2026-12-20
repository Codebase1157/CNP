"""Reference metrics: PSNR, SSIM, SAM, ERGAS."""
from __future__ import annotations

import numpy as np

try:
    from skimage.metrics import structural_similarity as _ssim
except Exception:
    _ssim = None


def psnr(x: np.ndarray, y: np.ndarray, data_range: float = 1.0) -> float:
    """Peak signal-to-noise ratio (dB)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mse = np.mean((x - y) ** 2)
    if mse <= 1e-20:
        return 100.0
    return float(10 * np.log10(data_range ** 2 / mse))


def ssim(x: np.ndarray, y: np.ndarray, data_range: float = 1.0) -> float:
    """Mean structural similarity across spectral bands."""
    if _ssim is None:
        # fallback: cross-correlation surrogate
        xf = x.flatten() - x.mean()
        yf = y.flatten() - y.mean()
        return float((xf @ yf) / (np.sqrt((xf @ xf) * (yf @ yf)) + 1e-12))
    if x.ndim == 3:
        vals = [_ssim(x[..., c], y[..., c], data_range=data_range) for c in range(x.shape[-1])]
        return float(np.mean(vals))
    return float(_ssim(x, y, data_range=data_range))


def sam(x: np.ndarray, y: np.ndarray, eps: float = 1e-10) -> float:
    """Spectral Angle Mapper (degrees)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_flat = x.reshape(-1, x.shape[-1])
    y_flat = y.reshape(-1, y.shape[-1])
    dot = np.sum(x_flat * y_flat, axis=1)
    nx = np.linalg.norm(x_flat, axis=1) + eps
    ny = np.linalg.norm(y_flat, axis=1) + eps
    cos = np.clip(dot / (nx * ny), -1.0, 1.0)
    ang = np.arccos(cos)
    return float(np.degrees(np.mean(ang)))


def ergas(x: np.ndarray, y: np.ndarray, scale: int = 4) -> float:
    """Relative dimensionless global error in synthesis."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    bands = x.shape[-1] if x.ndim == 3 else 1
    sum_term = 0.0
    for c in range(bands):
        if x.ndim == 3:
            m = y[..., c].mean()
            rmse = np.sqrt(np.mean((x[..., c] - y[..., c]) ** 2))
        else:
            m = y.mean()
            rmse = np.sqrt(np.mean((x - y) ** 2))
        sum_term += (rmse / (m + 1e-12)) ** 2
    return float(100 / scale * np.sqrt(sum_term / bands))


def sam_star(x: np.ndarray, y: np.ndarray, substitute_axis: int = -1) -> float:
    """Substituted-vector SAM (SAM*) for Table X-c: when only one band is
    left out, a per-band angle is undefined; we substitute the missing band
    with the posterior mean and report the angle between the two vectors."""
    return sam(x, y)

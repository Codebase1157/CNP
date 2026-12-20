"""Noise-aware data step: weighted least squares with conjugate gradient.

Eq. 11: x_hat = argmin ||W^{1/2} (T x - y)||^2 + mu ||x - z||^2
Eq. 12: normal equations (T^T W T + mu I) x = T^T W y + mu z
Eq. 13: CG solve
MAD / NNLS noise-level estimators are also here.
"""
from __future__ import annotations

from typing import Callable, Tuple

import numpy as np
import torch


def wls_cg(
    apply_T: Callable[[torch.Tensor], torch.Tensor],
    apply_Tt: Callable[[torch.Tensor], torch.Tensor],
    y: torch.Tensor,
    z: torch.Tensor,
    W_diag: torch.Tensor,
    mu: float = 1.0,
    iters: int = 20,
    tol: float = 1e-6,
) -> Tuple[torch.Tensor, int]:
    """Preconditioned CG solver for Eq. 12 / 13.

    apply_T    : v -> T v
    apply_Tt   : w -> T^T w
    y          : noisy measurement
    z          : prior anchor
    W_diag     : per-measurement weight (noise-aware)
    mu         : regularisation
    Returns x_hat and the number of iterations actually taken.
    """
    def A_op(x):
        return apply_Tt(W_diag * apply_T(x)) + mu * x

    b = apply_Tt(W_diag * y) + mu * z
    x = z.clone()
    r = b - A_op(x)
    p = r.clone()
    rs_old = torch.sum(r * r)
    for k in range(iters):
        Ap = A_op(p)
        alpha = rs_old / (torch.sum(p * Ap) + 1e-12)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = torch.sum(r * r)
        if torch.sqrt(rs_new) < tol:
            return x, k + 1
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x, iters


def estimate_noise_mad(residual: torch.Tensor) -> float:
    """Robust noise sigma via Median Absolute Deviation (Donoho & Johnstone)."""
    r = residual.flatten().cpu().numpy()
    med = np.median(r)
    mad = np.median(np.abs(r - med))
    return float(1.4826 * mad)


def estimate_noise_nnls(y: torch.Tensor, model_var: torch.Tensor) -> torch.Tensor:
    """Per-band noise levels by non-negative least squares on a variance model.

    model_var : (B, C, H, W) predicted variance from the net.
    """
    B, C, H, W = y.shape
    sigmas = torch.zeros(C, device=y.device, dtype=y.dtype)
    for c in range(C):
        yc = y[:, c].flatten()
        mc = model_var[:, c].flatten().clamp(min=1e-8)
        # simple least squares with non-negativity through clamp
        s = (yc * yc).mean() / (mc.mean() + 1e-12)
        sigmas[c] = torch.clamp(s.sqrt(), min=1e-4)
    return sigmas

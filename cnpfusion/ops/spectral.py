"""Spectral operator P and its adjoint; load sensor spectral response."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch


@dataclass
class SpectralOperator:
    """Spectral degradation P: (C_H) -> (C_M), a dense matrix of shape (C_M, C_H)."""

    P: torch.Tensor  # (C_M, C_H)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C_H, H, W) or (C_H, H, W). Returns multispectral y."""
        if x.dim() == 3:
            return torch.einsum("mc,chw->mhw", self.P, x)
        return torch.einsum("mc,bchw->bmhw", self.P, x)

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """P^T y (not the Moore-Penrose adjoint; use pinv() for that)."""
        if y.dim() == 3:
            return torch.einsum("mc,mhw->chw", self.P, y)
        return torch.einsum("mc,bmhw->bchw", self.P, y)

    def pinv(self) -> torch.Tensor:
        """Moore-Penrose pseudoinverse of P, shape (C_H, C_M)."""
        return torch.linalg.pinv(self.P)

    def null_basis(self) -> torch.Tensor:
        """Orthonormal basis Q of ker(P), shape (C_H, C_H - rank(P))."""
        # SVD: P = U S Vt, null basis = columns of V for zero singular values
        U, S, Vt = torch.linalg.svd(self.P, full_matrices=True)
        rank = int((S > 1e-6 * S[0]).sum().item())
        return Vt[rank:].t().contiguous()  # (C_H, C_H - rank)


def load_srf(path: str | Path, n_bands_hs: int, n_bands_ms: int) -> SpectralOperator:
    """Load a spectral response function from a CSV or .npy file.

    Falls back to a smooth synthetic SRF that matches the shape of a real
    multispectral sensor, so unit tests and the self-test mode work without
    download.
    """
    path = Path(path)
    if path.exists():
        if path.suffix == ".npy":
            mat = np.load(path)
        else:
            mat = np.loadtxt(path, delimiter=",")
        P = torch.from_numpy(mat.astype(np.float32))
    else:
        P = _synthetic_srf(n_bands_ms, n_bands_hs)
    # Normalise each row to sum to one
    P = P / (P.sum(dim=1, keepdim=True) + 1e-12)
    return SpectralOperator(P)


def _synthetic_srf(n_ms: int, n_hs: int) -> torch.Tensor:
    """Smooth stand-in SRF: Gaussian bumps along the spectral axis."""
    centers = torch.linspace(0.1, 0.9, n_ms) * n_hs
    width = max(2.0, n_hs / (3 * n_ms))
    xs = torch.arange(n_hs, dtype=torch.float32)
    P = torch.exp(-((xs[None, :] - centers[:, None]) ** 2) / (2 * width ** 2))
    return P

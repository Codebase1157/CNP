"""Degradation sampler D: HR-HSI -> (LR-HSI, HR-MSI) with the U1-U6 unseen settings."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch

from ..ops.spatial import (
    SpatialOperator,
    anisotropic_psf,
    defocus_disk_psf,
    make_separable_psf,
)
from ..ops.spectral import SpectralOperator, load_srf


@dataclass
class DegradationSampler:
    scale: int = 4
    sigma_psf: float = 1.5
    psf_size: int = 7
    noise_std: float = 0.01
    srf: Optional[SpectralOperator] = None
    separable: bool = True

    def sample(self, hr_hsi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (LR-HSI, HR-MSI) from an HR-HSI of shape (B, C_H, H, W)."""
        if hr_hsi.dim() == 3:
            hr_hsi = hr_hsi.unsqueeze(0)
        psf = make_separable_psf(self.sigma_psf, self.psf_size)
        A = SpatialOperator(psf=psf, scale=self.scale, separable=self.separable)
        lr_hsi = A.forward(hr_hsi)
        if self.srf is None:
            raise RuntimeError("supply srf before sampling")
        hr_msi = self.srf.forward(hr_hsi)
        if self.noise_std > 0:
            lr_hsi = lr_hsi + self.noise_std * torch.randn_like(lr_hsi)
            hr_msi = hr_msi + self.noise_std * torch.randn_like(hr_msi)
        return lr_hsi, hr_msi


def make_standard_degradation(scale: int, srf_path: str, n_hs: int, n_ms: int) -> DegradationSampler:
    srf = load_srf(srf_path, n_hs, n_ms)
    return DegradationSampler(scale=scale, srf=srf, separable=True)


def make_unseen_psf(kind: str) -> torch.Tensor:
    """Return the PSF for one of U1-U6."""
    k = kind.lower()
    if k == "u1":
        return anisotropic_psf(sigma_x=2.3, sigma_y=0.8, theta=np.pi / 6, size=15)
    if k == "u2":
        return defocus_disk_psf(radius=3.0, size=15)
    if k == "u3":
        return make_separable_psf(1.7, 9)
    if k == "u4":
        return make_separable_psf(1.5, 7)
    if k == "u5":
        return make_separable_psf(1.5, 7)
    if k == "u6":
        return make_separable_psf(1.5, 7)
    raise ValueError(f"unknown unseen kind {kind}")

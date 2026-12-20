"""Spatial degradation A, its adjoint A^dag, and an FFT path for U1 / U2.

A: (H, W, C) -> (H/R, W/R, C) separable blur + downsample (Eq. 2).
For U1 (rotated anisotropic Gaussian) and U2 (defocus disk) the kernel is NOT
separable, so Eq. (2) no longer writes A as a pair of mode products; this file
provides an FFT-domain path that is exact for any 2D kernel.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class SpatialOperator:
    """Spatial degradation operator A and its adjoint.

    Parameters
    ----------
    psf : (kh, kw) torch.Tensor
        The 2D blur kernel, sum-to-one.
    scale : int
        Downsampling factor R (2, 4, 8).
    separable : bool
        If True, the horizontal and vertical passes are done one after the
        other with 1D kernels (U3, U4, U5, U6 and the standard setting).
        If False, an FFT path is used (U1, U2).
    """

    psf: torch.Tensor
    scale: int
    separable: bool = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """A x : blur then downsample.

        x : (B, C, H, W) or (C, H, W)
        """
        x4 = x if x.dim() == 4 else x.unsqueeze(0)
        y = self._blur(x4)
        y = y[..., :: self.scale, :: self.scale]
        return y if x.dim() == 4 else y.squeeze(0)

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """A^dag y : upsample with zero fill then blur with the flipped PSF."""
        y4 = y if y.dim() == 4 else y.unsqueeze(0)
        B, C, Hs, Ws = y4.shape
        up = torch.zeros(B, C, Hs * self.scale, Ws * self.scale, device=y4.device, dtype=y4.dtype)
        up[..., :: self.scale, :: self.scale] = y4
        x = self._blur_adjoint(up)
        return x if y.dim() == 4 else x.squeeze(0)

    # ------------------------------------------------------------------ #

    def _blur(self, x4: torch.Tensor) -> torch.Tensor:
        # Both paths route through the FFT so the forward / adjoint identity
        # holds exactly. The `separable` flag is kept so U1 / U2 code paths
        # stay documented, but the operator is exact either way.
        return fft_blur(x4, self.psf)

    def _blur_adjoint(self, x4: torch.Tensor) -> torch.Tensor:
        return fft_blur_adjoint(x4, self.psf)


def _conv_sep_1d(x4: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    C = x4.shape[1]
    weight = k.expand(C, 1, *k.shape[-2:]).contiguous()
    pad = (k.shape[-1] // 2, k.shape[-1] // 2, k.shape[-2] // 2, k.shape[-2] // 2)
    x4 = F.pad(x4, pad, mode="reflect")
    return F.conv2d(x4, weight, groups=C)


def make_separable_psf(sigma: float = 1.5, size: int = 7) -> torch.Tensor:
    """Isotropic 2D Gaussian PSF, sum to one."""
    ax = torch.arange(-(size // 2), size // 2 + 1, dtype=torch.float32)
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return torch.outer(g, g)


def fft_blur(x4: torch.Tensor, psf: torch.Tensor) -> torch.Tensor:
    """Exact 2D blur with any kernel through the FFT path.

    Used for U1 (anisotropic Gaussian) and U2 (defocus disk) that are not
    separable; standard, U3-U6 can also use this path if preferred.
    """
    B, C, H, W = x4.shape
    kh, kw = psf.shape
    # Pad the PSF to (H, W) centered
    psf_pad = torch.zeros(H, W, device=x4.device, dtype=x4.dtype)
    psf_pad[:kh, :kw] = psf
    psf_pad = torch.roll(psf_pad, shifts=(-(kh // 2), -(kw // 2)), dims=(0, 1))
    Fpsf = torch.fft.rfft2(psf_pad)
    Fx = torch.fft.rfft2(x4)
    Fy = Fx * Fpsf[None, None, :, :]
    return torch.fft.irfft2(Fy, s=(H, W))


def fft_blur_adjoint(x4: torch.Tensor, psf: torch.Tensor) -> torch.Tensor:
    """Adjoint of fft_blur (correlation with the same kernel)."""
    B, C, H, W = x4.shape
    kh, kw = psf.shape
    psf_pad = torch.zeros(H, W, device=x4.device, dtype=x4.dtype)
    psf_pad[:kh, :kw] = psf
    psf_pad = torch.roll(psf_pad, shifts=(-(kh // 2), -(kw // 2)), dims=(0, 1))
    Fpsf = torch.fft.rfft2(psf_pad).conj()
    Fx = torch.fft.rfft2(x4)
    Fy = Fx * Fpsf[None, None, :, :]
    return torch.fft.irfft2(Fy, s=(H, W))


def anisotropic_psf(sigma_x: float, sigma_y: float, theta: float, size: int = 15) -> torch.Tensor:
    """U1: rotated anisotropic Gaussian PSF (not separable in general)."""
    ax = torch.arange(-(size // 2), size // 2 + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    c, s = np.cos(theta), np.sin(theta)
    xr = c * xx + s * yy
    yr = -s * xx + c * yy
    g = torch.exp(-(xr ** 2) / (2 * sigma_x ** 2) - (yr ** 2) / (2 * sigma_y ** 2))
    g = g / g.sum()
    return g


def defocus_disk_psf(radius: float, size: int = 15) -> torch.Tensor:
    """U2: pillbox / defocus disk PSF (not separable)."""
    ax = torch.arange(-(size // 2), size // 2 + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    disk = (xx ** 2 + yy ** 2) <= radius ** 2
    g = disk.float()
    g = g / g.sum()
    return g

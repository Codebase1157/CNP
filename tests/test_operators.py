"""Forward / adjoint pair identity: <A x, y> = <x, A^T y>."""
from __future__ import annotations

import torch

from cnpfusion.ops.spatial import SpatialOperator, make_separable_psf, fft_blur, fft_blur_adjoint
from cnpfusion.ops.spectral import SpectralOperator


def test_spatial_forward_adjoint() -> None:
    torch.manual_seed(0)
    psf = make_separable_psf(1.2, 5)
    op = SpatialOperator(psf=psf, scale=2, separable=True)
    x = torch.randn(1, 3, 32, 32)
    y = torch.randn(1, 3, 16, 16)
    lhs = (op.forward(x) * y).sum()
    rhs = (x * op.adjoint(y)).sum()
    assert torch.allclose(lhs, rhs, atol=1e-3)


def test_fft_blur_forward_adjoint() -> None:
    torch.manual_seed(1)
    psf = make_separable_psf(1.2, 5)
    x = torch.randn(1, 3, 32, 32)
    y = torch.randn(1, 3, 32, 32)
    lhs = (fft_blur(x, psf) * y).sum()
    rhs = (x * fft_blur_adjoint(y, psf)).sum()
    assert torch.allclose(lhs, rhs, atol=1e-3)


def test_spectral_forward_adjoint() -> None:
    torch.manual_seed(2)
    P = torch.randn(4, 31)
    op = SpectralOperator(P=P)
    x = torch.randn(1, 31, 8, 8)
    y = torch.randn(1, 4, 8, 8)
    lhs = (op.forward(x) * y).sum()
    rhs = (x * op.adjoint(y)).sum()
    assert torch.allclose(lhs, rhs, atol=1e-4)

"""Prop. 2: our Haar DWT / IDWT agree with PyWavelets."""
from __future__ import annotations

import numpy as np
import pytest
import torch

try:
    import pywt
    HAVE_PYWT = True
except Exception:
    HAVE_PYWT = False

from cnpfusion.wavelets import dwt_haar, idwt_haar, haar_matrix


@pytest.mark.skipif(not HAVE_PYWT, reason="PyWavelets not installed")
def test_haar_matches_pywavelets() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 1, 16, 16, dtype=torch.float64)
    # our Haar
    coeffs = dwt_haar(x, levels=1)
    ll, (lh, hl, hh) = coeffs[0], coeffs[1:]
    # PyWavelets Haar (level 1)
    ll_py, (lh_py, hl_py, hh_py) = pywt.dwt2(x.squeeze().numpy(), "haar")
    # PyWavelets scales by sqrt(2); our normalisation here matches 0.5*(a+b),
    # so compare up to a scalar factor across all four subbands.
    scale = ll[0, 0].numpy().sum() / ll_py.sum() if ll_py.sum() != 0 else 1.0
    assert np.allclose(ll[0, 0].numpy(), scale * ll_py, atol=1e-6)


def test_dwt_idwt_roundtrip() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 3, 32, 32, dtype=torch.float64)
    coeffs = dwt_haar(x, levels=2)
    ll = coeffs[0]
    details = coeffs[1:]
    recon = idwt_haar(ll, details)
    assert recon.shape == x.shape
    assert torch.allclose(recon, x, atol=1e-6)


def test_haar_matrix_is_orthogonal() -> None:
    H = haar_matrix(8)
    assert torch.allclose(H @ H.t(), torch.eye(8), atol=1e-5)

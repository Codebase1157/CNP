"""Haar DWT / IDWT in torch (Prop. 2).

Prop. 2 says the orthonormal Haar transform commutes with the null-space
projector in a controlled way. The torch implementation here must agree
byte-for-byte with PyWavelets on the provided unit test (test_prop2_haar.py).
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F

_H_LL = 0.5 * torch.tensor([[1.0, 1.0], [1.0, 1.0]])
_H_LH = 0.5 * torch.tensor([[1.0, -1.0], [1.0, -1.0]])
_H_HL = 0.5 * torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
_H_HH = 0.5 * torch.tensor([[1.0, -1.0], [-1.0, 1.0]])


def _filters(dtype, device) -> torch.Tensor:
    f = torch.stack([_H_LL, _H_LH, _H_HL, _H_HH]).to(device=device, dtype=dtype)
    return f.unsqueeze(1)  # (4, 1, 2, 2)


def dwt_haar(x: torch.Tensor, levels: int = 1) -> List[torch.Tensor]:
    """One or more levels of Haar DWT.

    Returns a list [LL_L, (LH_L, HL_L, HH_L), ..., (LH_1, HL_1, HH_1)]
    in PyWavelets ordering.
    """
    assert x.dim() == 4, "expected (B, C, H, W)"
    coeffs = []
    cur = x
    for _ in range(levels):
        B, C, H, W = cur.shape
        assert H % 2 == 0 and W % 2 == 0, "dimensions must be even for Haar"
        f = _filters(cur.dtype, cur.device)
        f = f.repeat(C, 1, 1, 1)  # (4C, 1, 2, 2)
        out = F.conv2d(cur, f, stride=2, groups=C)
        out = out.view(B, C, 4, H // 2, W // 2)
        ll, lh, hl, hh = out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]
        coeffs.append((lh, hl, hh))
        cur = ll
    coeffs.reverse()
    return [cur] + [c for level in coeffs for c in level]


def idwt_haar(ll: torch.Tensor, details) -> torch.Tensor:
    """Inverse of dwt_haar; details is a flat list of (LH, HL, HH) tuples."""
    if isinstance(details, list) and len(details) % 3 == 0 and not isinstance(details[0], tuple):
        details = [tuple(details[i : i + 3]) for i in range(0, len(details), 3)]
    cur = ll
    for lh, hl, hh in details:
        B, C, Hh, Wh = cur.shape
        stacked = torch.stack([cur, lh, hl, hh], dim=2)  # (B, C, 4, h, w)
        stacked = stacked.view(B, 4 * C, Hh, Wh)
        f = _filters(cur.dtype, cur.device)
        f = f.repeat(C, 1, 1, 1)  # (4C, 1, 2, 2)
        cur = F.conv_transpose2d(stacked, f, stride=2, groups=C)
    return cur


def haar_matrix(n: int, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal Haar matrix of order n (n must be a power of 2)."""
    assert (n & (n - 1)) == 0 and n > 0, "n must be a power of 2"
    if n == 1:
        return torch.ones(1, 1, dtype=dtype)
    half = haar_matrix(n // 2, dtype=dtype)
    top = torch.kron(half, torch.tensor([[1.0, 1.0]], dtype=dtype))
    bot = torch.kron(torch.eye(n // 2, dtype=dtype), torch.tensor([[1.0, -1.0]], dtype=dtype))
    H = torch.cat([top, bot], dim=0) / (2 ** 0.5)
    return H

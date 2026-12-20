"""Null-space basis Z_r (Eq. 6), projector Pi_N (Eq. 7), dim of N (Eq. 9).

The null space of the joint operator T(x) = (A x, P x) is the intersection of
ker(A) and ker(P). Prop. 1 states dim N = dim ker(A) + dim ker(P) under a
rank condition; Cor. 1 gives Z_r as the orthonormal basis built below.
"""
from __future__ import annotations

from typing import Tuple

import torch


def null_basis(A_mat: torch.Tensor, P_mat: torch.Tensor, tol: float = 1e-6) -> torch.Tensor:
    """Orthonormal basis Z_r of ker(A) ∩ ker(P).

    A_mat : (M_a, N) matrix form of A on the chosen patch.
    P_mat : (M_p, N) matrix form of P on the chosen spectral axis.
    Returns Z_r of shape (N, r) with r = dim N, columns orthonormal.
    """
    T = torch.cat([A_mat, P_mat], dim=0)  # stacked constraint
    U, S, Vt = torch.linalg.svd(T, full_matrices=True)
    rank = int((S > tol * S[0]).sum().item()) if S.numel() > 0 else 0
    Z = Vt[rank:].t().contiguous()  # (N, r)
    return Z


def project_null(Z_r: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Pi_N v = Z_r Z_r^T v  (Eq. 7)."""
    return Z_r @ (Z_r.t() @ v)


def null_dim(dim_ker_A: int, dim_ker_P: int, overlap: int = 0) -> int:
    """dim N = dim ker(A) + dim ker(P) - overlap  (Eq. 9).

    For the paper's operators the overlap is 0 under the rank condition of
    Prop. 1, so this returns dim ker(A) + dim ker(P).
    """
    return int(dim_ker_A + dim_ker_P - overlap)

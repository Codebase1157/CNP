r"""Prop. 1 and Cor. 1: Z_r is a basis of ker(A) \cap ker(P)."""
from __future__ import annotations

import torch

from cnpfusion.ops.nullspace import null_basis, project_null


def test_null_basis_annihilates_both_operators() -> None:
    torch.manual_seed(0)
    A = torch.randn(10, 40)
    P = torch.randn(6, 40)
    Z = null_basis(A, P)
    # Z columns orthonormal
    gram = Z.t() @ Z
    assert torch.allclose(gram, torch.eye(gram.shape[0]), atol=1e-5)
    # Z lies in both null spaces
    assert (A @ Z).abs().max() < 1e-4
    assert (P @ Z).abs().max() < 1e-4


def test_projector_is_idempotent() -> None:
    torch.manual_seed(1)
    A = torch.randn(8, 32)
    P = torch.randn(4, 32)
    Z = null_basis(A, P)
    v = torch.randn(32)
    pv = project_null(Z, v)
    ppv = project_null(Z, pv)
    assert torch.allclose(pv, ppv, atol=1e-5)

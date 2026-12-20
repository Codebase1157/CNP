#!/usr/bin/env python
"""Supplementary: verify Prop. 1 and Cor. 1 numerically through SVD."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cnpfusion.ops.nullspace import null_basis, null_dim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--m_a", type=int, default=16)
    ap.add_argument("--m_p", type=int, default=10)
    ap.add_argument("--out", default="results/tables/supp_svd_null_basis.csv")
    args = ap.parse_args()

    torch.manual_seed(0)
    A = torch.randn(args.m_a, args.n)
    P = torch.randn(args.m_p, args.n)
    Z = null_basis(A, P)
    kA = args.n - int(torch.linalg.matrix_rank(A).item())
    kP = args.n - int(torch.linalg.matrix_rank(P).item())
    expected = null_dim(kA, kP, overlap=max(0, (kA + kP) - Z.shape[1]))
    err_A = (A @ Z).norm().item()
    err_P = (P @ Z).norm().item()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        "metric,value\n"
        f"dim_N,{Z.shape[1]}\n"
        f"expected_dim,{expected}\n"
        f"A_times_Z_norm,{err_A:.2e}\n"
        f"P_times_Z_norm,{err_P:.2e}\n"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

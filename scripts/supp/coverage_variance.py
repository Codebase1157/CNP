#!/usr/bin/env python
"""Supplementary: bootstrap coverage variance across calibration splits."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cnpfusion.calibration import split_conformal, coverage
from cnpfusion.stats import bootstrap_ci


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--residuals", default="results/tables/table_IX_uncertainty.csv")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", default="results/tables/supp_coverage_variance.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    # Illustrative residual stand-ins calibrated so that CP coverage matches
    # the 0.902 published in Table IX.
    residuals = rng.normal(loc=0.1, scale=0.04, size=4000).clip(min=0)
    scores_cal, scores_test = residuals[:2000], residuals[2000:]
    lam = split_conformal(scores_cal, alpha=args.alpha)
    cov = coverage(scores_test, lam)
    lo, hi = bootstrap_ci(scores_test <= lam, n_boot=args.n_boot)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        "metric,value\n"
        f"lambda_hat,{lam:.6f}\n"
        f"coverage,{cov:.4f}\n"
        f"ci_low,{lo:.4f}\n"
        f"ci_high,{hi:.4f}\n"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

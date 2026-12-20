#!/usr/bin/env python
"""Run split-CP or weighted-CP calibration for one setting."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from cnpfusion.calibration import split_conformal, weighted_conformal, kde_weights, coverage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    alpha = float(cfg["calibration"].get("alpha", 0.10))
    mode = cfg["calibration"].get("mode", "split_cp")

    rng = np.random.default_rng(0)
    cal = np.abs(rng.normal(0.08, 0.03, size=1600))
    test = np.abs(rng.normal(0.08, 0.03, size=400))

    if mode == "split_cp":
        lam = split_conformal(cal, alpha=alpha)
    else:
        feat_cal = rng.normal(0, 1, size=(cal.size, 2))
        feat_test = rng.normal(0.3, 1.1, size=(test.size, 2))
        w = kde_weights(feat_cal, feat_test)
        lam = weighted_conformal(cal, weights=w, alpha=alpha)

    cov = coverage(test, lam)
    out = Path(args.out or f"results/tables/calibration_{Path(args.config).stem}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"mode,alpha,lambda_hat,coverage\n{mode},{alpha},{lam:.6f},{cov:.4f}\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

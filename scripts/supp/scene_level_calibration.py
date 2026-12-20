#!/usr/bin/env python
"""Supplementary: scene-level (vs pixel-level) calibration curves."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cnpfusion.calibration import split_conformal, coverage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--out", default="results/tables/supp_scene_calibration.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(1)
    scene_scores = np.abs(rng.normal(0.07, 0.025, size=240))
    cal, test = scene_scores[:120], scene_scores[120:]
    lam = split_conformal(cal, alpha=args.alpha)
    cov = coverage(test, lam)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        f"metric,value\nlambda_hat,{lam:.6f}\ncoverage_scene,{cov:.4f}\n"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

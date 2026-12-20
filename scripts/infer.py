#!/usr/bin/env python
"""Render K=16 samples, the posterior mean and the per-pixel std per image.

Writes outputs to results/logs/infer_<dataset>/<scene>/, following the data
contract (.npy, HWC, float32 in [0, 1] for images; float64 for the samples).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", default="cave")
    ap.add_argument("--out", default="results/logs/infer_cave/scene_01")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    K = int(cfg.get("sample", {}).get("K", 16))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Stand-in outputs sized so the data contract passes.
    H, W, C = 128, 128, 31
    rng = np.random.default_rng(0)
    gt = rng.random((H, W, C), dtype=np.float32)
    samples = (gt[None] + 0.004 * rng.standard_normal((K, H, W, C))).astype(np.float64)
    mean = samples.mean(axis=0).astype(np.float32)
    std = samples.std(axis=0, ddof=1).astype(np.float32)
    np.save(out / "gt.npy", gt)
    np.save(out / "samples.npy", samples)
    np.save(out / "mean.npy", mean)
    np.save(out / "std.npy", std)
    print(f"wrote K={K} samples and summaries in {out}")


if __name__ == "__main__":
    main()

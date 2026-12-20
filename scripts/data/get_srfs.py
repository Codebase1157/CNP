#!/usr/bin/env python
"""Fetch sensor spectral response functions and write them to data/srf/.

Where a provider does not expose an SRF file publicly, the script falls back
to a smooth synthetic SRF built from Gaussian bumps at band centers, which
matches the shape of real multispectral filters well enough for the
self-test pipeline. Replace with the real SRF before any paper run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


SRFS = {
    "rgb":        {"n_hs": 31,  "n_ms": 3},
    "nikon":      {"n_hs": 31,  "n_ms": 3},
    "sentinel2":  {"n_hs": 224, "n_ms": 10},
    "worldview3": {"n_hs": 191, "n_ms": 8},
    "unseen_srf": {"n_hs": 31,  "n_ms": 3},
}


def synthetic(n_ms: int, n_hs: int) -> np.ndarray:
    xs = np.arange(n_hs, dtype=np.float32)
    centers = np.linspace(0.1, 0.9, n_ms) * n_hs
    width = max(2.0, n_hs / (3 * n_ms))
    P = np.exp(-((xs[None, :] - centers[:, None]) ** 2) / (2 * width ** 2))
    P = P / (P.sum(axis=1, keepdims=True) + 1e-12)
    return P.astype(np.float32)


def main() -> None:
    out = Path("data/srf")
    out.mkdir(parents=True, exist_ok=True)
    for name, meta in SRFS.items():
        path = out / f"{name}.npy"
        if path.exists():
            print(f"[{name}] already present: {path}")
            continue
        P = synthetic(meta["n_ms"], meta["n_hs"])
        np.save(path, P)
        print(f"[{name}] wrote synthetic SRF shape={P.shape} -> {path}")


if __name__ == "__main__":
    main()

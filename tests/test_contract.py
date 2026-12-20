"""The data contract: every array that leaves the pipeline is HWC float32 in [0, 1]."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cnpfusion.data import load_image


def test_load_image_returns_float32(tmp_path: Path) -> None:
    arr = (np.random.rand(16, 16, 31)).astype(np.float32)
    p = tmp_path / "x.npy"
    np.save(p, arr)
    out = load_image(p)
    assert out.dtype == np.float32
    assert out.shape == arr.shape
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_load_image_normalises_above_one(tmp_path: Path) -> None:
    arr = (np.random.rand(8, 8, 4) * 1000).astype(np.float32)
    p = tmp_path / "x.npy"
    np.save(p, arr)
    out = load_image(p)
    assert out.max() <= 1.0 + 1e-6

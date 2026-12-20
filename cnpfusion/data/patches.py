"""Training and calibration patch extraction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PatchBuilder:
    patch_size: int = 128
    stride: int = 64
    rng_seed: int = 0

    def random_patches(self, img: np.ndarray, n: int) -> np.ndarray:
        H, W, _ = img.shape
        rng = np.random.default_rng(self.rng_seed)
        patches = []
        for _ in range(n):
            y = rng.integers(0, H - self.patch_size + 1)
            x = rng.integers(0, W - self.patch_size + 1)
            patches.append(img[y : y + self.patch_size, x : x + self.patch_size])
        return np.stack(patches)

    def tile(self, img: np.ndarray) -> np.ndarray:
        H, W, _ = img.shape
        s = self.stride
        p = self.patch_size
        patches = []
        for y in range(0, H - p + 1, s):
            for x in range(0, W - p + 1, s):
                patches.append(img[y : y + p, x : x + p])
        return np.stack(patches)

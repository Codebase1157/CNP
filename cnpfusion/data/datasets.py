"""Dataset readers producing (H, W, C) .npy arrays in [0, 1], float32."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np


@dataclass
class DatasetReader:
    root: Path
    name: str

    def __post_init__(self):
        self.root = Path(self.root)

    def iter_images(self) -> Iterator[np.ndarray]:
        files = sorted(self.root.glob("*.npy"))
        for f in files:
            yield load_image(f)

    def list_images(self):
        return sorted(self.root.glob("*.npy"))


def load_image(path: str | Path) -> np.ndarray:
    """Load an (H, W, C) image as float32 in [0, 1]."""
    path = Path(path)
    if path.suffix == ".npy":
        arr = np.load(path)
    else:
        raise ValueError(f"unsupported file type: {path.suffix}")
    arr = arr.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / arr.max()
    return arr

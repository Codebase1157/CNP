"""Figure helpers used by the Colab notebook: RGB composite, colorbars, crops."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import json
import hashlib

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rgb_composite(hsi: np.ndarray, bands: Tuple[int, int, int] = (30, 20, 10)) -> np.ndarray:
    """Pick three bands as R / G / B. Bands are 1-indexed."""
    r, g, b = [int(b) - 1 for b in bands]
    out = np.stack([hsi[..., r], hsi[..., g], hsi[..., b]], axis=-1)
    lo, hi = np.quantile(out, [0.01, 0.99])
    out = np.clip((out - lo) / (hi - lo + 1e-12), 0, 1)
    return out


def save_png_pdf(fig, path_stem: str | Path, dpi: int = 600) -> dict:
    """Save PNG + PDF + a JSON sidecar with sha256 of each."""
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    png = path_stem.with_suffix(".png")
    pdf = path_stem.with_suffix(".pdf")
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    side = {
        "png": _sha(png),
        "pdf": _sha(pdf),
    }
    (path_stem.with_suffix(".json")).write_text(json.dumps(side, indent=2))
    return side


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def draw_crop_box(ax, y, x, h, w, color="yellow"):
    import matplotlib.patches as patches

    rect = patches.Rectangle((x, y), w, h, linewidth=1.5, edgecolor=color, facecolor="none")
    ax.add_patch(rect)

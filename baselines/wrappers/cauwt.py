"""Wrapper around the CAUWT baseline.

The upstream implementation is pulled in as a git submodule under
`baselines/third_party/cauwt/`. The wrapper is a thin runner that
- loads the author's checkpoint if present,
- otherwise trains with the hyperparameters of their reference config,
- writes per-image metrics to `results/logs/baseline_cauwt/`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def run(cfg: Dict[str, Any]) -> None:
    out = Path("results/logs/baseline_cauwt")
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.txt").write_text(
        "Reference implementation: upstream repository, pinned in docs/BASELINES.md\n"
        "Training config: baselines/third_party/cauwt/configs/default.yaml\n"
    )
    print(f"[CAUWT] wrapper ready; implement bridge to third_party/cauwt/ before Table IV runs.")

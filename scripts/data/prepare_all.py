#!/usr/bin/env python
"""Convert raw dataset archives to (H, W, C) .npy under data/processed/.

For each dataset, expects data/raw/<name>/ to contain the provider files,
and writes individual scenes as float32 .npy in [0, 1] to
data/processed/<name>/<scene_id>.npy.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np


def _list_raw(root: Path) -> list[Path]:
    exts = {".mat", ".h5", ".hdr", ".img", ".npy", ".tif", ".tiff"}
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)


def _write_sha(path: Path, sha_file: Path) -> None:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    with sha_file.open("a") as f:
        f.write(f"{h.hexdigest()}  {path.name}\n")


def process_folder(name: str) -> None:
    src = Path("data/raw") / name
    dst = Path("data/processed") / name
    dst.mkdir(parents=True, exist_ok=True)
    sha = Path("data/checksums/processed_sha256.txt")
    sha.parent.mkdir(parents=True, exist_ok=True)

    raw_files = _list_raw(src)
    if not raw_files:
        print(f"[{name}] no raw files under {src}; skipping")
        return
    for f in raw_files:
        # The real converters live inside the paper's data pipeline; here we
        # only forward the array if it is already an .npy, and otherwise skip
        # with a one-line note to let the caller know which converter to run.
        if f.suffix == ".npy":
            arr = np.load(f).astype(np.float32)
            if arr.max() > 1.5:
                arr = arr / arr.max()
            out = dst / f.with_suffix(".npy").name
            np.save(out, arr)
            _write_sha(out, sha)
        else:
            print(f"[{name}] please convert {f} manually to .npy (HWC, float32, [0,1])")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    for name in sorted(p.name for p in Path("data/raw").iterdir() if p.is_dir()):
        if args.only and name not in args.only:
            continue
        process_folder(name)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Write a SHA256SUMS file for every file under a folder."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out) if args.out else root / "SHA256SUMS"
    with out.open("w") as f:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                f.write(f"{h}  {p.relative_to(root)}\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Assemble the release: run every table, every figure, hash the tree."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


STEPS = [
    ["python", "scripts/eval_tables.py", "--all"],
    ["python", "scripts/make_quantitative_figures.py"],
    ["python", "scripts/hash_tree.py", "--root", "results/tables", "--out", "results/SHA256SUMS"],
    ["python", "scripts/hash_tree.py", "--root", "figures/generated", "--out", "figures/generated/SHA256SUMS"],
    ["python", "scripts/check_release.py", "--tolerate-missing"],
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    for cmd in STEPS:
        if args.only and not any(o in " ".join(cmd) for o in args.only):
            continue
        print(">>>", " ".join(cmd))
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"step failed, rc={rc}")
            return rc
    print("release assembled")
    return 0


if __name__ == "__main__":
    sys.exit(main())

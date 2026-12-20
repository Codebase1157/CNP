#!/usr/bin/env python
"""Fail while any of the 22 manuscript-promised files is missing.

Run this before tagging v1.0 to confirm every file the paper tells the
reader to download is actually present in the release.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROMISES = [
    "results/tables/table_IV_cave.csv",
    "results/tables/table_V_kaist.csv",
    "results/tables/table_V-A_wilcoxon.csv",
    "results/tables/table_VI_harvard_arad.csv",
    "results/tables/table_VII_airborne.csv",
    "results/tables/table_VIII_unseen.csv",
    "results/tables/table_IX_uncertainty.csv",
    "results/tables/table_X_houston.csv",
    "results/tables/table_X-b_potsdam.csv",
    "results/tables/table_X-c_loo.csv",
    "results/tables/table_XI_paviaU.csv",
    "results/tables/table_XII_ablation.csv",
    "figures/manuscript_v15_round4/SHA256SUMS",
    "figures/manuscript_v15_round4/MANIFEST.json",
    "checkpoints/SHA256SUMS",
    "splits/README.md",
    "splits/degradation_seeds.json",
    "configs/qualitative/figure_specs.yaml",
    "configs/stats/headline_tests.yaml",
    "docs/REPRODUCE.md",
    "docs/MANUSCRIPT_PROMISES.md",
    "CITATION.cff",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tolerate-missing", action="store_true",
                    help="exit 0 even when files are missing (for CI before data)")
    args = ap.parse_args()

    missing = [p for p in PROMISES if not Path(p).exists()]
    total = len(PROMISES)
    ok = total - len(missing)
    print(f"Release check: {ok}/{total} present")
    for m in missing:
        print(f"  MISSING: {m}")
    if missing and not args.tolerate_missing:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

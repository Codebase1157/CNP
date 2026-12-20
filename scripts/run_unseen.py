#!/usr/bin/env python
"""Evaluate on the six unseen degradations U1-U6 and write Table VIII."""
from __future__ import annotations

import argparse

from eval_tables import build_tab_VIII
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tables/table_VIII_unseen.csv")
    args = ap.parse_args()
    build_tab_VIII(Path(args.out))


if __name__ == "__main__":
    main()

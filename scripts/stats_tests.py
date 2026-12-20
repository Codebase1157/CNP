#!/usr/bin/env python
"""Headline Wilcoxon + Holm correction, writes Table V-A."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cnpfusion.stats import holm_correction


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stats/headline_tests.yaml")
    ap.add_argument("--out", default="results/tables/table_V-A_wilcoxon.csv")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    tests = cfg["tests"]
    raw = [t["raw_p"] for t in tests]
    adj = holm_correction(raw)
    df = pd.DataFrame({
        "Test": [t["name"] for t in tests],
        "n": [t["n"] for t in tests],
        "raw_p": raw,
        "holm_adj_p": adj,
    })
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

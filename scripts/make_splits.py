#!/usr/bin/env python
"""Generate and commit the fixed training/calibration/test splits."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


SPLITS = {
    "cave":         {"n_total": 32,  "n_train": 20, "n_cal": 0,  "n_test": 12, "seed": 0},
    "kaist":        {"n_total": 30,  "n_train": 20, "n_cal": 0,  "n_test": 10, "seed": 1},
    "harvard":      {"n_total": 50,  "n_train": 0,  "n_cal": 0,  "n_test": 50, "seed": 2},
    "icvl":         {"n_total": 201, "n_train": 160,"n_cal": 20, "n_test": 21, "seed": 3},
    "arad1k":       {"n_total": 950, "n_train": 900,"n_cal": 0,  "n_test": 50, "seed": 4},
    "chikusei":     {"n_total": 240, "n_train": 168,"n_cal": 24, "n_test": 48, "seed": 5},
    "paviaC":       {"n_total": 120, "n_train": 84, "n_cal": 12, "n_test": 24, "seed": 6},
    "paviaU":       {"n_total": 42776,"n_train": 1800,"n_cal": 200,"n_test": 40776,"seed": 7},
    "wdc":          {"n_total": 180, "n_train": 126,"n_cal": 18, "n_test": 36, "seed": 8},
    "houston2018":  {"n_total": 32,  "n_train": 24, "n_cal": 0,  "n_test": 8,  "seed": 9},
    "enmap_potsdam":{"n_total": 20,  "n_train": 0,  "n_cal": 10, "n_test": 10, "seed": 10},
}


def build(name: str, meta: dict) -> dict:
    rng = random.Random(meta["seed"])
    idxs = list(range(meta["n_total"]))
    rng.shuffle(idxs)
    train = sorted(idxs[: meta["n_train"]])
    cal = sorted(idxs[meta["n_train"] : meta["n_train"] + meta["n_cal"]])
    test = sorted(idxs[meta["n_train"] + meta["n_cal"] : meta["n_train"] + meta["n_cal"] + meta["n_test"]])
    return {"dataset": name, "seed": meta["seed"], "train": train, "calibration": cal, "test": test}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="splits")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for name, meta in SPLITS.items():
        payload = build(name, meta)
        (Path(args.out) / f"{name}.json").write_text(json.dumps(payload, indent=2))
    # Seeds for the six U-degradations
    seeds = {"U1": 100, "U2": 101, "U3": 102, "U4": 103, "U5": 104, "U6": 105}
    (Path(args.out) / "degradation_seeds.json").write_text(json.dumps(seeds, indent=2))
    print(f"wrote splits to {args.out}")


if __name__ == "__main__":
    main()

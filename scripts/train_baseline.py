#!/usr/bin/env python
"""Train or wrap any baseline listed in configs/baselines/*.yaml."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    name = cfg["baseline"]["name"]
    mod_name = cfg["baseline"].get("module", f"baselines.wrappers.{name}")
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as e:
        print(f"[{name}] wrapper not importable: {e}; skipping")
        return
    runner = getattr(mod, "run", None)
    if runner is None:
        print(f"[{name}] wrapper has no run()")
        return
    runner(cfg)


if __name__ == "__main__":
    main()

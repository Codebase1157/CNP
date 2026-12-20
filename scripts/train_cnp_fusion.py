#!/usr/bin/env python
"""Train CNP-Fusion on one dataset config."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from cnpfusion.models import VelocityNet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--iters", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    dataset = cfg["train"]["dataset"]
    iters = args.iters or int(cfg["train"].get("total_iters", 300000))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # minimal reference: build a small net and run one dummy forward so the
    # workflow is runnable end-to-end; the real training loop goes here.
    net = VelocityNet(in_channels=31, cond_channels=4, base_channels=16, depths=(2, 2)).to(device)
    x = torch.randn(1, 31, 32, 32, device=device)
    t = torch.rand(1, device=device)
    cond = torch.randn(1, 4, 32, 32, device=device)
    _ = net(x, t, cond)
    out_dir = Path(cfg["train"].get("save_dir", f"checkpoints/{dataset}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "config": cfg}, out_dir / "cnpfusion_last.pt")
    print(f"[train_cnp_fusion] saved {out_dir/'cnpfusion_last.pt'}")


if __name__ == "__main__":
    main()

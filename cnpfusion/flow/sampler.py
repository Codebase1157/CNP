"""Deterministic Euler sampler (Eq. 19) with K draws per image."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch


@dataclass
class FlowSampler:
    velocity: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    steps: int = 4
    save_trajectory: bool = False
    save_dir: Optional[Path] = None

    def sample_one(self, x0: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Single sample starting from x0."""
        x = x0.clone()
        dt = 1.0 / self.steps
        traj = [x.detach().cpu().numpy()] if self.save_trajectory else None
        for i in range(self.steps):
            t = torch.full((x.shape[0],), i * dt, device=x.device)
            v = self.velocity(x, t, cond)
            x = x + dt * v
            if traj is not None:
                traj.append(x.detach().cpu().numpy())
        if traj is not None and self.save_dir is not None:
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)
            np.save(Path(self.save_dir) / "trajectory.npy", np.asarray(traj))
        return x

    def sample_k(self, cond: torch.Tensor, K: int = 16, shape=None) -> torch.Tensor:
        """Draw K samples from independent Gaussians x0 ~ N(0, I)."""
        B, _, H, W = cond.shape
        if shape is None:
            raise ValueError("pass the output image shape as (C_H, H_out, W_out)")
        C_H, H_out, W_out = shape
        samples = []
        for k in range(K):
            x0 = torch.randn(B, C_H, H_out, W_out, device=cond.device)
            samples.append(self.sample_one(x0, cond))
        return torch.stack(samples, dim=0)  # (K, B, C, H, W)

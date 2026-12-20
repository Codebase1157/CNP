"""Reflow: retrain the velocity on straightened trajectories from the teacher.

Reflow (Rectified Flow) replaces (x0, x1) by (x0, phi_theta(x0)) where
phi_theta is the current teacher sampler, and trains for another round.
"""
from __future__ import annotations

from typing import Callable

import torch

from .matching import flow_matching_loss


def reflow_step(
    velocity_student,
    teacher_sampler: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    cond: torch.Tensor,
    optimizer: torch.optim.Optimizer,
) -> float:
    """One gradient step of reflow."""
    with torch.no_grad():
        x1_hat = teacher_sampler(x0, cond)
    loss = flow_matching_loss(velocity_student, x0, x1_hat, cond)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu().item())

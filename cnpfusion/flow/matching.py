"""Flow-matching objectives: Eq. 15 target field, Eq. 16 loss, Eq. 17 CFG mix."""
from __future__ import annotations

from typing import Callable, Optional

import torch


def flow_matching_loss(
    velocity: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    x1: torch.Tensor,
    cond: torch.Tensor,
    sigma: float = 0.0,
) -> torch.Tensor:
    """Simple linear interpolation flow matching (Eq. 15-16).

    x_t = (1 - t) * x0 + t * x1 + sigma * eps
    target u_t = x1 - x0
    """
    B = x0.shape[0]
    t = torch.rand(B, device=x0.device)
    while t.dim() < x0.dim():
        t = t.unsqueeze(-1)
    x_t = (1 - t) * x0 + t * x1
    if sigma > 0:
        x_t = x_t + sigma * torch.randn_like(x_t)
    u = x1 - x0
    v = velocity(x_t, t.view(B), cond)
    return ((v - u) ** 2).mean()


def aux_consistency_loss(
    sample: torch.Tensor,
    gt: torch.Tensor,
    apply_T: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Auxiliary loss keeping T(sample) close to T(gt): the data constraint."""
    return ((apply_T(sample) - apply_T(gt)) ** 2).mean()

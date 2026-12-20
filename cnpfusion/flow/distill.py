"""Distill a 50-step teacher into a 4-step student."""
from __future__ import annotations

from typing import Callable

import torch


def distill_teacher(
    student,
    teacher_sampler: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    cond: torch.Tensor,
    student_steps: int = 4,
    optimizer: torch.optim.Optimizer = None,
) -> float:
    """Minimise ||phi_student(x0) - phi_teacher(x0)||^2.

    Both runs share x0 so the loss depends only on the student parameters.
    """
    with torch.no_grad():
        x1_teacher = teacher_sampler(x0, cond)
    x_cur = x0
    dt = 1.0 / student_steps
    t = torch.zeros(x0.shape[0], device=x0.device)
    for _ in range(student_steps):
        v = student(x_cur, t, cond)
        x_cur = x_cur + dt * v
        t = t + dt
    loss = ((x_cur - x1_teacher) ** 2).mean()
    if optimizer is not None:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return float(loss.detach().cpu().item())

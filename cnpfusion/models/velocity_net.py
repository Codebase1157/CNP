"""U-shaped wavelet Transformer velocity field v_theta(x_t, t | Y, Z)."""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from .embeddings import TimeEmbedding, ConditionEmbedding
from .hssa import HSSABlock


class _Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class _Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.ConvTranspose2d(ch, ch // 2, 2, stride=2)

    def forward(self, x):
        return self.conv(x)


class VelocityNet(nn.Module):
    """Predict the velocity dx/dt for the flow (Eq. 15-17)."""

    def __init__(
        self,
        in_channels: int,
        cond_channels: int,
        base_channels: int = 64,
        depths: List[int] = (6, 6, 6),
        time_dim: int = 128,
    ):
        super().__init__()
        self.in_proj = nn.Conv2d(in_channels + base_channels, base_channels, 3, padding=1)
        self.time = TimeEmbedding(dim=time_dim)
        self.cond = ConditionEmbedding(cond_channels, base_channels)

        # time projection to each stage
        self.t_proj = nn.ModuleList()
        self.encoder = nn.ModuleList()
        self.downs = nn.ModuleList()
        ch = base_channels
        for d in depths:
            self.encoder.append(nn.Sequential(*[HSSABlock(ch) for _ in range(d)]))
            self.t_proj.append(nn.Linear(time_dim * 4, ch))
            self.downs.append(_Down(ch))
            ch *= 2

        self.mid = nn.Sequential(*[HSSABlock(ch) for _ in range(2)])
        self.t_proj_mid = nn.Linear(time_dim * 4, ch)

        self.ups = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.t_proj_dec = nn.ModuleList()
        for d in reversed(depths):
            self.ups.append(_Up(ch))
            ch //= 2
            self.decoder.append(nn.Sequential(*[HSSABlock(ch) for _ in range(d)]))
            self.t_proj_dec.append(nn.Linear(time_dim * 4, ch))

        self.out = nn.Conv2d(base_channels, in_channels, 3, padding=1)

    def _add_time(self, x, t_emb, proj):
        t = proj(t_emb)[:, :, None, None]
        return x + t

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """x_t : noisy image at time t, shape (B, C, H, W).

        t    : (B,) scalar times in [0, 1].
        cond : (B, C_cond, H, W) with the upsampled LR-HSI, interpolated HR-MSI and
               the auxiliary conditioning channels described in Table III.
        """
        t_emb = self.time(t)
        c = self.cond(cond)
        h = torch.cat([x_t, c], dim=1)
        h = self.in_proj(h)
        skips = []
        for enc, tp, dn in zip(self.encoder, self.t_proj, self.downs):
            h = self._add_time(h, t_emb, tp)
            h = enc(h)
            skips.append(h)
            h = dn(h)
        h = self._add_time(h, t_emb, self.t_proj_mid)
        h = self.mid(h)
        for up, dec, tp, skip in zip(self.ups, self.decoder, self.t_proj_dec, reversed(skips)):
            h = up(h)
            # match sizes
            h = torch.nn.functional.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = h + skip
            h = self._add_time(h, t_emb, tp)
            h = dec(h)
        return self.out(h)

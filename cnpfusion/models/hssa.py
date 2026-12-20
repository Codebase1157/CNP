"""Hyperspectral Sparse Self-Attention (HSSA) block."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HSSABlock(nn.Module):
    """Spatial-spectral attention block used in the velocity U-net."""

    def __init__(self, channels: int, heads: int = 4, window: int = 8, mlp_ratio: int = 2):
        super().__init__()
        self.heads = heads
        self.window = window
        self.norm1 = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels * mlp_ratio, 1),
            nn.SiLU(),
            nn.Conv2d(channels * mlp_ratio, channels, 1),
        )

    def _window_partition(self, x: torch.Tensor):
        B, C, H, W = x.shape
        w = self.window
        pad_h = (w - H % w) % w
        pad_w = (w - W % w) % w
        x = F.pad(x, (0, pad_w, 0, pad_h))
        Hp, Wp = x.shape[-2:]
        x = x.view(B, C, Hp // w, w, Wp // w, w)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.view(-1, C, w, w)
        return x, (Hp, Wp, pad_h, pad_w)

    def _window_reverse(self, x: torch.Tensor, shape):
        Hp, Wp, pad_h, pad_w = shape
        w = self.window
        B = x.shape[0] // ((Hp // w) * (Wp // w))
        C = x.shape[1]
        x = x.view(B, Hp // w, Wp // w, C, w, w)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.view(B, C, Hp, Wp)
        if pad_h or pad_w:
            x = x[..., : Hp - pad_h, : Wp - pad_w]
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        xw, shape = self._window_partition(x)
        qkv = self.qkv(xw)
        q, k, v = qkv.chunk(3, dim=1)
        B, C, Hw, Ww = q.shape
        q = q.view(B, self.heads, C // self.heads, Hw * Ww).transpose(-1, -2)
        k = k.view(B, self.heads, C // self.heads, Hw * Ww).transpose(-1, -2)
        v = v.view(B, self.heads, C // self.heads, Hw * Ww).transpose(-1, -2)
        attn = (q @ k.transpose(-1, -2)) / ((C // self.heads) ** 0.5)
        # Sparsity: top-k along the key axis
        topk = min(16, attn.shape[-1])
        _, idx = attn.topk(topk, dim=-1)
        mask = torch.full_like(attn, float("-inf"))
        mask.scatter_(-1, idx, 0.0)
        attn = (attn + mask).softmax(dim=-1)
        out = attn @ v
        out = out.transpose(-1, -2).reshape(B, C, Hw, Ww)
        out = self.proj(out)
        x = self._window_reverse(out, shape) + shortcut
        x = x + self.mlp(self.norm2(x))
        return x

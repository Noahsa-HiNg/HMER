"""Positional encoding: 1D cho token, 2D chuẩn hóa cho ảnh (giống CoMER/BTTR)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class WordPosEnc(nn.Module):
    """Sin/cos chuẩn của Transformer: pe[p, 2i] = sin(p / T^(2i/d)), pe[p, 2i+1] = cos(...)."""

    def __init__(self, d_model: int, max_len: int = 500, temperature: float = 10000.0) -> None:
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float)  # [max_len]
        inv_freq = 1.0 / temperature ** (torch.arange(0, d_model, 2, dtype=torch.float) / d_model)  # [d/2]
        ang = pos[:, None] * inv_freq[None, :]  # [max_len, d/2]
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = ang.sin()
        pe[:, 1::2] = ang.cos()
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, d] → x + pe[:T]."""
        return x + self.pe[: x.shape[1]][None]


class ImgPosEnc(nn.Module):
    """2D positional encoding chuẩn hóa theo kích thước THẬT (không tính pad) của từng ảnh.

    Tọa độ của ô (y, x) = số ô thật tính đến nó (cumsum trên ~mask), chia cho tổng số ô thật
    của hàng/cột → nằm trong (0, 1], nhân 2π. Mỗi trục mã hóa sin/cos với d/2 chiều
    (xen kẽ sin, cos), rồi nối [x; y] → d chiều. Nhờ chuẩn hóa, cùng một ảnh cho cùng
    encoding dù bị pad nhiều hay ít trong batch.
    """

    def __init__(self, d_model: int, temperature: float = 10000.0, scale: float = 2 * math.pi) -> None:
        super().__init__()
        assert d_model % 4 == 0
        self.half = d_model // 2
        self.temperature = temperature
        self.scale = scale

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: [B, H, W, d], mask: [B, H, W] (True = pad) → [B, H, W, d]."""
        not_mask = ~mask
        y = not_mask.cumsum(1, dtype=torch.float32)  # [B, H, W]
        xx = not_mask.cumsum(2, dtype=torch.float32)  # [B, H, W]
        eps = 1e-6
        y = y / (y[:, -1:, :] + eps) * self.scale  # chia cho chiều cao thật của từng cột
        xx = xx / (xx[:, :, -1:] + eps) * self.scale  # chia cho chiều rộng thật của từng hàng

        dim_t = torch.arange(0, self.half, 2, dtype=torch.float32, device=x.device)
        inv_freq = 1.0 / self.temperature ** (dim_t / self.half)  # [d/4]
        pos_x = xx[..., None] * inv_freq  # [B, H, W, d/4]
        pos_y = y[..., None] * inv_freq
        pos_x = torch.stack([pos_x.sin(), pos_x.cos()], dim=4).flatten(3)  # [B, H, W, d/2] (xen kẽ)
        pos_y = torch.stack([pos_y.sin(), pos_y.cos()], dim=4).flatten(3)
        return x + torch.cat([pos_x, pos_y], dim=3).to(x.dtype)  # [B, H, W, d]

"""Positional encoding 1D (token) và 2D (ảnh) – chép `model/pos_enc.py` của mã gốc."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class WordPosEnc(nn.Module):
    """sin/cos chuẩn Transformer; pe[:, 0::2] = sin, pe[:, 1::2] = cos."""

    def __init__(self, d_model: int = 512, max_len: int = 500, temperature: float = 10000.0) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float)
        dim_t = torch.arange(0, d_model, 2, dtype=torch.float)
        div_term = 1.0 / (temperature ** (dim_t / d_model))
        inv_freq = torch.einsum("i, j -> i j", position, div_term)
        pe[:, 0::2] = inv_freq.sin()
        pe[:, 1::2] = inv_freq.cos()
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """x [b, l, d]; `offset` dùng khi giải mã từng bước (vị trí bắt đầu)."""
        seq_len = x.size(1)
        return x + self.pe[offset:offset + seq_len, :][None, :, :]


class ImgPosEnc(nn.Module):
    """2D sin/cos: toạ độ chuẩn hoá theo chiều cao/rộng THỰC của từng ảnh (bỏ vùng pad).

    Với mỗi ô (y, x): cumsum của các ô không phải pad theo từng trục, chia cho giá trị
    cuối (= kích thước thực) rồi nhân 2π; 128 chiều cho x (sin/cos xen kẽ) + 128 cho y.
    """

    def __init__(self, d_model: int = 512, temperature: float = 10000.0, normalize: bool = False,
                 scale: float | None = None) -> None:
        super().__init__()
        assert d_model % 2 == 0
        self.half_d_model = d_model // 2
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        self.scale = 2 * math.pi if scale is None else scale

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [b, h, w, d], mask [b, h, w] (True = pad) → [b, h, w, d]."""
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        dim_t = torch.arange(0, self.half_d_model, 2, dtype=torch.float, device=x.device)
        inv_feq = 1.0 / (self.temperature ** (dim_t / self.half_d_model))
        pos_x = torch.einsum("b h w, d -> b h w d", x_embed, inv_feq)  # [b, h, w, d/4]
        pos_y = torch.einsum("b h w, d -> b h w d", y_embed, inv_feq)
        pos_x = torch.stack((pos_x.sin(), pos_x.cos()), dim=4).flatten(3)  # [b, h, w, d/2]
        pos_y = torch.stack((pos_y.sin(), pos_y.cos()), dim=4).flatten(3)
        pos = torch.cat((pos_x, pos_y), dim=3)  # [b, h, w, d]
        return x + pos.to(x.dtype)

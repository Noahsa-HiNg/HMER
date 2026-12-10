"""Encoder = DenseNet → Conv1×1 (684 → d_model) → + 2D pos enc → LayerNorm (như mã gốc)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .densenet import DenseNet
from .pos_enc import ImgPosEnc


class Encoder(nn.Module):
    def __init__(self, d_model: int, growth_rate: int, num_layers: int) -> None:
        super().__init__()
        self.model = DenseNet(growth_rate=growth_rate, num_layers=num_layers)
        self.feature_proj = nn.Conv2d(self.model.out_channels, d_model, kernel_size=1)
        self.pos_enc_2d = ImgPosEnc(d_model, normalize=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, img: torch.Tensor, img_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """img [b, 1, H, W], img_mask [b, H, W] → feature [b, h, w, d], mask [b, h, w]."""
        feature, mask = self.model(img, img_mask)
        feature = self.feature_proj(feature)
        feature = feature.permute(0, 2, 3, 1)  # [b, h, w, d]
        feature = self.pos_enc_2d(feature, mask)
        feature = self.norm(feature)
        return feature, mask

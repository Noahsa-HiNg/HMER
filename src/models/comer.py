"""Ghép DenseNet encoder + Transformer decoder thành CoMER (ARM tắt → BTTR)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .decoder import Decoder
from .arm import AttentionRefinementModule
from .densenet import Encoder


class CoMER(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_idx: int,
        d_model: int,
        growth_rate: int,
        num_layers: int,
        reduction: float,
        encoder_dropout: float,
        nhead: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        self_coverage: bool = False,
        cross_coverage: bool = False,
        dc: int = 32,
        arm_kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(d_model, growth_rate, num_layers, reduction, encoder_dropout)
        # Tắt cả hai coverage → không có ARM → mô hình chính là BTTR.
        arm = (
            AttentionRefinementModule(nhead, dc, arm_kernel_size, self_coverage, cross_coverage)
            if (self_coverage or cross_coverage)
            else None
        )
        self.decoder = Decoder(
            vocab_size, d_model, nhead, num_decoder_layers, dim_feedforward, dropout, pad_idx, arm=arm
        )

    @classmethod
    def from_config(cls, model_cfg: dict, vocab_size: int, pad_idx: int) -> "CoMER":
        return cls(vocab_size=vocab_size, pad_idx=pad_idx, **model_cfg)

    def forward(self, img: torch.Tensor, img_mask: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """Huấn luyện hai chiều.

        img [B, 1, H, W], img_mask [B, H, W], tgt [2B, T] (nửa đầu L2R, nửa sau R2L)
        → logits [2B, T, V].
        """
        feat, mask = self.encoder(img, img_mask)  # [B, H', W', d], [B, H', W']
        # Mỗi ảnh xuất hiện 2 lần: một lần cho chuỗi L2R, một lần cho R2L; encoder chỉ chạy 1 lần.
        feat = torch.cat([feat, feat], dim=0)  # [2B, H', W', d]
        mask = torch.cat([mask, mask], dim=0)  # [2B, H', W']
        return self.decoder(feat, mask, tgt)

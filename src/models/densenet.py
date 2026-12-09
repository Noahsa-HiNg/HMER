"""DenseNet-B encoder (theo code CoMER chính thức) + chiếu về d_model + 2D positional encoding.

Cấu hình gốc (growth 24, 16 lớp/block, θ = 0.5):
    stem:   Conv7×7 s2 (1 → 48) → BN → ReLU → MaxPool2      (/4)
    block1: 48 + 16·24 = 432   → transition → 216, AvgPool2 (/8)
    block2: 216 + 384 = 600    → transition → 300, AvgPool2 (/16)
    block3: 300 + 384 = 684    → BN (post_norm)
    → Conv1×1 (684 → 256) → + 2D pos enc → LayerNorm
Lưu ý: code gốc dùng thứ tự Conv → BN → ReLU trong mỗi lớp (post-activation),
khác mô tả "BN → ReLU → Conv" của paper; ta theo code để tái tạo kết quả.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pos_enc import ImgPosEnc


class Bottleneck(nn.Module):
    """Conv1×1 (→ 4k) → BN → ReLU → [Dropout] → Conv3×3 (→ k) → BN → ReLU → [Dropout], rồi concat."""

    def __init__(self, in_ch: int, growth_rate: int, dropout: float) -> None:
        super().__init__()
        inter = 4 * growth_rate
        self.conv1 = nn.Conv2d(in_ch, inter, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(inter)
        self.conv2 = nn.Conv2d(inter, growth_rate, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(growth_rate)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout(F.relu(self.bn1(self.conv1(x)), inplace=True))
        out = self.dropout(F.relu(self.bn2(self.conv2(out)), inplace=True))
        return torch.cat([x, out], dim=1)  # [B, C + k, H, W] — dense connectivity


class Transition(nn.Module):
    """Conv1×1 (nén kênh theo θ) → BN → ReLU → [Dropout] → AvgPool2 (ceil_mode)."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout(F.relu(self.bn1(self.conv1(x)), inplace=True))
        return F.avg_pool2d(out, 2, ceil_mode=True)


class DenseNet(nn.Module):
    """3 dense block; tổng hệ số giảm kích thước = 16 (stem /4, mỗi transition /2)."""

    def __init__(self, growth_rate: int, num_layers: int, reduction: float, dropout: float) -> None:
        super().__init__()
        ch = 2 * growth_rate
        self.conv1 = nn.Conv2d(1, ch, kernel_size=7, padding=3, stride=2, bias=False)
        self.norm1 = nn.BatchNorm2d(ch)

        self.dense1, ch = self._make_dense(ch, growth_rate, num_layers, dropout)
        out = int(math.floor(ch * reduction))
        self.trans1, ch = Transition(ch, out, dropout), out

        self.dense2, ch = self._make_dense(ch, growth_rate, num_layers, dropout)
        out = int(math.floor(ch * reduction))
        self.trans2, ch = Transition(ch, out, dropout), out

        self.dense3, ch = self._make_dense(ch, growth_rate, num_layers, dropout)
        self.out_channels = ch
        self.post_norm = nn.BatchNorm2d(ch)

    @staticmethod
    def _make_dense(ch: int, k: int, n: int, dropout: float) -> tuple[nn.Sequential, int]:
        layers = []
        for _ in range(n):
            layers.append(Bottleneck(ch, k, dropout))
            ch += k
        return nn.Sequential(*layers), ch

    @staticmethod
    def _down(mask: torch.Tensor) -> torch.Tensor:
        # Mỗi lần giảm /2 (stride-2 hoặc pool ceil_mode): ô mới là pad nếu pixel góc trên-trái là pad.
        # Lấy mẫu 0::2 cho kích thước ceil(H/2), khớp với conv s2 (k7, p3) và pool ceil_mode.
        return mask[:, 0::2, 0::2]

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, 1, H, W], mask: [B, H, W] (True = pad) → ([B, C, H/16, W/16], [B, H/16, W/16])."""
        out = F.relu(self.norm1(self.conv1(x)), inplace=True)  # [B, 48, H/2, W/2]
        mask = self._down(mask)
        out = F.max_pool2d(out, 2, ceil_mode=True)  # [B, 48, H/4, W/4]
        mask = self._down(mask)
        out = self.trans1(self.dense1(out))  # [B, 216, H/8, W/8]
        mask = self._down(mask)
        out = self.trans2(self.dense2(out))  # [B, 300, H/16, W/16]
        mask = self._down(mask)
        out = self.post_norm(self.dense3(out))  # [B, 684, H/16, W/16]
        return out, mask


class Encoder(nn.Module):
    """Ảnh → memory cho decoder: [B, H', W', d_model] kèm mask [B, H', W']."""

    def __init__(self, d_model: int, growth_rate: int, num_layers: int, reduction: float, dropout: float) -> None:
        super().__init__()
        self.densenet = DenseNet(growth_rate, num_layers, reduction, dropout)
        self.feature_proj = nn.Conv2d(self.densenet.out_channels, d_model, kernel_size=1)
        self.pos_enc_2d = ImgPosEnc(d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, img: torch.Tensor, img_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat, mask = self.densenet(img, img_mask)  # [B, C, H', W'], [B, H', W']
        feat = self.feature_proj(feat).permute(0, 2, 3, 1)  # [B, H', W', d]
        feat = self.pos_enc_2d(feat, mask)  # + 2D positional encoding
        return self.norm(feat), mask

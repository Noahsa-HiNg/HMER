"""DenseNet-B encoder – chép kiến trúc `model/encoder.py` của mã gốc.

Lưu ý: mã gốc dùng thứ tự Conv → BN → ReLU trong mỗi lớp bottleneck (bài báo DenseNet
mô tả BN → ReLU → Conv). Giữ đúng mã gốc. Tên module trùng mã gốc để test đối chiếu.
Kênh: 48 → dense1 (+16×24) 432 → trans1 216 → dense2 600 → trans2 300 → dense3 684.
Tổng hệ số giảm kích thước = 16 (conv1 stride 2, maxpool 2, 2 transition avgpool 2).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Bottleneck(nn.Module):
    def __init__(self, n_channels: int, growth_rate: int, use_dropout: bool) -> None:
        super().__init__()
        inter = 4 * growth_rate
        self.bn1 = nn.BatchNorm2d(inter)
        self.conv1 = nn.Conv2d(n_channels, inter, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(growth_rate)
        self.conv2 = nn.Conv2d(inter, growth_rate, kernel_size=3, padding=1, bias=False)
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        if self.use_dropout:
            out = self.dropout(out)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        if self.use_dropout:
            out = self.dropout(out)
        return torch.cat((x, out), 1)


class _Transition(nn.Module):
    def __init__(self, n_channels: int, n_out_channels: int, use_dropout: bool) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(n_out_channels)
        self.conv1 = nn.Conv2d(n_channels, n_out_channels, kernel_size=1, bias=False)
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        if self.use_dropout:
            out = self.dropout(out)
        return F.avg_pool2d(out, 2, ceil_mode=True)


class DenseNet(nn.Module):
    def __init__(self, growth_rate: int, num_layers: int, reduction: float = 0.5, use_dropout: bool = True) -> None:
        super().__init__()
        n_channels = 2 * growth_rate
        self.conv1 = nn.Conv2d(1, n_channels, kernel_size=7, padding=3, stride=2, bias=False)
        self.norm1 = nn.BatchNorm2d(n_channels)
        self.dense1 = self._make_dense(n_channels, growth_rate, num_layers, use_dropout)
        n_channels += num_layers * growth_rate
        n_out = int(math.floor(n_channels * reduction))
        self.trans1 = _Transition(n_channels, n_out, use_dropout)
        n_channels = n_out
        self.dense2 = self._make_dense(n_channels, growth_rate, num_layers, use_dropout)
        n_channels += num_layers * growth_rate
        n_out = int(math.floor(n_channels * reduction))
        self.trans2 = _Transition(n_channels, n_out, use_dropout)
        n_channels = n_out
        self.dense3 = self._make_dense(n_channels, growth_rate, num_layers, use_dropout)
        self.out_channels = n_channels + num_layers * growth_rate
        self.post_norm = nn.BatchNorm2d(self.out_channels)

    @staticmethod
    def _make_dense(n_channels: int, growth_rate: int, n_layers: int, use_dropout: bool) -> nn.Sequential:
        layers = []
        for _ in range(int(n_layers)):
            layers.append(_Bottleneck(n_channels, growth_rate, use_dropout))
            n_channels += growth_rate
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B, 1, H, W], x_mask [B, H, W] (True = pad) → [B, 684, H/16, W/16], mask [B, H/16, W/16]."""
        out = self.conv1(x)
        out = self.norm1(out)
        out_mask = x_mask[:, 0::2, 0::2]  # mask giảm theo đúng cách mã gốc (lấy mẫu cách 1)
        out = F.relu(out, inplace=True)
        out = F.max_pool2d(out, 2, ceil_mode=True)
        out_mask = out_mask[:, 0::2, 0::2]
        out = self.dense1(out)
        out = self.trans1(out)
        out_mask = out_mask[:, 0::2, 0::2]
        out = self.dense2(out)
        out = self.trans2(out)
        out_mask = out_mask[:, 0::2, 0::2]
        out = self.dense3(out)
        out = self.post_norm(out)
        return out, out_mask

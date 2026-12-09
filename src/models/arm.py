"""Attention Refinement Module (ARM) — đóng góp chính của CoMER (Zhao & Gao, ECCV 2022, §3.4).

Ý tưởng: Transformer không "nhớ" vùng ảnh nào đã được đọc → dễ đọc lặp / bỏ sót ký hiệu.
ARM tính COVERAGE = tổng attention của các bước trước, rồi trừ một lượng tinh chỉnh vào logit
attention trước softmax, để các vùng đã đọc nhiều bị giảm ưu tiên:

    C_t = Σ_{k<t} A_k              (exclusive cumsum theo trục thời gian — vẫn train song song được)
    R   = BN( W_c · ReLU( K ∗ C + b_c ) )     (Eq. 15: conv k_c×k_c → ReLU → linear d_c→h → BatchNorm)
    Ê   = E − R ;   Â = softmax(Ê)            (Eq. 18)

Ba biến thể (theo nguồn coverage đưa vào ARM ở lớp j):
    self   : A^(j)       — attention CHƯA tinh chỉnh của chính lớp j        (h kênh)
    cross  : Â^(j−1)     — attention ĐÃ tinh chỉnh của lớp trước            (h kênh)
    fusion : [Â^(j−1); A^(j)] ghép theo trục head                           (2h kênh)
ARM dùng từ lớp decoder thứ 2 và dùng CHUNG trọng số giữa các lớp.

Chi tiết theo code chính thức (comer/model/transformer/arm.py), đã đối chiếu số học trong test:
    * thứ tự ghép kênh fusion: [cross (lớp trước), self (lớp hiện tại)];
    * "linear d_c→h" cài bằng Conv 1×1 không bias (tương đương);
    * sau ReLU, vùng pad được gán 0 (không rò giá trị pad vào projection);
    * BatchNorm chỉ tính thống kê trên các ô KHÔNG phải pad (MaskBatchNorm);
    * khi train, A đưa vào ARM là attention đã qua dropout.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import ArmFn


def exclusive_cumsum(attn: torch.Tensor, dim: int) -> torch.Tensor:
    """C_t = Σ_{k<t} A_k: cumsum trừ đi chính nó → C_0 = 0 (bước đầu chưa đọc vùng nào)."""
    return attn.cumsum(dim=dim) - attn


class MaskBatchNorm(nn.Module):
    """BatchNorm theo kênh, chỉ dùng (và chỉ chuẩn hóa) các ô không phải pad."""

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """x: [N, C, H, W], pad: [N, H, W] (True = pad) → [N, C, H, W]; ô pad giữ giá trị 0."""
        xp = x.permute(0, 2, 3, 1)  # [N, H, W, C]
        valid = ~pad
        out = torch.zeros_like(xp)
        out[valid] = self.bn(xp[valid])  # thống kê BN chỉ trên các ô ảnh thật: [N_valid, C]
        return out.permute(0, 3, 1, 2)


class AttentionRefinementModule(nn.Module):
    def __init__(self, nhead: int, dc: int, kernel_size: int, self_coverage: bool, cross_coverage: bool) -> None:
        super().__init__()
        assert self_coverage or cross_coverage
        self.nhead = nhead
        self.self_coverage, self.cross_coverage = self_coverage, cross_coverage
        in_ch = nhead * (int(self_coverage) + int(cross_coverage))  # fusion → 2h kênh
        self.conv = nn.Conv2d(in_ch, dc, kernel_size, padding=kernel_size // 2)  # K, b_c
        self.act = nn.ReLU()
        self.proj = nn.Conv2d(dc, nhead, kernel_size=1, bias=False)  # W_c: d_c → h
        self.post_norm = MaskBatchNorm(nhead)

    def bind(self, prev_attn: torch.Tensor, mem_pad: torch.Tensor, height: int) -> ArmFn:
        """Gắn ngữ cảnh của lớp trước → hàm R(A) để cross-attention của lớp hiện tại gọi."""
        return lambda curr_attn: self(curr_attn, prev_attn, mem_pad, height)

    def forward(
        self,
        curr_attn: torch.Tensor,  # A^(j):    [B, h, T, L] — attention chưa tinh chỉnh của lớp này
        prev_attn: torch.Tensor,  # Â^(j−1):  [B, h, T, L] — attention (đã tinh chỉnh) của lớp trước
        mem_pad: torch.Tensor,  # [B, L] True = vùng pad của ảnh
        height: int,  # H' của feature map (L = H'·W')
    ) -> torch.Tensor:
        attn = self.coverage_input(curr_attn, prev_attn)  # [B, h_in, T, L]
        # Coverage: tổng attention các bước TRƯỚC; tính một lần cho mọi t (song song khi train).
        cov = exclusive_cumsum(attn, dim=2)  # [B, h_in, T, L]
        return self.refine(cov, mem_pad, height)

    def coverage_input(self, curr_attn: torch.Tensor, prev_attn: torch.Tensor) -> torch.Tensor:
        """Ghép nguồn coverage theo biến thể: [cross (Â lớp trước); self (A lớp này)] → [B, h_in, T, L]."""
        srcs = []
        if self.cross_coverage:
            srcs.append(prev_attn)
        if self.self_coverage:
            srcs.append(curr_attn)
        return torch.cat(srcs, dim=1)

    def refine(self, cov: torch.Tensor, mem_pad: torch.Tensor, height: int) -> torch.Tensor:
        """Coverage đã cộng dồn [B, h_in, T, L] → lượng tinh chỉnh R [B, h, T, L].

        Dùng chung cho train song song (cov từ exclusive cumsum) và giải mã từng bước
        (cov là tổng cộng dồn giữ trong cache, T = 1).
        """
        B, _, T, L = cov.shape
        h = self.nhead
        W = L // height
        # Mỗi bước t là một bản đồ 2D trên feature map → conv 2D được.
        cov = cov.permute(0, 2, 1, 3).reshape(B * T, -1, height, W)  # [B·T, h_in, H', W']
        pad = mem_pad.view(B, 1, height, W).expand(B, T, height, W).reshape(B * T, height, W)  # [B·T, H', W']

        x = self.act(self.conv(cov))  # [B·T, d_c, H', W']
        x = x.masked_fill(pad[:, None], 0.0)  # không để giá trị ở vùng pad đi tiếp
        x = self.proj(x)  # [B·T, h, H', W']
        x = self.post_norm(x, pad)  # R
        return x.view(B, T, h, L).permute(0, 2, 1, 3)  # [B, h, T, L]

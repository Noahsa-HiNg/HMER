"""ARM – Attention Refinement Module (CoMER) + IAC (PosFormer), chép `transformer/arm.py` gốc.

Trong cross-attention của lớp j (từ lớp thứ 2):
  1. coverage = tổng attention của các bước TRƯỚC (exclusive cumsum theo trục thời gian):
       C = cumsum(A, dim=t) − A
     đầu vào nối theo trục head: [Â^(j−1) (cross, lớp trước, đã tinh chỉnh) ; A^(j) (self, lớp này)]
  2. R = BN( Conv1×1( mask( ReLU( Conv5×5(C) ) ) ) ),   BN chỉ tính trên ô không phải pad
  3. logit tinh chỉnh: Ê = E − R → softmax lại.
IAC (implicit attention correction): các bước có token ĐẦU VÀO là `{`, `^`, `_` không
có ký hiệu thật để "nhìn" → attention của các bước này bị loại khỏi coverage (nhân 0
trước cumsum). Mã gốc dùng cùng tập token cho cả hai chiều L2R/R2L.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MaskBatchNorm2d(nn.Module):
    """BatchNorm chỉ trên các ô không phải pad (như mã gốc). Ô pad trả về 0."""

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [N, C, h, w], mask [N, 1, h, w] (True = pad) → [N, C, h, w]."""
        xp = x.permute(0, 2, 3, 1)          # [N, h, w, C]
        not_mask = ~mask.squeeze(1)          # [N, h, w]
        flat = self.bn(xp[not_mask])         # [n_valid, C]
        out = xp.new_zeros(xp.shape)
        out[not_mask] = flat.to(out.dtype)
        return out.permute(0, 3, 1, 2)


class AttentionRefinementModule(nn.Module):
    def __init__(self, nhead: int, dc: int, cross_coverage: bool, self_coverage: bool,
                 iac_ids: tuple[int, ...] = ()) -> None:
        super().__init__()
        assert cross_coverage or self_coverage
        self.nhead = nhead
        self.cross_coverage = cross_coverage
        self.self_coverage = self_coverage
        in_chs = 2 * nhead if (cross_coverage and self_coverage) else nhead
        self.conv = nn.Conv2d(in_chs, dc, kernel_size=5, padding=2)
        self.act = nn.ReLU(inplace=True)
        self.proj = nn.Conv2d(dc, nhead, kernel_size=1, bias=False)
        self.post_norm = MaskBatchNorm2d(nhead)
        self.register_buffer("iac_ids", torch.tensor(list(iac_ids), dtype=torch.long), persistent=False)

    # ------------------------------------------------------------------ helpers
    def iac_keep(self, tgt_vocab: torch.Tensor) -> torch.Tensor:
        """[b, t] → [b, t] float: 0 tại bước có token đầu vào thuộc tập IAC, 1 nếu không."""
        if self.iac_ids.numel() == 0:
            return torch.ones_like(tgt_vocab, dtype=torch.float)
        hit = (tgt_vocab.unsqueeze(-1) == self.iac_ids.view(1, 1, -1)).any(-1)
        return (~hit).float()

    def coverage_input(self, prev_attn: torch.Tensor, curr_attn: torch.Tensor) -> torch.Tensor:
        """Nối [cross ; self] theo trục head (đúng thứ tự mã gốc)."""
        parts = []
        if self.cross_coverage:
            parts.append(prev_attn)
        if self.self_coverage:
            parts.append(curr_attn)
        return torch.cat(parts, dim=1)

    def refine(self, cov: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """cov [N, C_in, h, w] (đã cộng dồn), mask [N, 1, h, w] → R [N, nhead, h, w]."""
        x = self.conv(cov)
        x = self.act(x)
        x = x.masked_fill(mask, 0.0)  # không để giá trị "rò" vào vùng pad của ảnh
        x = self.proj(x)
        return self.post_norm(x, mask)

    # ------------------------------------------------------------------ song song
    def forward(self, prev_attn: torch.Tensor, key_padding_mask: torch.Tensor, h: int,
                curr_attn: torch.Tensor, tgt_vocab: torch.Tensor) -> torch.Tensor:
        """Chế độ song song (train / teacher forcing).

        prev_attn, curr_attn: [b, n, t, L] (L = h·w); key_padding_mask [b, L]; tgt_vocab [b, t].
        Trả về R: [b, n, t, L] để trừ vào logit.
        """
        b, n, t, L = curr_attn.shape
        w = L // h
        attns = self.coverage_input(prev_attn, curr_attn)            # [b, C_in, t, L]
        attns = attns * self.iac_keep(tgt_vocab)[:, None, :, None]   # IAC: bỏ bước `{ ^ _`
        attns = attns.cumsum(dim=2) - attns                          # exclusive cumsum theo t
        c_in = attns.size(1)
        attns = attns.permute(0, 2, 1, 3).reshape(b * t, c_in, h, w)  # [(b t), C_in, h, w]
        mask = key_padding_mask.view(b, 1, 1, h, w).expand(b, t, 1, h, w).reshape(b * t, 1, h, w)
        cov = self.refine(attns, mask)                               # [(b t), n, h, w]
        return cov.view(b, t, n, L).permute(0, 2, 1, 3)              # [b, n, t, L]

    # ------------------------------------------------------------------ từng bước
    def step(self, cov_sum: torch.Tensor, key_padding_mask: torch.Tensor, h: int) -> torch.Tensor:
        """Chế độ giải mã từng bước: cov_sum [b, C_in, L] = tổng (đã che IAC) của các bước trước.
        Trả về R của bước hiện tại: [b, n, 1, L]."""
        b, c_in, L = cov_sum.shape
        w = L // h
        mask = key_padding_mask.view(b, 1, h, w)
        cov = self.refine(cov_sum.view(b, c_in, h, w), mask)          # [b, n, h, w]
        return cov.view(b, self.nhead, 1, L)

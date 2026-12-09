"""Loss huấn luyện hai chiều theo BTTR (Zhao et al. 2021, Eq. 12–14), được CoMER dùng lại.

    L(θ) = 1/(2ZL) · Σ_z Σ_j [ −log p(y→_j | y→_<j, x) − log p(y←_j | y←_<j, x) ]

tức cross-entropy TRUNG BÌNH trên mọi vị trí token của cả hai chiều (L2R và R2L trọng số
bằng nhau). Với độ dài chuỗi khác nhau, "1/(ZL)" được hiểu là chia cho tổng số vị trí
hợp lệ (không phải <pad>), bao gồm cả token kết thúc — trùng với `ce_loss` của code CoMER.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def bidirectional_ce_loss(logits: torch.Tensor, out: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """logits [2B, T, V] (L2R ‖ R2L), out [2B, T] → loss vô hướng (trung bình theo token)."""
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),  # [2B·T, V]; ép float32 để ổn định khi AMP
        out.reshape(-1),  # [2B·T]
        ignore_index=pad_idx,  # bỏ qua vị trí <pad>
        reduction="mean",
    )

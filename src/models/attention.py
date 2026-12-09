"""Multi-head attention viết tay (batch-first), có chỗ cắm ARM giữa logit và softmax.

Không dùng nn.MultiheadAttention vì ARM cần sửa logit E trước softmax:
    E = Q·Kᵀ/√d_k → A = softmax(mask(E)) → [ARM] Ê = E − R(A) → Â = softmax(mask(Ê)) → Â·V
Khởi tạo trọng số và cách áp dropout khớp với code CoMER (bản sao MHA của PyTorch 1.8).
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# ARM nhận attention [B, h, T, L] và trả về lượng tinh chỉnh R cùng shape.
ArmFn = Callable[[torch.Tensor], torch.Tensor]


class MultiheadAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % nhead == 0
        self.d_model, self.nhead, self.head_dim = d_model, nhead, d_model // nhead
        self.dropout = dropout
        # Một ma trận gộp cho Q, K, V (giống PyTorch) → [3d, d]
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def project(self, x: torch.Tensor, which: int) -> torch.Tensor:
        """Chiếu x [B, N, d] thành Q (which=0), K (1) hoặc V (2), tách head → [B, h, N, d_k]."""
        d = self.d_model
        w = self.in_proj_weight[which * d : (which + 1) * d]
        b = self.in_proj_bias[which * d : (which + 1) * d]
        return self._split(F.linear(x, w, b))

    def merge(self, out: torch.Tensor) -> torch.Tensor:
        """[B, h, T, d_k] → ghép head → out_proj → [B, T, d]."""
        B, _, T, _ = out.shape
        return self.out_proj(out.transpose(1, 2).reshape(B, T, self.d_model))

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        return x.view(B, N, self.nhead, self.head_dim).transpose(1, 2)  # [B, h, N, d_k]

    def _mask_softmax_dropout(
        self,
        logits: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """logits [B, h, T, S] → xác suất attention; vị trí bị che có xác suất đúng bằng 0."""
        if attn_mask is not None:  # [T, S], True = cấm nhìn (causal mask)
            logits = logits.masked_fill(attn_mask[None, None], float("-inf"))
        if key_padding_mask is not None:  # [B, S], True = pad (token pad hoặc vùng pad của ảnh)
            logits = logits.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = F.softmax(logits, dim=-1)
        return F.dropout(attn, p=self.dropout, training=self.training)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        arm: Optional[ArmFn] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """query [B, T, d], key/value [B, S, d] → (output [B, T, d], attention [B, h, T, S])."""
        q = self.project(query, 0)  # [B, h, T, d_k]
        k = self.project(key, 1)  # [B, h, S, d_k]
        v = self.project(value, 2)  # [B, h, S, d_k]

        logits = (q * self.head_dim**-0.5) @ k.transpose(-1, -2)  # E: [B, h, T, S]
        attn = self._mask_softmax_dropout(logits, attn_mask, key_padding_mask)  # A
        if arm is not None:
            # ARM: trừ lượng tinh chỉnh R (tính từ coverage) vào logit rồi softmax lại;
            # mask được áp lại nên vùng pad vẫn có attention = 0 sau khi tinh chỉnh.
            # (Giống code gốc: khi train, A đưa vào ARM là A đã qua dropout.)
            logits = logits - arm(attn)  # Ê = E − R
            attn = self._mask_softmax_dropout(logits, attn_mask, key_padding_mask)  # Â

        return self.merge(attn @ v), attn  # [B, T, d], [B, h, T, S]

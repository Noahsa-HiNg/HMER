"""Multi-head attention viết tay (batch-first) có móc ARM – tương đương `transformer/attention.py` gốc.

Tên tham số giống mã gốc (`in_proj_weight`, `in_proj_bias`, `out_proj`) để đối chiếu.
Chi tiết giữ đúng mã gốc:
- q được nhân scale (1/sqrt(d_k)) TRƯỚC khi nhân với k;
- dropout attention nằm trong bước softmax, và attention SAU dropout là thứ được đưa
  vào ARM (coverage) và trả ra cho lớp sau (khi eval thì không có dropout).
"""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

ArmFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]  # (curr_attn, tgt_vocab) -> R


class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.constant_(self.in_proj_bias, 0.0)
        nn.init.constant_(self.out_proj.bias, 0.0)

    # ------------------------------------------------------------------ chiếu q/k/v
    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)  # [b, n, t, hd]

    def proj_q(self, x: torch.Tensor) -> torch.Tensor:
        d = self.embed_dim
        q = F.linear(x, self.in_proj_weight[:d], self.in_proj_bias[:d])
        return self._split(q * (float(self.head_dim) ** -0.5))

    def proj_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.embed_dim
        k, v = F.linear(x, self.in_proj_weight[d:], self.in_proj_bias[d:]).chunk(2, dim=-1)
        return self._split(k), self._split(v)

    def _merge(self, o: torch.Tensor) -> torch.Tensor:
        b, n, t, hd = o.shape
        return self.out_proj(o.transpose(1, 2).reshape(b, t, n * hd))

    def _masked_softmax(self, logits: torch.Tensor, key_padding_mask: Optional[torch.Tensor],
                        attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """logits [b, n, t, s]; key_padding_mask [b, s] (True = bỏ); attn_mask [t, s] bool."""
        if attn_mask is not None:
            logits = logits.masked_fill(attn_mask[None, None], float("-inf"))
        if key_padding_mask is not None:
            logits = logits.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = F.softmax(logits, dim=-1)
        return F.dropout(attn, p=self.dropout, training=self.training)

    # ------------------------------------------------------------------ dùng chung
    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               key_padding_mask: Optional[torch.Tensor] = None, attn_mask: Optional[torch.Tensor] = None,
               arm: Optional[ArmFn] = None, tgt_vocab: Optional[torch.Tensor] = None,
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """q [b, n, t, hd], k/v [b, n, s, hd] → (output [b, t, d], attention [b, n, t, s])."""
        logits = torch.matmul(q, k.transpose(-1, -2))                 # E: [b, n, t, s]
        attn = self._masked_softmax(logits, key_padding_mask, attn_mask)  # A (chưa tinh chỉnh)
        if arm is not None:
            # ARM: trừ bản đồ tinh chỉnh vào logit rồi softmax lại (áp lại mask)
            logits = logits - arm(attn, tgt_vocab)                    # Ê = E − R
            attn = self._masked_softmax(logits, key_padding_mask, attn_mask)  # Â
        out = torch.matmul(attn.to(v.dtype), v)                       # [b, n, t, hd]
        return self._merge(out), attn

    def self_attention(self, x: torch.Tensor, attn_mask: torch.Tensor, key_padding_mask: torch.Tensor
                       ) -> torch.Tensor:
        """Self-attention song song: x [b, t, d]."""
        q = self.proj_q(x)
        k, v = self.proj_kv(x)
        return self.attend(q, k, v, key_padding_mask, attn_mask)[0]

"""Transformer decoder (post-LN) có ARM – tương đương `transformer/transformer_decoder.py` gốc.

Hai chế độ:
- `forward`: song song trên cả chuỗi (train / teacher forcing / chấm điểm chiều ngược);
- `step`   : giải mã từng bước có cache (self-attention K/V, K/V của ảnh, tổng coverage),
             cho kết quả trùng chế độ song song ở eval (test `test_decoding.py`).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import partial
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .arm import AttentionRefinementModule
from .attention import ArmFn, MultiheadAttention


@dataclass
class LayerCache:
    k_mem: torch.Tensor                      # [b, n, S, hd]
    v_mem: torch.Tensor                      # [b, n, S, hd]
    k_self: Optional[torch.Tensor] = None    # [b, n, t, hd]
    v_self: Optional[torch.Tensor] = None
    cov_prev: Optional[torch.Tensor] = None  # [b, n, S] Σ_{s<t} keep_s · Â^(j−1)_s
    cov_self: Optional[torch.Tensor] = None  # [b, n, S] Σ_{s<t} keep_s · A^(j)_s

    def tensors(self) -> list[str]:
        return [k for k in ("k_mem", "v_mem", "k_self", "v_self", "cov_prev", "cov_self") if getattr(self, k) is not None]


@dataclass
class DecodeState:
    layers: list[LayerCache]
    mem_pad: torch.Tensor                    # [b, S] True = pad
    h: int                                   # chiều cao feature map (để reshape coverage)
    pad_hist: Optional[torch.Tensor] = None  # [b, t] token đầu vào nào là PAD
    t: int = 0
    extra: dict = field(default_factory=dict)

    def _apply(self, fn) -> None:
        for c in self.layers:
            for k in c.tensors():
                setattr(c, k, fn(getattr(c, k)))
        self.mem_pad = fn(self.mem_pad)
        if self.pad_hist is not None:
            self.pad_hist = fn(self.pad_hist)

    def index_select(self, idx: torch.Tensor) -> None:
        """Sắp xếp lại theo beam được chọn."""
        self._apply(lambda x: x.index_select(0, idx))

    def repeat_interleave(self, k: int) -> None:
        """Nhân mỗi phần tử thành k bản liên tiếp (như `repeat(..., "b ... -> (b m) ...")`)."""
        self._apply(lambda x: x.repeat_interleave(k, dim=0))


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        x2 = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return self.norm3(x + self.dropout3(x2))

    def forward(self, x: torch.Tensor, memory: torch.Tensor, arm: Optional[ArmFn], causal_mask: torch.Tensor,
                tgt_pad_mask: torch.Tensor, mem_pad_mask: torch.Tensor, tgt_vocab: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """x [b, t, d], memory [b, S, d] → (x [b, t, d], attention cross [b, n, t, S])."""
        x2 = self.self_attn.self_attention(x, causal_mask, tgt_pad_mask)
        x = self.norm1(x + self.dropout1(x2))
        q = self.multihead_attn.proj_q(x)
        k, v = self.multihead_attn.proj_kv(memory)
        x2, attn = self.multihead_attn.attend(q, k, v, mem_pad_mask, None, arm, tgt_vocab)
        x = self.norm2(x + self.dropout2(x2))
        return self._ffn(x), attn

    def step(self, x: torch.Tensor, cache: LayerCache, pad_hist: torch.Tensor, mem_pad: torch.Tensor,
             arm: Optional[ArmFn]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Một bước: x [b, 1, d]. Trả về (x, attention chưa tinh chỉnh, attention trả ra) – [b, n, 1, S]."""
        q = self.self_attn.proj_q(x)
        k, v = self.self_attn.proj_kv(x)
        cache.k_self = k if cache.k_self is None else torch.cat((cache.k_self, k), dim=2)
        cache.v_self = v if cache.v_self is None else torch.cat((cache.v_self, v), dim=2)
        # chỉ có khoá của các bước ≤ t nên không cần causal mask; vẫn che token PAD như mã gốc
        x2 = self.self_attn.attend(q, cache.k_self, cache.v_self, pad_hist, None)[0]
        x = self.norm1(x + self.dropout1(x2))
        q = self.multihead_attn.proj_q(x)
        holder: dict[str, torch.Tensor] = {}
        arm_fn = None
        if arm is not None:
            def arm_fn(a: torch.Tensor, tv: Optional[torch.Tensor]) -> torch.Tensor:
                holder["unrefined"] = a
                return arm(a, tv)
        x2, attn = self.multihead_attn.attend(q, cache.k_mem, cache.v_mem, mem_pad, None, arm_fn, None)
        x = self.norm2(x + self.dropout2(x2))
        return self._ffn(x), holder.get("unrefined", attn), attn


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer: TransformerDecoderLayer, num_layers: int,
                 arm: Optional[AttentionRefinementModule]) -> None:
        super().__init__()
        # như mã gốc (`_get_clones`): các lớp là bản sao sâu của CÙNG một lớp khởi tạo
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.arm = arm

    def forward(self, x: torch.Tensor, memory: torch.Tensor, h: int, causal_mask: torch.Tensor,
                tgt_pad_mask: torch.Tensor, mem_pad_mask: torch.Tensor, tgt_vocab: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor]:
        arm = None
        attn = None
        for i, mod in enumerate(self.layers):
            x, attn = mod(x, memory, arm, causal_mask, tgt_pad_mask, mem_pad_mask, tgt_vocab)
            if i != len(self.layers) - 1 and self.arm is not None:
                # ARM của lớp kế tiếp dùng attention (đã tinh chỉnh nếu có) của lớp này làm "cross"
                arm = partial(self.arm, attn, mem_pad_mask, h)
        return x, attn

    # ------------------------------------------------------------------ từng bước
    def init_state(self, memory: torch.Tensor, mem_pad: torch.Tensor, h: int) -> DecodeState:
        caches = []
        for i, mod in enumerate(self.layers):
            k, v = mod.multihead_attn.proj_kv(memory)
            c = LayerCache(k_mem=k, v_mem=v)
            if i > 0 and self.arm is not None:
                b, n, s, _ = k.shape
                c.cov_prev = memory.new_zeros((b, n, s), dtype=torch.float)
                c.cov_self = memory.new_zeros((b, n, s), dtype=torch.float)
            caches.append(c)
        return DecodeState(layers=caches, mem_pad=mem_pad, h=h)

    def step(self, x: torch.Tensor, state: DecodeState, keep: Optional[torch.Tensor]) -> torch.Tensor:
        """x [b, 1, d] (embedding của token đầu vào bước t); keep [b] (IAC: 0 nếu token ∈ {`{`,`^`,`_`})."""
        assert not self.training, "giải mã từng bước chỉ dùng ở eval"
        prev_ret: Optional[torch.Tensor] = None
        for i, mod in enumerate(self.layers):
            c = state.layers[i]
            arm = None
            if i > 0 and self.arm is not None:
                cov_sum = self.arm.coverage_input(c.cov_prev, c.cov_self)  # [b, C_in, S] (bước < t)
                arm = (lambda cs: (lambda a, tv: self.arm.step(cs, state.mem_pad, state.h)))(cov_sum)
            x, a_unref, a_ret = mod.step(x, c, state.pad_hist, state.mem_pad, arm)
            if i > 0 and self.arm is not None:
                assert keep is not None and prev_ret is not None
                kk = keep.view(-1, 1, 1)
                # cộng attention của bước t vào tổng coverage cho các bước sau
                c.cov_self = c.cov_self + kk * a_unref[:, :, 0, :].float()
                c.cov_prev = c.cov_prev + kk * prev_ret[:, :, 0, :].float()
            prev_ret = a_ret
        return x

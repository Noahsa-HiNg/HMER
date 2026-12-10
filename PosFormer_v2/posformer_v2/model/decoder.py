"""Decoder ký hiệu + PosDecoder (nhánh Position Forest) – tương đương `model/decoder.py` gốc.

PosDecoder là một decoder 3 lớp RIÊNG (có ARM riêng), chỉ dùng chung encoder; đầu vào
là vector cờ PF 5 chiều của token đầu vào; hai đầu ra MLP dự đoán độ sâu (5 lớp) và vị
trí tương đối (6 lớp) của token kế tiếp. Chỉ dùng lúc train (bỏ khi suy luận).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .arm import AttentionRefinementModule
from .pos_enc import WordPosEnc
from .transformer import DecodeState, TransformerDecoder, TransformerDecoderLayer

PAD_IDX = 0


def build_transformer_decoder(d_model: int, nhead: int, num_decoder_layers: int, dim_feedforward: int,
                              dropout: float, dc: int, cross_coverage: bool, self_coverage: bool,
                              iac_ids: tuple[int, ...]) -> TransformerDecoder:
    layer = TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
    arm = AttentionRefinementModule(nhead, dc, cross_coverage, self_coverage, iac_ids) \
        if (cross_coverage or self_coverage) else None
    return TransformerDecoder(layer, num_decoder_layers, arm)


def causal_mask(length: int, device: torch.device) -> torch.Tensor:
    """[l, l] bool, True ở phía trên đường chéo (vị trí tương lai bị che)."""
    return torch.ones((length, length), dtype=torch.bool, device=device).triu_(1)


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, nhead: int, num_decoder_layers: int, dim_feedforward: int,
                 dropout: float, dc: int, cross_coverage: bool, self_coverage: bool,
                 iac_ids: tuple[int, ...] = ()) -> None:
        super().__init__()
        self.word_embed = nn.Sequential(nn.Embedding(vocab_size, d_model), nn.LayerNorm(d_model))
        self.pos_enc = WordPosEnc(d_model=d_model)
        self.norm = nn.LayerNorm(d_model)
        self.model = build_transformer_decoder(d_model, nhead, num_decoder_layers, dim_feedforward, dropout, dc,
                                               cross_coverage, self_coverage, iac_ids)
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor, tgt: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """src [b, h, w, d], src_mask [b, h, w], tgt [b, l] → (logit [b, l, vocab], attention lớp cuối)."""
        b, l = tgt.shape
        h = src.size(1)
        x = self.norm(self.pos_enc(self.word_embed(tgt)))     # [b, l, d]
        memory = src.flatten(1, 2)                             # [b, h·w, d]
        mem_pad = src_mask.flatten(1)                          # [b, h·w]
        x, attn = self.model(x, memory, h, causal_mask(l, tgt.device), tgt == PAD_IDX, mem_pad, tgt)
        return self.proj(x), attn

    # ------------------------------------------------------------------ từng bước
    def init_state(self, src: torch.Tensor, src_mask: torch.Tensor) -> DecodeState:
        return self.model.init_state(src.flatten(1, 2), src_mask.flatten(1), src.size(1))

    def step(self, state: DecodeState, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [b] = token đầu vào ở vị trí `state.t` → logit [b, vocab] cho vị trí kế tiếp."""
        x = self.word_embed(tokens[:, None])
        x = self.norm(self.pos_enc(x, offset=state.t))
        is_pad = (tokens == PAD_IDX)[:, None]
        state.pad_hist = is_pad if state.pad_hist is None else torch.cat((state.pad_hist, is_pad), dim=1)
        keep = self.model.arm.iac_keep(tokens[:, None])[:, 0] if self.model.arm is not None else None
        x = self.model.step(x, state, keep)
        state.t += 1
        return self.proj(x[:, 0])


class PosDecoder(nn.Module):
    def __init__(self, d_model: int, nhead: int, num_decoder_layers: int, dim_feedforward: int, dropout: float,
                 dc: int, cross_coverage: bool, self_coverage: bool, iac_ids: tuple[int, ...] = (),
                 pf_dim: int = 5, n_layer_cls: int = 5, n_pos_cls: int = 6) -> None:
        super().__init__()
        self.pos_embed = nn.Sequential(nn.Linear(pf_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.pos_enc = WordPosEnc(d_model=d_model)
        self.norm = nn.LayerNorm(d_model)
        self.model = build_transformer_decoder(d_model, nhead, num_decoder_layers, dim_feedforward, dropout, dc,
                                               cross_coverage, self_coverage, iac_ids)
        self.layernum_proj = nn.Sequential(nn.Linear(d_model, 128), nn.ReLU(), nn.Linear(128, n_layer_cls))
        self.pos_proj = nn.Sequential(nn.Linear(d_model, 128), nn.ReLU(), nn.Linear(128, n_pos_cls))

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor, tgt: torch.Tensor, pf_in: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """pf_in [b, l, 5] (cờ PF của token đầu vào). Trả về (logit độ sâu [b, l, 5], logit vị trí [b, l, 6], attn)."""
        b, l = tgt.shape
        h = src.size(1)
        x = self.norm(self.pos_enc(self.pos_embed(pf_in)))
        memory = src.flatten(1, 2)
        mem_pad = src_mask.flatten(1)
        x, attn = self.model(x, memory, h, causal_mask(l, tgt.device), tgt == PAD_IDX, mem_pad, tgt)
        return self.layernum_proj(x), self.pos_proj(x), attn

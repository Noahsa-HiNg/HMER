"""Transformer decoder (post-LN, giống CoMER) với chỗ cắm ARM ở cross-attention."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import ArmFn, MultiheadAttention
from .pos_enc import WordPosEnc


class DecoderLayer(nn.Module):
    """masked self-attn → Add&Norm → cross-attn (có thể có ARM) → Add&Norm → FFN → Add&Norm."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout)
        self.multihead_attn = MultiheadAttention(d_model, nhead, dropout)  # cross-attention
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,  # [B, T, d]
        memory: torch.Tensor,  # [B, L, d]
        tgt_mask: torch.Tensor,  # [T, T] causal, True = cấm
        tgt_key_padding_mask: torch.Tensor,  # [B, T]
        memory_key_padding_mask: torch.Tensor,  # [B, L]
        arm: Optional[ArmFn] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.self_attn(tgt, tgt, tgt, tgt_mask, tgt_key_padding_mask)[0]
        tgt = self.norm1(tgt + self.dropout1(x))
        x, attn = self.multihead_attn(tgt, memory, memory, None, memory_key_padding_mask, arm)
        tgt = self.norm2(tgt + self.dropout2(x))
        x = self.linear2(self.dropout(F.relu(self.linear1(tgt))))
        tgt = self.norm3(tgt + self.dropout3(x))
        return tgt, attn  # attn: [B, h, T, L] — attention (đã tinh chỉnh nếu có ARM) của lớp này


class Decoder(nn.Module):
    """Token (shifted right) + memory ảnh → logit trên vocabulary.

    `arm` (Mốc 6) là module dùng chung giữa các lớp, chỉ áp dụng từ lớp thứ 2; khi arm=None
    mô hình chính là BTTR.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        pad_idx: int,
        arm: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.word_embed = nn.Sequential(nn.Embedding(vocab_size, d_model), nn.LayerNorm(d_model))
        self.pos_enc = WordPosEnc(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.layers = nn.ModuleList(
            DecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)
        )
        self.arm = arm
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        src: torch.Tensor,  # [B, H', W', d] memory ảnh
        src_mask: torch.Tensor,  # [B, H', W'] True = pad
        tgt: torch.Tensor,  # [B, T] chỉ số token
        return_attn: bool = False,
    ):
        B, H, W, d = src.shape
        T = tgt.shape[1]
        # Causal mask: vị trí t chỉ nhìn được các token ≤ t → song song hóa teacher forcing.
        tgt_mask = torch.ones(T, T, dtype=torch.bool, device=tgt.device).triu_(1)  # [T, T]
        tgt_pad = tgt == self.pad_idx  # [B, T]

        x = self.norm(self.pos_enc(self.word_embed(tgt)))  # [B, T, d]
        memory = src.reshape(B, H * W, d)  # [B, L, d], L = H'·W'
        mem_pad = src_mask.reshape(B, H * W)  # [B, L]

        attns = []
        arm_fn: Optional[ArmFn] = None  # lớp 1 không có ARM
        for i, layer in enumerate(self.layers):
            x, attn = layer(x, memory, tgt_mask, tgt_pad, mem_pad, arm_fn)
            attns.append(attn)
            if self.arm is not None and i < len(self.layers) - 1:
                # Lớp kế tiếp dùng ARM, nhận attention của lớp này (cho cross coverage).
                arm_fn = self.arm.bind(prev_attn=attn, mem_pad=mem_pad, height=H)
        logits = self.proj(x)  # [B, T, V]
        return (logits, attns) if return_attn else logits

    # ------------------------------------------------------------------ giải mã từng bước (KV-cache)
    @torch.no_grad()
    def init_state(self, src: torch.Tensor, src_mask: torch.Tensor) -> "DecodeState":
        """Chuẩn bị cache cho giải mã tuần tự: K/V của memory ảnh tính MỘT lần cho mỗi lớp."""
        assert not self.training, "giải mã tuần tự chỉ dùng ở eval mode"
        B, H, W, d = src.shape
        memory = src.reshape(B, H * W, d)  # [B, L, d]
        mem_k = [layer.multihead_attn.project(memory, 1) for layer in self.layers]  # [B, h, L, d_k]
        mem_v = [layer.multihead_attn.project(memory, 2) for layer in self.layers]
        return DecodeState(mem_pad=src_mask.reshape(B, H * W), height=H, mem_k=mem_k, mem_v=mem_v,
                           n_layers=len(self.layers))

    @torch.no_grad()
    def step(self, state: "DecodeState", tokens: torch.Tensor) -> torch.Tensor:
        """Đưa vào token ở vị trí t = state.length (shape [N]) → logit cho vị trí t ([N, V]).

        Tương đương chạy `forward` trên cả tiền tố rồi lấy bước cuối (đã test), nhưng mỗi bước
        chỉ tính cho token mới:
          * self-attention: K/V các token trước nằm trong cache (token <pad> bị che như forward);
          * coverage của ARM ở bước t = Σ attention các bước < t → chỉ cần giữ TỔNG cộng dồn
            (của A lớp j cho self coverage, của Â lớp j−1 cho cross coverage), không cần lưu
            attention của từng bước.
        """
        t = state.length
        x = self.norm(self.word_embed(tokens[:, None]) + self.pos_enc.pe[t])  # [N, 1, d]
        pad_new = (tokens == self.pad_idx)[:, None]  # [N, 1]
        state.tok_pad = pad_new if state.tok_pad is None else torch.cat([state.tok_pad, pad_new], 1)  # [N, t+1]

        new_cross: list[torch.Tensor] = []  # Â của từng lớp ở bước t (cộng vào cache sau vòng lặp)
        for i, layer in enumerate(self.layers):
            # --- masked self-attention với KV-cache (không cần causal mask: cache chỉ chứa quá khứ)
            sa = layer.self_attn
            q = sa.project(x, 0)  # [N, h, 1, d_k]
            k_new, v_new = sa.project(x, 1), sa.project(x, 2)
            state.k[i] = k_new if state.k[i] is None else torch.cat([state.k[i], k_new], 2)  # [N, h, t+1, d_k]
            state.v[i] = v_new if state.v[i] is None else torch.cat([state.v[i], v_new], 2)
            a = sa._mask_softmax_dropout((q * sa.head_dim**-0.5) @ state.k[i].transpose(-1, -2), None, state.tok_pad)
            x = layer.norm1(x + sa.merge(a @ state.v[i]))

            # --- cross-attention (+ ARM từ lớp 2)
            ca = layer.multihead_attn
            q = ca.project(x, 0)
            logits = (q * ca.head_dim**-0.5) @ state.mem_k[i].transpose(-1, -2)  # E: [N, h, 1, L]
            A = ca._mask_softmax_dropout(logits, None, state.mem_pad)  # attention chưa tinh chỉnh
            refined = A
            if self.arm is not None and i > 0:
                zero = torch.zeros_like(A)  # bước đầu (t = 0): chưa đọc vùng nào → coverage = 0
                cs = zero if state.cov_self[i] is None else state.cov_self[i]
                cc = zero if state.cov_cross[i] is None else state.cov_cross[i]
                cov = self.arm.coverage_input(cs, cc)  # [N, h_in, 1, L]
                R = self.arm.refine(cov, state.mem_pad, state.height)  # [N, h, 1, L]
                refined = ca._mask_softmax_dropout(logits - R, None, state.mem_pad)  # Â
            if self.arm is not None:
                # Cập nhật tổng cộng dồn SAU khi dùng → bước t+1 mới thấy đóng góp của bước t
                # (exclusive cumsum). Self: cộng ngay được vì lớp i đã dùng xong cov_self[i].
                state.cov_self[i] = A if state.cov_self[i] is None else state.cov_self[i] + A
                # Cross: Â của lớp i là nguồn coverage cho lớp i+1 — lớp i+1 ở CÙNG bước t chưa được
                # thấy nó, nên chỉ cộng sau khi đã xử lý hết các lớp (xem cuối hàm).
                new_cross.append(refined)
            x = layer.norm2(x + ca.merge(refined @ state.mem_v[i]))
            x = layer.norm3(x + layer.linear2(F.relu(layer.linear1(x))))
        for i, r in enumerate(new_cross[:-1]):
            state.cov_cross[i + 1] = r if state.cov_cross[i + 1] is None else state.cov_cross[i + 1] + r
        state.length += 1
        return self.proj(x)[:, 0]  # [N, V]


class DecodeState:
    """Cache của giải mã tuần tự cho N hàng (N = số chuỗi × số beam)."""

    def __init__(self, mem_pad, height, mem_k, mem_v, n_layers) -> None:
        self.mem_pad, self.height = mem_pad, height  # [N, L]
        self.mem_k, self.mem_v = mem_k, mem_v  # mỗi lớp: [N, h, L, d_k]
        self.k: list = [None] * n_layers  # self-attn K mỗi lớp: [N, h, t, d_k]
        self.v: list = [None] * n_layers
        self.tok_pad = None  # [N, t] token nào là <pad>
        self.cov_self: list = [None] * n_layers  # Σ A^(j) các bước trước: [N, h, 1, L]
        self.cov_cross: list = [None] * n_layers  # Σ Â^(j−1) các bước trước: [N, h, 1, L]
        self.length = 0

    def select(self, idx: torch.Tensor) -> "DecodeState":
        """Chọn / sắp lại / nhân bản các hàng (beam search đổi beam, hoặc lặp beam_size lần)."""
        pick = lambda t: None if t is None else t.index_select(0, idx)  # noqa: E731
        new = DecodeState(self.mem_pad.index_select(0, idx), self.height,
                          [pick(t) for t in self.mem_k], [pick(t) for t in self.mem_v], len(self.k))
        new.k, new.v = [pick(t) for t in self.k], [pick(t) for t in self.v]
        new.tok_pad = pick(self.tok_pad)
        new.cov_self, new.cov_cross = [pick(t) for t in self.cov_self], [pick(t) for t in self.cov_cross]
        new.length = self.length
        return new

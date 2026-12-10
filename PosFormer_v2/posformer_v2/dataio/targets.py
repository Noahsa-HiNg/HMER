"""Tạo chuỗi đích hai chiều (BTTR) và nhãn Position Forest cho cả batch.

Huấn luyện hai chiều: mỗi ảnh xuất hiện 2 lần trong batch giải mã –
  L2R: tgt = <sos> y1 .. yn,  out = y1 .. yn <eos>
  R2L: tgt = <eos> yn .. y1,  out = yn .. y1 <sos>
cùng một decoder, cùng trọng số; loss là CE trung bình trên mọi vị trí không phải pad.
"""
from __future__ import annotations

import torch

from .pos_forest import FLAG_EOS, FLAG_PAD, FLAG_SOS, PF_DIM, path_to_flags, path_to_layer_pos
from .vocab import Vocab


def to_tgt_output(tokens: list[list[int]], direction: str, pad_to_len: int | None = None
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Chép `to_tgt_output` gốc. Trả về tgt, out: [b, l]."""
    assert direction in {"l2r", "r2l"}
    toks = [list(t) for t in tokens]
    if direction == "l2r":
        start_w, stop_w = Vocab.SOS_IDX, Vocab.EOS_IDX
    else:
        toks = [t[::-1] for t in toks]
        start_w, stop_w = Vocab.EOS_IDX, Vocab.SOS_IDX
    lens = [len(t) for t in toks]
    length = max(lens) + 1
    if pad_to_len is not None:
        length = max(length, pad_to_len)
    tgt = torch.full((len(toks), length), Vocab.PAD_IDX, dtype=torch.long)
    out = torch.full((len(toks), length), Vocab.PAD_IDX, dtype=torch.long)
    for i, t in enumerate(toks):
        tgt[i, 0] = start_w
        tgt[i, 1:1 + lens[i]] = torch.tensor(t, dtype=torch.long)
        out[i, :lens[i]] = torch.tensor(t, dtype=torch.long)
        out[i, lens[i]] = stop_w
    return tgt, out


def to_bi_tgt_out(tokens: list[list[int]], pad_to_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """[2b, l]: nửa đầu L2R, nửa sau R2L (như mã gốc)."""
    l2r_tgt, l2r_out = to_tgt_output(tokens, "l2r", pad_to_len)
    r2l_tgt, r2l_out = to_tgt_output(tokens, "r2l", pad_to_len)
    return torch.cat((l2r_tgt, r2l_tgt), dim=0), torch.cat((l2r_out, r2l_out), dim=0)


def build_pf_targets(paths: list[list[list[int]]], length: int
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nhãn PF cho batch hai chiều từ đường đi đã tính sẵn của từng mẫu.

    paths[i]: đường đi PF của từng token của mẫu i (không có sos/eos).
    length  : độ dài l của tgt/out (= max n + 1).
    Trả về:
      pf_in   [2b, l, 5] float – đầu vào PosDecoder (nhãn của token ĐẦU VÀO tgt[t]);
      layer_t [2b, l] long     – độ sâu của token ĐẦU RA out[t];
      pos_t   [2b, l] long     – vị trí tương đối của token ĐẦU RA out[t].
    Kết quả trùng `tgt2muti_label` + `out2layernum_and_pos` gốc áp lên `to_bi_tgt_out`,
    kể cả chi tiết: nhãn đầu ra được xoay trái 1 bước nên vị trí cuối của hàng dài
    nhất nhận nhãn của token bắt đầu (sos/eos) – test đối chiếu từng batch.
    """
    b = len(paths)
    pf_in = torch.zeros((2 * b, length, PF_DIM), dtype=torch.float)
    layer_t = torch.zeros((2 * b, length), dtype=torch.long)
    pos_t = torch.zeros((2 * b, length), dtype=torch.long)
    for d, start_flag in ((0, FLAG_SOS), (1, FLAG_EOS)):
        for i, p in enumerate(paths):
            n = len(p)
            seq = p if d == 0 else p[::-1]
            # nhãn theo từng vị trí của tgt: [start] + token + pad
            labels: list[list[int]] = [[start_flag]] + [list(x) for x in seq] + [[FLAG_PAD]] * (length - 1 - n)
            row = d * b + i
            pf_in[row] = torch.tensor([path_to_flags(x) for x in labels], dtype=torch.float)
            rot = labels[1:] + labels[:1]
            lp = [path_to_layer_pos(x) for x in rot]
            layer_t[row] = torch.tensor([a for a, _ in lp], dtype=torch.long)
            pos_t[row] = torch.tensor([c for _, c in lp], dtype=torch.long)
    return pf_in, layer_t, pos_t

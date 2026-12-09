"""Greedy decoding (tạm dùng để đo ExpRate khi train; Mốc 5 thay bằng approximate joint search)."""

from __future__ import annotations

import torch

from ..data.vocab import Vocab


@torch.no_grad()
def greedy_decode(
    model, img: torch.Tensor, img_mask: torch.Tensor, max_len: int = 200, direction: str = "l2r"
) -> list[list[int]]:
    """Giải mã từng token với KV-cache (tương đương chạy lại decoder trên cả tiền tố, đã test).
    Trả về chuỗi chỉ số theo thứ tự L2R (chuỗi R2L được đảo lại), không gồm sos/eos.
    """
    start, stop = (Vocab.SOS_IDX, Vocab.EOS_IDX) if direction == "l2r" else (Vocab.EOS_IDX, Vocab.SOS_IDX)
    feat, mask = model.encoder(img, img_mask)  # [B, H', W', d]
    B = feat.shape[0]
    seq = torch.full((B, 1), start, dtype=torch.long, device=feat.device)  # [B, 1]
    done = torch.zeros(B, dtype=torch.bool, device=feat.device)
    state = model.decoder.init_state(feat, mask)  # KV-cache: mỗi bước chỉ tính token mới
    for _ in range(max_len):
        logits = model.decoder.step(state, seq[:, -1]).float()  # [B, V] — logit của bước cuối
        # Không bao giờ sinh <pad> hay token mở đầu của chiều đang giải mã.
        logits[:, Vocab.PAD_IDX] = float("-inf")
        logits[:, start] = float("-inf")
        nxt = logits.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, Vocab.PAD_IDX), nxt)  # chuỗi đã xong → pad
        seq = torch.cat([seq, nxt[:, None]], dim=1)
        done |= nxt == stop
        if done.all():
            break
    out = []
    for row in seq[:, 1:].tolist():
        toks = []
        for t in row:
            if t in (stop, Vocab.PAD_IDX):
                break
            toks.append(t)
        out.append(toks if direction == "l2r" else toks[::-1])
    return out

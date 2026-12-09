"""Beam search hai chiều + approximate joint search (BTTR §4.3, CoMER §4.1).

Viết lại từ `comer/utils/generation_utils.py` + `beam_search.py` của code CoMER chính thức
(vốn chỉnh từ HuggingFace), giữ nguyên ngữ nghĩa để kết quả trùng khớp:

* Chuỗi L2R bắt đầu bằng <sos>, kết thúc khi sinh <eos>; chuỗi R2L bắt đầu bằng <eos>,
  kết thúc khi sinh <sos>. Cả hai chiều được giải mã CÙNG LÚC trong một batch.
* Điểm một giả thuyết đã kết thúc = (tổng log-prob) / (độ dài kể cả token mở đầu)^α.
* Approximate joint search: mỗi giả thuyết của chiều này được "chấm lại" bằng chiều kia
  (teacher forcing), điểm cuối = điểm chiều xuôi + điểm chiều ngược (đều đã chuẩn hóa độ dài),
  rồi chọn giả thuyết tốt nhất trong 2×beam ứng viên của mỗi ảnh.

Khác bản gốc (chỉ về hiệu năng, không đổi kết quả): phần chọn beam chạy trên CPU với dữ liệu
được chuyển về một lần mỗi bước, thay vì gọi `.item()` cho từng ứng viên.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..data.targets import to_tgt_out
from ..data.vocab import Vocab


@dataclass
class Hypothesis:
    seq: list[int]  # chuỗi token theo thứ tự L2R, không gồm sos/eos
    score: float


class _BeamHyps:
    """Danh sách n-best giả thuyết đã kết thúc của MỘT chuỗi (giống BeamHypotheses gốc)."""

    def __init__(self, num_beams: int, alpha: float) -> None:
        self.num_beams, self.alpha = num_beams, alpha
        self.beams: list[tuple[float, torch.Tensor]] = []  # (điểm đã chuẩn hóa, chuỗi gồm token mở đầu)
        self.worst_score = 1e9

    def add(self, hyp: torch.Tensor, sum_logprobs: float) -> None:
        score = sum_logprobs / (hyp.shape[-1] ** self.alpha)  # chuẩn hóa theo độ dài
        if len(self.beams) < self.num_beams or score > self.worst_score:
            self.beams.append((score, hyp))
            if len(self.beams) > self.num_beams:
                order = sorted((s, i) for i, (s, _) in enumerate(self.beams))
                del self.beams[order[0][1]]
                self.worst_score = order[1][0]
            else:
                self.worst_score = min(score, self.worst_score)

    def is_done(self, best_sum_logprobs: float, cur_len: int) -> bool:
        # Xong khi đã đủ n-best và không beam đang mở nào có thể vượt giả thuyết kém nhất.
        if len(self.beams) < self.num_beams:
            return False
        return self.worst_score >= best_sum_logprobs / cur_len**self.alpha


@torch.no_grad()
def beam_search(
    decoder,
    src: torch.Tensor,  # [N, H', W', d] — memory ảnh, mỗi hàng là một chuỗi cần giải mã
    src_mask: torch.Tensor,  # [N, H', W']
    start_tokens: list[int],  # token mở đầu của từng hàng (<sos> = L2R, <eos> = R2L)
    beam_size: int,
    max_len: int,
    alpha: float,
    temperature: float = 1.0,
    use_cache: bool = True,
) -> tuple[list[list[torch.Tensor]], list[list[float]]]:
    """Beam search cho N chuỗi; trả về với mỗi chuỗi `beam_size` giả thuyết (bỏ token mở đầu)
    theo thứ tự chèn (giống bản gốc) và điểm đã chuẩn hóa độ dài tương ứng.

    use_cache=True: giải mã từng bước với KV-cache (`decoder.step`) — cùng kết quả nhưng mỗi bước
    chỉ tính token mới. use_cache=False: chạy lại decoder trên cả tiền tố mỗi bước (như code gốc).
    """
    N, dev = src.shape[0], src.device
    stop_of = {Vocab.SOS_IDX: Vocab.EOS_IDX, Vocab.EOS_IDX: Vocab.SOS_IDX}
    stops = [stop_of[s] for s in start_tokens]
    hyps = [_BeamHyps(beam_size, alpha) for _ in range(N)]
    done = [False] * N

    input_ids = torch.tensor(start_tokens, dtype=torch.long, device=dev)[:, None]  # [N, 1]
    beam_scores = torch.zeros(N, device=dev)
    cur_len = 1
    state = decoder.init_state(src, src_mask) if use_cache else None
    while cur_len < max_len and not all(done):
        if use_cache:
            logits = decoder.step(state, input_ids[:, -1]).float() / temperature  # [rows, V]
        else:
            logits = decoder(src, src_mask, input_ids)[:, -1, :].float() / temperature  # [rows, V]
        V = logits.shape[-1]
        scores = F.log_softmax(logits, dim=-1) + beam_scores[:, None]  # log-prob cộng dồn
        m = scores.shape[0] // N  # số beam hiện có mỗi chuỗi (1 ở bước đầu)
        top_s, top_i = scores.view(N, m * V).topk(2 * beam_size, dim=1)  # [N, 2·beam]
        next_beam = top_i // V  # beam gốc của ứng viên
        next_tok = top_i % V

        if cur_len == 1:  # bước đầu: nhân mỗi chuỗi thành beam_size bản
            input_ids = input_ids.repeat_interleave(beam_size, dim=0)  # [N·beam, 1]
            src = src.repeat_interleave(beam_size, dim=0)
            src_mask = src_mask.repeat_interleave(beam_size, dim=0)
            if use_cache:
                state = state.select(torch.arange(N, device=dev).repeat_interleave(beam_size))

        # ---- chọn beam cho bước kế tiếp (CPU, một lần đồng bộ) ----
        ts, tt, tb = top_s.tolist(), next_tok.tolist(), next_beam.tolist()
        nb_scores = torch.zeros(N, beam_size)
        nb_tokens = torch.zeros(N, beam_size, dtype=torch.long)
        nb_index = torch.zeros(N, beam_size, dtype=torch.long)
        for b in range(N):
            if done[b]:  # chuỗi đã xong: giữ chỗ bằng <pad>, không ảnh hưởng kết quả
                nb_tokens[b] = Vocab.PAD_IDX
                nb_index[b] = b * beam_size
                continue
            k = 0
            for rank, (s, tok, src_beam) in enumerate(zip(ts[b], tt[b], tb[b])):
                row = b * beam_size + src_beam
                if tok == stops[b]:  # sinh token kết thúc → thành giả thuyết hoàn chỉnh
                    if rank < beam_size:
                        hyps[b].add(input_ids[row].clone(), s)
                else:
                    nb_scores[b, k], nb_tokens[b, k], nb_index[b, k] = s, tok, row
                    k += 1
                if k == beam_size:
                    break
            done[b] = hyps[b].is_done(nb_scores[b].max().item(), input_ids.shape[-1])

        beam_scores = nb_scores.view(-1).to(dev)
        idx = nb_index.view(-1).to(dev)
        input_ids = torch.cat([input_ids[idx], nb_tokens.view(-1, 1).to(dev)], dim=1)
        if use_cache:
            state = state.select(idx)  # cache đi theo beam được chọn
        cur_len += 1

    # Chuỗi chưa xong khi hết max_len: đưa các beam đang mở vào danh sách n-best.
    final = beam_scores.tolist()
    for b in range(N):
        if not done[b]:
            for j in range(beam_size):
                hyps[b].add(input_ids[b * beam_size + j], final[b * beam_size + j])
    seqs = [[h[1:] for _, h in hb.beams] for hb in hyps]  # bỏ token mở đầu
    scs = [[s for s, _ in hb.beams] for hb in hyps]
    return seqs, scs


@torch.no_grad()
def _rate(decoder, src, src_mask, tgt, out, alpha: float, temperature: float) -> torch.Tensor:
    """Điểm của chuỗi cho trước theo teacher forcing: −(Σ CE) / (số token của tgt)^α  → [rows]."""
    logits = decoder(src, src_mask, tgt).float() / temperature  # [rows, T, V]
    ce = F.cross_entropy(logits.transpose(1, 2), out, ignore_index=Vocab.PAD_IDX, reduction="none")  # [rows, T]
    penalty = (tgt != Vocab.PAD_IDX).sum(dim=1) ** alpha
    return -ce.sum(dim=1) / penalty


@torch.no_grad()
def approximate_joint_search(
    model,
    img: torch.Tensor,  # [B, 1, H, W]
    img_mask: torch.Tensor,  # [B, H, W]
    beam_size: int = 10,
    max_len: int = 200,
    alpha: float = 1.0,
    temperature: float = 1.0,
    use_cache: bool = True,
) -> list[Hypothesis]:
    """Giải mã hai chiều rồi chọn ứng viên được CẢ HAI chiều đánh giá cao nhất."""
    feat, mask = model.encoder(img, img_mask)  # [B, H', W', d]
    B, dev = feat.shape[0], feat.device
    # 1) Beam search L2R (B hàng đầu) và R2L (B hàng sau) trong cùng một batch
    src = torch.cat([feat, feat], 0)  # [2B, H', W', d]
    src_mask = torch.cat([mask, mask], 0)
    starts = [Vocab.SOS_IDX] * B + [Vocab.EOS_IDX] * B
    seqs, scs = beam_search(model.decoder, src, src_mask, starts, beam_size, max_len, alpha, temperature, use_cache)

    # Làm phẳng: hàng i·beam + j; nửa sau (R2L) đảo lại thành thứ tự L2R
    flat = [s for row in seqs for s in row]  # 2B·beam chuỗi
    half = B * beam_size
    flat = [s if i < half else s.flip(0) for i, s in enumerate(flat)]
    fwd = torch.tensor([x for row in scs for x in row], dtype=torch.float32, device=dev)

    # 2) Chấm lại bằng chiều NGƯỢC: ứng viên L2R → chấm theo R2L, ứng viên R2L → chấm theo L2R
    pad_to = max(len(s) for s in flat) + 1
    r2l_tgt, r2l_out = to_tgt_out([s.tolist() for s in flat[:half]], "r2l", dev, pad_to_len=pad_to)
    l2r_tgt, l2r_out = to_tgt_out([s.tolist() for s in flat[half:]], "l2r", dev, pad_to_len=pad_to)
    tgt = torch.cat([l2r_tgt, r2l_tgt], 0)  # [2B·beam, T]
    out = torch.cat([l2r_out, r2l_out], 0)
    rsrc = src.repeat_interleave(beam_size, dim=0)  # memory tương ứng từng hàng
    rmask = src_mask.repeat_interleave(beam_size, dim=0)
    rev = _rate(model.decoder, rsrc, rmask, tgt, out, alpha, temperature)
    rev = torch.cat([rev[half:], rev[:half]], 0)  # sắp lại cho khớp thứ tự `flat`

    # 3) Điểm cuối = điểm chiều xuôi + điểm chiều ngược; chọn tốt nhất trong 2·beam ứng viên/ảnh
    total = (fwd + rev).view(2, B, beam_size).permute(1, 0, 2).reshape(B, 2 * beam_size).cpu()
    best_s, best_i = total.max(dim=1)
    res = []
    for b in range(B):
        split, j = divmod(int(best_i[b]), beam_size)
        res.append(Hypothesis(flat[split * half + b * beam_size + j].tolist(), float(best_s[b])))
    return res

"""Beam search hai chiều + approximate joint search (AJS) – chép `utils/beam_search.py` và
`utils/generation_utils.py` của mã gốc (bản gốc lấy từ HuggingFace).

AJS:
  1. beam search đồng thời L2R (bắt đầu <sos>) và R2L (bắt đầu <eos>), beam 10;
     điểm ứng viên = tổng log-prob / (độ dài + 1)^alpha;
  2. lật các ứng viên R2L về thứ tự L2R; chấm điểm mỗi ứng viên theo CHIỀU CÒN LẠI
     bằng teacher forcing (cùng cách chuẩn hoá độ dài);
  3. điểm cuối = điểm chiều tìm + điểm chiều ngược; chọn ứng viên tốt nhất trong 2×beam.
Khác mã gốc duy nhất: mặc định giải mã từng bước có cache (`use_cache=True`) thay vì
chạy lại toàn bộ tiền tố mỗi bước – test chứng minh cho cùng kết quả.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from ..dataio.targets import to_tgt_output
from ..dataio.vocab import Vocab

PAD, SOS, EOS = Vocab.PAD_IDX, Vocab.SOS_IDX, Vocab.EOS_IDX


class Hypothesis:
    def __init__(self, seq_tensor: torch.Tensor, score: float, direction: str) -> None:
        assert direction in {"l2r", "r2l"}
        raw = seq_tensor.tolist()
        self.seq: List[int] = raw[::-1] if direction == "r2l" else raw
        self.score = float(score)

    def __len__(self) -> int:
        return len(self.seq) if len(self.seq) != 0 else 1


class BeamHypotheses:
    def __init__(self, num_beams: int, length_penalty: float, early_stopping: bool) -> None:
        self.length_penalty = length_penalty
        self.early_stopping = early_stopping
        self.num_beams = num_beams
        self.beams: List[Tuple[float, torch.Tensor]] = []
        self.worst_score = 1e9

    def __len__(self) -> int:
        return len(self.beams)

    def add(self, hyp: torch.Tensor, sum_logprobs: float) -> None:
        score = sum_logprobs / (hyp.shape[-1] ** self.length_penalty)
        if len(self) < self.num_beams or score > self.worst_score:
            self.beams.append((score, hyp))
            if len(self) > self.num_beams:
                sorted_scores = sorted([(s, idx) for idx, (s, _) in enumerate(self.beams)])
                del self.beams[sorted_scores[0][1]]
                self.worst_score = sorted_scores[1][0]
            else:
                self.worst_score = min(score, self.worst_score)

    def is_done(self, best_sum_logprobs: float, cur_len: int) -> bool:
        if len(self) < self.num_beams:
            return False
        if self.early_stopping:
            return True
        cur_score = best_sum_logprobs / cur_len ** self.length_penalty
        return self.worst_score >= cur_score


class BeamSearchScorer:
    def __init__(self, batch_size: int, beam_size: int, alpha: float, do_early_stopping: bool,
                 device: torch.device) -> None:
        self.batch_size = batch_size
        self.beam_size = beam_size
        self.alpha = alpha
        self.device = device
        self._beam_hyps = [BeamHypotheses(beam_size, alpha, do_early_stopping) for _ in range(batch_size)]
        self._done = torch.tensor([False] * batch_size, dtype=torch.bool, device=device)

    def is_done(self) -> bool:
        return bool(self._done.all())

    def process(self, input_ids: torch.Tensor, next_scores: torch.Tensor, next_tokens: torch.Tensor,
                next_indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """input_ids [b·beam, l]; next_* [b, 2·beam] → (scores, tokens, indices) [b·beam]."""
        nbs = torch.zeros((self.batch_size, self.beam_size), dtype=next_scores.dtype, device=self.device)
        nbt = torch.zeros((self.batch_size, self.beam_size), dtype=next_tokens.dtype, device=self.device)
        nbi = torch.zeros((self.batch_size, self.beam_size), dtype=next_indices.dtype, device=self.device)
        # chuyển sang Python một lần cho nhanh (mã gốc gọi .item() từng phần tử)
        first_tok = input_ids[:, 0].tolist()
        ns_l, nt_l, ni_l = next_scores.tolist(), next_tokens.tolist(), next_indices.tolist()
        done_l = self._done.tolist()
        for batch_idx, beam_hyp in enumerate(self._beam_hyps):
            if done_l[batch_idx]:
                assert len(beam_hyp) >= self.beam_size
                nbs[batch_idx, :] = 0
                nbt[batch_idx, :] = PAD
                nbi[batch_idx, :] = batch_idx * self.beam_size
                continue
            beam_idx = 0
            for rank, (score, token, index) in enumerate(zip(ns_l[batch_idx], nt_l[batch_idx], ni_l[batch_idx])):
                bb = batch_idx * self.beam_size + index
                l2r_done = first_tok[bb] == SOS and token == EOS
                r2l_done = first_tok[bb] == EOS and token == SOS
                if l2r_done or r2l_done:
                    if rank >= self.beam_size:
                        continue
                    beam_hyp.add(input_ids[bb].clone(), score)
                else:
                    nbs[batch_idx, beam_idx] = score
                    nbt[batch_idx, beam_idx] = token
                    nbi[batch_idx, beam_idx] = bb
                    beam_idx += 1
                if beam_idx == self.beam_size:
                    break
            assert beam_idx == self.beam_size
            self._done[batch_idx] = beam_hyp.is_done(best_sum_logprobs=nbs[batch_idx].max().item(),
                                                     cur_len=input_ids.shape[-1])
        return nbs.view(-1), nbt.view(-1), nbi.view(-1)

    def finalize(self, input_ids: torch.Tensor, final_scores: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Trả về các chuỗi (bỏ token bắt đầu) và điểm đã chuẩn hoá, [b·beam]."""
        for batch_idx, beam_hyp in enumerate(self._beam_hyps):
            if self._done[batch_idx]:
                continue
            for beam_id in range(self.beam_size):
                bb = batch_idx * self.beam_size + beam_id
                beam_hyp.add(input_ids[bb], final_scores[bb].item())
        all_hyps: List[torch.Tensor] = []
        scores = torch.zeros(self.batch_size * self.beam_size, dtype=torch.float, device=self.device)
        for beam_hyp in self._beam_hyps:
            for score, seq in beam_hyp.beams:
                scores[len(all_hyps)] = score
                all_hyps.append(seq[1:])
        return all_hyps, scores


# ---------------------------------------------------------------------------
def _rate(decoder, src: torch.Tensor, src_mask: torch.Tensor, tgt: torch.Tensor, out: torch.Tensor,
          alpha: float, temperature: float) -> torch.Tensor:
    """Điểm teacher forcing: −Σ CE / (số token không pad của tgt)^alpha. [b·beam]."""
    out_hat = decoder(src, src_mask, tgt)[0].float() / temperature
    b = tgt.shape[0]
    loss = F.cross_entropy(out_hat.flatten(0, 1), out.flatten(), ignore_index=PAD, reduction="none").view(b, -1)
    penalty = (tgt != PAD).sum(dim=1) ** alpha
    return -torch.sum(loss, dim=1) / penalty


def _beam_search(decoder, src: torch.Tensor, src_mask: torch.Tensor, input_ids: torch.Tensor,
                 scorer: BeamSearchScorer, beam_size: int, max_len: int, temperature: float, use_cache: bool,
                 ) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Trả về (hyps, scores, src lặp theo beam, src_mask lặp theo beam)."""
    batch_size, cur_len = input_ids.shape
    vocab_size = decoder.proj.out_features
    beam_scores = torch.zeros(batch_size, dtype=torch.float, device=input_ids.device)
    state = decoder.init_state(src, src_mask) if use_cache else None
    logits: Optional[torch.Tensor] = decoder.step(state, input_ids[:, -1]) if use_cache else None
    while cur_len < max_len and not scorer.is_done():
        if not use_cache:
            logits = decoder(src, src_mask, input_ids)[0][:, -1, :]
        next_token_scores = F.log_softmax(logits.float() / temperature, dim=-1)        # [b·m, V]
        next_token_scores = next_token_scores + beam_scores[:, None].expand_as(next_token_scores)
        m = next_token_scores.shape[0] // batch_size
        next_token_scores = next_token_scores.view(batch_size, m * vocab_size)         # [b, m·V]
        next_token_scores, next_tokens = torch.topk(next_token_scores, 2 * beam_size, dim=1)
        next_indices = torch.div(next_tokens, vocab_size, rounding_mode="floor")
        next_tokens = next_tokens % vocab_size
        if cur_len == 1:
            # bước đầu: nhân mỗi chuỗi thành beam_size bản
            input_ids = input_ids.repeat_interleave(beam_size, dim=0)
            src = src.repeat_interleave(beam_size, dim=0)
            src_mask = src_mask.repeat_interleave(beam_size, dim=0)
            if use_cache:
                state.repeat_interleave(beam_size)
        beam_scores, beam_next_tokens, beam_idx = scorer.process(input_ids, next_token_scores, next_tokens,
                                                                 next_indices)
        input_ids = torch.cat((input_ids[beam_idx, :], beam_next_tokens.unsqueeze(-1)), dim=-1)
        cur_len += 1
        if use_cache and cur_len < max_len and not scorer.is_done():
            state.index_select(beam_idx)
            logits = decoder.step(state, beam_next_tokens)
    hyps, scores = scorer.finalize(input_ids, beam_scores)
    return hyps, scores, src, src_mask


@torch.no_grad()
def approximate_joint_search(model, img: torch.Tensor, img_mask: torch.Tensor, beam_size: int = 10,
                             max_len: int = 200, alpha: float = 1.0, early_stopping: bool = False,
                             temperature: float = 1.0, use_cache: bool = True) -> List[Hypothesis]:
    """AJS cho một batch ảnh (như `PosFormer.beam_search` + `DecodeModel.beam_search` gốc)."""
    decoder = model.decoder
    feature, mask = model.encoder(img, img_mask)                    # [b, h, w, d]
    b = feature.shape[0]
    batch_size = 2 * b                                              # ×2 cho hai chiều
    batch_beam_size = batch_size * beam_size
    half = batch_beam_size // 2
    src = torch.cat((feature, feature), dim=0)                      # [l2r ×b, r2l ×b]
    src_mask = torch.cat((mask, mask), dim=0)
    dev = img.device
    input_ids = torch.cat((torch.full((b, 1), SOS, dtype=torch.long, device=dev),
                           torch.full((b, 1), EOS, dtype=torch.long, device=dev)), dim=0)
    scorer = BeamSearchScorer(batch_size, beam_size, alpha, early_stopping, dev)
    hyps, scores, src, src_mask = _beam_search(decoder, src, src_mask, input_ids, scorer, beam_size, max_len,
                                               temperature, use_cache)
    # lật nửa sau (ứng viên R2L) về thứ tự L2R
    for i in range(half, batch_beam_size):
        hyps[i] = torch.flip(hyps[i], dims=[0])
    lens = [len(h) + 1 for h in hyps]
    # ứng viên L2R được chấm theo chiều R2L và ngược lại
    r2l_tgt, r2l_out = to_tgt_output([h.tolist() for h in hyps[:half]], "r2l", pad_to_len=max(lens))
    l2r_tgt, l2r_out = to_tgt_output([h.tolist() for h in hyps[half:]], "l2r", pad_to_len=max(lens))
    tgt = torch.cat((l2r_tgt, r2l_tgt), dim=0).to(dev)
    out = torch.cat((l2r_out, r2l_out), dim=0).to(dev)
    rev_scores = _rate(decoder, src, src_mask, tgt, out, alpha, temperature)
    rev_scores = torch.cat((rev_scores[half:], rev_scores[:half]), dim=0)
    scores = scores + rev_scores
    scores = scores.view(batch_size, beam_size)                     # [2b, beam]
    l2r_scores, r2l_scores = torch.chunk(scores, 2, dim=0)
    scores = torch.cat((l2r_scores, r2l_scores), dim=1)             # [b, 2·beam]
    best_scores, best_indices = torch.max(scores, dim=1)
    best_split = torch.div(best_indices, beam_size, rounding_mode="floor")
    best_indices = best_indices % beam_size
    batch_indices = torch.arange(0, b, dtype=torch.long, device=dev)
    best_indices = best_split * half + batch_indices * beam_size + best_indices
    return [Hypothesis(hyps[idx], score, "l2r") for idx, score in zip(best_indices.tolist(), best_scores.tolist())]


@torch.no_grad()
def greedy_search(model, img: torch.Tensor, img_mask: torch.Tensor, max_len: int = 200) -> List[List[int]]:
    """Greedy L2R có cache – rẻ, chỉ để theo dõi nhanh (không dùng chọn best.pt)."""
    decoder = model.decoder
    feature, mask = model.encoder(img, img_mask)
    b = feature.shape[0]
    state = decoder.init_state(feature, mask)
    tok = torch.full((b,), SOS, dtype=torch.long, device=img.device)
    seqs: List[List[int]] = [[] for _ in range(b)]
    done = [False] * b
    for _ in range(max_len - 1):
        logits = decoder.step(state, tok)
        tok = logits.argmax(dim=-1)
        for i, t in enumerate(tok.tolist()):
            if not done[i]:
                if t == EOS:
                    done[i] = True
                else:
                    seqs[i].append(t)
        if all(done):
            break
    return seqs

"""Test Mốc 5: beam search + approximate joint search (đối chiếu code CoMER gốc)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.config import load_config
from src.data import Vocab, collate_fn
from src.decoding.beam_search import _rate, approximate_joint_search, beam_search
from src.data.targets import to_tgt_out
from src.models import CoMER

from .reference_comer import load_reference, map_reference_state_dict

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(growth_rate=4, num_layers=2)


def _models(seed: int, **cov):
    """Cặp (model của ta, model gốc) cùng trọng số; eval mode."""
    ref = load_reference()
    if ref is None:
        pytest.skip("không có reference/CoMER hoặc einops")
    cfg = load_config(ROOT / "configs" / "bttr.yaml")["model"]
    cfg.update(SMALL, **cov)
    torch.manual_seed(seed)
    theirs = ref.CoMER(
        d_model=cfg["d_model"], growth_rate=cfg["growth_rate"], num_layers=cfg["num_layers"],
        nhead=cfg["nhead"], num_decoder_layers=cfg["num_decoder_layers"],
        dim_feedforward=cfg["dim_feedforward"], dropout=cfg["dropout"], dc=cfg["dc"],
        cross_coverage=cfg["cross_coverage"], self_coverage=cfg["self_coverage"],
    ).eval()
    ours = CoMER.from_config(cfg, 113, Vocab.PAD_IDX).eval()
    ours.load_state_dict(map_reference_state_dict(theirs.state_dict()))
    return ours, theirs


def _imgs(seed: int, n: int = 3):
    g = torch.Generator().manual_seed(seed)
    sizes = [(40, 90), (64, 50), (30, 120), (50, 60)][:n]
    return collate_fn([(f"i{k}", torch.rand(1, h, w, generator=g), [5]) for k, (h, w) in enumerate(sizes)])


@pytest.mark.parametrize("seed,beam,max_len", [(0, 3, 12), (1, 10, 15), (2, 5, 30)])
def test_joint_search_matches_official(seed, beam, max_len):
    ours, theirs = _models(seed)
    b = _imgs(seed)
    with torch.no_grad():
        ref = theirs.beam_search(b.imgs, b.mask, beam_size=beam, max_len=max_len, alpha=1.0,
                                 early_stopping=False, temperature=1.0)
        got = approximate_joint_search(ours, b.imgs, b.mask, beam_size=beam, max_len=max_len, alpha=1.0)
    assert [h.seq for h in got] == [h.seq for h in ref]
    for g, r in zip(got, ref):
        assert abs(g.score - float(r.score)) < 1e-4


def test_beam1_equals_stepwise_argmax():
    """beam=1, một chiều: phải đúng bằng chọn argmax từng bước (không che token nào)."""
    ours, _ = _models(3)
    b = _imgs(3, n=2)
    feat, mask = ours.encoder(b.imgs, b.mask)
    seqs, _ = beam_search(ours.decoder, feat, mask, [Vocab.SOS_IDX] * 2, beam_size=1, max_len=10, alpha=1.0)
    for i in range(2):
        cur = torch.tensor([[Vocab.SOS_IDX]])
        for _ in range(9):
            nxt = ours.decoder(feat[i : i + 1], mask[i : i + 1], cur)[0, -1].argmax().item()
            if nxt == Vocab.EOS_IDX:
                break
            cur = torch.cat([cur, torch.tensor([[nxt]])], 1)
        assert seqs[i][0].tolist() == cur[0, 1:].tolist()


def test_beam_scores_equal_teacher_forcing_rescore():
    """Điểm beam của giả thuyết đã kết thúc = −ΣCE/(len+1)^α khi chấm lại cùng chiều bằng teacher forcing."""
    ours, _ = _models(4)
    b = _imgs(4, n=2)
    feat, mask = ours.encoder(b.imgs, b.mask)
    seqs, scs = beam_search(ours.decoder, feat, mask, [Vocab.SOS_IDX, Vocab.EOS_IDX], 4, 40, 1.0)
    for i, start in enumerate(["l2r", "r2l"]):
        for s, sc in zip(seqs[i], scs[i]):
            toks = s.tolist() if start == "l2r" else s.flip(0).tolist()
            tgt, out = to_tgt_out([toks], start)
            if len(toks) == 39:  # beam còn mở khi hết max_len: không có token kết thúc → bỏ qua
                continue
            r = _rate(ours.decoder, feat[i : i + 1], mask[i : i + 1], tgt, out, 1.0, 1.0).item()
            assert abs(r - sc) < 1e-4

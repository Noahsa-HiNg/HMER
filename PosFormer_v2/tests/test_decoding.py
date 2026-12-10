"""Giải mã: từng bước có cache = song song (gồm ARM + IAC); AJS của v2 = beam_search của mã gốc."""
from __future__ import annotations

import pytest
import torch

from posformer_v2.decoding import approximate_joint_search, greedy_search

from .test_model import CFG, _batch, _make_pair


@pytest.fixture(scope="module")
def pair(official):
    o_enc, o_dec, o_pos, ours = _make_pair(official, seed=11)
    for m in (o_enc, o_dec, o_pos, ours):
        m.eval()
    return o_enc, o_dec, ours


def test_step_equals_parallel(pair, vocab, pf):
    _, _, ours = pair
    img, mask, _, tgt, _, _, _, _ = _batch(vocab, pf, seed=2)
    # chèn PAD vào giữa một chuỗi để kiểm tra che khoá PAD giống chế độ song song
    tgt = tgt.clone()
    tgt[1, 5] = 0
    with torch.no_grad():
        feat, fmask = ours.encoder(img, mask)
        src = torch.cat((feat, feat))
        smask = torch.cat((fmask, fmask))
        par = ours.decoder(src, smask, tgt)[0]                      # [2b, l, V]
        state = ours.decoder.init_state(src, smask)
        steps = [ours.decoder.step(state, tgt[:, t]) for t in range(tgt.size(1))]
    seq = torch.stack(steps, dim=1)
    valid = tgt != 0
    assert torch.allclose(par[valid], seq[valid], atol=1e-4), float((par[valid] - seq[valid]).abs().max())


def _bias(dec, v: float, ids: tuple[int, ...]) -> None:
    with torch.no_grad():
        for i in ids:
            dec.proj.bias[i] += v


# (bias, token được tăng bias, max_len):
#  - không bias: mọi beam chạy tới max_len (nhánh finalize);
#  - bias SOS+EOS: có ứng viên kết thúc trong lúc tìm (beam_hyp.add) nhưng không xong sớm;
#  - chỉ bias EOS: chiều L2R xong sớm → các hàng "đã xong" được đệm PAD (đi qua cache với PAD).
@pytest.mark.parametrize("end_bias,ids,max_len", [(0.0, (), 12), (3.0, (1, 2), 40), (3.0, (2,), 40),
                                                   (8.0, (2,), 30)])
def test_ajs_matches_official(official, pair, vocab, pf, end_bias, ids, max_len):
    o_enc, o_dec, ours = pair
    _bias(o_dec, end_bias, ids)
    _bias(ours.decoder, end_bias, ids)
    try:
        img, mask, _, _, _, _, _, _ = _batch(vocab, pf, seed=4)
        kw = dict(beam_size=4, max_len=max_len, alpha=1.0, early_stopping=False, temperature=1.0)
        with torch.no_grad():
            feat, fmask = o_enc(img, mask)
            ref = o_dec.beam_search([feat], [fmask], kw["beam_size"], kw["max_len"], kw["alpha"],
                                    kw["early_stopping"], kw["temperature"])
            got_nc = approximate_joint_search(ours, img, mask, use_cache=False, **kw)
            got_c = approximate_joint_search(ours, img, mask, use_cache=True, **kw)
        for r, a, b in zip(ref, got_nc, got_c):
            assert r.seq == a.seq == b.seq
            assert abs(float(r.score) - a.score) < 1e-4 and abs(a.score - b.score) < 1e-3
            assert torch.isfinite(torch.tensor(b.score))
    finally:
        _bias(o_dec, -end_bias, ids)
        _bias(ours.decoder, -end_bias, ids)


def test_greedy_runs(pair, vocab, pf):
    _, _, ours = pair
    img, mask, _, _, _, _, _, _ = _batch(vocab, pf)
    seqs = greedy_search(ours, img, mask, max_len=10)
    assert len(seqs) == img.size(0) and all(len(s) <= 9 for s in seqs)

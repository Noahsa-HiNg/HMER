"""Mô hình v2 phải khớp số học với module của mã gốc (trọng số ngẫu nhiên, chép qua state_dict)."""
from __future__ import annotations

import pytest
import torch

from posformer_v2.dataio import build_pf_targets, to_bi_tgt_out
from posformer_v2.losses import posformer_loss
from posformer_v2.model import PosFormer

CFG = dict(d_model=256, nhead=8, num_decoder_layers=3, dim_feedforward=1024, dropout=0.3, dc=32,
           cross_coverage=True, self_coverage=True)


def _make_pair(official, seed: int = 0):
    torch.manual_seed(seed)
    o_enc = official.enc.Encoder(d_model=256, growth_rate=24, num_layers=16)
    o_dec = official.dec.Decoder(**CFG)
    o_pos = official.dec.PosDecoder(**CFG)
    ours = PosFormer(vocab_size=113, growth_rate=24, num_layers=16, iac_ids=(110, 82, 83), **CFG)
    ours.encoder.load_state_dict(o_enc.state_dict(), strict=True)
    ours.decoder.load_state_dict(o_dec.state_dict(), strict=True)
    ours.posdecoder.load_state_dict(o_pos.state_dict(), strict=True)
    return o_enc, o_dec, o_pos, ours


def _batch(vocab, pf, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    sizes = [(70, 230), (45, 300), (96, 160)]
    B = len(sizes)
    H, W = max(s[0] for s in sizes), max(s[1] for s in sizes)
    img = torch.zeros(B, 1, H, W)
    mask = torch.ones(B, H, W, dtype=torch.bool)
    for k, (h, w) in enumerate(sizes):
        img[k, 0, :h, :w] = (torch.rand(h, w, generator=g) > 0.85).float()
        mask[k, :h, :w] = False
    caps = ["x ^ { 2 } + \\frac { a _ { i } } { b } = \\sqrt [ 3 ] { y }",
            "\\sum \\limits _ { i = 1 } ^ { n } i",
            "a + b"]
    indices = [vocab.encode(c.split()) for c in caps]
    tgt, out = to_bi_tgt_out(indices)
    pf_in, layer_t, pos_t = build_pf_targets([pf.paths(x) for x in indices], tgt.size(1))
    return img, mask, indices, tgt, out, pf_in, layer_t, pos_t


def _official_forward(official, o_enc, o_dec, o_pos, img, mask, tgt):
    feature, fmask = o_enc(img, mask)
    feature = torch.cat((feature, feature), dim=0)
    fmask = torch.cat((fmask, fmask), dim=0)
    out, _ = o_dec(feature, fmask, tgt)
    muti = torch.FloatTensor(official.lmm.tgt2muti_label(tgt.tolist()))
    out_layer, out_pos, _ = o_pos(feature, fmask, tgt, muti)
    return out, out_layer, out_pos


def _no_dropout(*modules):
    for m in modules:
        for sub in m.modules():
            if isinstance(sub, torch.nn.Dropout):
                sub.p = 0.0
            if hasattr(sub, "dropout") and isinstance(getattr(sub, "dropout"), float):
                sub.dropout = 0.0


def test_param_count(official):
    o_enc, o_dec, o_pos, ours = _make_pair(official)
    n_o = sum(p.numel() for m in (o_enc, o_dec, o_pos) for p in m.parameters())
    assert sum(p.numel() for p in ours.parameters()) == n_o


def test_eval_forward_matches_official(official, vocab, pf):
    o_enc, o_dec, o_pos, ours = _make_pair(official)
    for m in (o_enc, o_dec, o_pos, ours):
        m.eval()
    img, mask, _, tgt, _, pf_in, _, _ = _batch(vocab, pf)
    with torch.no_grad():
        f_o, m_o = o_enc(img, mask)
        f_v, m_v = ours.encoder(img, mask)
        assert torch.equal(m_o, m_v)
        assert torch.allclose(f_o, f_v, atol=1e-5)
        ref = _official_forward(official, o_enc, o_dec, o_pos, img, mask, tgt)
        got = ours(img, mask, tgt, pf_in)
    for a, b in zip(ref, got):
        assert torch.allclose(a, b, atol=2e-5), float((a - b).abs().max())


def test_train_forward_and_grads_match_official(official, vocab, pf):
    """Chế độ train (BN dùng thống kê batch, MaskBatchNorm của ARM) – tắt dropout để so được."""
    o_enc, o_dec, o_pos, ours = _make_pair(official, seed=3)
    _no_dropout(o_enc, o_dec, o_pos, ours)
    for m in (o_enc, o_dec, o_pos, ours):
        m.train()
    img, mask, indices, tgt, out, pf_in, layer_t, pos_t = _batch(vocab, pf, seed=5)
    ref = _official_forward(official, o_enc, o_dec, o_pos, img, mask, tgt)
    got = ours(img, mask, tgt, pf_in)
    for a, b in zip(ref, got):
        assert torch.allclose(a, b, atol=5e-5), float((a - b).abs().max())
    # loss trùng ce_loss_all + công thức trộn của mã gốc
    o_layer, o_pos_t = official.lmm.out2layernum_and_pos(tgt.tolist())
    l, ll, lp = official.ut.ce_loss_all(ref[0], out, ref[1], torch.LongTensor(o_layer), ref[2], torch.LongTensor(o_pos_t))
    o_loss = (l + 0.25 * ll + 0.25 * lp) / 1.5
    v = posformer_loss(got[0], out, got[1], layer_t, got[2], pos_t)
    assert torch.allclose(o_loss, v["loss"], atol=1e-6)
    o_loss.backward()
    v["loss"].backward()
    pairs = [(o_enc.model.conv1.weight, ours.encoder.model.conv1.weight),
             (o_dec.model.arm.conv.weight, ours.decoder.model.arm.conv.weight),
             (o_pos.model.arm.conv.weight, ours.posdecoder.model.arm.conv.weight),
             (o_dec.model.layers[2].multihead_attn.in_proj_weight, ours.decoder.model.layers[2].multihead_attn.in_proj_weight),
             (o_pos.pos_embed[0].weight, ours.posdecoder.pos_embed[0].weight)]
    for a, b in pairs:
        assert torch.allclose(a.grad, b.grad, atol=1e-5, rtol=1e-3), float((a.grad - b.grad).abs().max())


def test_layers_start_identical_like_official():
    m = PosFormer(vocab_size=113, iac_ids=(110, 82, 83))
    l0, l1 = m.decoder.model.layers[0], m.decoder.model.layers[1]
    assert torch.equal(l0.linear1.weight, l1.linear1.weight)  # deepcopy của cùng một lớp (như _get_clones)

"""Test mô hình BTTR (Mốc 3): shape, causal mask, masking, positional encoding, loss, đối chiếu code gốc."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.config import load_config
from src.data import Vocab, collate_fn, to_bi_tgt_out
from src.losses import bidirectional_ce_loss
from src.models import CoMER, ImgPosEnc, WordPosEnc

from .reference_comer import load_reference, map_reference_state_dict

ROOT = Path(__file__).resolve().parents[1]
V = 113


def _cfg(**over) -> dict:
    cfg = load_config(ROOT / "configs" / "bttr.yaml")["model"]
    cfg.update(over)
    return cfg


def _small_cfg() -> dict:
    # Mô hình nhỏ để test nhanh trên CPU (cấu trúc giữ nguyên).
    return _cfg(growth_rate=4, num_layers=2, d_model=32, nhead=4, dim_feedforward=64, num_decoder_layers=3)


def _batch(sizes=((40, 70), (64, 33), (17, 120)), seed=0):
    g = torch.Generator().manual_seed(seed)
    items = [(f"im{i}", torch.rand(1, h, w, generator=g), [5 + i, 6, 7 + i][: i + 1]) for i, (h, w) in enumerate(sizes)]
    return collate_fn(items)


@pytest.fixture(scope="module")
def small_model():
    torch.manual_seed(0)
    return CoMER.from_config(_small_cfg(), V, Vocab.PAD_IDX).eval()


# ---------------------------------------------------------------- shape (test bắt buộc #1)
def test_encoder_and_decoder_shapes(small_model):
    b = _batch()
    feat, mask = small_model.encoder(b.imgs, b.mask)
    H, W = b.imgs.shape[-2:]
    assert feat.shape == (3, math.ceil(H / 16), math.ceil(W / 16), 32)
    assert mask.shape == feat.shape[:3] and mask.dtype == torch.bool
    tgt, out = to_bi_tgt_out(b.indices)
    logits = small_model(b.imgs, b.mask, tgt)
    assert logits.shape == (6, tgt.shape[1], V)  # [2B, T, V]
    assert torch.isfinite(logits).all()


def test_full_size_encoder_channels():
    m = CoMER.from_config(_cfg(), V, Vocab.PAD_IDX)
    assert m.encoder.densenet.out_channels == 684  # 300 + 16·24, khớp code gốc
    n = sum(p.numel() for p in m.parameters())
    assert 6.0e6 < n < 7.0e6, n  # BTTR ≈ 6.3M tham số


def test_feature_mask_marks_real_region(small_model):
    b = _batch()
    _, mask = small_model.encoder(b.imgs, b.mask)
    for k, (h, w) in enumerate([(40, 70), (64, 33), (17, 120)]):
        rh, rw = math.ceil(h / 16), math.ceil(w / 16)
        assert not mask[k, :rh, :rw].any()
        assert mask[k, rh:].all() and mask[k, :, rw:].all()


# ---------------------------------------------------------------- causal mask (test bắt buộc #2)
def test_causal_mask(small_model):
    b = _batch()
    tgt, _ = to_bi_tgt_out(b.indices)
    tgt = torch.randint(3, V, tgt.shape, generator=torch.Generator().manual_seed(1))
    base = small_model(b.imgs, b.mask, tgt)
    for t in range(1, tgt.shape[1]):
        tgt2 = tgt.clone()
        tgt2[:, t] = (tgt2[:, t] + 7) % (V - 3) + 3
        out2 = small_model(b.imgs, b.mask, tgt2)
        torch.testing.assert_close(out2[:, :t], base[:, :t], rtol=1e-5, atol=1e-5)
        assert not torch.allclose(out2[:, t:], base[:, t:])


# ---------------------------------------------------------------- masking (test bắt buộc #6, phần không ARM)
def test_cross_attention_zero_on_image_pad(small_model):
    b = _batch()
    tgt, _ = to_bi_tgt_out(b.indices)
    feat, mask = small_model.encoder(b.imgs, b.mask)
    feat2, mask2 = torch.cat([feat, feat]), torch.cat([mask, mask])
    _, attns = small_model.decoder(feat2, mask2, tgt, return_attn=True)
    pad = mask2.flatten(1)[:, None, None, :]  # [2B, 1, 1, L]
    for a in attns:  # [2B, h, T, L]
        assert a.masked_select(pad.expand_as(a)).abs().max() == 0
        torch.testing.assert_close(a.sum(-1), torch.ones_like(a.sum(-1)))


def test_token_padding_does_not_change_valid_outputs(small_model):
    """Thêm <pad> vào cuối chuỗi không làm đổi logit ở các vị trí thật."""
    b = _batch()
    tgt, _ = to_bi_tgt_out(b.indices)
    tgt_long = F.pad(tgt, (0, 5), value=Vocab.PAD_IDX)
    a = small_model(b.imgs, b.mask, tgt)
    c = small_model(b.imgs, b.mask, tgt_long)
    torch.testing.assert_close(c[:, : tgt.shape[1]], a, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------- positional encoding
def test_word_pos_enc_formula():
    pe = WordPosEnc(16).pe
    p, i = 7, 3
    assert math.isclose(pe[p, 2 * i].item(), math.sin(p / 10000 ** (2 * i / 16)), abs_tol=1e-6)
    assert math.isclose(pe[p, 2 * i + 1].item(), math.cos(p / 10000 ** (2 * i / 16)), abs_tol=1e-6)


def test_img_pos_enc_uses_real_size_only():
    """Cùng một ảnh 3×5, dù bị pad thành 6×9, phải nhận cùng encoding trên vùng thật."""
    enc = ImgPosEnc(32)
    x_small = torch.zeros(1, 3, 5, 32)
    pe_small = enc(x_small, torch.zeros(1, 3, 5, dtype=torch.bool))
    mask = torch.ones(1, 6, 9, dtype=torch.bool)
    mask[:, :3, :5] = False
    pe_big = enc(torch.zeros(1, 6, 9, 32), mask)
    torch.testing.assert_close(pe_big[:, :3, :5], pe_small)
    # nửa đầu (x) chỉ phụ thuộc cột, nửa sau (y) chỉ phụ thuộc hàng
    assert torch.allclose(pe_small[0, 0, :, :16], pe_small[0, 2, :, :16])
    assert torch.allclose(pe_small[0, :, 0, 16:], pe_small[0, :, 4, 16:])
    # ô cuối của vùng thật có tọa độ chuẩn hóa = 2π → sin(2π·1) ≈ 0 ở tần số đầu
    assert abs(pe_small[0, 2, 4, 0].item()) < 1e-4 and abs(pe_small[0, 2, 4, 16].item()) < 1e-4


# ---------------------------------------------------------------- loss
def test_bidirectional_loss_is_token_mean_over_both_directions():
    torch.manual_seed(0)
    seqs = [[5, 6, 7], [8]]
    tgt, out = to_bi_tgt_out(seqs)  # [4, 4]
    logits = torch.randn(4, 4, V)
    loss = bidirectional_ce_loss(logits, out, Vocab.PAD_IDX)
    logp = logits.log_softmax(-1)
    terms = [-logp[i, j, out[i, j]] for i in range(4) for j in range(4) if out[i, j] != Vocab.PAD_IDX]
    assert len(terms) == 2 * (4 + 2)  # (3+1) + (1+1) vị trí, nhân 2 chiều
    torch.testing.assert_close(loss, torch.stack(terms).mean())


# ---------------------------------------------------------------- đối chiếu với code CoMER gốc
@pytest.mark.parametrize("seed", [0, 1])
def test_matches_official_comer_with_same_weights(seed):
    ref = load_reference()
    if ref is None:
        pytest.skip("không có reference/CoMER hoặc einops")
    c = _cfg(growth_rate=8, num_layers=4)  # nhỏ hơn cho nhanh, đủ để kiểm cấu trúc
    torch.manual_seed(seed)
    theirs = ref.CoMER(
        d_model=c["d_model"], growth_rate=c["growth_rate"], num_layers=c["num_layers"],
        nhead=c["nhead"], num_decoder_layers=c["num_decoder_layers"],
        dim_feedforward=c["dim_feedforward"], dropout=c["dropout"], dc=c["dc"],
        cross_coverage=False, self_coverage=False,
    ).eval()
    ours = CoMER.from_config(c, V, Vocab.PAD_IDX).eval()
    missing, unexpected = ours.load_state_dict(map_reference_state_dict(theirs.state_dict()), strict=True)
    assert not missing and not unexpected

    b = _batch(sizes=((50, 90), (70, 40), (33, 150)), seed=seed)
    tgt, _ = to_bi_tgt_out([[5, 6, 7, 8], [9], [10, 11]])
    with torch.no_grad():
        # So ở eval mode (dropout của hai bản gọi RNG theo thứ tự khác nhau nên không so train mode).
        # Gán running stats ngẫu nhiên cho BN để phép so không tầm thường (mặc định mean=0, var=1).
        for mod in theirs.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.uniform_(-0.5, 0.5)
                mod.running_var.uniform_(0.5, 2.0)
        ours.load_state_dict(map_reference_state_dict(theirs.state_dict()))
        y_ref = theirs(b.imgs, b.mask, tgt)
        y = ours(b.imgs, b.mask, tgt)
    torch.testing.assert_close(y, y_ref, rtol=1e-4, atol=1e-4)

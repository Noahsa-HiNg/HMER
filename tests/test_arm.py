"""Test Mốc 6: ARM (self / cross / fusion coverage)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.config import load_config
from src.data import Vocab, collate_fn, to_bi_tgt_out
from src.decoding.beam_search import approximate_joint_search
from src.models import CoMER
from src.models.arm import AttentionRefinementModule, exclusive_cumsum
from src.models.attention import MultiheadAttention

from .reference_comer import load_reference, map_reference_state_dict

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"self": (True, False), "cross": (False, True), "fusion": (True, True)}
V = 113


def _cfg(variant: str | None, **over) -> dict:
    cfg = load_config(ROOT / "configs" / "bttr.yaml")["model"]
    s, c = VARIANTS[variant] if variant else (False, False)
    cfg.update(self_coverage=s, cross_coverage=c, growth_rate=4, num_layers=2, **over)
    return cfg


def _batch(seed=0, sizes=((40, 90), (64, 50), (30, 120))):
    g = torch.Generator().manual_seed(seed)
    return collate_fn([(f"i{k}", torch.rand(1, h, w, generator=g), [5]) for k, (h, w) in enumerate(sizes)])


def _randomize_bn(model: nn.Module, seed: int = 0) -> None:
    """Running stats ngẫu nhiên cho mọi BN (mặc định mean=0, var=1 làm phép so sánh quá dễ)."""
    g = torch.Generator().manual_seed(seed)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.running_mean.copy_(torch.rand(m.running_mean.shape, generator=g) - 0.5)
            m.running_var.copy_(torch.rand(m.running_var.shape, generator=g) + 0.5)


# ---------------------------------------------------------------- #3 exclusive cumsum
def test_exclusive_cumsum():
    a = torch.rand(2, 8, 6, 15)  # [B, h, T, L]
    c = exclusive_cumsum(a, dim=2)
    assert torch.equal(c[:, :, 0], torch.zeros_like(c[:, :, 0]))  # bước đầu: chưa đọc gì
    for t in range(1, 6):
        torch.testing.assert_close(c[:, :, t], a[:, :, :t].sum(dim=2))  # tổng các bước 0..t−1


# ---------------------------------------------------------------- #1 shape
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_arm_and_model_shapes(variant):
    s, c = VARIANTS[variant]
    arm = AttentionRefinementModule(nhead=8, dc=32, kernel_size=5, self_coverage=s, cross_coverage=c)
    assert arm.conv.in_channels == 8 * (int(s) + int(c))  # fusion: 2h kênh
    B, T, H, W = 3, 7, 4, 9
    pad = torch.zeros(B, H, W, dtype=torch.bool)
    pad[1, 3:, :] = True
    pad[2, :, 5:] = True
    A = torch.rand(B, 8, T, H * W).softmax(-1)
    R = arm(A, A.flip(2), pad.view(B, -1), H)
    assert R.shape == (B, 8, T, H * W)
    assert R[pad.view(B, 1, 1, -1).expand_as(R)].abs().max() == 0  # R = 0 ở vùng pad

    torch.manual_seed(0)
    m = CoMER.from_config(_cfg(variant), V, Vocab.PAD_IDX).eval()
    b = _batch()
    tgt, _ = to_bi_tgt_out([[5, 6, 7], [8], [9, 10]])
    assert m(b.imgs, b.mask, tgt).shape == (6, tgt.shape[1], V)


# ---------------------------------------------------------------- #4 tắt ARM = BTTR
def test_attention_without_arm_equals_standard_mha():
    """MHA viết tay (không ARM) phải trùng nn.MultiheadAttention của PyTorch, kể cả các mask."""
    torch.manual_seed(0)
    ours = MultiheadAttention(32, 4).eval()
    ref = nn.MultiheadAttention(32, 4, batch_first=True).eval()
    ref.in_proj_weight.data.copy_(ours.in_proj_weight.data)
    ref.in_proj_bias.data.copy_(ours.in_proj_bias.data)
    ref.out_proj.load_state_dict(ours.out_proj.state_dict())
    q, kv = torch.randn(2, 5, 32), torch.randn(2, 11, 32)
    kpm = torch.zeros(2, 11, dtype=torch.bool)
    kpm[1, 7:] = True
    out, attn = ours(q, kv, kv, key_padding_mask=kpm)
    out_r, attn_r = ref(q, kv, kv, key_padding_mask=kpm, average_attn_weights=False)
    torch.testing.assert_close(out, out_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(attn, attn_r, rtol=1e-5, atol=1e-5)
    causal = torch.ones(5, 5, dtype=torch.bool).triu(1)
    out, _ = ours(q, q, q, attn_mask=causal)
    out_r, _ = ref(q, q, q, attn_mask=causal)
    torch.testing.assert_close(out, out_r, rtol=1e-5, atol=1e-5)


def test_no_coverage_means_bttr():
    m = CoMER.from_config(_cfg(None), V, Vocab.PAD_IDX)
    assert m.decoder.arm is None
    bttr_keys = set(CoMER.from_config(load_config(ROOT / "configs" / "bttr.yaml")["model"] | dict(growth_rate=4, num_layers=2), V, 0).state_dict())
    assert set(m.state_dict()) == bttr_keys
    fusion = CoMER.from_config(_cfg("fusion"), V, Vocab.PAD_IDX)
    extra = set(fusion.state_dict()) - bttr_keys
    assert extra and all(k.startswith("decoder.arm.") for k in extra)  # ARM là phần thêm duy nhất


# ---------------------------------------------------------------- ARM từ lớp 2, dùng chung trọng số
def test_arm_starts_at_layer2_and_is_shared():
    torch.manual_seed(0)
    m = CoMER.from_config(_cfg("fusion"), V, Vocab.PAD_IDX).eval()
    assert sum(isinstance(x, AttentionRefinementModule) for x in m.modules()) == 1  # một ARM duy nhất
    b = _batch()
    tgt, _ = to_bi_tgt_out([[5, 6, 7], [8], [9, 10]])
    feat, mask = m.encoder(b.imgs, b.mask)
    feat, mask = torch.cat([feat, feat]), torch.cat([mask, mask])
    with torch.no_grad():
        _, a1 = m.decoder(feat, mask, tgt, return_attn=True)
        m.decoder.arm.conv.weight.add_(0.5)
        _, a2 = m.decoder(feat, mask, tgt, return_attn=True)
    torch.testing.assert_close(a1[0], a2[0])  # lớp 1 không có ARM
    assert not torch.allclose(a1[1], a2[1]) and not torch.allclose(a1[2], a2[2])  # lớp 2, 3 dùng ARM


# ---------------------------------------------------------------- #6 masking với ARM
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_refined_attention_zero_on_pad(variant):
    torch.manual_seed(1)
    m = CoMER.from_config(_cfg(variant), V, Vocab.PAD_IDX)
    m.train()  # cả chế độ train (BN theo batch, có dropout)
    b = _batch(1)
    tgt, _ = to_bi_tgt_out([[5, 6, 7, 8], [9], [10, 11]])
    feat, mask = m.encoder(b.imgs, b.mask)
    feat, mask = torch.cat([feat, feat]), torch.cat([mask, mask])
    for mode in ("train", "eval"):
        getattr(m, mode)()
        _, attns = m.decoder(feat, mask, tgt, return_attn=True)
        pad = mask.flatten(1)[:, None, None, :]
        for a in attns:
            assert a.masked_select(pad.expand_as(a)).abs().max() == 0


def test_arm_no_leak_from_padding():
    """R trên vùng ảnh thật không phụ thuộc việc ảnh bị pad thêm bao nhiêu (eval mode)."""
    torch.manual_seed(2)
    arm = AttentionRefinementModule(8, 32, 5, True, True).eval()
    _randomize_bn(arm)
    B, T, H, W = 1, 6, 3, 5
    A = torch.rand(B, 8, T, H * W).softmax(-1)
    P = torch.rand(B, 8, T, H * W).softmax(-1)
    R_small = arm(A, P, torch.zeros(B, H * W, dtype=torch.bool), H)
    # Đặt cùng attention vào góc trên-trái của lưới 5×9, phần còn lại là pad (attention = 0)
    H2, W2 = 5, 9
    pad = torch.ones(B, H2, W2, dtype=torch.bool)
    pad[:, :H, :W] = False

    def embed(x):
        y = torch.zeros(B, 8, T, H2, W2)
        y[..., :H, :W] = x.view(B, 8, T, H, W)
        return y.view(B, 8, T, H2 * W2)

    R_big = arm(embed(A), embed(P), pad.view(B, -1), H2).view(B, 8, T, H2, W2)
    torch.testing.assert_close(R_big[..., :H, :W].reshape(B, 8, T, H * W), R_small, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------- #5 song song vs tuần tự (có ARM)
@pytest.mark.parametrize("variant", [None, *VARIANTS])
def test_parallel_equals_sequential_with_arm(variant):
    torch.manual_seed(3)
    m = CoMER.from_config(_cfg(variant), V, Vocab.PAD_IDX).eval()
    _randomize_bn(m)
    b = _batch(3)
    feat, mask = m.encoder(b.imgs, b.mask)
    tgt = torch.randint(3, V, (3, 10), generator=torch.Generator().manual_seed(3))
    tgt[:, 0] = Vocab.SOS_IDX
    with torch.no_grad():
        parallel = m.decoder(feat, mask, tgt)  # teacher forcing: mọi bước cùng lúc
        for t in range(1, tgt.shape[1] + 1):  # tuần tự: mỗi bước chỉ thấy tiền tố
            step = m.decoder(feat, mask, tgt[:, :t])[:, -1]
            torch.testing.assert_close(step, parallel[:, t - 1], rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- đối chiếu code CoMER gốc
def _pair(variant: str, seed: int, **over):
    ref = load_reference()
    if ref is None:
        pytest.skip("không có reference/CoMER hoặc einops")
    c = _cfg(variant, **over)
    torch.manual_seed(seed)
    theirs = ref.CoMER(
        d_model=c["d_model"], growth_rate=c["growth_rate"], num_layers=c["num_layers"], nhead=c["nhead"],
        num_decoder_layers=c["num_decoder_layers"], dim_feedforward=c["dim_feedforward"], dropout=c["dropout"],
        dc=c["dc"], cross_coverage=c["cross_coverage"], self_coverage=c["self_coverage"],
    )
    _randomize_bn(theirs, seed)
    ours = CoMER.from_config(c, V, Vocab.PAD_IDX)
    ours.load_state_dict(map_reference_state_dict(theirs.state_dict()), strict=True)
    return ours, theirs


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_matches_official_eval(variant):
    ours, theirs = _pair(variant, 0)
    ours.eval(), theirs.eval()
    b = _batch(5)
    tgt, _ = to_bi_tgt_out([[5, 6, 7, 8, 9], [10], [11, 12, 13]])
    with torch.no_grad():
        torch.testing.assert_close(ours(b.imgs, b.mask, tgt), theirs(b.imgs, b.mask, tgt), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_matches_official_decoder_train_mode(variant):
    """Train mode (BN của ARM dùng thống kê batch, chỉ trên ô không pad); dropout = 0 để so được."""
    ours, theirs = _pair(variant, 1, dropout=0.0)
    ours.train(), theirs.train()
    b = _batch(6)
    with torch.no_grad():
        ours.eval()
        feat, mask = ours.encoder(b.imgs, b.mask)  # cùng một memory cho cả hai decoder
        ours.train()
        tgt, _ = to_bi_tgt_out([[5, 6, 7, 8, 9], [10], [11, 12, 13]])
        feat, mask = torch.cat([feat, feat]), torch.cat([mask, mask])
        y = ours.decoder(feat, mask, tgt)
        y_ref = theirs.decoder(feat, mask, tgt)
    torch.testing.assert_close(y, y_ref, rtol=1e-4, atol=1e-4)
    for k, v in ours.decoder.arm.state_dict().items():  # running stats cập nhật giống nhau
        torch.testing.assert_close(v.float(), theirs.decoder.model.arm.state_dict()[k].float(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("variant", ["fusion", "cross"])
def test_joint_search_with_arm_matches_official(variant):
    ours, theirs = _pair(variant, 2)
    ours.eval(), theirs.eval()
    b = _batch(7)
    with torch.no_grad():
        ref = theirs.beam_search(b.imgs, b.mask, beam_size=4, max_len=12, alpha=1.0,
                                 early_stopping=False, temperature=1.0)
        got = approximate_joint_search(ours, b.imgs, b.mask, beam_size=4, max_len=12, alpha=1.0)
    assert [h.seq for h in got] == [h.seq for h in ref]
    for g, r in zip(got, ref):
        assert abs(g.score - float(r.score)) < 1e-4


# ---------------------------------------------------------------- KV-cache (giải mã tuần tự nhanh) ≡ forward
@pytest.mark.parametrize("variant", [None, *VARIANTS])
def test_cached_step_equals_forward(variant):
    """decoder.step (KV-cache + coverage cộng dồn) = forward trên cả tiền tố, kể cả có <pad> giữa chuỗi."""
    torch.manual_seed(4)
    m = CoMER.from_config(_cfg(variant), V, Vocab.PAD_IDX).eval()
    _randomize_bn(m, 4)
    b = _batch(4)
    feat, mask = m.encoder(b.imgs, b.mask)
    tgt = torch.randint(3, V, (3, 12), generator=torch.Generator().manual_seed(4))
    tgt[:, 0] = Vocab.SOS_IDX
    tgt[1, 5] = Vocab.PAD_IDX  # <pad> giữa chuỗi (beam search gốc không cấm sinh <pad>)
    with torch.no_grad():
        full = m.decoder(feat, mask, tgt)
        state = m.decoder.init_state(feat, mask)
        steps = torch.stack([m.decoder.step(state, tgt[:, t]) for t in range(tgt.shape[1])], 1)
    torch.testing.assert_close(steps, full, rtol=1e-4, atol=1e-5)


def test_cache_state_select_follows_beams():
    """Sắp lại hàng của cache (đổi beam) = chạy forward trên các tiền tố đã sắp lại."""
    torch.manual_seed(5)
    m = CoMER.from_config(_cfg("fusion"), V, Vocab.PAD_IDX).eval()
    b = _batch(5)
    feat, mask = m.encoder(b.imgs, b.mask)
    tgt = torch.randint(3, V, (3, 8), generator=torch.Generator().manual_seed(5))
    idx = torch.tensor([2, 0, 0])  # hàng 0 ← chuỗi 2, hàng 1, 2 ← chuỗi 0
    with torch.no_grad():
        state = m.decoder.init_state(feat, mask)
        for t in range(5):
            m.decoder.step(state, tgt[:, t])
        state = state.select(idx)
        nxt = torch.tensor([7, 8, 9])
        got = m.decoder.step(state, nxt)
        pref = torch.cat([tgt[idx, :5], nxt[:, None]], 1)
        ref = m.decoder(feat[idx], mask[idx], pref)[:, -1]
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("variant", [None, "fusion", "self"])
def test_joint_search_cache_equals_no_cache(variant):
    torch.manual_seed(6)
    m = CoMER.from_config(_cfg(variant), V, Vocab.PAD_IDX).eval()
    _randomize_bn(m, 6)
    b = _batch(6)
    with torch.no_grad():
        a = approximate_joint_search(m, b.imgs, b.mask, beam_size=5, max_len=25, use_cache=True)
        c = approximate_joint_search(m, b.imgs, b.mask, beam_size=5, max_len=25, use_cache=False)
    assert [h.seq for h in a] == [h.seq for h in c]
    for x, y in zip(a, c):
        assert abs(x.score - y.score) < 1e-4

"""Test data pipeline (Mốc 2). Các test đánh dấu `data` dùng dữ liệu CROHME thật."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from src.data import (
    Batch,
    BucketBatchSampler,
    CROHMEDataset,
    Vocab,
    build_dataloader,
    build_transform,
    collate_fn,
    make_size_buckets,
    read_split,
    set_epoch,
    to_bi_tgt_out,
    to_tgt_out,
)
from src.data.transforms import ScaleAugmentation, ScaleToLimitRange, to_tensor

SPLITS = ["train", "2014", "2016", "2019"]


# ---------------------------------------------------------------- vocab
def test_vocab_layout(vocab: Vocab):
    assert len(vocab) == 113  # 110 token + <pad> <sos> <eos>
    assert vocab.decode([0, 1, 2]) == ["<pad>", "<sos>", "<eos>"]
    assert vocab.encode(["!"]) == [3]  # token đầu tiên của dictionary.txt (giống CoMER)


def test_vocab_roundtrip_and_oov(vocab: Vocab):
    toks = r"\frac { a } { \sqrt { 2 } }".split()
    assert vocab.decode(vocab.encode(toks)) == toks
    assert vocab.to_label(vocab.encode(toks)) == " ".join(toks)
    with pytest.raises(KeyError):
        vocab.encode([r"\notatoken"])


# ---------------------------------------------------------------- target hai chiều (test bắt buộc #7)
def test_bidirectional_targets():
    S, E, P = Vocab.SOS_IDX, Vocab.EOS_IDX, Vocab.PAD_IDX
    seqs = [[10, 11, 12], [20]]
    tgt, out = to_bi_tgt_out(seqs)
    assert tgt.shape == out.shape == (4, 4)  # [2B, max_len + 1]
    # L2R
    assert tgt[0].tolist() == [S, 10, 11, 12] and out[0].tolist() == [10, 11, 12, E]
    assert tgt[1].tolist() == [S, 20, P, P] and out[1].tolist() == [20, E, P, P]
    # R2L: đảo nhãn, <eos> làm token bắt đầu, <sos> làm token kết thúc
    assert tgt[2].tolist() == [E, 12, 11, 10] and out[2].tolist() == [12, 11, 10, S]
    assert tgt[3].tolist() == [E, 20, P, P] and out[3].tolist() == [20, S, P, P]


def test_r2l_is_reverse_of_l2r_on_random_sequences():
    rng = random.Random(0)
    seqs = [[rng.randrange(3, 113) for _ in range(rng.randint(1, 30))] for _ in range(16)]
    l2r_tgt, l2r_out = to_tgt_out(seqs, "l2r")
    r2l_tgt, r2l_out = to_tgt_out(seqs, "r2l")
    for i, s in enumerate(seqs):
        n = len(s)
        # out bỏ token kết thúc = nhãn; R2L đảo lại phải trùng L2R
        assert l2r_out[i, :n].tolist() == s
        assert r2l_out[i, :n].flip(0).tolist() == s
        # teacher forcing: tgt dịch phải 1 bước so với out
        assert l2r_tgt[i, 1 : n + 1].tolist() == l2r_out[i, :n].tolist()
        assert r2l_tgt[i, 1 : n + 1].tolist() == r2l_out[i, :n].tolist()
        assert (l2r_out[i, n + 1 :] == Vocab.PAD_IDX).all()


def test_pad_to_len():
    tgt, out = to_tgt_out([[5, 6]], "l2r", pad_to_len=10)
    assert tgt.shape == (1, 10) and out[0, 3:].eq(Vocab.PAD_IDX).all()


# ---------------------------------------------------------------- transforms
def test_scale_to_limit_range():
    f = ScaleToLimitRange(h_lo=16, h_hi=256, w_lo=16, w_hi=1024)
    for h, w in [(481, 600), (100, 2116), (8, 40), (20, 10), (100, 300)]:
        out = f(np.zeros((h, w), np.uint8))
        oh, ow = out.shape
        assert 16 <= oh <= 256 and 16 <= ow <= 1024, (h, w, out.shape)
        assert abs(oh / ow - h / w) < 0.1 * h / w + 2 / ow  # giữ tỉ lệ (sai số làm tròn)
    same = np.zeros((100, 300), np.uint8)
    assert f(same) is same  # trong khoảng thì không resize


def test_scale_augmentation_range():
    random.seed(0)
    f = ScaleAugmentation(0.7, 1.4)
    hs = [f(np.zeros((100, 200), np.uint8)).shape[0] for _ in range(300)]
    assert 70 <= min(hs) < 80 and 130 < max(hs) <= 140


def test_to_tensor_range():
    t = to_tensor(np.array([[0, 255], [128, 0]], np.uint8))
    assert t.shape == (1, 2, 2) and t.dtype == torch.float32
    assert t.min() == 0 and t.max() == 1


# ---------------------------------------------------------------- gom batch
def _comer_data_iterator(areas, lens, batch_size, max_pixels, maxlen=200):
    """Chép lại nguyên logic `data_iterator` của CoMER (chỉ trên diện tích) làm chuẩn đối chiếu."""
    data = sorted(range(len(areas)), key=lambda i: areas[i])
    total, batch, biggest, i = [], [], 0, 0
    for idx in data:
        size = areas[idx]
        if size > biggest:
            biggest = size
        batch_image_size = biggest * (i + 1)
        if lens[idx] > maxlen or size > max_pixels:
            continue
        if batch_image_size > max_pixels or i == batch_size:
            total.append(batch)
            i, biggest, batch = 0, size, []
            batch.append(idx)
            i += 1
        else:
            batch.append(idx)
            i += 1
    total.append(batch)
    return total


@pytest.mark.parametrize("seed", range(5))
def test_buckets_match_comer_on_random_sizes(seed):
    rng = random.Random(seed)
    areas = [rng.randint(1_000, 150_000) for _ in range(500)]
    ref = _comer_data_iterator(areas, [10] * 500, 8, 320_000)
    assert make_size_buckets(areas, 8, 320_000) == ref


def test_buckets_constraints():
    rng = random.Random(1)
    areas = [rng.randint(1_000, 200_000) for _ in range(1000)] + [400_000]  # 1 ảnh vượt ngưỡng
    batches = make_size_buckets(areas, 8, 320_000)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(len(areas)))  # mỗi mẫu xuất hiện đúng 1 lần
    for b in batches:
        assert 1 <= len(b) <= 8
        assert len(b) == 1 or max(areas[i] for i in b) * len(b) <= 320_000
    assert [len(areas) - 1] in batches  # ảnh quá lớn thành batch riêng, không bị mất


def test_bucket_sampler_shuffle_is_reproducible():
    areas = list(range(1, 2001))
    s = BucketBatchSampler(areas, 8, 1e9, shuffle=True, seed=7)
    s.set_epoch(3)
    a = list(s)
    s.set_epoch(4)
    b = list(s)
    s.set_epoch(3)
    assert list(s) == a and a != b
    assert sorted(map(tuple, a)) == sorted(map(tuple, s.batches))  # chỉ xáo thứ tự batch


# ---------------------------------------------------------------- collate + mask
def test_collate_pads_and_masks():
    imgs = [torch.rand(1, 20, 30), torch.rand(1, 35, 12)]
    b = collate_fn([("a", imgs[0], [5, 6]), ("b", imgs[1], [7])])
    assert isinstance(b, Batch) and len(b) == 2
    assert b.imgs.shape == (2, 1, 35, 30) and b.mask.shape == (2, 35, 30)
    assert b.mask.dtype == torch.bool
    for k, (h, w) in enumerate([(20, 30), (35, 12)]):
        assert torch.equal(b.imgs[k, :, :h, :w], imgs[k])
        assert not b.mask[k, :h, :w].any()  # ảnh thật: False
        assert b.mask[k].sum() == 35 * 30 - h * w  # còn lại là pad: True
        assert b.imgs[k, 0][b.mask[k]].eq(0).all()  # pad = 0 = màu nền
    assert b.indices == [[5, 6], [7]] and b.names == ["a", "b"]


# ---------------------------------------------------------------- dữ liệu thật
@pytest.mark.data
def test_split_sizes_and_filtering(data_root, vocab, data_cfg):
    expect = {"train": 8834, "2014": 986, "2016": 1147, "2019": 1199}
    for split, n in expect.items():
        assert len(read_split(data_root, split)) == n
    t = build_transform(data_cfg, train=False)
    train = CROHMEDataset(data_root, "train", vocab, t, max_pixels=320_000, max_len=200)
    assert len(train) == 8832 and train.num_filtered == 2  # 2 ảnh quá lớn (giống CoMER)
    val = CROHMEDataset(data_root, "2014", vocab, t)
    assert len(val) == 986 and val.num_filtered == 0  # đánh giá: giữ đủ 986


@pytest.mark.data
@pytest.mark.parametrize("split,bs,filt", [("train", 8, True), ("2014", 4, False)])
def test_real_buckets_match_comer(data_root, split, bs, filt):
    samples = read_split(data_root, split)
    areas = [s.height * s.width for s in samples]
    lens = [len(s.tokens) for s in samples]
    ref = _comer_data_iterator(areas, lens, bs, 320_000)
    keep = [i for i in range(len(samples)) if not filt or (areas[i] <= 320_000 and lens[i] <= 200)]
    ours = [[keep[j] for j in b] for b in make_size_buckets([areas[i] for i in keep], bs, 320_000)]
    if filt:
        assert ours == ref
    else:  # CoMER bỏ 505_em_51 khỏi 2014; ta giữ nó thành batch riêng ở cuối
        assert ours[:-1] == ref and [samples[i].name for i in ours[-1]] == ["505_em_51"]


@pytest.mark.data
def test_all_aspect_ratios_are_valid(data_root):
    """ScaleToLimitRange sẽ assert nếu tỉ lệ h/w vượt [16/1024, 256/16] → kiểm trước toàn bộ dữ liệu."""
    for split in SPLITS:
        for s in read_split(data_root, split):
            assert 16 / 1024 <= s.height / s.width <= 256 / 16, (split, s.name)


@pytest.mark.data
def test_real_batches(data_root, vocab, data_cfg):
    loader = build_dataloader(data_cfg, "train", vocab, train=True, seed=7)
    assert len(loader) == len(loader.batch_sampler.batches)
    set_epoch(loader, 0, seed=7)
    for k, b in enumerate(loader):
        B, C, H, W = b.imgs.shape
        assert C == 1 and 1 <= B <= 8 and len(b.indices) == B
        assert 16 <= H <= 256 and 16 <= W <= 1024
        assert b.imgs.min() >= 0 and b.imgs.max() <= 1
        assert b.imgs[:, 0][b.mask].eq(0).all()  # pad = nền đen
        for j in range(B):  # mỗi ảnh thật có nét (giá trị > 0) và nằm ở góc trên-trái
            assert b.imgs[j, 0][~b.mask[j]].max() > 0.5
            assert not b.mask[j, 0, 0]
        if k == 30:
            break


@pytest.mark.data
def test_background_is_black(data_root, vocab, data_cfg):
    ds = CROHMEDataset(data_root, "2016", vocab, build_transform(data_cfg, train=False))
    for i in range(0, len(ds), 50):
        _, img, _ = ds[i]
        assert img.median() == 0  # đa số pixel là nền = 0 → nét trắng trên nền đen


@pytest.mark.data
def test_augmentation_reproducible_with_workers(data_root, vocab, data_cfg):
    """Cùng (seed, epoch) → cùng thứ tự batch và cùng kích thước ảnh sau scale aug, kể cả có worker."""
    cfg = dict(data_cfg, num_workers=2)

    def shapes(epoch: int) -> list:
        loader = build_dataloader(cfg, "2019", vocab, train=True, seed=7)
        set_epoch(loader, epoch, seed=7)
        res = []
        for k, b in enumerate(loader):
            res.append((tuple(b.names), tuple(b.imgs.shape)))
            if k == 15:
                break
        return res

    assert shapes(2) == shapes(2)
    assert shapes(2) != shapes(3)

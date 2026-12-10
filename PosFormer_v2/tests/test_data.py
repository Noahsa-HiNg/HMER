"""Dữ liệu: gom batch và biến đổi ảnh phải trùng mã gốc; augmentation xoay/mờ giữ đủ nét."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from posformer_v2.dataio import BatchedDataset, ImageTransform, build_batches, load_split
from posformer_v2.dataio.transforms import (content_bbox, gaussian_blur, rotate_keep_all, scale_augment,
                                            scale_to_limit_range)
from posformer_v2.engine import load_train_samples

from .conftest import CROHME


def _write_split(d, names):
    (d / "img").mkdir(parents=True)
    (d / "caption.txt").write_text("".join(f"{n}\tx ^ {{ 2 }}\n" for n in names), encoding="utf-8")
    for n in names:
        Image.fromarray(np.full((20, 30), 255, dtype=np.uint8)).save(d / "img" / f"{n}.bmp")


def test_extra_sets_resolve_next_to_crohme(tmp_path):
    """`--extra mathwriting_4k mathwriting_2k` (tên trần) → <thư mục chứa crohme>/<tên>; đường dẫn tuyệt đối giữ nguyên."""
    data = tmp_path / "data"
    _write_split(data / "crohme" / "train", ["c1", "c2"])
    _write_split(data / "mw_a", ["a1"])
    _write_split(data / "mw_b", ["b1", "b2", "b3"])
    other = tmp_path / "elsewhere" / "mw_c"
    _write_split(other, ["z1"])
    cfg = {"data": {"root": str(data / "crohme"), "train_sets": ["train"],
                    "extra_train_sets": ["mw_a", "mw_b", str(other)]}}
    got = [(s.source, s.name) for s in load_train_samples(cfg)]
    assert got == [("crohme_train", "c1"), ("crohme_train", "c2"), ("mw_a", "a1"),
                   ("mw_b", "b1"), ("mw_b", "b2"), ("mw_b", "b3"), ("mw_c", "z1")]
    cfg["data"]["extra_train_sets"] = []                      # `--extra` rỗng → chỉ CROHME
    assert len(load_train_samples(cfg)) == 2


class _FakeImg:
    """Đủ cho `data_iterator` gốc: thuộc tính .size (w, h) và chuyển được sang numpy."""

    def __init__(self, w: int, h: int) -> None:
        self.size = (w, h)

    def __array__(self, dtype=None, copy=None):
        return np.zeros((1, 1), dtype=np.uint8)


@pytest.mark.parametrize("split,bs", [("train", 8), ("2014", 4), ("2019", 4)])
def test_batches_match_official(official, crohme_captions, split, bs):
    caps = crohme_captions[split]
    sizes = []
    for name, _ in caps:
        with Image.open(CROHME / split / "img" / f"{name}.bmp") as im:
            sizes.append(im.size)  # (w, h)
    data = [(name, _FakeImg(w, h), toks) for (name, toks), (w, h) in zip(caps, sizes)]
    theirs = [list(b[0]) for b in official.dm.data_iterator(list(data), bs)]
    ours, skipped = build_batches([w * h for w, h in sizes], [len(t) for _, t in caps], bs)
    assert [[caps[k][0] for k in b] for b in ours] == theirs
    if split == "train":
        assert len(skipped) == 2  # như ghi chú dự án: 2 ảnh bị lọc (quá lớn / nhãn quá dài)


def test_scale_and_limit_match_official(official):
    rng = np.random.default_rng(0)
    for _ in range(50):
        h, w = int(rng.integers(8, 400)), int(rng.integers(8, 1500))
        if not (16 / 1024 <= h / w <= 256 / 16):
            continue
        img = (rng.random((h, w)) > 0.8).astype(np.uint8) * 255
        np.random.seed(123)
        theirs = official.tfm.ScaleAugmentation(0.7, 1.4)(img)
        np.random.seed(123)
        k = np.random.uniform(0.7, 1.4)
        assert np.array_equal(scale_augment(img, k), theirs)
        lim = official.tfm.ScaleToLimitRange(w_lo=16, w_hi=1024, h_lo=16, h_hi=256)
        assert np.array_equal(scale_to_limit_range(img, 16, 1024, 16, 256), lim(img))


def _synthetic_formula(h: int = 80, w: int = 400) -> np.ndarray:
    img = np.zeros((h + 23, w + 23), np.uint8)
    img[12:12 + h, 12] = 255            # nét chạm đúng mép nội dung trái
    img[12:12 + h, 12 + w - 1] = 255    # mép phải
    img[12, 12:12 + w] = 255            # mép trên
    img[12 + h - 1, 12:12 + w] = 255    # mép dưới
    img[40:60, 100:300] = 255
    return img


@pytest.mark.parametrize("angle", [-10.0, -3.0, 4.5, 10.0])
def test_rotation_keeps_all_ink_and_margins(angle):
    img = _synthetic_formula()
    rot = rotate_keep_all(img, angle)
    y0, y1, x0, x1 = content_bbox(rot)
    h, w = rot.shape
    assert (y0, h - 1 - y1, x0, w - 1 - x1) == (12, 11, 12, 11)  # lề giữ nguyên quy ước CROHME
    # khối lượng mực gần như bảo toàn (nội suy tuyến tính) → không bị cắt mất nét
    assert abs(rot.astype(float).sum() / img.astype(float).sum() - 1.0) < 0.03


def test_blur_and_transform_determinism():
    img = _synthetic_formula()
    assert gaussian_blur(img, 0.0) is img
    b = gaussian_blur(img, 0.8)
    assert b.shape == img.shape and b.max() <= 255 and (b > 0).sum() > (img > 0).sum()
    cfg = {"scale": {"enabled": True}, "rotate_blur": {"enabled": True, "p": 0.3},
           "limit": {"w_lo": 16, "w_hi": 1024, "h_lo": 16, "h_hi": 256}}
    t = ImageTransform(cfg, train=True)
    a1 = t(img, np.random.default_rng([7, 3, 5]))
    a2 = t(img, np.random.default_rng([7, 3, 5]))
    assert np.array_equal(a1, a2)
    # tỉ lệ ảnh được xoay ≈ p
    n_rot = 0
    t2 = ImageTransform({"scale": {"enabled": False}, "rotate_blur": {"enabled": True, "p": 0.3}, "limit": cfg["limit"]},
                        train=True)
    for i in range(400):
        out = t2(img, np.random.default_rng([1, 0, i]))
        n_rot += int(not np.array_equal(out, img))
    assert 0.22 < n_rot / 400 < 0.38
    # eval: không ngẫu nhiên
    te = ImageTransform(cfg, train=False)
    assert np.array_equal(te(img, None), img)


def test_batched_dataset_item(vocab, pf):
    if not CROHME.exists():
        pytest.skip("chưa có data/crohme")
    samples = load_split(CROHME / "2014")[:40]
    areas = [s.image.shape[0] * s.image.shape[1] for s in samples]
    batches, _ = build_batches(areas, [len(s.tokens) for s in samples], 4)
    cfg = {"scale": {"enabled": True}, "rotate_blur": {"enabled": True, "p": 0.3},
           "limit": {"w_lo": 16, "w_hi": 1024, "h_lo": 16, "h_hi": 256}}
    ds = BatchedDataset(samples, batches, vocab, pf, ImageTransform(cfg, train=True), seed=7)
    ds.set_epoch(3)
    b1 = ds[2]
    b2 = ds[2]
    assert torch.equal(b1.imgs, b2.imgs)  # cùng (seed, epoch, batch) → cùng augmentation
    ds.set_epoch(4)
    assert not torch.equal(ds[2].imgs, b1.imgs) or b1.imgs.shape != ds[2].imgs.shape
    B = len(b1)
    assert b1.imgs.shape[0] == B and b1.mask.shape == (B, b1.imgs.shape[2], b1.imgs.shape[3])
    assert b1.tgt.shape == b1.out.shape == (2 * B, max(len(x) for x in b1.indices) + 1)
    assert b1.pf_in.shape == (2 * B, b1.tgt.shape[1], 5)
    # vùng không pad của mask khớp kích thước từng ảnh (giá trị pad = 0)
    assert float(b1.imgs[b1.mask.unsqueeze(1)].abs().sum()) == 0.0

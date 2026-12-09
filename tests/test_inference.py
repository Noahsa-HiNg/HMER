"""Test tiền xử lý ảnh người dùng cho web demo (không cần checkpoint)."""

import cv2
import numpy as np
import pytest
from PIL import Image

from src.inference import CROHME_MARGIN, CROHME_SYMBOL_HEIGHT, binarize, normalize_like_crohme, preprocess


def _crohme_image(data_root) -> np.ndarray:
    path = next((data_root / "train" / "img").glob("*.bmp"))
    return np.array(Image.open(path).convert("L"))


def test_binarize_is_polarity_invariant(data_root):
    a = _crohme_image(data_root)  # nét trắng / nền đen
    m1 = binarize(a)
    m2 = binarize(255 - a)  # mực đen / giấy trắng
    orig = (a > 127).astype(np.uint8)
    assert (m1 ^ orig).mean() < 0.01 and (m2 ^ orig).mean() < 0.01


def test_binarize_handles_shadow(data_root):
    a = _crohme_image(data_root)
    paper = (255 - a).astype(np.float32) * 0.8 + 30
    paper *= np.linspace(0.55, 1.0, a.shape[1])[None]  # bóng đổ đậm ở mép trái
    m = binarize(np.clip(paper, 0, 255).astype(np.uint8))
    assert (m ^ (a > 127)).mean() < 0.02


def test_normalize_output_looks_like_crohme(data_root):
    a = _crohme_image(data_root)
    big = cv2.resize(255 - a, None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)  # ảnh giấy cỡ lớn
    out = preprocess(big)
    assert out.dtype == np.uint8 and set(np.unique(out)) <= {0, 255}
    assert out[:CROHME_MARGIN].max() == 0 and out[:, :CROHME_MARGIN].max() == 0  # lề đen
    n, _, st, _ = cv2.connectedComponentsWithStats((out > 0).astype(np.uint8))
    # chiều cao ký hiệu trung vị nằm trong khoảng 5–95 % của ảnh train (17–39 px)
    assert 0.6 * CROHME_SYMBOL_HEIGHT <= np.median(st[1:, cv2.CC_STAT_HEIGHT]) <= 1.5 * CROHME_SYMBOL_HEIGHT
    # phóng ×3 rồi chuẩn hóa → kích thước về gần ảnh gốc
    assert 0.6 < out.shape[0] / a.shape[0] < 1.6


def test_crohme_style_image_is_kept_unchanged(data_root):
    """Ảnh đã đúng kiểu CROHME (chỉ đảo màu) → chỉ cắt sát + thêm lề, không resize/đổi nét."""
    a = _crohme_image(data_root)
    out = preprocess(255 - a)
    m = (a > 127).astype(np.uint8)
    ys, xs = np.nonzero(m)
    crop = m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] * 255
    assert out.shape == (crop.shape[0] + 2 * CROHME_MARGIN, crop.shape[1] + 2 * CROHME_MARGIN)
    inner = out[CROHME_MARGIN:-CROHME_MARGIN, CROHME_MARGIN:-CROHME_MARGIN]
    assert (inner != crop).mean() < 0.02


def test_transparent_canvas_strokes():
    canvas = np.zeros((200, 300, 4), dtype=np.uint8)  # nền trong suốt (như Sketchpad)
    cv2.line(canvas, (50, 50), (60, 150), (0, 0, 0, 255), 6)
    cv2.line(canvas, (120, 60), (200, 140), (0, 0, 0, 255), 6)
    out = preprocess(Image.fromarray(canvas, "RGBA"))
    assert out.max() == 255 and out.mean() < 128  # có nét, nền đen


def test_empty_image_raises():
    with pytest.raises(ValueError):
        normalize_like_crohme(binarize(np.full((100, 100), 240, dtype=np.uint8)))

"""Biến đổi ảnh.

- `scale_augment`, `scale_to_limit_range`: chép đúng mã gốc (`ScaleAugmentation`,
  `ScaleToLimitRange`, cv2 INTER_LINEAR).
- `rotate_keep_all` + `gaussian_blur`: augmentation bổ sung của v2 theo yêu cầu: mỗi
  epoch, mỗi ảnh độc lập có xác suất p (mặc định 0,3) bị xoay ngẫu nhiên trong
  [-10°, 10°] rồi làm mờ nhẹ. Khi xoay, khung ảnh được nới rộng để không cắt mất nét,
  sau đó cắt sát nội dung và đặt lại đúng lề như ảnh trước khi xoay.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import torch


def scale_augment(img: np.ndarray, k: float) -> np.ndarray:
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)


def scale_to_limit_range(img: np.ndarray, w_lo: int, w_hi: int, h_lo: int, h_hi: int) -> np.ndarray:
    """Chép đúng `ScaleToLimitRange` của mã gốc."""
    h, w = img.shape[:2]
    r = h / w
    lo_r = h_lo / w_hi
    hi_r = h_hi / w_lo
    assert lo_r <= h / w <= hi_r, f"img ratio h:w {r} not in range [{lo_r}, {hi_r}]"

    scale_r = min(h_hi / h, w_hi / w)
    if scale_r < 1.0:
        # một trong hai cạnh vượt ngưỡng trên → thu nhỏ
        return cv2.resize(img, None, fx=scale_r, fy=scale_r, interpolation=cv2.INTER_LINEAR)

    scale_r = max(h_lo / h, w_lo / w)
    if scale_r > 1.0:
        # một trong hai cạnh dưới ngưỡng dưới → phóng to
        return cv2.resize(img, None, fx=scale_r, fy=scale_r, interpolation=cv2.INTER_LINEAR)

    assert h_lo <= h <= h_hi and w_lo <= w <= w_hi
    return img


def content_bbox(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """(y0, y1, x0, x1) bao nội dung (pixel > 0), y1/x1 là chỉ số cuối (bao gồm). None nếu ảnh trống."""
    rows = np.flatnonzero(img.max(axis=1) > 0)
    if rows.size == 0:
        return None
    cols = np.flatnonzero(img.max(axis=0) > 0)
    return int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])


def rotate_keep_all(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Xoay quanh tâm, nới khung để giữ toàn bộ nét, rồi cắt sát và đặt lại lề cũ."""
    box = content_bbox(img)
    if box is None:
        return img
    h, w = img.shape[:2]
    y0, y1, x0, x1 = box
    top, bottom, left, right = y0, h - 1 - y1, x0, w - 1 - x1  # lề hiện tại của ảnh

    a = math.radians(angle_deg)
    cos_a, sin_a = abs(math.cos(a)), abs(math.sin(a))
    new_w = int(math.ceil(h * sin_a + w * cos_a)) + 2
    new_h = int(math.ceil(h * cos_a + w * sin_a)) + 2
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    m[0, 2] += new_w / 2.0 - w / 2.0
    m[1, 2] += new_h / 2.0 - h / 2.0
    rot = cv2.warpAffine(img, m, (new_w, new_h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    box = content_bbox(rot)
    if box is None:
        return img
    y0, y1, x0, x1 = box
    crop = rot[y0:y1 + 1, x0:x1 + 1]
    return cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 [H, W] → float [1, H, W] trong [0, 1] (như torchvision ToTensor)."""
    return torch.from_numpy(np.ascontiguousarray(img)).float().div_(255.0).unsqueeze(0)


class ImageTransform:
    """Chuỗi biến đổi cho một ảnh. `rng` được truyền từ ngoài để tái lập được khi resume."""

    def __init__(self, aug_cfg: dict[str, Any], train: bool) -> None:
        self.train = train
        sc = aug_cfg.get("scale", {})
        self.scale_on = bool(sc.get("enabled", True)) and train
        self.scale_lo = float(sc.get("lo", 0.7))
        self.scale_hi = float(sc.get("hi", 1.4))
        rb = aug_cfg.get("rotate_blur", {})
        self.rb_on = bool(rb.get("enabled", False)) and train
        self.rb_p = float(rb.get("p", 0.3))
        self.max_angle = float(rb.get("max_angle", 10.0))
        sig = rb.get("blur_sigma", [0.3, 1.0])
        self.sigma_lo, self.sigma_hi = float(sig[0]), float(sig[1])
        lim = aug_cfg.get("limit", {})
        self.w_lo = int(lim.get("w_lo", 16))
        self.w_hi = int(lim.get("w_hi", 1024))
        self.h_lo = int(lim.get("h_lo", 16))
        self.h_hi = int(lim.get("h_hi", 256))

    def __call__(self, img: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
        if self.scale_on:
            assert rng is not None
            img = scale_augment(img, float(rng.uniform(self.scale_lo, self.scale_hi)))
        if self.rb_on:
            assert rng is not None
            # rút đủ 3 số ngẫu nhiên cho mọi ảnh để dãy ngẫu nhiên không phụ thuộc nhánh
            u, angle, sigma = rng.random(), rng.uniform(-self.max_angle, self.max_angle), \
                rng.uniform(self.sigma_lo, self.sigma_hi)
            if u < self.rb_p:
                img = rotate_keep_all(img, float(angle))
                img = gaussian_blur(img, float(sigma))
        return scale_to_limit_range(img, self.w_lo, self.w_hi, self.h_lo, self.h_hi)

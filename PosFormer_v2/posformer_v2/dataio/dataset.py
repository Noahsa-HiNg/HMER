"""Đọc dữ liệu dạng CROHME: `<split>/caption.txt` (tên<TAB>token token ...) + `<split>/img/<tên>.bmp`.

Ảnh CROHME (đã khảo sát): mode 'L', uint8, chỉ có 0/255, nét TRẮNG trên nền ĐEN,
lề cố định trên/dưới/trái/phải = 12/11/12/11 px. Dữ liệu MathWriting bổ sung được
render theo đúng quy ước này nên dùng chung loader.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Sample:
    name: str
    image: np.ndarray  # uint8 [H, W], nét trắng (255) trên nền đen (0)
    tokens: list[str]
    source: str


def read_captions(path: str | Path) -> list[tuple[str, list[str]]]:
    """Giống `extract_data` gốc: `line.strip().split()` → (tên ảnh, danh sách token)."""
    out: list[tuple[str, list[str]]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            out.append((parts[0], parts[1:]))
    return out


def load_image(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        if im.mode != "L":
            im = im.convert("L")
        return np.array(im, dtype=np.uint8)


def load_split(split_dir: str | Path, source: str | None = None, img_ext: str = ".bmp") -> list[Sample]:
    """Nạp toàn bộ một split vào RAM (CROHME ~9K ảnh nhỏ, MathWriting bổ sung ~4K)."""
    split_dir = Path(split_dir)
    src = source if source is not None else split_dir.name
    samples = []
    for name, tokens in read_captions(split_dir / "caption.txt"):
        img = load_image(split_dir / "img" / f"{name}{img_ext}")
        samples.append(Sample(name=name, image=img, tokens=tokens, source=src))
    return samples

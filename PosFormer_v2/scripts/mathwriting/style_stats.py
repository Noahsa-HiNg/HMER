"""Đo "phong cách" ảnh dạng CROHME: kích thước, độ dày nét, cỡ ký hiệu, lề.

Dùng chung cho (a) ảnh CROHME thật – làm mục tiêu khi render MathWriting, và (b) ảnh đã render
– để so phân phối. Ước lượng:
  - độ dày nét ≈ 2 × (số pixel mực) / (số pixel biên) (nét rộng w, dài L: mực ≈ wL, biên ≈ 2L);
  - cỡ ký hiệu = trung vị chiều cao các thành phần liên thông (8-liên thông) của ảnh;
  - lề = khoảng cách từ khung nội dung tới mép ảnh (trên, dưới, trái, phải).

  python -I scripts/mathwriting/style_stats.py --dir ../data/crohme/train --out data/mathwriting_work/crohme_style.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def image_style(img: np.ndarray) -> dict | None:
    """img uint8, nét trắng trên nền đen."""
    ink = img > 127
    n_ink = int(ink.sum())
    if n_ink == 0:
        return None
    er = cv2.erode(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), borderValue=0)
    boundary = n_ink - int(er.sum())
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    hs = stats[1:, cv2.CC_STAT_HEIGHT]
    ys, xs = np.nonzero(ink)
    h, w = img.shape
    return {
        "h": h, "w": w,
        "thickness": 2.0 * n_ink / max(boundary, 1),
        "cc_h_median": float(np.median(hs)) if len(hs) else 0.0,
        "n_cc": int(n - 1),
        "margin": [int(ys.min()), int(h - 1 - ys.max()), int(xs.min()), int(w - 1 - xs.max())],
        "binary": bool(np.isin(img, (0, 255)).all()),
    }


def summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for k in ("h", "w", "thickness", "cc_h_median", "n_cc"):
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = {q: round(float(np.percentile(v, p)), 2) for q, p in
                  (("p05", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95))}
        out[k]["mean"] = round(float(v.mean()), 2)
    out["binary_fraction"] = float(np.mean([r["binary"] for r in rows]))
    m = np.array([r["margin"] for r in rows])
    out["margin_median_tblr"] = np.median(m, axis=0).tolist()
    return out


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="thư mục split (có img/)")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    rows = []
    for f in sorted((Path(args.dir) / "img").glob("*.bmp")):
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        st = image_style(img)
        if st is not None:
            st["name"] = f.stem
            rows.append(st)
    summ = summarize(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summ, "rows": rows}), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

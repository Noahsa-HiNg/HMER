"""Khảo sát dữ liệu CROHME offline (data.zip của CoMER).

Chạy: python scripts/survey_data.py --root data/crohme --dict data/crohme/dictionary.txt
In ra: số mẫu mỗi split, định dạng ảnh, phân bố kích thước, độ dài chuỗi,
token ngoài từ điển, độ phủ của từ điển, phân cực ảnh (nét trắng/nền đen?).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = ["train", "2014", "2016", "2019"]


def pct(a: np.ndarray, qs=(0, 5, 25, 50, 75, 95, 99, 100)) -> str:
    return "  ".join(f"p{q}={np.percentile(a, q):.0f}" for q in qs)


def read_captions(path: Path) -> list[tuple[str, list[str]]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, _, formula = line.partition("\t")  # phân tách tên/nhãn bằng TAB
        rows.append((name.strip(), formula.split()))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--dict", type=Path, required=True)
    args = ap.parse_args()

    vocab = [w.strip() for w in args.dict.read_text().splitlines() if w.strip()]
    vset = set(vocab)
    print(f"Dictionary: {len(vocab)} token (+3 đặc biệt = {len(vocab) + 3})")

    all_counts: dict[str, Counter] = {}
    for split in SPLITS:
        d = args.root / split
        rows = read_captions(d / "caption.txt")
        names = [n for n, _ in rows]
        img_files = {p.stem for p in (d / "img").iterdir()}
        print(f"\n===== {split}: {len(rows)} caption, {len(img_files)} ảnh")
        print(f"  tên trùng: {len(names) - len(set(names))}; "
              f"caption thiếu ảnh: {len(set(names) - img_files)}; "
              f"ảnh thiếu caption: {len(img_files - set(names))}")

        hs, ws, lens = [], [], []
        modes, dtypes, uniq_vals = Counter(), Counter(), Counter()
        bg_white = 0
        stroke_frac = []
        for name, toks in rows:
            im = Image.open(d / "img" / f"{name}.bmp")
            modes[im.mode] += 1
            a = np.asarray(im)
            dtypes[str(a.dtype)] += 1
            u = np.unique(a)
            uniq_vals["binary{0,255}" if set(u.tolist()) <= {0, 255} else "gray"] += 1
            # Nền = giá trị xuất hiện nhiều nhất; dùng để xác định phân cực.
            vals, cnt = np.unique(a, return_counts=True)
            bg = vals[cnt.argmax()]
            bg_white += int(bg > 127)
            stroke_frac.append(float((a > 127).mean()) if bg <= 127 else float((a <= 127).mean()))
            h, w = a.shape[:2]
            hs.append(h); ws.append(w); lens.append(len(toks))
        hs, ws, lens = map(np.array, (hs, ws, lens))
        area = hs * ws
        print(f"  mode ảnh: {dict(modes)}  dtype: {dict(dtypes)}  giá trị: {dict(uniq_vals)}")
        print(f"  nền trắng: {bg_white}/{len(rows)}  (còn lại nền đen); tỉ lệ pixel nét: median={np.median(stroke_frac):.3f}")
        print(f"  H: {pct(hs)}")
        print(f"  W: {pct(ws)}")
        print(f"  H*W: {pct(area)}  | >32e4 (MAX_SIZE CoMER): {(area > 32e4).sum()}")
        print(f"  W/H: {pct(ws / hs)}")
        print(f"  H>256: {(hs > 256).sum()}  W>1024: {(ws > 1024).sum()}  H<16: {(hs < 16).sum()}  W<16: {(ws < 16).sum()}")
        print(f"  độ dài token: {pct(lens)}  mean={lens.mean():.1f}  >200: {(lens > 200).sum()}  rỗng: {(lens == 0).sum()}")
        b = Counter()
        for L in lens:
            b["<=10" if L <= 10 else "11-20" if L <= 20 else "21-50" if L <= 50 else ">50"] += 1
        print(f"  nhóm độ dài: {dict(sorted(b.items()))}")

        c = Counter(t for _, toks in rows for t in toks)
        all_counts[split] = c
        oov = {t: n for t, n in c.items() if t not in vset}
        print(f"  số token khác nhau: {len(c)};  OOV: {oov if oov else 'không có'}")
        braces_bad = sum(1 for _, t in rows if t.count("{") != t.count("}"))
        print(f"  nhãn có {{}} không cân: {braces_bad}")
        for name, toks in rows[:3]:
            print(f"    ví dụ: {name}: {' '.join(toks)}")

    tr = all_counts["train"]
    print(f"\n===== Từ điển vs train")
    print(f"  token trong dict nhưng không xuất hiện ở train: {[w for w in vocab if w not in tr]}")
    print(f"  10 token phổ biến nhất (train): {tr.most_common(10)}")
    print(f"  10 token hiếm nhất (train): {sorted(tr.items(), key=lambda x: x[1])[:10]}")
    for s in SPLITS[1:]:
        print(f"  token ở {s} mà không có ở train: {sorted(set(all_counts[s]) - set(tr))}")


if __name__ == "__main__":
    main()

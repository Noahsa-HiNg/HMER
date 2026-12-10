"""Bước 5: kiểm tra bộ dữ liệu đã render + tạo ảnh xem trước để người dùng tự soát.

Kiểm tra: mọi token thuộc từ điển; nhãn Position Forest tính được (ngoặc khớp); ảnh nhị phân,
nét trắng nền đen, lề 12/11/12/11; kích thước trong giới hạn của mã gốc; không trùng nhãn test.
Xem trước: preview/sheet_XX.png (lưới ảnh kèm nhãn), preview/compare_crohme_vs_mw.png
(ảnh CROHME và MathWriting có độ dài nhãn tương đương, cùng tỉ lệ pixel).

  python -I scripts/mathwriting/mw_check.py --data ../data/mathwriting_4k --crohme ../data/crohme \
      --dict configs/dictionary.txt
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from posformer_v2.dataio import PosForest, Vocab, load_split  # noqa: E402


def _font(size: int = 13):
    for f in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def sheet(items: list[tuple[np.ndarray, str]], path: Path, cols: int = 2, cell_w: int = 620, max_h: int = 200) -> None:
    font = _font()
    rows = (len(items) + cols - 1) // cols
    cell_h = max_h + 36
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for k, (img, text) in enumerate(items):
        r, c = divmod(k, cols)
        x0, y0 = c * cell_w, r * cell_h
        im = Image.fromarray(img)
        if im.width > cell_w - 10 or im.height > max_h:  # chỉ thu nhỏ khi không vừa ô (ghi rõ tỉ lệ)
            sc = min((cell_w - 10) / im.width, max_h / im.height)
            im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.NEAREST)
            text = f"[x{sc:.2f}] " + text
        canvas.paste(im.convert("RGB"), (x0 + 5, y0 + 2))
        d.text((x0 + 5, y0 + max_h + 6), text[:95], fill=(200, 0, 0), font=font)
        d.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=(180, 180, 180))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--crohme", required=True)
    p.add_argument("--dict", required=True)
    p.add_argument("--sheets", type=int, default=4)
    p.add_argument("--per-sheet", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    vocab = Vocab(args.dict)
    pf = PosForest(vocab)
    data = Path(args.data)
    mw = load_split(data, source="mw")
    test_labels = set()
    for s in ("2014", "2016", "2019"):
        for line in (Path(args.crohme) / s / "caption.txt").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts:
                test_labels.add(" ".join(parts[1:]))
    problems: dict[str, int] = {"oov": 0, "pf_error": 0, "not_binary": 0, "margin": 0, "size": 0,
                                "test_label": 0, "polarity": 0}
    for s in mw:
        if any(t not in vocab for t in s.tokens):
            problems["oov"] += 1
            continue
        try:
            pf.paths(vocab.encode(s.tokens))
        except Exception:
            problems["pf_error"] += 1
        img = s.image
        if not np.isin(img, (0, 255)).all():
            problems["not_binary"] += 1
        if (img > 0).mean() > 0.5:
            problems["polarity"] += 1
        ys, xs = np.nonzero(img)
        h, w = img.shape
        if (ys.min(), h - 1 - ys.max(), xs.min(), w - 1 - xs.max()) != (12, 11, 12, 11):
            problems["margin"] += 1
        if h > 256 or w > 1024 or h * w > 320000 or h < 16 or w < 16:
            problems["size"] += 1
        if " ".join(s.tokens) in test_labels:
            problems["test_label"] += 1
    print(f"{len(mw)} ảnh; lỗi: {problems}")

    rnd = random.Random(args.seed)
    picks = rnd.sample(mw, min(len(mw), args.sheets * args.per_sheet))
    for k in range(args.sheets):
        part = picks[k * args.per_sheet:(k + 1) * args.per_sheet]
        sheet([(s.image, f"{s.name}: {' '.join(s.tokens)}") for s in part], data / "preview" / f"sheet_{k + 1:02d}.png")
    # so sánh cạnh nhau: cùng độ dài nhãn, cùng tỉ lệ pixel
    crohme = load_split(Path(args.crohme) / "train", source="crohme")
    by_len: dict[int, list] = {}
    for s in crohme:
        by_len.setdefault(len(s.tokens), []).append(s)
    pairs = []
    for s in rnd.sample(mw, 12):
        L = len(s.tokens)
        near = [c for d in (0, 1, -1, 2, -2) for c in by_len.get(L + d, [])]
        if near:
            c = rnd.choice(near)
            pairs += [(c.image, f"CROHME {c.name}: {' '.join(c.tokens)}"), (s.image, f"MW {s.name}: {' '.join(s.tokens)}")]
    sheet(pairs, data / "preview" / "compare_crohme_vs_mw.png")
    (data / "check.json").write_text(json.dumps({"n": len(mw), "problems": problems}, indent=2), encoding="utf-8")
    print(f"xem trước: {data / 'preview'}")


if __name__ == "__main__":
    main()

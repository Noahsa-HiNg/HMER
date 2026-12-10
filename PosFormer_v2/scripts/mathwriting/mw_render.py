"""Bước 4: render nét InkML của MathWriting thành ảnh theo ĐÚNG phong cách CROHME.

Phong cách CROHME (đo bằng style_stats.py trên 8.834 ảnh train): nhị phân {0, 255}, nét trắng
trên nền đen, độ dày nét rất đều (ước lượng 3,4–4,0 px), lề trên/dưới/trái/phải = 12/11/12/11.
Cách làm:
  - nét vẽ bằng cv2.polylines ở độ phân giải ×4 rồi thu nhỏ + nhị phân hoá (độ rộng nét lẻ
    được, cố định `--thickness`), toạ độ dưới pixel, nét một điểm vẽ thành chấm tròn;
  - cỡ chữ: ánh xạ phân vị – mẫu có "cỡ ký hiệu tự nhiên" (trung vị chiều cao nét trong
    đơn vị InkML) ở phân vị u được scale sao cho trung vị chiều cao thành phần liên thông
    sau render bằng phân vị u của phân phối CROHME → khớp phân phối mà vẫn giữ thứ tự;
  - cắt sát nội dung rồi thêm lề 12/11/12/11; bỏ ảnh rộng > --max-w, cao > --max-h hoặc
    diện tích > --max-area (mã gốc bỏ ảnh > 32e4 px; ScaleToLimitRange giới hạn 1024×256).
Lấy mẫu theo thứ tự ưu tiên của selected.jsonl tới khi đủ --total ảnh.

  python -I scripts/mathwriting/mw_render.py --ink data/mathwriting_work/selected_ink.jsonl \
      --selected data/mathwriting_work/selected.jsonl --style data/mathwriting_work/crohme_style.json \
      --out data/mathwriting_4k --total 4000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_stats import image_style, summarize  # noqa: E402

MARGIN_TBLR = (12, 11, 12, 11)
SHIFT = 4
MAX_CANVAS = 3000  # px ở độ phân giải gốc; lớn hơn chắc chắn bị loại


def draw(traces: list[np.ndarray], scale: float, width: float, ss: int = 4) -> np.ndarray:
    """Vẽ các nét (toạ độ InkML, y hướng xuống) ở tỉ lệ `scale`, độ rộng nét `width` px.

    Siêu lấy mẫu: vẽ ở độ phân giải ×ss với nét rộng round(width·ss), thu nhỏ INTER_AREA rồi
    ngưỡng 128 → ảnh nhị phân, độ rộng nét trung bình lẻ được (cv2 chỉ cho độ dày nguyên).
    Trả về ảnh đã cắt sát nội dung + lề CROHME.
    """
    th = max(1, int(round(width * ss)))
    pts = [np.asarray(t, dtype=np.float64)[:, :2] * (scale * ss) for t in traces if len(t)]
    allp = np.concatenate(pts, axis=0)
    mn = allp.min(axis=0)
    pad = th + 2 * ss
    w = int(np.ceil((allp[:, 0].max() - mn[0] + 2 * pad) / ss)) * ss
    h = int(np.ceil((allp[:, 1].max() - mn[1] + 2 * pad) / ss)) * ss
    if w > MAX_CANVAS * ss or h > MAX_CANVAS * ss:
        raise ValueError("too_big")
    canvas = np.zeros((h, w), dtype=np.uint8)
    f = float(1 << SHIFT)
    for t in pts:
        q = np.round((t - mn + pad) * f).astype(np.int32)
        if len(q) == 1 or (q == q[0]).all():
            cv2.circle(canvas, (int(q[0, 0]), int(q[0, 1])), int(round(th / 2.0 * f)), 255, -1, cv2.LINE_8, SHIFT)
        else:
            cv2.polylines(canvas, [q.reshape(-1, 1, 2)], False, 255, th, cv2.LINE_8, SHIFT)
    small = cv2.resize(canvas, (w // ss, h // ss), interpolation=cv2.INTER_AREA)
    small = np.where(small >= 128, 255, 0).astype(np.uint8)
    ys, xs = np.nonzero(small)
    crop = small[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    t, b, l, r = MARGIN_TBLR
    return cv2.copyMakeBorder(crop, t, b, l, r, cv2.BORDER_CONSTANT, value=0)


def median_cc_height(img: np.ndarray) -> float:
    n, _, stats, _ = cv2.connectedComponentsWithStats((img > 127).astype(np.uint8), connectivity=8)
    return float(np.median(stats[1:, cv2.CC_STAT_HEIGHT])) if n > 1 else 0.0


def natural_size(traces: list[np.ndarray], width: float) -> float:
    """"Cỡ ký hiệu tự nhiên" (đơn vị InkML): render tạm với khung cao 64 px, đo trung vị chiều cao
    thành phần liên thông m0 rồi quy đổi (m0 − độ rộng nét) / scale. Cùng đại lượng với mục tiêu
    nên ổn định hơn trung vị chiều cao từng nét (nét ngang có chiều cao ≈ 0)."""
    allp = np.concatenate([np.asarray(t, dtype=float)[:, :2] for t in traces if len(t)], axis=0)
    bh = allp[:, 1].max() - allp[:, 1].min()
    bw = allp[:, 0].max() - allp[:, 0].min()
    s0 = 64.0 / max(bh, bw / 10.0, 1e-3)
    m0 = median_cc_height(draw(traces, s0, width))
    return max(m0 - width, 1.0) / s0


def render_to_target(traces: list[np.ndarray], natural: float, target: float, thickness: float,
                     iters: int = 4) -> tuple[np.ndarray, float]:
    """Tìm scale sao cho trung vị chiều cao thành phần liên thông ≈ target (vài vòng lặp điểm bất động)."""
    s = max(target - thickness, 1.0) / max(natural, 1e-6)
    img = draw(traces, s, thickness)
    for _ in range(iters):
        m = median_cc_height(img)
        if m <= 0 or abs(m - target) <= 0.5:
            break
        # chiều cao thành phần ≈ s·h_ink + độ dày → chỉnh phần phụ thuộc scale
        s *= max(target - thickness, 1.0) / max(m - thickness, 1.0)
        img = draw(traces, s, thickness)
    return img, s


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ink", required=True)
    p.add_argument("--selected", required=True)
    p.add_argument("--style", required=True, help="crohme_style.json (style_stats.py)")
    p.add_argument("--out", required=True)
    p.add_argument("--total", type=int, default=4000)
    p.add_argument("--thickness", type=float, default=3.0, help="độ rộng nét (px, lẻ được)")
    p.add_argument("--max-w", type=int, default=1000)
    p.add_argument("--max-h", type=int, default=256)
    p.add_argument("--max-area", type=int, default=320000)
    p.add_argument("--calibrate", type=int, default=0, help=">0: chỉ đo độ dày trên N mẫu với vài độ rộng rồi thoát")
    args = p.parse_args(argv)

    style = json.loads(Path(args.style).read_text(encoding="utf-8"))
    crohme_cc = np.sort(np.array([r["cc_h_median"] for r in style["rows"]], dtype=float))
    sel = [json.loads(l) for l in open(args.selected, encoding="utf-8")]
    ink = {}
    for line in open(args.ink, encoding="utf-8"):
        r = json.loads(line)
        ink[r["id"]] = r
    natural = {}
    for r in sel:
        tr = [np.asarray(t, dtype=float) for t in ink[r["id"]]["traces"]]
        natural[r["id"]] = natural_size(tr, args.thickness)
    ranks = {sid: k for k, sid in enumerate(sorted(natural, key=lambda s: natural[s]))}
    n_all = len(natural)

    def target_for(sid: str) -> float:
        u = (ranks[sid] + 0.5) / n_all
        return float(np.quantile(crohme_cc, u))

    if args.calibrate:
        for th in (2.75, 3.0, 3.25, 3.5, 3.75, 4.0):
            vals = []
            for r in sel[: args.calibrate]:
                tr = [np.asarray(t, dtype=float) for t in ink[r["id"]]["traces"]]
                img, _ = render_to_target(tr, natural[r["id"]], target_for(r["id"]), th)
                vals.append(image_style(img)["thickness"])
            v = np.array(vals)
            print(f"thickness={th}: ước lượng p05 {np.percentile(v, 5):.2f} p50 {np.median(v):.2f} "
                  f"p95 {np.percentile(v, 95):.2f}  (CROHME p50 {style['summary']['thickness']['p50']})")
        return

    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    kept, rows, rejected = [], [], {"too_wide": 0, "too_tall": 0, "too_big": 0, "missing_ink": 0}
    for r in sel:
        if len(kept) >= args.total:
            break
        sid = r["id"]
        if sid not in ink or not ink[sid]["traces"]:
            rejected["missing_ink"] += 1
            continue
        tr = [np.asarray(t, dtype=float) for t in ink[sid]["traces"]]
        try:
            img, s = render_to_target(tr, natural[sid], target_for(sid), args.thickness)
        except ValueError:
            rejected["too_big"] += 1
            continue
        h, w = img.shape
        if w > args.max_w:
            rejected["too_wide"] += 1
            continue
        if h > args.max_h:
            rejected["too_tall"] += 1
            continue
        if h * w > args.max_area:
            rejected["too_big"] += 1
            continue
        name = f"mw_{sid}"
        cv2.imwrite(str(out / "img" / f"{name}.bmp"), img)
        st = image_style(img)
        st["name"] = name
        rows.append(st)
        kept.append((name, r["tokens"], r["why"], s))
    with (out / "caption.txt").open("w", encoding="utf-8") as f:
        for name, toks, _, _ in kept:
            f.write(f"{name}\t{toks}\n")
    with (out / "provenance.tsv").open("w", encoding="utf-8") as f:
        f.write("name\tmathwriting_split\tsample_id\tselection_reason\tscale\n")
        for name, _, why, s in kept:
            f.write(f"{name}\ttrain\t{name[3:]}\t{why}\t{s:.5f}\n")
    summary = {"n_images": len(kept), "rejected_at_render": rejected, "thickness_px": args.thickness,
               "style_rendered": summarize(rows), "style_crohme_train": style["summary"],
               "source": "MathWriting 2024 (Google), split train (human), CC BY-NC-SA 4.0"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_images", "rejected_at_render", "thickness_px")}, ensure_ascii=False))
    for k in ("h", "w", "thickness", "cc_h_median", "n_cc"):
        print(f"{k:12s} CROHME {style['summary'][k]}\n{'':12s} MW     {summary['style_rendered'][k]}")


if __name__ == "__main__":
    main()

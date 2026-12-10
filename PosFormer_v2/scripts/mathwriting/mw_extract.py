"""Đọc trực tiếp file mathwriting-2024.tgz (stream, KHÔNG giải nén ra đĩa).

Hai chế độ:
  labels : lượt 1 – trích nhãn + thống kê nét của mọi mẫu trong một split → JSONL.
  ink    : lượt 2 – trích toạ độ nét của các mẫu đã chọn (theo danh sách id) → JSONL.

Dữ liệu tải về là dữ liệu không tin cậy: chạy bằng `python -I`, chỉ đọc byte của
các member khớp mẫu tên, không ghi file nào theo đường dẫn lấy từ archive.

Ví dụ:
  python -I scripts/mathwriting/mw_extract.py labels --tgz data/mathwriting_raw/mathwriting-2024.tgz \
      --split train --out data/mathwriting_work/train_labels.jsonl
  python -I scripts/mathwriting/mw_extract.py ink --tgz ... --split train \
      --ids data/mathwriting_work/selected_ids.txt --out data/mathwriting_work/selected_ink.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

NS = "{http://www.w3.org/2003/InkML}"


def parse_inkml(data: bytes) -> tuple[dict[str, str], list[np.ndarray]]:
    """Trả về (annotation, danh sách nét); mỗi nét là mảng [N, 3] gồm x, y, t."""
    root = ET.fromstring(data)
    ann = {a.get("type", ""): (a.text or "") for a in root.findall(NS + "annotation")}
    traces: list[np.ndarray] = []
    for tr in root.findall(NS + "trace"):
        text = (tr.text or "").strip()
        if not text:
            continue
        vals = np.array(text.replace(",", " ").split(), dtype=np.float64)
        if vals.size % 3 != 0:
            raise ValueError("trace không chia hết cho 3 kênh X Y T")
        traces.append(vals.reshape(-1, 3))
    return ann, traces


def iter_split(tgz: Path, split: str):
    """Duyệt tuần tự các file <root>/<split>/<id>.inkml trong archive."""
    pat = re.compile(r"^[^/]+/" + re.escape(split) + r"/([0-9a-f]+)\.inkml$")
    with tarfile.open(tgz, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            mm = pat.match(m.name)
            if mm is None:
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            yield mm.group(1), f.read()


def cmd_labels(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n, n_err, t0 = 0, 0, time.time()
    with out.open("w", encoding="utf-8") as fo:
        for sid, data in iter_split(Path(args.tgz), args.split):
            try:
                ann, traces = parse_inkml(data)
            except Exception as e:  # mẫu hỏng → ghi lý do, bỏ qua
                n_err += 1
                fo.write(json.dumps({"id": sid, "error": repr(e)[:200]}) + "\n")
                continue
            if traces:
                allp = np.concatenate(traces, axis=0)
                x0, y0 = allp[:, 0].min(), allp[:, 1].min()
                x1, y1 = allp[:, 0].max(), allp[:, 1].max()
                # chiều cao từng nét → ước lượng cỡ ký hiệu (median)
                sh = [float(t[:, 1].max() - t[:, 1].min()) for t in traces]
                med_h = float(np.median(sh))
                n_pts = int(allp.shape[0])
            else:
                x0 = y0 = x1 = y1 = med_h = 0.0
                n_pts = 0
            rec = {
                "id": sid,
                "label": ann.get("label", ""),
                "normalized": ann.get("normalizedLabel", ""),
                "method": ann.get("inkCreationMethod", ""),
                "split_orig": ann.get("splitTagOriginal", ""),
                "n_strokes": len(traces),
                "n_points": n_pts,
                "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                "med_stroke_h": round(med_h, 2),
            }
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % 20000 == 0:
                print(f"{n} mẫu, {time.time() - t0:.0f}s", flush=True)
    print(f"Xong: {n} mẫu, {n_err} lỗi, {time.time() - t0:.0f}s → {out}")


def cmd_ink(args: argparse.Namespace) -> None:
    ids = {ln.strip() for ln in Path(args.ids).read_text(encoding="utf-8").splitlines() if ln.strip()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    found, t0 = 0, time.time()
    with out.open("w", encoding="utf-8") as fo:
        for sid, data in iter_split(Path(args.tgz), args.split):
            if sid not in ids:
                continue
            ann, traces = parse_inkml(data)
            rec = {
                "id": sid,
                "label": ann.get("label", ""),
                "normalized": ann.get("normalizedLabel", ""),
                # chỉ giữ x, y (bỏ t), làm tròn 2 chữ số để file gọn
                "traces": [np.round(t[:, :2], 2).tolist() for t in traces],
            }
            fo.write(json.dumps(rec) + "\n")
            found += 1
            if found == len(ids):
                break
    print(f"Xong: {found}/{len(ids)} mẫu, {time.time() - t0:.0f}s → {out}")


def main(argv: list[str] | None = None) -> None:
    # console Windows (cp1258) không in được tiếng Việt → ép UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("labels")
    a.add_argument("--tgz", required=True)
    a.add_argument("--split", default="train")
    a.add_argument("--out", required=True)
    b = sub.add_parser("ink")
    b.add_argument("--tgz", required=True)
    b.add_argument("--split", default="train")
    b.add_argument("--ids", required=True)
    b.add_argument("--out", required=True)
    args = p.parse_args(argv)
    {"labels": cmd_labels, "ink": cmd_ink}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

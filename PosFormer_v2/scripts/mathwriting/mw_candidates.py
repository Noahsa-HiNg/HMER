"""Bước 2: chuyển nhãn toàn bộ mẫu đã trích (lượt 1) → danh sách ứng viên hợp lệ theo quy ước CROHME.

  python -I scripts/mathwriting/mw_candidates.py --labels data/mathwriting_work/train_labels.jsonl \
      --crohme ../data/crohme --dict configs/dictionary.txt --out data/mathwriting_work/candidates.jsonl

Loại thêm: nhãn trùng y hệt một nhãn test CROHME 2014/2016/2019 (tránh rò rỉ), độ dài ngoài
[min_len, max_len]. Ghi thống kê lý do loại ra `<out>.stats.json`.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mw_normalize import convert, load_vocab  # noqa: E402


def read_crohme_labels(root: Path, split: str) -> list[str]:
    out = []
    for line in (root / split / "caption.txt").read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            out.append(" ".join(parts[1:]))
    return out


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", required=True)
    p.add_argument("--crohme", required=True, help="thư mục data/crohme (train, 2014, 2016, 2019)")
    p.add_argument("--dict", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min-len", type=int, default=3)
    p.add_argument("--max-len", type=int, default=100)
    args = p.parse_args(argv)

    vocab = load_vocab(args.dict)
    root = Path(args.crohme)
    test_labels = set()
    for s in ("2014", "2016", "2019"):
        test_labels.update(read_crohme_labels(root, s))
    train_labels = set(read_crohme_labels(root, "train"))
    reasons: collections.Counter = collections.Counter()
    n_ok = 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fo:
        for line in open(args.labels, encoding="utf-8"):
            r = json.loads(line)
            if "error" in r:
                reasons["parse_error"] += 1
                continue
            toks, why = convert(r["normalized"], r["label"], vocab)
            if toks is None:
                reasons[why.split(":")[0]] += 1
                reasons["detail:" + why] += 1
                continue
            s = " ".join(toks)
            if not (args.min_len <= len(toks) <= args.max_len):
                reasons["length"] += 1
                continue
            if s in test_labels:
                reasons["same_as_crohme_test"] += 1
                continue
            rec = {"id": r["id"], "tokens": s, "len": len(toks), "in_crohme_train": s in train_labels,
                   "n_strokes": r["n_strokes"], "bbox": r["bbox"], "med_stroke_h": r["med_stroke_h"]}
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
    top = {k: v for k, v in reasons.most_common() if not k.startswith("detail:")}
    detail = {k[7:]: v for k, v in reasons.most_common(60) if k.startswith("detail:")}
    stats = {"ok": n_ok, "rejected": top, "rejected_detail_top": detail}
    Path(str(out) + ".stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=1, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()

"""Kiểm tra trùng lặp giữa các bộ MathWriting đã render và các tập đánh giá CROHME 2014/2016/2019.

Ảnh MathWriting và CROHME đến từ người viết và thiết bị khác nhau nên không thể trùng ảnh; thứ có thể rò
rỉ là NHÃN (cùng một công thức). Kiểm tra:
  1. nhãn trùng y hệt (chuỗi token) với nhãn của từng tập 2014 / 2016 / 2019 → phải bằng 0;
  2. nhãn trùng "lỏng" (bỏ dấu cách và `\\limits`) → báo cáo, để thấy cả trường hợp gần trùng;
  3. id và nhãn trùng giữa các bộ MathWriting với nhau (đợt 2 không được lặp đợt 1);
  4. mọi ảnh đều đến từ split `train` của MathWriting (theo provenance.tsv).
Ghi báo cáo JSON (--out) và thoát mã 1 nếu (1), id trùng hay (4) vi phạm.

  python -I scripts/mathwriting/mw_overlap.py --mw ../data/mathwriting_4k ../data/mathwriting_2k \
      --crohme ../data/crohme --out ../data/mathwriting_2k/overlap.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path


def read_captions(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            out[parts[0]] = " ".join(parts[1:])
    return out


def loose(label: str) -> str:
    return "".join(t for t in label.split() if t != "\\limits")


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mw", nargs="+", required=True, help="các thư mục MathWriting đã render")
    p.add_argument("--crohme", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    evals = {s: read_captions(Path(a.crohme) / s / "caption.txt") for s in ("2014", "2016", "2019")}
    ev_exact = {s: set(c.values()) for s, c in evals.items()}
    ev_loose = {s: {loose(v) for v in c.values()} for s, c in evals.items()}

    report: dict = {"sets": {}, "eval_sizes": {s: len(c) for s, c in evals.items()}}
    all_ids: collections.Counter = collections.Counter()
    label_owner: dict[str, set[str]] = collections.defaultdict(set)
    fatal = []
    for d in map(Path, a.mw):
        caps = read_captions(d / "caption.txt")
        splits = collections.Counter()
        prov = d / "provenance.tsv"
        if prov.exists():
            for row in csv.DictReader(prov.open(encoding="utf-8"), delimiter="\t"):
                splits[row["mathwriting_split"]] += 1
        exact = {s: sorted(n for n, lab in caps.items() if lab in ev_exact[s]) for s in evals}
        near = {s: sorted(n for n, lab in caps.items() if loose(lab) in ev_loose[s]) for s in evals}
        for n, lab in caps.items():
            all_ids[n] += 1
            label_owner[lab].add(d.name)
        report["sets"][d.name] = {
            "n": len(caps), "unique_labels": len(set(caps.values())), "mathwriting_splits": dict(splits),
            "exact_label_overlap": {s: len(v) for s, v in exact.items()},
            "loose_label_overlap": {s: len(v) for s, v in near.items()},
            "loose_examples": {s: [(n, caps[n]) for n in v[:5]] for s, v in near.items() if v},
        }
        if any(exact.values()):
            fatal.append(f"{d.name}: trùng nhãn y hệt với tập đánh giá {[(s, len(v)) for s, v in exact.items() if v]}")
        if set(splits) - {"train"}:
            fatal.append(f"{d.name}: có ảnh không thuộc split train của MathWriting: {dict(splits)}")
    dup_ids = [n for n, c in all_ids.items() if c > 1]
    shared_labels = [lab for lab, owners in label_owner.items() if len(owners) > 1]
    report["cross_set"] = {"duplicate_ids": len(dup_ids), "labels_shared_between_sets": len(shared_labels),
                           "total_images": sum(all_ids.values())}
    if dup_ids:
        fatal.append(f"id trùng giữa các bộ: {dup_ids[:5]}")
    report["ok"] = not fatal
    report["problems"] = fatal
    Path(a.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, r in report["sets"].items():
        print(f"{name}: {r['n']} ảnh ({r['unique_labels']} nhãn khác nhau), split {r['mathwriting_splits']} | "
              f"trùng y hệt {r['exact_label_overlap']} | trùng lỏng {r['loose_label_overlap']}")
    print("giữa các bộ:", report["cross_set"])
    print("KẾT LUẬN:", "đạt" if report["ok"] else "LỖI → " + "; ".join(fatal))
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()

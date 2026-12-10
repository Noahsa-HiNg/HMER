"""Bước 3: chọn ~4K mẫu MathWriting nhắm vào điểm yếu đã biết, theo THỐNG KÊ TẬP TRAIN CROHME.

Không dùng nhãn / lỗi trên tập test 2016/2019 để chọn (tránh "nhìn trộm" tập test).

Thứ tự ưu tiên:
  A. quota token hiếm: token có tần suất train < --rare-max-count được đảm bảo xuất hiện trong
     ít nhất --quota-rare mẫu đã chọn (xét từ token hiếm nhất);
  B. quota cặp dễ nhầm (hoa/thường, ký hiệu giống hình – từ phân tích lỗi): --quota-confusable;
  C. lấp đầy: bốc thăm có trọng số, trọng số mẫu = Σ_token 1/sqrt(tần_suất_train + 20) × ưu tiên độ dài.
Ưu tiên độ dài 11–50 token (nhóm chiếm ~70 % lỗi), ngoài khoảng × --len-off-weight.
Mỗi nhãn y hệt nhau lấy tối đa --max-per-label mẫu. Xuất danh sách CÓ THỨ TỰ (dư một phần
dự phòng) để bước render lấy lần lượt tới khi đủ --total ảnh hợp lệ.

  python -I scripts/mathwriting/mw_select.py --candidates data/mathwriting_work/candidates.jsonl \
      --crohme ../data/crohme --out data/mathwriting_work/selected.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path

CONFUSABLE = ["X", "x", "C", "c", "P", "p", "Y", "y", "S", "s", "V", "v", "o", "0", "z", "2", "|", "1", "r",
              "\\gamma", "n", "m", ".", ",", "]", ")", "\\ldots", "\\cdots"]


def max_letter_run(toks: list[str]) -> int:
    best = cur = 0
    for t in toks:
        if len(t) == 1 and t.isalpha():
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates", required=True)
    p.add_argument("--crohme", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--total", type=int, default=4000, help="số ảnh cần có sau khi render")
    p.add_argument("--reserve", type=float, default=0.25, help="chọn dư (tỉ lệ) để bù mẫu render hỏng")
    p.add_argument("--rare-max-count", type=int, default=150)
    p.add_argument("--quota-rare", type=int, default=100)
    p.add_argument("--quota-confusable", type=int, default=60)
    p.add_argument("--len-min", type=int, default=5)
    p.add_argument("--len-max", type=int, default=70)
    p.add_argument("--len-pref", type=int, nargs=2, default=[11, 50])
    p.add_argument("--len-off-weight", type=float, default=0.3)
    p.add_argument("--max-letter-run", type=int, default=4, help="bỏ nhãn có chuỗi chữ cái liền nhau dài hơn")
    p.add_argument("--max-per-label", type=int, default=2)
    p.add_argument("--seed", type=int, default=2024)
    args = p.parse_args(argv)
    rnd = random.Random(args.seed)

    # tần suất token train CROHME (số lần xuất hiện)
    freq: collections.Counter = collections.Counter()
    for line in (Path(args.crohme) / "train" / "caption.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        freq.update(parts[1:])

    cands = []
    for line in open(args.candidates, encoding="utf-8"):
        r = json.loads(line)
        toks = r["tokens"].split()
        if not (args.len_min <= len(toks) <= args.len_max):
            continue
        if max_letter_run(toks) > args.max_letter_run:
            continue
        r["toks"] = toks
        r["set"] = set(toks)
        lo, hi = args.len_pref
        r["lw"] = 1.0 if lo <= len(toks) <= hi else args.len_off_weight
        cands.append(r)
    rnd.shuffle(cands)
    print(f"ứng viên sau lọc độ dài/chuỗi chữ: {len(cands)}")

    n_target = int(round(args.total * (1 + args.reserve)))
    chosen: list[dict] = []
    chosen_ids: set[str] = set()
    per_label: collections.Counter = collections.Counter()
    have: collections.Counter = collections.Counter()  # số mẫu đã chọn chứa token t

    def take(r: dict, why: str) -> bool:
        if r["id"] in chosen_ids or per_label[r["tokens"]] >= args.max_per_label or len(chosen) >= n_target:
            return False
        r["why"] = why
        chosen.append(r)
        chosen_ids.add(r["id"])
        per_label[r["tokens"]] += 1
        have.update(r["set"])
        return True

    vocab_tokens = set(t for r in cands for t in r["set"]) | set(freq)
    rare = sorted([t for t in vocab_tokens if freq.get(t, 0) < args.rare_max_count], key=lambda t: freq.get(t, 0))
    by_tok: dict[str, list[dict]] = collections.defaultdict(list)
    for r in cands:
        for t in r["set"]:
            by_tok[t].append(r)
    for t in by_tok:  # ưu tiên mẫu đúng khoảng độ dài
        by_tok[t].sort(key=lambda r: -r["lw"])

    def fill_quota(tokens: list[str], quota: int, tag: str) -> None:
        for t in tokens:
            for r in by_tok.get(t, []):
                if have[t] >= quota:
                    break
                take(r, f"{tag}:{t}")

    fill_quota(rare, args.quota_rare, "rare")
    n_a = len(chosen)
    conf = sorted(CONFUSABLE, key=lambda t: freq.get(t, 0))
    fill_quota(conf, args.quota_confusable, "confusable")
    n_b = len(chosen)

    # lấp đầy có trọng số (Efraimidis–Spirakis: khoá = u^(1/w), lấy khoá lớn nhất)
    def weight(r: dict) -> float:
        return r["lw"] * sum(1.0 / math.sqrt(freq.get(t, 0) + 20.0) for t in r["set"])

    rest = [r for r in cands if r["id"] not in chosen_ids]
    keyed = sorted(rest, key=lambda r: -(rnd.random() ** (1.0 / max(weight(r), 1e-9))))
    for r in keyed:
        if len(chosen) >= n_target:
            break
        take(r, "fill")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fo:
        for k, r in enumerate(chosen):
            fo.write(json.dumps({"rank": k, "id": r["id"], "tokens": r["tokens"], "len": len(r["toks"]),
                                 "why": r["why"]}, ensure_ascii=False) + "\n")
    (out.parent / "selected_ids.txt").write_text("\n".join(r["id"] for r in chosen) + "\n", encoding="utf-8")

    # thống kê: token mục tiêu – tần suất train CROHME và số lần thêm (trong --total mẫu đầu)
    head = chosen[: args.total]
    added: collections.Counter = collections.Counter()
    for r in head:
        added.update(r["toks"])
    lens = collections.Counter("<=10" if len(r["toks"]) <= 10 else "11-20" if len(r["toks"]) <= 20
                               else "21-50" if len(r["toks"]) <= 50 else ">50" for r in head)
    stats = {
        "n_selected_with_reserve": len(chosen), "phase_A_rare": n_a, "phase_B_confusable": n_b - n_a,
        "phase_C_fill": len(chosen) - n_b, "length_buckets_first_total": dict(lens),
        "rare_tokens": {t: {"crohme_train": freq.get(t, 0), "added_occurrences": added.get(t, 0),
                            "added_samples": sum(t in r["set"] for r in head)} for t in rare},
        "confusable_tokens": {t: {"crohme_train": freq.get(t, 0), "added_occurrences": added.get(t, 0)}
                              for t in conf},
        "args": vars(args),
    }
    (out.parent / "selection_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("rare_tokens", "confusable_tokens", "args")},
                     ensure_ascii=False))
    print("token hiếm (train → thêm số mẫu):",
          ", ".join(f"{t} {v['crohme_train']}→+{v['added_samples']}" for t, v in stats["rare_tokens"].items()))


if __name__ == "__main__":
    main()

"""Chọn THÊM mẫu MathWriting (đợt 2, mặc định 2.000 ảnh) nhắm vào lỗi của mô hình trên val CROHME 2014.

Khác `mw_select.py` (đợt 1, chọn theo thống kê tập train): đợt này dùng file dự đoán từng mẫu của
checkpoint tốt nhất trên **val CROHME 2014** để biết mô hình đang yếu ở đâu. Không bao giờ dùng dự đoán
trên 2016/2019 (đó là tập test sạch): script từ chối file dự đoán có tên mẫu không thuộc split 2014.

Ba nhóm điểm yếu đo được trên val 2014 → ba thành phần trọng số của mỗi ứng viên:
  1. cấu trúc: lỗi chủ yếu là thiếu/thừa `{ } _ ^` → ưu tiên mẫu nhiều chỉ số trên/dưới và phân số;
  2. độ dài: nhóm 21–50 token đúng ~58 % → ưu tiên 21–70 token, giảm 11–20, bỏ ≤ 10;
  3. token hay sai: tỉ lệ token bị thay/xoá trong alignment (nhãn ↔ dự đoán) trên val 2014.
Trọng số = w_len × (1 + a·min(#chỉ số, 6) + b·min(#\\frac, 3)) × (1 + min(Σ tỉ lệ sai các token, 2)).
Bốc thăm có trọng số không hoàn lại (Efraimidis–Spirakis), mỗi nhãn tối đa 1 mẫu.

Loại: id và nhãn đã có trong các bộ đã render (--exclude-data, ví dụ mathwriting_4k), nhãn trùng
nhãn test CROHME 2014/2016/2019 (kiểm lại dù candidates đã loại), chuỗi chữ cái liền nhau > 4.
Xuất danh sách CÓ THỨ TỰ, dư --reserve để bước render lấy lần lượt tới khi đủ --total ảnh hợp lệ.

  python -I scripts/mathwriting/mw_select_more.py --candidates ../data/mathwriting_work/candidates.jsonl \
      --crohme ../data/crohme --val-pred ../outputs/modal/m1_mw4k/final_eval/pred_2014.csv \
      --exclude-data ../data/mathwriting_4k --out ../data/mathwriting_work_2k/selected.jsonl
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import sys
from pathlib import Path

STRUCT_TOKENS = ("{", "}", "^", "_")


def align(a: list[str], b: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Alignment Levenshtein giữa nhãn a và dự đoán b → các phép (sub/del/ins, token nhãn, token đoán)."""
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                ops.append(("sub", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", a[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, b[j - 1]))
            j -= 1
    return ops


def read_captions(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            out[parts[0]] = " ".join(parts[1:])
    return out


def val_token_error(pred_csv: Path, val_names: set[str], min_samples: int) -> tuple[dict[str, float], dict]:
    """Tỉ lệ sai theo token trên val 2014: (số lần token bị thay/xoá) / (số lần xuất hiện trong nhãn)."""
    rows = list(csv.DictReader(pred_csv.open(encoding="utf-8")))
    bad = [r["name"] for r in rows if r["name"] not in val_names]
    if bad:
        raise SystemExit(f"file dự đoán có {len(bad)} mẫu không thuộc val CROHME 2014 (ví dụ {bad[:3]}) → từ chối")
    freq, samples, err = collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        a = r["label"].split()
        freq.update(a)
        samples.update(set(a))
        if r["correct"] != "1":
            for op, ta, _ in align(a, r["pred"].split()):
                if op in ("sub", "del"):
                    err[ta] += 1
    rate = {t: err[t] / freq[t] for t in freq if samples[t] >= min_samples and t not in STRUCT_TOKENS}
    info = {"n_val": len(rows), "n_wrong": sum(r["correct"] != "1" for r in rows)}
    return rate, info


def max_letter_run(toks: list[str]) -> int:
    best = cur = 0
    for t in toks:
        if len(t) == 1 and t.isalpha():
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def bucket(n: int) -> str:
    return "<=10" if n <= 10 else "11-20" if n <= 20 else "21-50" if n <= 50 else ">50"


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates", required=True)
    p.add_argument("--crohme", required=True, help="thư mục data/crohme (train, 2014, 2016, 2019)")
    p.add_argument("--val-pred", required=True, help="pred_2014.csv của checkpoint tốt nhất (CHỈ val 2014)")
    p.add_argument("--exclude-data", nargs="*", default=[], help="các bộ MathWriting đã render (loại id + nhãn)")
    p.add_argument("--out", required=True)
    p.add_argument("--total", type=int, default=2000, help="số ảnh cần có sau khi render")
    p.add_argument("--reserve", type=float, default=0.5, help="chọn dư (mẫu dài/nhiều tầng hay bị loại khi render)")
    p.add_argument("--len-min", type=int, default=11)
    p.add_argument("--len-max", type=int, default=70)
    p.add_argument("--len-short-weight", type=float, default=0.4, help="trọng số cho 11–20 token (21–70: 1,0)")
    p.add_argument("--script-weight", type=float, default=0.2, help="a: mỗi chỉ số trên/dưới (tối đa 6)")
    p.add_argument("--frac-weight", type=float, default=0.1, help="b: mỗi \\frac (tối đa 3)")
    p.add_argument("--tok-err-min", type=float, default=0.15, help="chỉ tính token có tỉ lệ sai ≥ ngưỡng")
    p.add_argument("--tok-min-samples", type=int, default=5)
    p.add_argument("--max-letter-run", type=int, default=4)
    p.add_argument("--seed", type=int, default=2025)
    args = p.parse_args(argv)
    rnd = random.Random(args.seed)
    crohme = Path(args.crohme)

    val_caps = read_captions(crohme / "2014" / "caption.txt")
    tok_rate, val_info = val_token_error(Path(args.val_pred), set(val_caps), args.tok_min_samples)
    hot = {t: r for t, r in tok_rate.items() if r >= args.tok_err_min}
    test_labels = set()
    for s in ("2014", "2016", "2019"):
        test_labels.update(read_captions(crohme / s / "caption.txt").values())

    ex_ids, ex_labels = set(), set()
    for d in args.exclude_data:
        for name, lab in read_captions(Path(d) / "caption.txt").items():
            ex_ids.add(name[3:] if name.startswith("mw_") else name)
            ex_labels.add(lab)

    cands, skipped = [], collections.Counter()
    for line in open(args.candidates, encoding="utf-8"):
        r = json.loads(line)
        toks = r["tokens"].split()
        if r["id"] in ex_ids:
            skipped["id_da_co"] += 1
            continue
        if r["tokens"] in ex_labels:
            skipped["nhan_da_co"] += 1
            continue
        if r["tokens"] in test_labels:
            skipped["nhan_test"] += 1
            continue
        if not (args.len_min <= len(toks) <= args.len_max):
            skipped["do_dai"] += 1
            continue
        if max_letter_run(toks) > args.max_letter_run:
            skipped["chuoi_chu"] += 1
            continue
        n_scr = toks.count("^") + toks.count("_")
        n_frac = toks.count("\\frac")
        w_len = args.len_short_weight if len(toks) <= 20 else 1.0
        w_struct = 1.0 + args.script_weight * min(n_scr, 6) + args.frac_weight * min(n_frac, 3)
        w_tok = 1.0 + min(sum(hot.get(t, 0.0) for t in set(toks)), 2.0)
        r.update(toks=toks, n_scr=n_scr, n_frac=n_frac, w=w_len * w_struct * w_tok)
        cands.append(r)
    print(f"ứng viên hợp lệ: {len(cands)} | bỏ: {dict(skipped)}")

    # Efraimidis–Spirakis: khoá = u^(1/w), lấy khoá lớn nhất → bốc thăm có trọng số không hoàn lại
    keyed = sorted(cands, key=lambda r: -(rnd.random() ** (1.0 / r["w"])))
    n_target = int(round(args.total * (1 + args.reserve)))
    chosen, seen_labels = [], set()
    for r in keyed:
        if len(chosen) >= n_target:
            break
        if r["tokens"] in seen_labels:
            continue
        seen_labels.add(r["tokens"])
        chosen.append(r)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fo:
        for k, r in enumerate(chosen):
            why = f"val2014:scr{r['n_scr']}_frac{r['n_frac']}_w{r['w']:.2f}"
            fo.write(json.dumps({"rank": k, "id": r["id"], "tokens": r["tokens"], "len": len(r["toks"]),
                                 "why": why}, ensure_ascii=False) + "\n")
    (out.parent / "selected_ids.txt").write_text("\n".join(r["id"] for r in chosen) + "\n", encoding="utf-8")

    # thống kê trên --total mẫu đầu (gần đúng bộ sẽ render) so với toàn bộ ứng viên hợp lệ
    def describe(rs: list[dict]) -> dict:
        n = max(len(rs), 1)
        occ = collections.Counter(t for r in rs for t in r["toks"])
        return {
            "n": len(rs),
            "len_buckets": dict(collections.Counter(bucket(len(r["toks"])) for r in rs)),
            "mean_len": round(sum(len(r["toks"]) for r in rs) / n, 1),
            "share_scripts_ge3": round(sum(r["n_scr"] >= 3 for r in rs) / n, 3),
            "share_frac_ge1": round(sum(r["n_frac"] >= 1 for r in rs) / n, 3),
            "hot_token_occurrences": {t: occ.get(t, 0) for t in sorted(hot, key=lambda t: -hot[t])},
        }

    stats = {"val": val_info, "hot_tokens_val2014": {t: round(v, 3) for t, v in sorted(hot.items(), key=lambda x: -x[1])},
             "selected_first_total": describe(chosen[: args.total]), "pool": describe(cands),
             "n_selected_with_reserve": len(chosen), "skipped": dict(skipped), "args": vars(args)}
    (out.parent / "selection_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("val", "n_selected_with_reserve")}, ensure_ascii=False))
    for k in ("selected_first_total", "pool"):
        s = stats[k]
        print(k, {kk: s[kk] for kk in ("n", "len_buckets", "mean_len", "share_scripts_ge3", "share_frac_ge1")})
    print("token hay sai (val 2014) → số lần xuất hiện trong", args.total, "mẫu đầu:",
          ", ".join(f"{t} {stats['hot_tokens_val2014'][t]:.2f}→{c}"
                    for t, c in stats["selected_first_total"]["hot_token_occurrences"].items()))


if __name__ == "__main__":
    main()

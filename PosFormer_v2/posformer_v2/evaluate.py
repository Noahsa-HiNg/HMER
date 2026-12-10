"""Đánh giá checkpoint trên CROHME 2014/2016/2019 bằng AJS (beam 10), ghi file dự đoán từng mẫu.

  python -m posformer_v2.evaluate --ckpt outputs/m1/best.pt --sets 2014 2016 2019 --out outputs/m1/eval
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .checkpoint import load
from .config import set_by_path
from .dataio import PosForest, Vocab, load_split
from .engine import make_eval_loader, resolve_device, resolve_split_dir, run_evaluation, setup_backends, write_rows_csv
from .model import build_model


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Đánh giá PosFormer_v2")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--sets", nargs="+", default=["2014", "2016", "2019"])
    p.add_argument("--out", required=True)
    p.add_argument("--data-root", dest="data_root")
    p.add_argument("--decode", choices=["ajs", "greedy"], default="ajs")
    p.add_argument("--beam", type=int)
    p.add_argument("--device")
    p.add_argument("--precision", choices=["fp32", "tf32", "bf16", "fp16"])
    p.add_argument("--no-cache", action="store_true", help="giải mã chạy lại toàn bộ tiền tố (như mã gốc)")
    args = p.parse_args(argv)

    ck = load(args.ckpt)
    cfg = ck["config"]
    if args.data_root:
        set_by_path(cfg, "data.root", args.data_root)
    if args.beam:
        set_by_path(cfg, "eval.beam_size", args.beam)
    if args.precision:
        set_by_path(cfg, "train.precision", args.precision)
    if args.no_cache:
        set_by_path(cfg, "eval.use_cache", False)
    device = resolve_device(args.device or cfg.get("device"))
    setup_backends(cfg["train"].get("precision", "fp32"))
    vocab = Vocab(cfg["data"]["dictionary"])
    pf = PosForest(vocab)
    model = build_model(cfg, vocab).to(device)
    model.load_state_dict(ck["model"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"ckpt": str(args.ckpt), "epoch": ck.get("epoch") or ck.get("state", {}).get("epoch"), "sets": {}}
    for name in args.sets:
        samples = load_split(resolve_split_dir(cfg["data"]["root"], name), source=name)
        loader = make_eval_loader(cfg, samples, vocab, pf)
        summ, rows = run_evaluation(model, loader, vocab, cfg, device, decode=args.decode)
        write_rows_csv(rows, out / f"pred_{Path(name).name}.csv")
        report["sets"][name] = summ
        print(f"[{name}] n={summ['n']} ExpRate {summ['exprate']:.2f} ≤1 {summ['le1']:.2f} ≤2 {summ['le2']:.2f} "
              f"≤3 {summ['le3']:.2f} TER {summ['token_error_rate']:.2f} ({summ['seconds']:.0f}s)", flush=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

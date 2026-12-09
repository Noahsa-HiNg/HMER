"""Đo tốc độ từng phần trên GPU để tìm nút thắt (chạy trên Kaggle).

    python scripts/profile_speed.py --config configs/bttr.yaml [data.root=...]

Đo: (1) chỉ đọc dữ liệu, (2) bước train (fwd+bwd+SGD) với các tổ hợp cudnn.benchmark × AMP,
(3) greedy decoding trên tập val. Ngoại suy ra thời gian 1 epoch / 1 lần validation.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data import Vocab, build_dataloader, set_epoch, to_bi_tgt_out  # noqa: E402
from src.decoding import approximate_joint_search, greedy_decode  # noqa: E402
from src.losses import bidirectional_ce_loss  # noqa: E402
from src.models import CoMER  # noqa: E402


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def summarize(name: str, ts: list[float], total_batches: int) -> None:
    ts = ts[5:] if len(ts) > 10 else ts  # bỏ vài batch khởi động
    mean = statistics.mean(ts)
    print(f"{name:42s} mean {mean * 1000:7.1f} ms  p50 {statistics.median(ts) * 1000:7.1f}  "
          f"max {max(ts) * 1000:8.1f}  → ×{total_batches} = {mean * total_batches / 60:6.1f} phút", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-train", type=int, default=150)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--n-val-ajs", type=int, default=10)
    ap.add_argument("--with-benchmark", action="store_true", help="đo cả cudnn.benchmark=True (rất chậm)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "torch", torch.__version__)
    vocab = Vocab(cfg["data"]["dict_path"])
    train_loader = build_dataloader(cfg["data"], cfg["data"]["train_split"], vocab, True, cfg["seed"])
    val_loader = build_dataloader(cfg["data"], cfg["data"]["val_split"], vocab, False, cfg["seed"])
    n_train, n_val = len(train_loader), len(val_loader)

    # (1) Chỉ đọc dữ liệu
    set_epoch(train_loader, 0, cfg["seed"])
    t = time.time()
    batches = []
    for i, b in enumerate(train_loader):
        batches.append(b)
        if len(batches) == args.n_train:
            break
    print(f"(1) đọc {len(batches)} batch train: {time.time() - t:.1f}s (gồm khởi tạo worker)", flush=True)

    torch.manual_seed(0)
    model = CoMER.from_config(cfg["model"], len(vocab), Vocab.PAD_IDX).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.9, weight_decay=1e-4)

    # (2) Bước train trên cùng các batch đã đọc sẵn (loại trừ thời gian dữ liệu)
    for bench in ((False, True) if args.with_benchmark else (False,)):
        for amp in (True, False):
            torch.backends.cudnn.benchmark = bench
            scaler = torch.amp.GradScaler("cuda", enabled=amp and dev.type == "cuda")
            model.train()
            ts = []
            for b in batches:
                sync()
                t0 = time.time()
                b = b.to(dev)
                tgt, out = to_bi_tgt_out(b.indices, dev)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
                    logits = model(b.imgs, b.mask, tgt)
                loss = bidirectional_ce_loss(logits, out, Vocab.PAD_IDX)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sync()
                ts.append(time.time() - t0)
            summarize(f"(2) train step benchmark={bench} amp={amp}", ts, n_train)
    torch.backends.cudnn.benchmark = False
    if dev.type == "cuda":
        print(f"    max mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

    # (3) Greedy decoding trên val (mô hình gần như chưa train → thường chạy đủ max_len bước)
    model.eval()
    ts, steps = [], []
    for i, b in enumerate(val_loader):
        if i == args.n_val:
            break
        b = b.to(dev)
        sync()
        t0 = time.time()
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            preds = greedy_decode(model, b.imgs, b.mask, cfg["eval"]["max_len"])
        sync()
        ts.append(time.time() - t0)
        steps.append(max(len(p) for p in preds) + 1)
    summarize("(3) greedy decode / batch val", ts, n_val)
    print(f"    so buoc giai ma trung binh {statistics.mean(steps):.0f} (toi da {cfg['eval']['max_len']})")

    # (4) Approximate joint search (beam 10, hai chiều) — cách validation của paper, fp32
    ts, lens = [], []
    for i, b in enumerate(val_loader):
        if i == args.n_val_ajs:
            break
        b = b.to(dev)
        sync()
        t0 = time.time()
        hyps = approximate_joint_search(model, b.imgs, b.mask, cfg["eval"]["beam_size"],
                                        cfg["eval"]["max_len"], cfg["eval"]["alpha"])
        sync()
        ts.append(time.time() - t0)
        lens.append(statistics.mean(len(h.seq) for h in hyps))
    summarize("(4) joint search (beam) / batch val", ts, n_val)
    print(f"    do dai du doan trung binh {statistics.mean(lens):.0f}")


if __name__ == "__main__":
    main()

"""Đo tốc độ train / đánh giá để chọn GPU + precision TRƯỚC khi train thật (tiết kiệm credit).

  python -m posformer_v2.bench --config configs/posformer_v2.yaml --data-root ../data/crohme \
      --extra ../data/mathwriting_4k --precisions fp32,tf32,bf16 --steps 150

Với mỗi precision: khởi tạo mô hình ngẫu nhiên (cùng seed), chạy `--warmup` bước rồi đo `--steps`
bước train thật (đúng loader + augmentation + loss + SGD như train.py), sau đó đo AJS (beam như
config) trên một tập con ngẫu nhiên của tập val. In ra ms/bước, thời gian chờ dữ liệu, bộ nhớ đỉnh,
giây/ảnh AJS và ước lượng phút/epoch, giờ cho cả lịch train.

Lưu ý: mô hình ngẫu nhiên hiếm khi sinh <eos> nên AJS chạy tới `--eval-max-len` bước → thời gian
đánh giá đo được là CẬN TRÊN (mô hình đã train dừng ở độ dài nhãn, trung vị CROHME ≈ 15 token).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import add_config_args, build_config
from .dataio import PosForest, Vocab, load_split
from .engine import (autocast_ctx, load_train_samples, make_eval_loader, make_train_loader, resolve_device,
                     resolve_split_dir, run_evaluation, seed_everything, setup_backends)
from .losses import posformer_loss
from .model import build_model
from .train import eval_due


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def bench_train(cfg: dict[str, Any], model: torch.nn.Module, loader, ds, sampler, device: torch.device,
                precision: str, warmup: int, steps: int) -> dict[str, float]:
    """ms/bước train (trung bình trên `steps` bước sau warmup, đồng hồ tường, gồm cả chờ dữ liệu)."""
    o, lw = cfg["optim"], cfg["loss"]
    opt = torch.optim.SGD(model.parameters(), lr=float(o["lr"]), momentum=float(o["momentum"]),
                          weight_decay=float(o["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda") if (precision == "fp16" and device.type == "cuda") else None
    model.train()
    # cùng epoch → cùng thứ tự batch cho mọi precision (so sánh công bằng)
    sampler.set_epoch(0)
    ds.set_epoch(0)
    it = iter(loader)
    wait, t_start = 0.0, 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(warmup + steps):
        if step == warmup:
            _sync(device)
            t_start, wait = time.perf_counter(), 0.0
        t0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        wait += time.perf_counter() - t0
        batch = batch.to(device, non_blocking=True)
        with autocast_ctx(precision, device):
            out_hat, layer_hat, pos_hat = model(batch.imgs, batch.mask, batch.tgt, batch.pf_in)
        loss = posformer_loss(out_hat, batch.out, layer_hat, batch.layer_t, pos_hat, batch.pos_t,
                              lw["layer_weight"], lw["pos_weight"], lw["normalize"])["loss"]
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
    _sync(device)
    total = time.perf_counter() - t_start
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan")
    return {"ms_per_step": 1000 * total / steps, "data_wait_ms": 1000 * wait / steps, "peak_mem_gib": peak,
            "last_loss": float(loss.detach())}


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Đo tốc độ train/đánh giá PosFormer_v2")
    add_config_args(p)
    p.add_argument("--precisions", default="fp32,tf32,bf16", help="danh sách, phân tách bằng dấu phẩy")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--eval-samples", type=int, default=48, help="số ảnh val (ngẫu nhiên) để đo AJS")
    p.add_argument("--eval-max-len", type=int, default=40)
    p.add_argument("--limit-train", type=int, default=0, help="debug: chỉ nạp N mẫu train")
    p.add_argument("--json", dest="json_out", help="ghi kết quả ra file JSON")
    args = p.parse_args(argv)
    cfg = build_config(args)
    device = resolve_device(cfg.get("device"))
    seed_everything(int(cfg["seed"]))

    vocab = Vocab(cfg["data"]["dictionary"])
    pf = PosForest(vocab)
    t0 = time.time()
    train_samples = load_train_samples(cfg)
    if args.limit_train:
        train_samples = train_samples[: args.limit_train]
    val_samples = load_split(resolve_split_dir(cfg["data"]["root"], cfg["data"]["val_set"]), source="val")
    loader, ds, sampler, skipped = make_train_loader(cfg, train_samples, vocab, pf)
    rng = np.random.default_rng(0)
    sub = [val_samples[i] for i in sorted(rng.choice(len(val_samples), min(args.eval_samples, len(val_samples)),
                                                     replace=False))]
    ecfg = copy.deepcopy(cfg)
    ecfg["eval"]["max_len"] = args.eval_max_len
    val_loader = make_eval_loader(ecfg, sub, vocab, pf)
    epochs = int(cfg["train"]["epochs"])
    n_evals = sum(eval_due(cfg, e, epochs) for e in range(epochs))
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    print(f"[bench] {dev_name} | train {len(train_samples)} mẫu → {len(ds)} batch/epoch (bỏ {len(skipped)}) | "
          f"val {len(val_samples)} | nạp dữ liệu {time.time() - t0:.0f}s | {epochs} epoch, {n_evals} lần val",
          flush=True)

    results = []
    for prec in [s.strip() for s in args.precisions.split(",") if s.strip()]:
        setup_backends(prec, False)
        torch.manual_seed(int(cfg["seed"]))
        model = build_model(cfg, vocab).to(device)
        r: dict[str, Any] = {"precision": prec, "device": dev_name}
        r.update(bench_train(cfg, model, loader, ds, sampler, device, prec, args.warmup, args.steps))
        ecfg["train"]["precision"] = prec
        summ, _ = run_evaluation(model, val_loader, vocab, ecfg, device, decode=ecfg["eval"]["decode"],
                                 with_loss=False)
        r["eval_sec_per_img"] = summ["seconds"] / len(sub)
        r["epoch_min"] = r["ms_per_step"] * len(ds) / 60000
        r["eval_min_upper"] = r["eval_sec_per_img"] * len(val_samples) / 60
        r["total_hours_upper"] = (epochs * r["epoch_min"] + n_evals * r["eval_min_upper"]) / 60
        results.append(r)
        print(f"[bench] {prec:5s}: {r['ms_per_step']:.1f} ms/bước (chờ dữ liệu {r['data_wait_ms']:.1f}) | "
              f"đỉnh {r['peak_mem_gib']:.2f} GiB | epoch ≈ {r['epoch_min']:.1f} phút | AJS {r['eval_sec_per_img']:.3f} "
              f"s/ảnh → val ≤ {r['eval_min_upper']:.1f} phút | cả lịch ≤ {r['total_hours_upper']:.1f} h", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

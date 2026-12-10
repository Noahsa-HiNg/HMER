"""Huấn luyện PosFormer_v2 (PyTorch thuần, chạy được ở local / Modal / Kaggle).

  python -m posformer_v2.train --config configs/posformer_v2.yaml --out outputs/m1 [--resume auto]

Checkpoint (trong --out):
  last.pt          mỗi epoch, đủ để resume (model, optimizer, lịch LR, epoch, RNG, cấu hình, danh sách mẫu)
  best.pt          trọng số tốt nhất theo ExpRate AJS (beam 10) trên tập val (CROHME 2014)
  snap_epXXX.pt    bản chụp đầy đủ mỗi `train.snapshot_every` epoch
  log.csv, preds/val_epXXX.csv, best_val_predictions.csv, config.yaml

Nhiều GPU trên một máy (Kaggle 2 × T4): `torchrun --standalone --nproc_per_node 2 -m posformer_v2.train ...`
– mỗi batch 8 ảnh được chia cho các GPU, phép toán giữ như 1 GPU (xem distributed.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

from . import __version__
from .checkpoint import capture_rng, load, restore_rng, save_atomic
from .config import add_config_args, build_config, dump_config
from .distributed import (DistCtx, all_reduce_sum, broadcast_flag, cleanup, convert_sync_bn, init_distributed,
                          prepare_step, sync_buffers, wrap_model)
from .dataio import PosForest, Vocab, load_split
from .engine import (autocast_ctx, make_eval_loader, make_train_loader, load_train_samples, resolve_device,
                     resolve_split_dir, run_evaluation, seed_everything, setup_backends, write_rows_csv)
from .losses import posformer_loss
from .model import build_model


class LRPolicy:
    """Lịch LR.
    - multistep (mặc định v2): lr = base × gamma^(số mốc đã qua), có warmup tuyến tính tuỳ chọn;
      tính trực tiếp từ (epoch, bước) nên resume / đổi máy không lệch.
    - plateau (mã gốc): ReduceLROnPlateau(mode=max, factor, patience = patience_epoch // val_every)
      theo ExpRate validation.
    """

    def __init__(self, cfg: dict[str, Any], optimizer: torch.optim.Optimizer) -> None:
        s = cfg["sched"]
        self.name = s.get("name", "multistep")
        self.base = float(cfg["optim"]["lr"])
        self.gamma = float(s.get("gamma", 0.25))
        self.milestones = sorted(int(m) for m in s.get("milestones", []))
        self.warmup = float(s.get("warmup_epochs", 0))
        self.opt = optimizer
        self.plateau = None
        if self.name == "plateau":
            every = int(cfg["eval"]["every_n_epochs"])
            self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=self.gamma, patience=int(s.get("plateau_patience", 20)) // every)
        elif self.name != "multistep":
            raise ValueError(f"sched.name không hợp lệ: {self.name}")

    def _set(self, lr: float) -> None:
        for g in self.opt.param_groups:
            g["lr"] = lr

    def at_step(self, epoch: int, it: int, n_iters: int) -> float:
        if self.name == "plateau":
            return self.opt.param_groups[0]["lr"]
        lr = self.base * self.gamma ** sum(epoch >= m for m in self.milestones)
        if self.warmup > 0:
            prog = epoch + it / max(n_iters, 1)
            if prog < self.warmup:
                lr *= max(prog / self.warmup, 1e-3)
        self._set(lr)
        return lr

    def after_eval(self, metric: float) -> None:
        if self.plateau is not None:
            self.plateau.step(metric)

    def state_dict(self) -> dict[str, Any]:
        return {"plateau": self.plateau.state_dict() if self.plateau is not None else None}

    def load_state_dict(self, st: dict[str, Any]) -> None:
        if self.plateau is not None and st.get("plateau") is not None:
            self.plateau.load_state_dict(st["plateau"])


def eval_due(cfg: dict[str, Any], epoch: int, epochs: int) -> bool:
    """epoch tính từ 0; đánh giá sau epoch (epoch+1) nếu chia hết cho every_n_epochs, hoặc epoch cuối."""
    e = cfg["eval"]
    n = epoch + 1
    if n < int(e.get("start_epoch", 1)):
        return False
    return n % int(e["every_n_epochs"]) == 0 or n == epochs


def append_csv(path: Path, row: dict[str, Any]) -> None:
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def run(cfg: dict[str, Any], on_epoch_end: Callable[[int], None] | None = None) -> dict[str, Any]:
    """Vòng lặp train. `on_epoch_end(epoch)` được gọi sau khi đã ghi last.pt / best.pt / log.csv
    (Modal dùng để commit Volume ngay → bị preempt cũng không mất epoch đã xong)."""
    ctx = init_distributed(cfg.get("device"))
    try:
        return _run(cfg, ctx, on_epoch_end)
    finally:
        cleanup(ctx)


def _run(cfg: dict[str, Any], ctx: DistCtx, on_epoch_end: Callable[[int], None] | None) -> dict[str, Any]:
    main = ctx.is_main
    say = print if main else (lambda *a, **k: None)  # chỉ tiến trình chính in / ghi file
    out_dir = Path(cfg["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = cfg["train"]
    precision = tr.get("precision", "fp32")
    if ctx.enabled:
        device = torch.device("cuda", ctx.local_rank) if (torch.cuda.is_available() and cfg.get("device") != "cpu") \
            else torch.device("cpu")
    else:
        device = resolve_device(cfg.get("device"))
    setup_backends(precision, bool(tr.get("deterministic", False)))
    seed_everything(int(cfg["seed"]))

    vocab = Vocab(cfg["data"]["dictionary"])
    pf = PosForest(vocab)
    train_samples = load_train_samples(cfg)
    val_samples = load_split(resolve_split_dir(cfg["data"]["root"], cfg["data"]["val_set"]), source="val")
    if tr.get("limit_train_samples"):
        train_samples = train_samples[: int(tr["limit_train_samples"])]
    if tr.get("limit_val_samples"):
        val_samples = val_samples[: int(tr["limit_val_samples"])]
    train_loader, train_ds, sampler, skipped = make_train_loader(cfg, train_samples, vocab, pf, shard=ctx.shard)
    val_loader = make_eval_loader(cfg, val_samples, vocab, pf, subset=ctx.shard)
    say(f"[data] train {len(train_samples)} mẫu → {len(train_ds)} batch (bỏ {len(skipped)}: "
          f"{[train_samples[i].name for i in skipped][:5]}), val {len(val_samples)} mẫu", flush=True)

    model = convert_sync_bn(ctx, build_model(cfg, vocab), device).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    o = cfg["optim"]
    optimizer = torch.optim.SGD(model.parameters(), lr=float(o["lr"]), momentum=float(o["momentum"]),
                                weight_decay=float(o["weight_decay"]))
    lr_policy = LRPolicy(cfg, optimizer)
    scaler = torch.amp.GradScaler("cuda") if (precision == "fp16" and device.type == "cuda") else None

    st: dict[str, Any] = {"epoch": 0, "global_step": 0, "best": -1.0, "best_epoch": -1,
                          "best_greedy": -1.0, "history": []}
    resume = str(cfg.get("resume", "auto") or "none")
    ckpt_path = None
    if resume == "auto":
        if (out_dir / "last.pt").exists():
            ckpt_path = out_dir / "last.pt"
    elif resume.lower() not in ("none", "false", "no"):
        ckpt_path = Path(resume)
    init_from = cfg.get("init_from")
    if ckpt_path is not None:
        ck = load(ckpt_path)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        lr_policy.load_state_dict(ck.get("lr_policy", {}))
        if scaler is not None and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        for k in st:
            if k in ck.get("state", {}):
                st[k] = ck["state"][k]
        restore_rng(ck["rng"])
        say(f"[resume] từ {ckpt_path} → bắt đầu epoch {st['epoch'] + 1}", flush=True)
    elif init_from:
        # fine-tune: chỉ nạp trọng số (từ checkpoint CỦA CHÍNH TA, không phải pretrained bên ngoài)
        ck = load(init_from)
        model.load_state_dict(ck["model"])
        say(f"[init] nạp trọng số từ {init_from}", flush=True)
    if main:
        dump_config(cfg, out_dir / "config.yaml")
    net = wrap_model(ctx, model, device)  # forward train đi qua DDP; đánh giá / lưu dùng `model` gốc
    gpus = f" | {ctx.world} GPU (chia batch, SyncBatchNorm)" if ctx.enabled else ""
    say(f"[model] {n_params:,} tham số | device {device} | precision {precision}{gpus} | v{__version__}", flush=True)

    epochs = int(tr["epochs"])
    max_steps = tr.get("max_steps_per_epoch")
    time_limit = float(tr.get("time_limit_hours") or 0) * 3600
    t_start = time.time()
    lw = cfg["loss"]
    last_epoch_time = 0.0
    log_every = int(tr.get("log_every", 100))
    grad_clip = float(tr.get("grad_clip", 0) or 0)

    for epoch in range(int(st["epoch"]), epochs):
        stop = bool(time_limit and (time.time() - t_start) + 1.3 * last_epoch_time > time_limit)
        if broadcast_flag(ctx, stop):  # tiến trình chính quyết định, mọi GPU cùng dừng
            say(f"[stop] sắp hết giới hạn thời gian ({time_limit / 3600:.1f} h) → dừng, resume sau", flush=True)
            break
        t0 = time.time()
        if ctx.enabled:
            # dropout mỗi GPU một dòng ngẫu nhiên riêng, tái lập được khi resume
            torch.manual_seed(int(cfg["seed"]) * 1000003 + epoch * 101 + ctx.rank)
        net.train()
        sampler.set_epoch(epoch)
        train_ds.set_epoch(epoch)
        n_iters = len(train_ds) if not max_steps else min(len(train_ds), int(max_steps))
        # cộng dồn loss trên thiết bị (không .item() mỗi bước để khỏi đồng bộ GPU)
        sums = {k: torch.zeros((), device=device) for k in ("loss", "rec", "layer", "pos")}
        n_ok, n_bad = 0, 0
        check_finite = precision in ("bf16", "fp16")
        lr = optimizer.param_groups[0]["lr"]
        for it, batch in enumerate(train_loader):
            if it >= n_iters:
                break
            # nhiều GPU: pad theo cả batch; loss_scale = n_token GPU này × world / n_token cả batch
            batch, loss_scale, share = prepare_step(ctx, batch, device)
            lr = lr_policy.at_step(epoch, it, n_iters)
            with autocast_ctx(precision, device):
                out_hat, layer_hat, pos_hat = net(batch.imgs, batch.mask, batch.tgt, batch.pf_in)
            losses = posformer_loss(out_hat, batch.out, layer_hat, batch.layer_t, pos_hat, batch.pos_t,
                                    lw["layer_weight"], lw["pos_weight"], lw["normalize"])
            loss = losses["loss"] * loss_scale if ctx.enabled else losses["loss"]
            optimizer.zero_grad(set_to_none=True)
            if check_finite:
                bad = all_reduce_sum(ctx, (~torch.isfinite(losses["loss"].detach())).float())
                if bool(bad > 0):
                    n_bad += 1  # bỏ bước lỗi số (phòng bf16/fp16; fp32 như mã gốc không kiểm)
                    continue
            if scaler is not None:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            for k in sums:
                if k in losses:
                    # nhiều GPU: cộng phần đóng góp → sau all_reduce = loss trung bình của cả batch như 1 GPU
                    sums[k] += losses[k].detach() * share
            n_ok += 1
            st["global_step"] += 1
            if log_every and (it + 1) % log_every == 0:
                tot = all_reduce_sum(ctx, torch.stack([sums["loss"], sums["rec"]]))
                say(f"  ep {epoch + 1} it {it + 1}/{n_iters} loss {float(tot[0]) / n_ok:.4f} "
                    f"rec {float(tot[1]) / n_ok:.4f} lr {lr:.5f} {time.time() - t0:.0f}s", flush=True)
        train_time = time.time() - t0
        tot = all_reduce_sum(ctx, torch.stack([sums[k] for k in ("loss", "rec", "layer", "pos")]))
        avg = {k: float(tot[i]) / max(n_ok, 1) for i, k in enumerate(("loss", "rec", "layer", "pos"))}
        row: dict[str, Any] = {"epoch": epoch + 1, "lr": lr, "train_loss": avg["loss"], "train_rec": avg["rec"],
                               "train_layer": avg["layer"], "train_pos": avg["pos"], "bad_steps": n_bad,
                               "train_sec": round(train_time, 1)}

        # ---------------- validation
        best_now = False
        if eval_due(cfg, epoch, epochs):
            e = cfg["eval"]
            decode = e.get("decode", "ajs")
            if decode == "ajs" and (epoch + 1) < int(e.get("ajs_start_epoch", 0)):
                decode = "greedy"  # giai đoạn đầu: greedy cho rẻ, chỉ để theo dõi
            sync_buffers(ctx, model)
            summ, rows = run_evaluation(model, val_loader, vocab, cfg, device, decode=decode, ctx=ctx)
            if main:
                write_rows_csv(rows, out_dir / "preds" / f"val_ep{epoch + 1:03d}_{decode}.csv")
            row.update({"val_decode": decode, "val_loss": summ.get("val_loss"), "val_exprate": summ["exprate"],
                        "val_le1": summ["le1"], "val_le2": summ["le2"], "val_le3": summ["le3"],
                        "val_sec": round(summ["seconds"], 1)})
            say(f"[val] ep {epoch + 1} {decode}: ExpRate {summ['exprate']:.2f} ≤1 {summ['le1']:.2f} "
                  f"≤2 {summ['le2']:.2f} ≤3 {summ['le3']:.2f} val_loss {summ.get('val_loss', float('nan')):.4f} "
                  f"({summ['seconds']:.0f}s)", flush=True)
            if decode == "ajs":
                lr_policy.after_eval(summ["exprate"])
                if summ["exprate"] > st["best"]:
                    st["best"], st["best_epoch"], best_now = summ["exprate"], epoch + 1, True
                    if main:
                        save_atomic({"model": model.state_dict(), "config": cfg, "epoch": epoch + 1, "metrics": summ,
                                     "vocab": [vocab.idx2word[i] for i in range(len(vocab))], "version": __version__},
                                    out_dir / "best.pt")
                        write_rows_csv(rows, out_dir / "best_val_predictions.csv")
            elif summ["exprate"] > st["best_greedy"]:
                st["best_greedy"] = summ["exprate"]
                if main:
                    save_atomic({"model": model.state_dict(), "config": cfg, "epoch": epoch + 1, "metrics": summ,
                                 "version": __version__}, out_dir / "best_greedy.pt")
        row["best_exprate"] = st["best"]
        row["best_epoch"] = st["best_epoch"]
        st["history"].append(row)

        # ---------------- checkpoint (sau validation để lưu cả trạng thái plateau / best)
        st["epoch"] = epoch + 1
        last_epoch_time = time.time() - t0
        if not main:
            continue
        ck = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "lr_policy": lr_policy.state_dict(),
              "scaler": scaler.state_dict() if scaler is not None else None, "state": st, "rng": capture_rng(),
              "config": cfg, "train_names": [s.name for s in train_samples], "version": __version__}
        save_atomic(ck, out_dir / "last.pt")
        snap = int(tr.get("snapshot_every", 0) or 0)
        if snap and (epoch + 1) % snap == 0:
            shutil.copyfile(out_dir / "last.pt", out_dir / f"snap_ep{epoch + 1:03d}.pt")
        last_epoch_time = time.time() - t0
        row["epoch_sec"] = round(last_epoch_time, 1)
        append_csv(out_dir / "log.csv", {k: row.get(k) for k in LOG_FIELDS})
        print(f"[epoch {epoch + 1}/{epochs}] loss {row['train_loss']:.4f} lr {lr:.5f} "
              f"{'★ best ' if best_now else ''}{last_epoch_time / 60:.1f} phút", flush=True)
        if on_epoch_end is not None:
            on_epoch_end(epoch + 1)

    result = {"best_exprate": st["best"], "best_epoch": st["best_epoch"], "epochs_done": st["epoch"]}
    if main:
        (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


LOG_FIELDS = ["epoch", "lr", "train_loss", "train_rec", "train_layer", "train_pos", "bad_steps", "train_sec",
              "val_decode", "val_loss", "val_exprate", "val_le1", "val_le2", "val_le3", "val_sec",
              "best_exprate", "best_epoch", "epoch_sec"]


def config_from_argv(argv: list[str] | None = None) -> dict[str, Any]:
    """Dựng cấu hình từ dòng lệnh (dùng chung cho CLI local, Modal và Kaggle)."""
    p = argparse.ArgumentParser(description="Huấn luyện PosFormer_v2")
    add_config_args(p)
    p.add_argument("--max-steps-per-epoch", dest="max_steps", type=int, help="debug: giới hạn số bước mỗi epoch")
    p.add_argument("--init-from", dest="init_from", help="fine-tune: nạp trọng số từ checkpoint của ta")
    args = p.parse_args(argv)
    cfg = build_config(args)
    if args.max_steps:
        cfg["train"]["max_steps_per_epoch"] = args.max_steps
    if args.init_from:
        cfg["init_from"] = args.init_from
    return cfg


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run(config_from_argv(argv))


if __name__ == "__main__":
    main()

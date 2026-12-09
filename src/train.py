"""Vòng lặp huấn luyện CoMER/BTTR: AMP, gradient accumulation, checkpoint, resume.

Ví dụ:
    python -m src.train --config configs/bttr.yaml --out outputs/bttr
    python -m src.train --config configs/bttr.yaml --out outputs/bttr --resume auto
    python -m src.train --config configs/e0_overfit.yaml --out outputs/e0 train.epochs=200
"""

from __future__ import annotations

import argparse
import csv
import faulthandler
import json
import shutil
import time
from pathlib import Path

import torch
import yaml

from .config import load_config
from .data import Vocab, build_dataloader, set_epoch, to_bi_tgt_out
from .decoding import decode_batch
from .losses import bidirectional_ce_loss
from .metrics import ExpRateMeter
from .models import CoMER
from .utils import get_rng_state, seed_everything, set_rng_state

LOG_FIELDS = ["epoch", "step", "lr", "train_loss", "val_loss", "val_exprate", "val_le1", "val_le2",
              "val_le3", "epoch_time", "val_time", "max_mem_gb"]


class Trainer:
    def __init__(self, cfg: dict, out_dir: Path, device: torch.device) -> None:
        self.cfg, self.out, self.device = cfg, Path(out_dir), device
        self.out.mkdir(parents=True, exist_ok=True)
        tc = cfg["train"]
        seed_everything(cfg["seed"])
        self.vocab = Vocab(cfg["data"]["dict_path"])

        self.train_loader = build_dataloader(cfg["data"], cfg["data"]["train_split"], self.vocab, True, cfg["seed"])
        self.val_loader = build_dataloader(cfg["data"], cfg["data"]["val_split"], self.vocab, False, cfg["seed"])

        self.model = CoMER.from_config(cfg["model"], len(self.vocab), Vocab.PAD_IDX).to(device)
        if tc.get("optimizer", "sgd") == "sgd":  # theo paper
            self.opt = torch.optim.SGD(
                self.model.parameters(), lr=tc["lr"], momentum=tc["momentum"], weight_decay=tc["weight_decay"]
            )
        else:  # "adam" — chỉ dùng cho thí nghiệm chẩn đoán (E0), không phải cấu hình paper
            self.opt = torch.optim.Adam(self.model.parameters(), lr=tc["lr"])
        # Giảm lr ×0.25 khi val ExpRate không tăng trong `patience` epoch (= patience/val_every lần đánh giá),
        # giống ReduceLROnPlateau trong code CoMER.
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.opt, mode="max", factor=tc["lr_factor"], patience=tc["lr_patience"] // tc["val_every"]
        )
        self.use_amp = tc["amp"] and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.epoch = 0  # epoch tiếp theo sẽ chạy
        self.step = 0  # số lần cập nhật optimizer
        self.best = -1.0
        self.tb = None
        if tc.get("tensorboard", True):
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tb = SummaryWriter(str(out_dir / "tb"))
            except ImportError:
                print("[warn] không có tensorboard, chỉ ghi CSV")

    # ------------------------------------------------------------------ checkpoint
    def state_dict(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": self.epoch,
            "step": self.step,
            "best": self.best,
            "rng": get_rng_state(),
            "config": self.cfg,
        }

    def save(self, name: str) -> None:
        tmp = self.out / f"{name}.tmp"
        torch.save(self.state_dict(), tmp)
        tmp.replace(self.out / name)  # ghi nguyên tử: không bao giờ để lại checkpoint hỏng khi bị ngắt

    def load(self, path: Path) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.sched.load_state_dict(ck["scheduler"])
        self.scaler.load_state_dict(ck["scaler"])
        self.epoch, self.step, self.best = ck["epoch"], ck["step"], ck["best"]
        set_rng_state(ck["rng"])
        print(f"Resume từ {path}: epoch={self.epoch}, step={self.step}, best={self.best:.4f}")

    # ------------------------------------------------------------------ train / val
    def train_epoch(self) -> float:
        tc = self.cfg["train"]
        accum = tc["grad_accum"]
        self.model.train()
        set_epoch(self.train_loader, self.epoch, self.cfg["seed"])
        total, ntok, k = 0.0, 0, 0
        self.opt.zero_grad(set_to_none=True)
        n_batches = len(self.train_loader)
        watchdog = tc.get("watchdog_s", 0)
        t_data = t_comp = 0.0  # thời gian chờ dữ liệu / tính toán (để chẩn đoán chậm)
        t_mark = time.time()
        for i, batch in enumerate(self.train_loader):
            if watchdog:
                # Nếu batch kế tiếp (gồm cả lấy dữ liệu) chạy quá `watchdog` giây → in stack trace
                # mọi thread ra stderr, để biết bị treo ở đâu thay vì im lặng.
                faulthandler.dump_traceback_later(watchdog, repeat=True)
            t_got = time.time()
            t_data += t_got - t_mark
            batch = batch.to(self.device, non_blocking=True)
            tgt, out = to_bi_tgt_out(batch.indices, self.device)  # [2B, T] (L2R ‖ R2L)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
                logits = self.model(batch.imgs, batch.mask, tgt)  # [2B, T, V]
            loss = bidirectional_ce_loss(logits, out, Vocab.PAD_IDX)
            # Gradient accumulation: chia loss cho `accum` → gradient = trung bình loss của `accum`
            # batch, tương đương DDP 4 GPU của bản gốc (mỗi GPU 1 batch, gradient lấy trung bình).
            self.scaler.scale(loss / accum).backward()
            k += 1
            if k == accum or i == n_batches - 1:
                if tc.get("clip_grad"):
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc["clip_grad"])
                self.scaler.step(self.opt)
                self.scaler.update()
                self.opt.zero_grad(set_to_none=True)
                self.step, k = self.step + 1, 0
            n = int((out != Vocab.PAD_IDX).sum())
            total, ntok = total + loss.item() * n, ntok + n  # .item() đồng bộ GPU → t_comp đo đúng
            t_mark = time.time()
            t_comp += t_mark - t_got
            if tc["log_every"] and (i + 1) % tc["log_every"] == 0:
                print(f"  ep {self.epoch} [{i + 1}/{n_batches}] loss {total / ntok:.4f} "
                      f"| data {t_data:.1f}s compute {t_comp:.1f}s", flush=True)
                t_data = t_comp = 0.0
        if watchdog:
            faulthandler.cancel_dump_traceback_later()
        return total / max(ntok, 1)

    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        meter = ExpRateMeter(self.vocab.idx2word)
        total, ntok = 0.0, 0
        for batch in self.val_loader:
            batch = batch.to(self.device, non_blocking=True)
            tgt, out = to_bi_tgt_out(batch.indices, self.device)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
                logits = self.model(batch.imgs, batch.mask, tgt)
                # Như code gốc: ExpRate validation tính bằng approximate joint search (eval.decode=ajs)
                preds = decode_batch(self.model, batch.imgs, batch.mask, self.cfg["eval"])
            loss = bidirectional_ce_loss(logits, out, Vocab.PAD_IDX)
            n = int((out != Vocab.PAD_IDX).sum())
            total, ntok = total + loss.item() * n, ntok + n
            meter.update(preds, batch.indices)
        res = meter.compute()
        res["loss"] = total / max(ntok, 1)
        return res

    # ------------------------------------------------------------------ main loop
    def log(self, row: dict) -> None:
        path = self.out / "log.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in LOG_FIELDS})
        if self.tb is not None:
            for k, v in row.items():
                if k != "epoch" and isinstance(v, (int, float)):
                    self.tb.add_scalar(k, v, row["epoch"])
            self.tb.flush()

    def fit(self, time_limit_h: float | None) -> None:
        tc = self.cfg["train"]
        t_start = time.time()
        epoch_times: list[float] = []
        while self.epoch < tc["epochs"]:
            t0 = time.time()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            train_loss = self.train_epoch()
            t_train = time.time() - t0
            row = {"epoch": self.epoch, "step": self.step, "lr": self.opt.param_groups[0]["lr"],
                   "train_loss": train_loss, "epoch_time": t_train}
            is_best = False

            if (self.epoch + 1) % tc["val_every"] == 0 or self.epoch + 1 == tc["epochs"]:
                t1 = time.time()
                res = self.validate()
                row.update(val_loss=res["loss"], val_exprate=res["exprate"], val_le1=res["le1"],
                           val_le2=res["le2"], val_le3=res["le3"], val_time=time.time() - t1)
                self.sched.step(res["exprate"])
                if res["exprate"] > self.best:
                    self.best, is_best = res["exprate"], True
            if self.device.type == "cuda":
                row["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            self.log(row)

            self.epoch += 1  # checkpoint lưu "epoch tiếp theo cần chạy"
            self.save("last.pt")
            if is_best:  # chọn model theo val ExpRate (CROHME 2014)
                shutil.copyfile(self.out / "last.pt", self.out / "best.pt")
            if tc["save_every"] and self.epoch % tc["save_every"] == 0:
                self.save(f"epoch{self.epoch:03d}.pt")

            # Dừng an toàn trước giới hạn phiên (Kaggle ~12h): ước lượng thời gian epoch kế tiếp.
            epoch_times.append(time.time() - t0)
            if time_limit_h is not None:
                elapsed = time.time() - t_start
                need = 1.3 * max(epoch_times[-3:])
                if elapsed + need > time_limit_h * 3600:
                    print(f"Dừng do sắp hết thời gian ({elapsed / 3600:.2f}h); resume bằng --resume auto")
                    break
        if self.tb is not None:
            self.tb.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None, help="đường dẫn checkpoint, hoặc 'auto' = <out>/last.pt nếu có")
    ap.add_argument("--time-limit-h", type=float, default=None)
    ap.add_argument("overrides", nargs="*", help="ghi đè config, ví dụ train.epochs=10")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = cfg["train"].get("cudnn_benchmark", False)
    print(f"device={device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    trainer = Trainer(cfg, out, device)
    n_params = sum(p.numel() for p in trainer.model.parameters())
    print(f"params={n_params:,} train_batches={len(trainer.train_loader)} val_batches={len(trainer.val_loader)}")
    if args.resume:
        path = out / "last.pt" if args.resume == "auto" else Path(args.resume)
        if path.exists():
            trainer.load(path)
        elif args.resume != "auto":
            raise FileNotFoundError(path)
    trainer.fit(args.time_limit_h)
    print(f"Xong. best val ExpRate = {trainer.best:.4f}")


if __name__ == "__main__":
    main()

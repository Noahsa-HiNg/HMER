"""Phần dùng chung giữa train và evaluate: thiết bị, độ chính xác số, nạp dữ liệu, chạy đánh giá."""
from __future__ import annotations

import contextlib
import csv
import random
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .dataio import (BatchedDataset, EpochShuffleSampler, ImageTransform, PosForest, Sample, Vocab, build_batches,
                     load_split, make_loader)
from .decoding import approximate_joint_search, greedy_search
from .losses import posformer_loss
from .metrics import ExpRateMeter


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str | None) -> torch.device:
    if name in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def setup_backends(precision: str, deterministic: bool = False) -> None:
    # kích thước ảnh đổi theo từng batch → benchmark của cuDNN chỉ làm chậm (đã đo ở dự án CoMER)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(deterministic)
    tf32 = precision in ("tf32", "bf16", "fp16")
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


def autocast_ctx(precision: str, device: torch.device):
    if device.type != "cuda" or precision in ("fp32", "tf32"):
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


# ---------------------------------------------------------------------------- dữ liệu
def resolve_split_dir(root: str | Path, name: str | Path) -> Path:
    """`2014` → <root>/2014 ; đường dẫn tuyệt đối / có dấu '/' được dùng nguyên."""
    p = Path(name)
    if p.is_absolute() or len(p.parts) > 1:
        return p
    return Path(root) / p


def load_train_samples(cfg: dict[str, Any]) -> list[Sample]:
    d = cfg["data"]
    samples: list[Sample] = []
    for name in d.get("train_sets", ["train"]):
        samples += load_split(resolve_split_dir(d["root"], name), source=f"crohme_{Path(name).name}")
    # tập bổ sung: tên trần (vd `mathwriting_2k`) nằm CẠNH thư mục crohme/ (cùng gói dữ liệu trên Modal / Kaggle /
    # máy local) → `--extra mathwriting_4k mathwriting_2k` dùng được ở mọi nơi; đường dẫn tuyệt đối / có '/' giữ nguyên
    for extra in d.get("extra_train_sets") or []:
        p = resolve_split_dir(Path(d["root"]).parent, extra)
        samples += load_split(p, source=p.name)
    return samples


def make_train_loader(cfg: dict[str, Any], samples: list[Sample], vocab: Vocab, pf: PosForest,
                      shard: tuple[int, int] | None = None,
                      ) -> tuple[torch.utils.data.DataLoader, BatchedDataset, EpochShuffleSampler, list[int]]:
    """shard=(rank, world): train nhiều GPU – mọi GPU đi cùng thứ tự batch, mỗi GPU nạp phần batch của mình."""
    d = cfg["data"]
    areas = [int(s.image.shape[0] * s.image.shape[1]) for s in samples]
    lens = [len(s.tokens) for s in samples]
    batches, skipped = build_batches(areas, lens, int(d["train_batch_size"]), float(d["max_batch_area"]),
                                     float(d["max_image_area"]), int(d["max_label_len"]))
    ds = BatchedDataset(samples, batches, vocab, pf, ImageTransform(cfg["aug"], train=True), int(cfg["seed"]),
                        shard=shard, per_sample_rng=bool(cfg["aug"].get("per_sample_rng", False)))
    sampler = EpochShuffleSampler(len(ds), int(cfg["seed"]), shuffle=True)
    loader = make_loader(ds, sampler, _workers(cfg, shard), pin_memory=torch.cuda.is_available())
    return loader, ds, sampler, skipped


def _workers(cfg: dict[str, Any], shard: tuple[int, int] | None) -> int:
    """Số worker nạp dữ liệu mỗi tiến trình: chia đều số CPU đã cấu hình cho các GPU."""
    n = int(cfg["data"].get("num_workers", 0))
    if shard is None or n == 0:
        return n
    return max(1, n // shard[1])


def make_eval_loader(cfg: dict[str, Any], samples: list[Sample], vocab: Vocab, pf: PosForest,
                     subset: tuple[int, int] | None = None) -> torch.utils.data.DataLoader:
    """Đánh giá: giữ đủ mẫu (không lọc), gom batch ≤ eval_batch_size theo diện tích như mã gốc.
    subset=(rank, world): GPU này chỉ chạy batch rank, rank+world, … (kết quả ghép lại ở `run_evaluation`)."""
    d = cfg["data"]
    areas = [int(s.image.shape[0] * s.image.shape[1]) for s in samples]
    lens = [len(s.tokens) for s in samples]
    batches, skipped = build_batches(areas, lens, int(d["eval_batch_size"]), float(d["max_batch_area"]),
                                     float("inf"), 10**9)
    assert not skipped
    ds = BatchedDataset(samples, batches, vocab, pf, ImageTransform(cfg["aug"], train=False), int(cfg["seed"]))
    sampler = EpochShuffleSampler(len(ds), 0, shuffle=False, subset=subset)
    return make_loader(ds, sampler, _workers(cfg, subset), pin_memory=torch.cuda.is_available())


# ---------------------------------------------------------------------------- đánh giá
@torch.no_grad()
def run_evaluation(model: torch.nn.Module, loader: Iterable, vocab: Vocab, cfg: dict[str, Any],
                   device: torch.device, decode: str | None = None, with_loss: bool = True, ctx: Any = None,
                   ) -> tuple[dict[str, Any], list[dict]]:
    """Trả về (tóm tắt metric, danh sách từng mẫu). decode ∈ {ajs, greedy}.
    ctx (DistCtx, nhiều GPU): mỗi GPU chạy một phần batch (loader tạo với `subset`), kết quả được ghép về
    đúng thứ tự chạy 1 GPU → mọi GPU nhận cùng tóm tắt."""
    e = cfg["eval"]
    lw = cfg["loss"]
    decode = decode or e.get("decode", "ajs")
    precision = cfg["train"].get("precision", "fp32")
    model.eval()
    entries: list[tuple] = []  # (chỉ số batch, vị trí trong batch, tên, dự đoán, nhãn)
    loss_sum, loss_n = 0.0, 0
    t0 = time.time()
    for nb, batch in enumerate(loader):
        batch = batch.to(device, non_blocking=True)
        with autocast_ctx(precision, device):
            if with_loss:
                out_hat, layer_hat, pos_hat = model(batch.imgs, batch.mask, batch.tgt, batch.pf_in)
                losses = posformer_loss(out_hat, batch.out, layer_hat, batch.layer_t, pos_hat, batch.pos_t,
                                        lw["layer_weight"], lw["pos_weight"], lw["normalize"])
                loss_sum += float(losses["rec"]) * len(batch)
                loss_n += len(batch)
            if decode == "ajs":
                hyps = approximate_joint_search(model, batch.imgs, batch.mask, beam_size=int(e["beam_size"]),
                                                max_len=int(e["max_len"]), alpha=float(e["alpha"]),
                                                early_stopping=bool(e["early_stopping"]),
                                                temperature=float(e["temperature"]),
                                                use_cache=bool(e.get("use_cache", True)))
                preds = [h.seq for h in hyps]
            elif decode == "greedy":
                preds = greedy_search(model, batch.imgs, batch.mask, max_len=int(e["max_len"]))
            else:
                raise ValueError(f"decode không hợp lệ: {decode}")
        bi = int(batch.extra.get("bi", nb)) if batch.extra else nb
        for j, (name, pred, label) in enumerate(zip(batch.names, preds, batch.indices)):
            entries.append((bi, j, name, [vocab.idx2word[i] for i in pred], vocab.decode(label)))
    if ctx is not None and getattr(ctx, "enabled", False):
        from .distributed import gather_objects, merge_eval_entries

        parts = gather_objects(ctx, (entries, loss_sum, loss_n))
        entries = merge_eval_entries([p[0] for p in parts])
        loss_sum, loss_n = sum(p[1] for p in parts), sum(p[2] for p in parts)
    meter = ExpRateMeter()
    for _, _, name, pred, label in entries:
        meter.update(name, pred, label)
    summary = meter.summary()
    summary["decode"] = decode
    summary["seconds"] = time.time() - t0
    if with_loss and loss_n:
        summary["val_loss"] = loss_sum / loss_n
    return summary, meter.rows


def write_rows_csv(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

"""Train nhiều GPU trên MỘT máy (Kaggle 2 × T4) mà vẫn giữ đúng phép toán của train 1 GPU, batch 8.

Cách làm: chia MỖI batch 8 ảnh cho các GPU (xen kẽ 4 + 4, xem `shard_positions`), không phải mỗi GPU
một batch riêng (batch hiệu dụng sẽ thành 16 → đổi công thức train giữa chừng).

Để kết quả trùng train 1 GPU (chỉ khác thứ tự cộng số thực và mẫu dropout):
  1. Ảnh được pad về (H, W) lớn nhất của CẢ batch, chuỗi đích về độ dài của CẢ batch → tensor trên các
     GPU ghép lại đúng bằng tensor 1 GPU (các hàng của nó);
  2. BatchNorm → SyncBatchNorm: thống kê tính trên cả 8 ảnh như 1 GPU (MaskBatchNorm của ARM cũng vậy);
  3. Loss: mỗi thành phần là CE TRUNG BÌNH theo token (khác pad) của cả batch. GPU r có n_r token, cả batch
     N token → loss_r × n_r · world / N; DDP lấy trung bình gradient trên `world` GPU → đúng gradient của
     trung bình trên N token.
  Batch 1 ảnh (n < world): mọi GPU xử lý cùng ảnh, token được đếm lặp nên mỗi bản góp 1/world.

Chạy: `torchrun --standalone --nproc_per_node 2 -m posformer_v2.train ...` (WORLD_SIZE > 1 → tự bật).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist

from .dataio import Batch


@dataclass
class DistCtx:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    cpu_group: Any = None  # nhóm gloo để trao đổi số nhỏ / đối tượng Python mà không đồng bộ GPU

    @property
    def enabled(self) -> bool:
        return self.world > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def shard(self) -> tuple[int, int] | None:
        return (self.rank, self.world) if self.enabled else None


def init_distributed(device_pref: str | None = None, timeout_min: float = 30.0) -> DistCtx:
    """Đọc biến môi trường của torchrun; WORLD_SIZE ≤ 1 → chạy 1 tiến trình như cũ."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return DistCtx()
    rank = int(os.environ["RANK"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    use_cuda = torch.cuda.is_available() and device_pref != "cpu"
    if use_cuda:
        torch.cuda.set_device(local)
    dist.init_process_group("nccl" if use_cuda else "gloo", timeout=timedelta(minutes=timeout_min))
    cpu_group = dist.new_group(backend="gloo", timeout=timedelta(minutes=timeout_min)) if use_cuda else None
    return DistCtx(rank, world, local, cpu_group)


def cleanup(ctx: DistCtx) -> None:
    if ctx.enabled and dist.is_initialized():
        dist.barrier(group=ctx.cpu_group)
        dist.destroy_process_group()


def local_tokens(batch: Batch) -> int:
    """Số vị trí out ≠ pad của batch hai chiều: mỗi mẫu n token + 1 token kết thúc, × 2 chiều.
    Tính từ nhãn (CPU) để không phải đồng bộ GPU."""
    return 2 * sum(len(ix) + 1 for ix in batch.indices)


def batch_geometry(ctx: DistCtx, batch: Batch) -> tuple[int, int, int]:
    """(H lớn nhất, W lớn nhất, tổng token) trên mọi GPU – một lần all_gather qua gloo (CPU)."""
    h, w = int(batch.imgs.shape[-2]), int(batch.imgs.shape[-1])
    mine = torch.tensor([h, w, local_tokens(batch)], dtype=torch.long)
    if not ctx.enabled:
        return h, w, int(mine[2])
    allv = [torch.zeros_like(mine) for _ in range(ctx.world)]
    dist.all_gather(allv, mine, group=ctx.cpu_group)
    st = torch.stack(allv)
    return int(st[:, 0].max()), int(st[:, 1].max()), int(st[:, 2].sum())


def pad_images(batch: Batch, h: int, w: int) -> Batch:
    """Pad ảnh (0 = nền) và mask (True = pad) về (h, w) – đúng giá trị pad của `collate_images`."""
    b, _, h0, w0 = batch.imgs.shape
    if (h0, w0) == (h, w):
        return batch
    imgs = batch.imgs.new_zeros((b, 1, h, w))
    imgs[:, :, :h0, :w0] = batch.imgs
    mask = torch.ones((b, h, w), dtype=torch.bool, device=batch.mask.device)
    mask[:, :h0, :w0] = batch.mask
    return Batch(batch.names, imgs, mask, batch.indices, batch.tgt, batch.out, batch.pf_in, batch.layer_t,
                 batch.pos_t, batch.extra)


def prepare_step(ctx: DistCtx, batch: Batch, device: torch.device) -> tuple[Batch, float, float]:
    """Chuyển batch lên thiết bị (pad theo cả batch nếu nhiều GPU).
    Trả về (batch, hệ số nhân loss trước backward, phần đóng góp của GPU này vào loss của cả batch)."""
    if not ctx.enabled:
        return batch.to(device, non_blocking=True), 1.0, 1.0
    h, w, n_all = batch_geometry(ctx, batch)
    n_mine = local_tokens(batch)
    batch = pad_images(batch.to(device, non_blocking=True), h, w)
    share = n_mine / n_all
    return batch, share * ctx.world, share


def all_reduce_sum(ctx: DistCtx, t: torch.Tensor) -> torch.Tensor:
    """Tổng trên mọi GPU (bản sao, không sửa tensor gốc)."""
    if not ctx.enabled:
        return t
    t = t.clone()
    dist.all_reduce(t)
    return t


def gather_objects(ctx: DistCtx, obj: Any) -> list[Any]:
    if not ctx.enabled:
        return [obj]
    out: list[Any] = [None] * ctx.world
    dist.all_gather_object(out, obj, group=ctx.cpu_group)
    return out


def broadcast_flag(ctx: DistCtx, flag: bool) -> bool:
    """Quyết định của tiến trình chính (ví dụ dừng vì hết giờ) → mọi tiến trình làm theo, không lệch nhau."""
    if not ctx.enabled:
        return flag
    box = [bool(flag)]
    dist.broadcast_object_list(box, src=0, group=ctx.cpu_group)
    return bool(box[0])


def wrap_model(ctx: DistCtx, model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """DDP (gradient trung bình trên các GPU). SyncBatchNorm phải chuyển TRƯỚC khi tạo optimizer – xem
    `convert_sync_bn`. broadcast_buffers=False: thống kê BN đã đồng bộ sẵn bởi SyncBatchNorm."""
    if not ctx.enabled:
        return model
    import inspect

    from torch.nn.parallel import DistributedDataParallel as DDP

    # torch mới đổi tên tuỳ chọn (broadcast_buffers → forward_sync_buffers); Kaggle có thể dùng bản cũ
    params = inspect.signature(DDP.__init__).parameters
    kw = {"forward_sync_buffers": False} if "forward_sync_buffers" in params else {"broadcast_buffers": False}
    if device.type == "cuda":
        return DDP(model, device_ids=[device.index], output_device=device.index, **kw)
    return DDP(model, **kw)


def sync_buffers(ctx: DistCtx, model: torch.nn.Module) -> None:
    """Trước khi đánh giá: chép buffer (thống kê BN chạy) của tiến trình chính sang các tiến trình khác →
    mọi GPU đánh giá đúng trọng số sẽ được lưu vào checkpoint. Với SyncBatchNorm chúng vốn đã bằng nhau,
    đây là chốt an toàn (và cần thiết khi kiểm thử trên CPU, nơi không có SyncBatchNorm)."""
    if not ctx.enabled:
        return
    for b in model.buffers():
        dist.broadcast(b, src=0)


def convert_sync_bn(ctx: DistCtx, model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """BatchNorm → SyncBatchNorm (chỉ CUDA hỗ trợ; trên CPU/gloo dùng cho kiểm thử thì giữ BN thường).
    Tên tham số / buffer không đổi → checkpoint dùng chung với chạy 1 GPU."""
    if ctx.enabled and device.type == "cuda":
        return torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    return model


def merge_eval_entries(parts: list[list[tuple]]) -> list[tuple]:
    """Ghép kết quả đánh giá từ các GPU về đúng thứ tự chạy 1 GPU (theo chỉ số batch, rồi vị trí trong batch)."""
    allv = [e for p in parts for e in p]
    allv.sort(key=lambda e: (e[0], e[1]))
    return allv


__all__ = ["DistCtx", "init_distributed", "cleanup", "local_tokens", "batch_geometry", "pad_images", "prepare_step",
           "all_reduce_sum", "gather_objects", "broadcast_flag", "wrap_model", "sync_buffers", "convert_sync_bn",
           "merge_eval_entries"]

"""Gom batch theo diện tích ảnh (chép `data_iterator` gốc) + Dataset/DataLoader.

Mã gốc: sắp xếp ảnh theo diện tích GỐC, rồi lần lượt nhét vào batch cho tới khi
đủ `batch_size` ảnh hoặc (diện tích lớn nhất trong batch × số ảnh) > 32e4. Batch
cố định suốt quá trình train, mỗi epoch chỉ xáo thứ tự batch. Ảnh > 32e4 px hoặc
nhãn > 200 token bị bỏ.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .dataset import Sample
from .pos_forest import PosForest
from .targets import build_pf_targets, to_bi_tgt_out
from .transforms import ImageTransform, to_tensor
from .vocab import Vocab


def build_batches(areas: list[int], label_lens: list[int], batch_size: int,
                  max_batch_area: float = 32e4, max_image_area: float = 32e4, max_label_len: int = 200,
                  ) -> tuple[list[list[int]], list[int]]:
    """Chép đúng thuật toán `data_iterator` (kể cả chi tiết `biggest_image_size` được
    cập nhật trước khi kiểm tra bỏ ảnh). Trả về (danh sách batch chỉ số mẫu, chỉ số bị bỏ)."""
    order = sorted(range(len(areas)), key=lambda k: areas[k])  # sort ổn định như list.sort
    batches: list[list[int]] = []
    skipped: list[int] = []
    cur: list[int] = []
    biggest = 0
    i = 0
    for idx in order:
        size = areas[idx]
        if size > biggest:
            biggest = size
        batch_image_size = biggest * (i + 1)
        if label_lens[idx] > max_label_len or size > max_image_area:
            skipped.append(idx)
            continue
        if batch_image_size > max_batch_area or i == batch_size:  # batch đầy
            batches.append(cur)
            i = 0
            biggest = size
            cur = [idx]
            i += 1
        else:
            cur.append(idx)
            i += 1
    batches.append(cur)
    batches = [bt for bt in batches if bt]
    return batches, skipped


@dataclass
class Batch:
    names: list[str]
    imgs: torch.Tensor        # [B, 1, H, W] float, 1 = nét
    mask: torch.Tensor        # [B, H, W] bool, True = vùng pad
    indices: list[list[int]]  # id token (không sos/eos)
    tgt: torch.Tensor         # [2B, l] long (nửa đầu L2R, nửa sau R2L)
    out: torch.Tensor         # [2B, l] long
    pf_in: torch.Tensor       # [2B, l, 5] float
    layer_t: torch.Tensor     # [2B, l] long
    pos_t: torch.Tensor       # [2B, l] long
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.names)

    def to(self, device: torch.device | str, non_blocking: bool = False) -> "Batch":
        mv = lambda t: t.to(device, non_blocking=non_blocking)  # noqa: E731
        return Batch(self.names, mv(self.imgs), mv(self.mask), self.indices, mv(self.tgt), mv(self.out),
                     mv(self.pf_in), mv(self.layer_t), mv(self.pos_t), self.extra)

    def pin_memory(self) -> "Batch":
        return Batch(self.names, self.imgs.pin_memory(), self.mask.pin_memory(), self.indices,
                     self.tgt.pin_memory(), self.out.pin_memory(), self.pf_in.pin_memory(),
                     self.layer_t.pin_memory(), self.pos_t.pin_memory(), self.extra)


def collate_images(images: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad về kích thước lớn nhất trong batch; mask True ở vùng pad (như `collate_fn` gốc)."""
    hs = [im.size(1) for im in images]
    ws = [im.size(2) for im in images]
    n, mh, mw = len(images), max(hs), max(ws)
    x = torch.zeros(n, 1, mh, mw)
    x_mask = torch.ones(n, mh, mw, dtype=torch.bool)
    for k, im in enumerate(images):
        x[k, :, :hs[k], :ws[k]] = im
        x_mask[k, :hs[k], :ws[k]] = False
    return x, x_mask


def shard_positions(n: int, rank: int, world: int) -> list[int]:
    """Vị trí (trong batch n ảnh) mà tiến trình `rank` xử lý khi chia MỘT batch cho `world` GPU.
    Chia xen kẽ (0,2,4,… / 1,3,5,…) vì batch đã sắp theo diện tích → hai nửa cân tải.
    n < world (batch 1 ảnh, 2 GPU): mọi GPU cùng xử lý ảnh đó (loss được chia theo token nên mỗi bản
    chỉ góp một phần, xem `distributed.py`)."""
    if n >= world:
        return list(range(rank, n, world))
    return [rank % n]


class BatchedDataset(Dataset):
    """Mỗi phần tử là MỘT batch đã gom sẵn. Ngẫu nhiên của augmentation lấy từ
    `np.random.default_rng([seed, epoch, chỉ số batch])` → tái lập được khi resume và
    không phụ thuộc số worker.

    `shard=(rank, world)` (train nhiều GPU): chỉ nạp phần batch của GPU này; khi đó ngẫu nhiên
    augmentation tách theo TỪNG ẢNH (`[seed, epoch, batch, vị trí]`) để mọi cách chia GPU cho cùng ảnh,
    và độ dài chuỗi đích lấy theo CẢ batch (nhãn PF ở token kết thúc phụ thuộc độ dài này)."""

    def __init__(self, samples: list[Sample], batches: list[list[int]], vocab: Vocab, pf: PosForest,
                 transform: ImageTransform, seed: int, shard: tuple[int, int] | None = None,
                 per_sample_rng: bool = False) -> None:
        self.samples = samples
        self.batches = batches
        self.vocab = vocab
        self.transform = transform
        self.seed = int(seed)
        self.epoch = 0
        self.shard = shard
        self.per_sample_rng = bool(per_sample_rng or shard is not None)
        # tính sẵn id token và đường đi PF của từng mẫu (không đổi theo epoch)
        self.ids = [vocab.encode(s.tokens) for s in samples]
        self.paths = [pf.paths(x) for x in self.ids]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, bi: int) -> Batch:
        full = self.batches[bi]
        pos = shard_positions(len(full), *self.shard) if self.shard else list(range(len(full)))
        idxs = [full[p] for p in pos]
        if not self.transform.train:
            imgs = [to_tensor(self.transform(self.samples[k].image, None)) for k in idxs]
        elif self.per_sample_rng:
            imgs = [to_tensor(self.transform(self.samples[k].image, np.random.default_rng([self.seed, self.epoch, bi, p])))
                    for p, k in zip(pos, idxs)]
        else:
            rng = np.random.default_rng([self.seed, self.epoch, bi])
            imgs = [to_tensor(self.transform(self.samples[k].image, rng)) for k in idxs]
        x, x_mask = collate_images(imgs)
        indices = [self.ids[k] for k in idxs]
        length = max(len(self.ids[k]) for k in full) + 1  # = max n + 1 của CẢ batch (không chia: như cũ)
        tgt, out = to_bi_tgt_out(indices, pad_to_len=length)
        pf_in, layer_t, pos_t = build_pf_targets([self.paths[k] for k in idxs], length)
        return Batch([self.samples[k].name for k in idxs], x, x_mask, indices, tgt, out, pf_in, layer_t, pos_t,
                     {"bi": bi, "pos": pos})


class EpochShuffleSampler(Sampler[int]):
    """Xáo thứ tự batch mỗi epoch bằng generator seed theo (seed, epoch) → resume tái lập được.
    `subset=(rank, world)`: chỉ lấy batch thứ rank, rank+world, … (đánh giá chia cho nhiều GPU)."""

    def __init__(self, n: int, seed: int, shuffle: bool = True, subset: tuple[int, int] | None = None) -> None:
        self.n = n
        self.seed = int(seed)
        self.shuffle = shuffle
        self.subset = subset
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _order(self) -> list[int]:
        if not self.shuffle:
            return list(range(self.n))
        g = torch.Generator()
        g.manual_seed(self.seed * 100003 + self.epoch)
        return torch.randperm(self.n, generator=g).tolist()

    def __iter__(self) -> Iterator[int]:
        order = self._order()
        if self.subset is not None:
            order = order[self.subset[0]::self.subset[1]]
        return iter(order)

    def __len__(self) -> int:
        if self.subset is None:
            return self.n
        r, w = self.subset
        return len(range(r, self.n, w))


def _identity(x: Batch) -> Batch:
    return x


def make_loader(ds: BatchedDataset, sampler: EpochShuffleSampler, num_workers: int, pin_memory: bool) -> DataLoader:
    return DataLoader(ds, batch_size=None, sampler=sampler, num_workers=num_workers, collate_fn=_identity,
                      pin_memory=pin_memory, persistent_workers=False,
                      prefetch_factor=4 if num_workers > 0 else None)

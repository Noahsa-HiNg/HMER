"""Train nhiều GPU (chia mỗi batch cho các GPU) phải cho cùng phép toán với train 1 GPU.

- dữ liệu: phần batch của các GPU, sau khi pad theo cả batch, đúng bằng các hàng của batch 1 GPU;
- gradient: DDP 2 tiến trình (gloo, CPU) = gradient 1 tiến trình trên cả batch (mô hình ở eval mode để bỏ
  dropout; trên CPU không có SyncBatchNorm nên BN dùng thống kê chạy – phần đồng bộ BN là của PyTorch);
- vòng lặp train 2 tiến trình chạy hết, không treo; đánh giá chia 2 GPU = đánh giá 1 GPU.
"""
from __future__ import annotations

import os
import socket

import pytest
import torch

from posformer_v2.config import load_yaml, set_by_path
from posformer_v2.dataio import BatchedDataset, ImageTransform, PosForest, Vocab, build_batches, load_split
from posformer_v2.dataio import shard_positions
from posformer_v2.distributed import local_tokens, pad_images

from .conftest import CROHME, ROOT

needs_data = pytest.mark.skipif(not CROHME.exists(), reason="chưa có data/crohme")
TINY = {"model.d_model": 64, "model.nhead": 4, "model.growth_rate": 8, "model.num_layers": 2,
        "model.dim_feedforward": 64, "model.dc": 8}


def test_shard_positions():
    assert shard_positions(8, 0, 2) == [0, 2, 4, 6]
    assert shard_positions(8, 1, 2) == [1, 3, 5, 7]
    assert shard_positions(3, 1, 2) == [1]
    assert shard_positions(1, 0, 2) == [0] and shard_positions(1, 1, 2) == [0]
    for n in range(1, 9):
        got = sorted(p for r in range(2) for p in shard_positions(n, r, 2))
        assert got == list(range(n)) or (n == 1 and got == [0, 0])


def _cfg(**extra):
    cfg = load_yaml(ROOT / "configs" / "posformer_v2.yaml")
    for k, v in {"data.root": str(CROHME), "data.dictionary": str(ROOT / "configs" / "dictionary.txt"),
                 "device": "cpu", **extra}.items():
        set_by_path(cfg, k, v)
    return cfg


def _datasets(n_samples: int = 160):
    cfg = _cfg()
    vocab = Vocab(cfg["data"]["dictionary"])
    pf = PosForest(vocab)
    samples = load_split(CROHME / "2014")[:n_samples]
    areas = [int(s.image.shape[0] * s.image.shape[1]) for s in samples]
    batches, _ = build_batches(areas, [len(s.tokens) for s in samples], 8)
    tf = ImageTransform(cfg["aug"], train=True)
    full = BatchedDataset(samples, batches, vocab, pf, tf, 7, per_sample_rng=True)
    shards = [BatchedDataset(samples, batches, vocab, pf, tf, 7, shard=(r, 2)) for r in range(2)]
    return cfg, vocab, full, shards


@needs_data
def test_shard_batches_equal_rows_of_full_batch():
    _, _, full, shards = _datasets()
    for ds in (full, *shards):
        ds.set_epoch(3)
    for bi in range(len(full)):
        fb = full[bi]
        b = len(fb)
        h, w = fb.imgs.shape[-2:]
        assert local_tokens(fb) == int((fb.out != 0).sum())
        for ds in shards:
            sb = ds[bi]
            pos = sb.extra["pos"]
            rows = pos + [b + p for p in pos]
            assert max(int(s[bi].imgs.shape[-2]) for s in shards) == h  # pad theo cả batch = kích thước 1 GPU
            sb = pad_images(sb, h, w)
            assert torch.equal(sb.imgs, fb.imgs[pos])
            assert torch.equal(sb.mask, fb.mask[pos])
            for name in ("tgt", "out", "pf_in", "layer_t", "pos_t"):
                assert torch.equal(getattr(sb, name), getattr(fb, name)[rows]), (bi, name)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env(rank: int, world: int, port: int) -> None:
    os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": str(rank),
                       "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank), "USE_LIBUV": "0"})


def _grads(model) -> dict[str, torch.Tensor]:
    return {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}


def _grad_worker(rank: int, world: int, port: int, out_path: str, bis: list[int]) -> None:
    _env(rank, world, port)
    from posformer_v2.distributed import cleanup, init_distributed, prepare_step, wrap_model
    from posformer_v2.losses import posformer_loss
    from posformer_v2.model import build_model

    ctx = init_distributed("cpu")
    cfg, vocab, _, shards = _datasets()
    torch.manual_seed(0)
    model = build_model(_cfg(**TINY), vocab)
    net = wrap_model(ctx, model, torch.device("cpu"))
    net.eval()  # bỏ dropout, BN theo thống kê chạy → so được từng số
    lw = cfg["loss"]
    res = {}
    for bi in bis:
        batch, scale, _ = prepare_step(ctx, shards[rank][bi], torch.device("cpu"))
        model.zero_grad(set_to_none=True)
        out_hat, layer_hat, pos_hat = net(batch.imgs, batch.mask, batch.tgt, batch.pf_in)
        loss = posformer_loss(out_hat, batch.out, layer_hat, batch.layer_t, pos_hat, batch.pos_t,
                              lw["layer_weight"], lw["pos_weight"], lw["normalize"])["loss"]
        (loss * scale).backward()
        res[bi] = _grads(model)
    if rank == 0:
        torch.save(res, out_path)
    cleanup(ctx)


@needs_data
def test_ddp_gradient_equals_single_process(tmp_path):
    import torch.multiprocessing as mp

    from posformer_v2.losses import posformer_loss
    from posformer_v2.model import build_model

    cfg, vocab, full, _ = _datasets()
    sizes = {len(b): bi for bi, b in enumerate(full.batches)}
    bis = sorted(set(sizes.values()))  # mỗi cỡ batch (1…8 ảnh) một batch
    out = tmp_path / "ddp.pt"
    mp.spawn(_grad_worker, args=(2, _free_port(), str(out), bis), nprocs=2, join=True)
    ddp = torch.load(out)
    torch.manual_seed(0)
    model = build_model(_cfg(**TINY), vocab)
    model.eval()
    lw = cfg["loss"]
    for bi in bis:
        batch = full[bi]
        model.zero_grad(set_to_none=True)
        out_hat, layer_hat, pos_hat = model(batch.imgs, batch.mask, batch.tgt, batch.pf_in)
        posformer_loss(out_hat, batch.out, layer_hat, batch.layer_t, pos_hat, batch.pos_t,
                       lw["layer_weight"], lw["pos_weight"], lw["normalize"])["loss"].backward()
        ref = _grads(model)
        assert ref.keys() == ddp[bi].keys()
        for k in ref:
            torch.testing.assert_close(ddp[bi][k], ref[k], rtol=1e-4, atol=1e-6, msg=lambda m: f"batch {bi} ({len(batch)} ảnh) {k}: {m}")


def _train_cfg(out):
    return _cfg(**TINY, **{
        "out": str(out), "resume": "auto", "data.num_workers": 0, "train.epochs": 2,
        "train.limit_train_samples": 40, "train.limit_val_samples": 10, "train.max_steps_per_epoch": 4,
        "train.log_every": 2, "train.snapshot_every": 0, "eval.every_n_epochs": 1, "eval.beam_size": 2,
        "eval.max_len": 12})


def _train_worker(rank: int, world: int, port: int, out: str) -> None:
    _env(rank, world, port)
    from posformer_v2.train import run

    run(_train_cfg(out))


@needs_data
def test_ddp_train_loop_and_sharded_eval(tmp_path):
    import csv

    import torch.multiprocessing as mp

    from posformer_v2.checkpoint import load
    from posformer_v2.dataio import load_split as ls
    from posformer_v2.engine import make_eval_loader, run_evaluation
    from posformer_v2.model import build_model

    out = tmp_path / "ddp_run"
    mp.spawn(_train_worker, args=(2, _free_port(), str(out)), nprocs=2, join=True)
    rows = list(csv.DictReader((out / "log.csv").open(encoding="utf-8")))
    assert [r["epoch"] for r in rows] == ["1", "2"]
    ck = load(out / "last.pt")
    assert ck["state"]["epoch"] == 2
    # đánh giá chia 2 tiến trình (ghi trong log) = đánh giá 1 tiến trình trên cùng trọng số
    cfg = _train_cfg(out)
    vocab = Vocab(cfg["data"]["dictionary"])
    model = build_model(cfg, vocab)
    model.load_state_dict(ck["model"])
    loader = make_eval_loader(cfg, ls(CROHME / "2014")[:10], vocab, PosForest(vocab))
    summ, preds = run_evaluation(model, loader, vocab, cfg, torch.device("cpu"), decode="ajs")
    assert summ["n"] == 10
    assert float(rows[-1]["val_exprate"]) == pytest.approx(summ["exprate"])
    assert float(rows[-1]["val_loss"]) == pytest.approx(summ["val_loss"], rel=1e-5)
    logged = list(csv.DictReader((out / "preds" / "val_ep002_ajs.csv").open(encoding="utf-8")))
    assert [r["name"] for r in logged] == [r["name"] for r in preds]
    assert [r["pred"] for r in logged] == [r["pred"] for r in preds]

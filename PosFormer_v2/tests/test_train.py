"""Vòng lặp train: chạy được, ghi checkpoint đúng, resume cho trọng số GIỐNG HỆT chạy liền."""
from __future__ import annotations

import pytest
import torch

from posformer_v2.checkpoint import load
from posformer_v2.config import load_yaml, set_by_path
from posformer_v2.train import LRPolicy, run

from .conftest import CROHME, ROOT


def _cfg(out, epochs: int):
    cfg = load_yaml(ROOT / "configs" / "posformer_v2.yaml")
    for k, v in {
        "out": str(out), "device": "cpu", "resume": "auto",
        "data.root": str(CROHME), "data.dictionary": str(ROOT / "configs" / "dictionary.txt"),
        "data.num_workers": 0, "train.epochs": epochs, "train.limit_train_samples": 24,
        "train.limit_val_samples": 6, "train.max_steps_per_epoch": 3, "train.log_every": 0,
        "train.snapshot_every": 1, "eval.every_n_epochs": 1, "eval.beam_size": 2, "eval.max_len": 12,
    }.items():
        set_by_path(cfg, k, v)
    return cfg


@pytest.mark.skipif(not CROHME.exists(), reason="chưa có data/crohme")
def test_resume_is_bitwise_identical(tmp_path):
    run(_cfg(tmp_path / "a", 2))                      # chạy liền 2 epoch
    run(_cfg(tmp_path / "b", 1))                      # chạy 1 epoch ...
    res = run(_cfg(tmp_path / "b", 2))                # ... rồi resume epoch 2
    a = load(tmp_path / "a" / "last.pt")
    b = load(tmp_path / "b" / "last.pt")
    assert a["state"]["epoch"] == b["state"]["epoch"] == 2
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    for f in ("best.pt", "snap_ep001.pt", "snap_ep002.pt", "log.csv", "config.yaml"):
        assert (tmp_path / "b" / f).exists(), f
    assert (tmp_path / "b" / "preds" / "val_ep002_ajs.csv").exists()
    assert res["epochs_done"] == 2


def test_lr_policy_multistep():
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.08)
    cfg = {"optim": {"lr": 0.08}, "sched": {"name": "multistep", "milestones": [55, 75], "gamma": 0.25},
           "eval": {"every_n_epochs": 2}}
    p = LRPolicy(cfg, opt)
    assert p.at_step(0, 0, 10) == pytest.approx(0.08)
    assert p.at_step(54, 9, 10) == pytest.approx(0.08)
    assert p.at_step(55, 0, 10) == pytest.approx(0.02)
    assert p.at_step(80, 0, 10) == pytest.approx(0.005)
    cfg["sched"]["warmup_epochs"] = 1
    p = LRPolicy(cfg, opt)
    assert p.at_step(0, 5, 10) == pytest.approx(0.04)


def test_restore_cuda_rng_tolerates_different_gpu_count():
    """Checkpoint từ máy 2 GPU (Kaggle 2 × T4) nạp trên máy 1 GPU (Modal) – lỗi thật đã gặp: IndexError."""
    from posformer_v2.checkpoint import restore_cuda_rng

    calls = []

    def fake_set(state, idx):
        if idx >= 1:  # máy chỉ có 1 GPU
            raise IndexError("tuple index out of range")
        calls.append(idx)

    states = [torch.zeros(16, dtype=torch.uint8), torch.ones(16, dtype=torch.uint8)]
    assert restore_cuda_rng(states, 1, fake_set) == 1 and calls == [0]   # chỉ nạp GPU 0
    calls.clear()
    assert restore_cuda_rng(states[:1], 2, fake_set) == 1 and calls == [0]  # lưu 1, máy có 2
    calls.clear()
    assert restore_cuda_rng(states, 2, fake_set) == 1 and calls == [0]   # lỗi ở GPU 1 bị bỏ qua

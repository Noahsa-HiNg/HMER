"""Test Mốc 4: resume tái lập, greedy decoding nhất quán với teacher forcing, metric, smoke train."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.config import load_config
from src.data import Vocab
from src.decoding.greedy import greedy_decode
from src.metrics import ExpRateMeter, edit_distance
from src.models import CoMER
from src.train import Trainer

ROOT = Path(__file__).resolve().parents[1]

TINY_MODEL = [
    "model.growth_rate=4", "model.num_layers=2", "model.d_model=32", "model.nhead=4",
    "model.dim_feedforward=64",
]


def _tiny_cfg(data_root, *extra: str) -> dict:
    return load_config(
        ROOT / "configs" / "bttr.yaml",
        TINY_MODEL + [
            f"data.root={data_root}", f"data.dict_path={ROOT / 'configs' / 'dictionary.txt'}",
            "data.num_workers=0", "data.subset=24", "data.val_split=2014",
            "train.grad_accum=2", "train.tensorboard=false", "train.log_every=0", "train.save_every=0",
            "train.val_every=100", "train.lr_patience=100000", "eval.max_len=5", *extra,
        ],
    )


# ---------------------------------------------------------------- metric (test bắt buộc #8)
def test_edit_distance():
    assert edit_distance([], []) == 0
    assert edit_distance([1, 2, 3], [1, 2, 3]) == 0
    assert edit_distance([1, 2, 3], [1, 3]) == 1  # xóa
    assert edit_distance([1, 2], [1, 9, 2]) == 1  # chèn
    assert edit_distance([1, 2, 3], [1, 5, 3]) == 1  # thay
    assert edit_distance([1, 2, 3, 4], [4, 3, 2, 1]) == 4
    assert edit_distance("kitten", "sitting") == 3


def test_exprate_meter():
    m = ExpRateMeter()
    m.update([[1, 2], [1, 2, 3], [9, 9, 9], []], [[1, 2], [1, 2], [1, 2, 3], [5]])
    r = m.compute()
    assert r["exprate"] == 0.25 and r["le1"] == 0.75 and r["le2"] == 0.75 and r["le3"] == 1.0 and r["n"] == 4


# ---------------------------------------------------------------- greedy ≡ teacher forcing (dạng không ARM của test #5)
def test_greedy_matches_parallel_logits():
    torch.manual_seed(0)
    cfg = load_config(ROOT / "configs" / "bttr.yaml", TINY_MODEL)["model"]
    m = CoMER.from_config(cfg, 113, Vocab.PAD_IDX).eval()
    img = torch.rand(2, 1, 48, 96)
    mask = torch.zeros(2, 48, 96, dtype=torch.bool)
    mask[1, 30:, :] = True
    mask[1, :, 70:] = True
    img[mask[:, None]] = 0
    # Giải mã tuần tự 12 bước, ghi lại logit mỗi bước
    feat, fmask = m.encoder(img, mask)
    seq = torch.full((2, 1), Vocab.SOS_IDX)
    step_logits = []
    with torch.no_grad():
        for _ in range(12):
            lg = m.decoder(feat, fmask, seq)[:, -1]
            step_logits.append(lg.clone())
            lg[:, [Vocab.PAD_IDX, Vocab.SOS_IDX]] = float("-inf")  # như greedy_decode
            seq = torch.cat([seq, lg.argmax(-1, keepdim=True)], 1)
        parallel = m.decoder(feat, fmask, seq[:, :-1])  # teacher forcing trên chính chuỗi đã sinh
    torch.testing.assert_close(torch.stack(step_logits, 1), parallel, rtol=1e-5, atol=1e-5)
    # greedy_decode trả về đúng chuỗi argmax (cắt tại <eos>)
    out = greedy_decode(m, img, mask, max_len=12)
    for b in range(2):
        row = seq[b, 1:].tolist()
        expect = row[: row.index(Vocab.EOS_IDX)] if Vocab.EOS_IDX in row else row
        assert out[b] == expect


# ---------------------------------------------------------------- resume tái lập
@pytest.mark.data
def test_resume_is_bitwise_identical(data_root, tmp_path):
    dev = torch.device("cpu")
    # A: chạy liền 2 epoch
    a = Trainer(_tiny_cfg(data_root, "train.epochs=2"), tmp_path / "a", dev)
    a.fit(None)
    # B: chạy 1 epoch, lưu; C: process "mới" resume từ checkpoint của B và chạy tiếp tới epoch 2
    b = Trainer(_tiny_cfg(data_root, "train.epochs=1", "train.val_every=1000"), tmp_path / "b", dev)
    b.fit(None)
    c = Trainer(_tiny_cfg(data_root, "train.epochs=2"), tmp_path / "b", dev)
    torch.manual_seed(12345)  # làm bẩn RNG: resume phải tự khôi phục
    c.load(tmp_path / "b" / "last.pt")
    assert c.epoch == 1
    c.fit(None)
    for (k, va), vc in zip(a.model.state_dict().items(), c.model.state_dict().values()):
        assert torch.equal(va, vc), k
    for f in ["last.pt", "best.pt", "log.csv"]:
        assert (tmp_path / "a" / f).exists()


@pytest.mark.data
def test_smoke_overfit_tiny(data_root, tmp_path):
    """Mô hình nhỏ trên 8 mẫu: loss phải giảm mạnh (kiểm tra gradient chảy đúng)."""
    cfg = _tiny_cfg(data_root, "data.subset=8", "data.val_split=train", "data.scale_aug=false",
                    "train.epochs=60", "train.grad_accum=1", "train.lr=0.1")
    t = Trainer(cfg, tmp_path, torch.device("cpu"))
    t.model.train()
    first = t.train_epoch()
    t.epoch += 1
    for _ in range(59):
        last = t.train_epoch()
        t.epoch += 1
    assert last < 0.5 * first, (first, last)


def test_metrics_extended():
    from src.metrics import braces_balanced, length_bucket

    assert braces_balanced("\\frac { a } { b }".split())
    assert not braces_balanced("\\frac { a } b }".split())
    assert not braces_balanced("} {".split())  # sai thứ tự lồng
    assert braces_balanced("\\{ x \\}".split())  # \{ \} là ký hiệu tập hợp, không phải ngoặc nhóm
    assert [length_bucket(n) for n in (1, 10, 11, 20, 21, 50, 51)] == ["<=10", "<=10", "11-20", "11-20", "21-50", "21-50", ">50"]
    words = ["<pad>", "<sos>", "<eos>", "{", "}", "a"]
    m = ExpRateMeter(words)
    m.update([[3, 5, 4], [3, 5], [5] * 12], [[3, 5, 4], [3, 5, 4], [5] * 12])
    r = m.compute()
    assert r["exprate"] == 2 / 3 and abs(r["ter"] - 1 / 18) < 1e-9
    assert r["unbalanced_braces"] == 1 / 3
    assert r["n_len<=10"] == 2 and r["exprate_len<=10"] == 0.5 and r["exprate_len11-20"] == 1.0


def test_set_rng_state_moves_tensors_to_cpu(monkeypatch):
    """Hồi quy (lỗi trên Kaggle): torch.load(map_location='cuda') đưa ByteTensor RNG lên GPU;
    set_rng_state phải tự đưa về CPU. Giả lập bằng tensor có .cpu() bị theo dõi."""
    from src.utils import get_rng_state, set_rng_state

    state = get_rng_state()
    called = []

    class OnDevice(torch.Tensor):  # tensor "giả GPU": ghi lại việc gọi .cpu()
        def cpu(self, *a, **k):
            called.append(True)
            return torch.Tensor(self).as_subclass(torch.Tensor).clone()

    state["torch"] = state["torch"].as_subclass(OnDevice)
    set_rng_state(state)
    assert called

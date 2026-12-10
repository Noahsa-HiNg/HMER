"""Fixture chung. Mã gốc PosFormer (reference/PosFormer) được import để ĐỐI CHIẾU số học.

Mã gốc phụ thuộc pytorch_lightning / torchmetrics / torchvision (không cài trong venv này)
→ tạo module giả tối thiểu, chỉ đủ để import các lớp nn.Module của mã gốc.
Không nạp bất kỳ trọng số nào của mã gốc (mọi so sánh dùng trọng số ngẫu nhiên).
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]          # PosFormer_v2/
HMER = ROOT.parent                                  # thư mục dự án
REF = HMER / "reference" / "PosFormer"
CROHME = HMER / "data" / "crohme"

# tiến trình con của test DDP (mp.spawn) in tiếng Việt: console Windows (cp1258) không mã hoá được → bật UTF-8
os.environ.setdefault("PYTHONUTF8", "1")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _install_stubs() -> None:
    if "pytorch_lightning" not in sys.modules:
        pl = types.ModuleType("pytorch_lightning")

        class LightningModule(nn.Module):
            @property
            def device(self) -> torch.device:
                for p in self.parameters():
                    return p.device
                for b in self.buffers():
                    return b.device
                return torch.device("cpu")

        class LightningDataModule:  # pragma: no cover
            pass

        pl.LightningModule = LightningModule
        pl.LightningDataModule = LightningDataModule
        sys.modules["pytorch_lightning"] = pl
    if "torchmetrics" not in sys.modules:
        tm = types.ModuleType("torchmetrics")

        class Metric:  # pragma: no cover
            def __init__(self, *a, **k) -> None:
                pass

        tm.Metric = Metric
        sys.modules["torchmetrics"] = tm
    try:
        import torchvision  # noqa: F401
    except Exception:
        tv = types.ModuleType("torchvision")
        tvt = types.ModuleType("torchvision.transforms")

        class Compose:  # pragma: no cover
            def __init__(self, ts):
                self.ts = ts

            def __call__(self, x):
                for t in self.ts:
                    x = t(x)
                return x

        class ToTensor:  # pragma: no cover
            def __call__(self, x):
                return torch.from_numpy(np.asarray(x)).float().div(255).unsqueeze(0)

        tvt.Compose, tvt.ToTensor = Compose, ToTensor
        tv.transforms = tvt
        sys.modules["torchvision"] = tv
        sys.modules["torchvision.transforms"] = tvt


@pytest.fixture(scope="session")
def official():
    """Các module của mã gốc (namespace đơn giản)."""
    if not REF.exists():
        pytest.skip("không có reference/PosFormer")
    _install_stubs()
    if str(REF) not in sys.path:
        sys.path.insert(0, str(REF))
    from Pos_Former.datamodule import datamodule as dm
    from Pos_Former.datamodule import label_make_muti as lmm
    from Pos_Former.datamodule import transforms as tfm
    from Pos_Former.model import decoder as dec
    from Pos_Former.model import encoder as enc
    from Pos_Former.utils import utils as ut

    return types.SimpleNamespace(dm=dm, lmm=lmm, tfm=tfm, dec=dec, enc=enc, ut=ut)


@pytest.fixture(scope="session")
def vocab():
    from posformer_v2.dataio import Vocab

    return Vocab(ROOT / "configs" / "dictionary.txt")


@pytest.fixture(scope="session")
def pf(vocab):
    from posformer_v2.dataio import PosForest

    return PosForest(vocab)


@pytest.fixture(scope="session")
def crohme_captions():
    """{split: [(tên, token)]} – bỏ qua nếu chưa giải nén dữ liệu."""
    from posformer_v2.dataio import read_captions

    if not CROHME.exists():
        pytest.skip("chưa có data/crohme")
    return {s: read_captions(CROHME / s / "caption.txt") for s in ("train", "2014", "2016", "2019")}

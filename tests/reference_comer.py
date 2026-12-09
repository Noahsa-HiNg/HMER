"""Nạp code CoMER chính thức (reference/CoMER) để đối chiếu số học trong test.

Code gốc phụ thuộc pytorch_lightning / torchmetrics / torchvision (cũ); ta chỉ cần phần model,
nên thay các thư viện đó bằng stub tối thiểu. Trả về None nếu không có reference/CoMER hoặc einops.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

REF = Path(__file__).resolve().parents[1] / "reference" / "CoMER"


def _install_stubs() -> None:
    if "pytorch_lightning" not in sys.modules:
        pl = types.ModuleType("pytorch_lightning")

        class LightningModule(nn.Module):
            @property
            def device(self) -> torch.device:
                p = next(self.parameters(), None)
                if p is None:
                    b = next(self.buffers(), None)
                    return b.device if b is not None else torch.device("cpu")
                return p.device

        pl.LightningModule = LightningModule
        pl.LightningDataModule = object
        sys.modules["pytorch_lightning"] = pl
    if "torchmetrics" not in sys.modules:
        tm = types.ModuleType("torchmetrics")
        tm.Metric = object
        sys.modules["torchmetrics"] = tm
    if "torchvision" not in sys.modules:
        tv = types.ModuleType("torchvision")
        tv.transforms = types.ModuleType("torchvision.transforms")
        sys.modules["torchvision"] = tv
        sys.modules["torchvision.transforms"] = tv.transforms


def load_reference():
    """Trả về module `comer.model.comer` của code gốc, hoặc None."""
    if not (REF / "comer").exists():
        return None
    try:
        import einops  # noqa: F401
    except ImportError:
        return None
    _install_stubs()
    if str(REF) not in sys.path:
        sys.path.insert(0, str(REF))
    import comer.model.comer as ref_comer

    return ref_comer


def map_reference_state_dict(ref_sd: dict) -> dict:
    """Đổi tên tham số của model gốc sang tên trong src/models (cấu trúc giữ nguyên)."""
    out = {}
    for k, v in ref_sd.items():
        if k == "decoder.pos_enc.pe":  # buffer cố định, bên ta không lưu vào state_dict
            continue
        k = k.replace("encoder.model.", "encoder.densenet.")
        k = k.replace("decoder.model.layers.", "decoder.layers.")
        k = k.replace("decoder.model.arm.", "decoder.arm.")
        out[k] = v
    return out

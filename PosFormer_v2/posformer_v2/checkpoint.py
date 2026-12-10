"""Lưu / nạp checkpoint (ghi nguyên tử để không hỏng file khi bị ngắt giữa chừng) + trạng thái RNG."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def capture_rng() -> dict[str, Any]:
    # trạng thái numpy lưu bằng kiểu Python thuần (list/int/float): pickle chứa ndarray của numpy 2.x
    # không nạp được ở numpy 1.x → resume chéo máy (Modal ↔ Kaggle) sẽ hỏng
    name, keys, pos, has_gauss, cached = np.random.get_state()
    st: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": (str(name), [int(k) for k in keys], int(pos), int(has_gauss), float(cached)),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def restore_rng(st: dict[str, Any]) -> None:
    random.setstate(st["python"])
    name, keys, pos, has_gauss, cached = st["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(st["torch"].cpu() if hasattr(st["torch"], "cpu") else st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        restore_cuda_rng(st["cuda"], torch.cuda.device_count(), torch.cuda.set_rng_state)


def restore_cuda_rng(states: list, n_devices: int, set_state) -> int:
    """Nạp RNG CUDA cho min(số trạng thái đã lưu, số GPU hiện có) GPU; trả về số GPU đã nạp.
    Checkpoint có thể đến từ máy khác số GPU (Kaggle 2 × T4 → Modal 1 × A100): GPU thừa / thiếu bỏ qua,
    lỗi nạp cũng bỏ qua – RNG CUDA chỉ ảnh hưởng dropout, không đáng làm hỏng việc resume."""
    done = 0
    for i, s in enumerate(list(states)[:max(n_devices, 0)]):
        try:
            set_state(s.cpu() if hasattr(s, "cpu") else s, i)
            done += 1
        except Exception:  # noqa: BLE001
            pass
    return done


def save_atomic(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    # weights_only=False vì checkpoint chứa cả trạng thái RNG/cấu hình do chính ta ghi
    return torch.load(path, map_location=map_location, weights_only=False)

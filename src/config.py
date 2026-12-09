"""Đọc config YAML: hỗ trợ kế thừa `_base_` và ghi đè từ dòng lệnh dạng `a.b=value`."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Đọc YAML (đệ quy theo `_base_`, đường dẫn tương đối với file hiện tại), rồi áp overrides."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = cfg.pop("_base_", None)
    if base is not None:
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    for ov in overrides or []:
        key, _, raw = ov.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(raw)  # "0.1" -> float, "true" -> bool, "[1,2]" -> list
    return cfg

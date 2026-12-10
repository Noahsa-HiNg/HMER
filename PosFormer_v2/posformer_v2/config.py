"""Cấu hình: file YAML + ghi đè bằng argparse.

Thứ tự ưu tiên (sau ghi đè trước):
  1. file YAML (`--config`), có thể kế thừa file khác qua khoá `_base_`;
  2. các cờ tắt (`--epochs`, `--lr`, `--out`, ...);
  3. `--set khoa.con=gia_tri` (lặp được; giá trị được đọc bằng YAML nên `0.08`,
     `true`, `[55, 75]` đều ra đúng kiểu).

Ví dụ:
  python -m posformer_v2.train --config configs/posformer_v2.yaml \
      --epochs 90 --set sched.milestones=[55,75] --set train.precision=bf16
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Đọc YAML; nếu có `_base_` thì nạp file gốc (đường dẫn tương đối theo file hiện tại) rồi gộp."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base is not None:
        base_cfg = load_yaml(path.parent / base)
        cfg = deep_update(base_cfg, cfg)
    return cfg


def deep_update(base: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    """Gộp đệ quy `upd` vào bản sao của `base`."""
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_by_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = cfg
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def get_by_path(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


# cờ tắt → khoá trong cấu hình
_SHORTCUTS: dict[str, str] = {
    "epochs": "train.epochs",
    "lr": "optim.lr",
    "batch_size": "data.train_batch_size",
    "precision": "train.precision",
    "out": "out",
    "resume": "resume",
    "device": "device",
    "seed": "seed",
    "data_root": "data.root",
    "num_workers": "data.num_workers",
    "milestones": "sched.milestones",
    "extra": "data.extra_train_sets",
}


def add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", required=True, help="file YAML cấu hình")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="KEY=VALUE", help="ghi đè một khoá, ví dụ --set optim.lr=0.04")
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--batch-size", dest="batch_size", type=int)
    p.add_argument("--precision", choices=["fp32", "tf32", "bf16", "fp16"])
    p.add_argument("--out", help="thư mục output (checkpoint, log)")
    p.add_argument("--resume", help="auto | none | đường dẫn checkpoint")
    p.add_argument("--device", help="cuda | cpu | cuda:1 ...")
    p.add_argument("--seed", type=int)
    p.add_argument("--data-root", dest="data_root")
    p.add_argument("--num-workers", dest="num_workers", type=int)
    p.add_argument("--milestones", type=int, nargs="+")
    p.add_argument("--extra", nargs="*", help="thư mục dữ liệu train bổ sung (caption.txt + img/)")


def build_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_yaml(args.config)
    for name, key in _SHORTCUTS.items():
        val = getattr(args, name, None)
        if val is not None:
            set_by_path(cfg, key, val)
    for item in args.overrides:
        if "=" not in item:
            raise ValueError(f"--set cần dạng KEY=VALUE, nhận được: {item!r}")
        k, v = item.split("=", 1)
        set_by_path(cfg, k.strip(), yaml.safe_load(v))
    return cfg


def dump_config(cfg: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def config_to_str(cfg: dict[str, Any]) -> str:
    return json.dumps(cfg, ensure_ascii=False, indent=2)

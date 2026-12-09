"""Giải mã: greedy (nhanh, để chẩn đoán) và approximate joint search (giống paper)."""

from __future__ import annotations

import torch

from .beam_search import Hypothesis, approximate_joint_search, beam_search
from .greedy import greedy_decode

__all__ = ["Hypothesis", "approximate_joint_search", "beam_search", "decode_batch", "greedy_decode"]


@torch.no_grad()
def decode_batch(model, img: torch.Tensor, img_mask: torch.Tensor, eval_cfg: dict) -> list[list[int]]:
    """Giải mã một batch theo `eval.decode` trong config: "ajs" (mặc định, như paper) hoặc "greedy"."""
    method = eval_cfg.get("decode", "ajs")
    if method == "greedy":
        return greedy_decode(model, img, img_mask, eval_cfg["max_len"])
    if method == "ajs":
        hyps = approximate_joint_search(
            model, img, img_mask, eval_cfg["beam_size"], eval_cfg["max_len"], eval_cfg["alpha"],
            eval_cfg.get("temperature", 1.0),
        )
        return [h.seq for h in hyps]
    raise ValueError(f"eval.decode không hợp lệ: {method}")

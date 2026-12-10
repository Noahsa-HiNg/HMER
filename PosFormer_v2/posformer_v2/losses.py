"""Hàm mất mát – chép `ce_loss_all` + công thức trộn trong `training_step` của mã gốc.

L = (L_rec + 0,25·L_layer + 0,25·L_pos) / 1,5
- L_rec  : CE trung bình trên mọi vị trí out ≠ PAD của cả hai chiều;
- L_layer, L_pos: CE (độ sâu / vị trí) trung bình trên CÙNG các vị trí out ≠ PAD.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

PAD_IDX = 0


def posformer_loss(out_hat: torch.Tensor, out: torch.Tensor, layer_hat: torch.Tensor | None,
                   layer_t: torch.Tensor | None, pos_hat: torch.Tensor | None, pos_t: torch.Tensor | None,
                   layer_weight: float = 0.25, pos_weight: float = 0.25, normalize: float = 1.5,
                   ) -> dict[str, torch.Tensor]:
    """out_hat [b, l, V], out [b, l]; layer_hat [b, l, 5]; pos_hat [b, l, 6]."""
    flat = out.reshape(-1)
    rec = F.cross_entropy(out_hat.float().reshape(-1, out_hat.size(-1)), flat, ignore_index=PAD_IDX)
    if layer_hat is None or pos_hat is None:
        return {"loss": rec, "rec": rec}
    flag = flat != PAD_IDX
    layer = F.cross_entropy(layer_hat.float().reshape(-1, layer_hat.size(-1)), layer_t.reshape(-1),
                            reduction="none")[flag].mean()
    pos = F.cross_entropy(pos_hat.float().reshape(-1, pos_hat.size(-1)), pos_t.reshape(-1),
                          reduction="none")[flag].mean()
    total = (rec + layer_weight * layer + pos_weight * pos) / normalize
    return {"loss": total, "rec": rec, "layer": layer, "pos": pos}

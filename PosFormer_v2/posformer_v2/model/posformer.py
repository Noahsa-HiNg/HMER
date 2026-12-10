"""PosFormer = Encoder (DenseNet) + Decoder (ARM + IAC) + PosDecoder (chỉ lúc train)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ..dataio.vocab import Vocab
from .decoder import Decoder, PosDecoder
from .encoder import Encoder


class PosFormer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, growth_rate: int = 24, num_layers: int = 16,
                 nhead: int = 8, num_decoder_layers: int = 3, dim_feedforward: int = 1024, dropout: float = 0.3,
                 dc: int = 32, cross_coverage: bool = True, self_coverage: bool = True,
                 iac_ids: tuple[int, ...] = (), pos_decoder: bool = True) -> None:
        super().__init__()
        self.encoder = Encoder(d_model=d_model, growth_rate=growth_rate, num_layers=num_layers)
        kw = dict(d_model=d_model, nhead=nhead, num_decoder_layers=num_decoder_layers,
                  dim_feedforward=dim_feedforward, dropout=dropout, dc=dc, cross_coverage=cross_coverage,
                  self_coverage=self_coverage, iac_ids=iac_ids)
        self.decoder = Decoder(vocab_size=vocab_size, **kw)
        self.posdecoder = PosDecoder(**kw) if pos_decoder else None

    def forward(self, img: torch.Tensor, img_mask: torch.Tensor, tgt: torch.Tensor, pf_in: torch.Tensor | None
                ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """img [b, 1, H, W], img_mask [b, H, W], tgt [2b, l] (L2R rồi R2L), pf_in [2b, l, 5].

        Trả về (logit ký hiệu [2b, l, V], logit độ sâu [2b, l, 5], logit vị trí [2b, l, 6]).
        """
        feature, mask = self.encoder(img, img_mask)          # [b, h, w, d]
        feature = torch.cat((feature, feature), dim=0)       # [2b, h, w, d] – mỗi ảnh 2 lần (2 chiều)
        mask = torch.cat((mask, mask), dim=0)
        out, _ = self.decoder(feature, mask, tgt)
        if self.posdecoder is None or pf_in is None:
            return out, None, None
        out_layer, out_pos, _ = self.posdecoder(feature, mask, tgt, pf_in)
        return out, out_layer, out_pos


def iac_token_ids(vocab: Vocab, enabled: bool) -> tuple[int, ...]:
    """Token đầu vào bị loại khỏi coverage (mã gốc: `{`=110, `^`=82, `_`=83)."""
    return (vocab.id("{"), vocab.id("^"), vocab.id("_")) if enabled else ()


def build_model(cfg: dict[str, Any], vocab: Vocab) -> PosFormer:
    m = cfg["model"]
    return PosFormer(
        vocab_size=len(vocab), d_model=m["d_model"], growth_rate=m["growth_rate"], num_layers=m["num_layers"],
        nhead=m["nhead"], num_decoder_layers=m["num_decoder_layers"], dim_feedforward=m["dim_feedforward"],
        dropout=m["dropout"], dc=m["dc"], cross_coverage=m["cross_coverage"], self_coverage=m["self_coverage"],
        iac_ids=iac_token_ids(vocab, bool(m.get("iac", True))), pos_decoder=bool(m.get("pos_decoder", True)),
    )

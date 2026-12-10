"""Từ điển token LaTeX (giống `CROHMEVocab` của mã gốc: PAD=0, SOS=1, EOS=2, rồi 110 token)."""
from __future__ import annotations

from pathlib import Path


class Vocab:
    PAD_IDX = 0
    SOS_IDX = 1
    EOS_IDX = 2

    def __init__(self, dict_path: str | Path) -> None:
        self.word2idx: dict[str, int] = {"<pad>": self.PAD_IDX, "<sos>": self.SOS_IDX, "<eos>": self.EOS_IDX}
        with open(dict_path, "r", encoding="utf-8") as f:
            for line in f.readlines():
                w = line.strip()
                if not w:
                    continue
                if w in self.word2idx:
                    raise ValueError(f"token trùng trong từ điển: {w!r}")
                self.word2idx[w] = len(self.word2idx)
        self.idx2word: dict[int, str] = {v: k for k, v in self.word2idx.items()}

    def __len__(self) -> int:
        return len(self.word2idx)

    def __contains__(self, token: str) -> bool:
        return token in self.word2idx

    def id(self, token: str) -> int:
        return self.word2idx[token]

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.word2idx[w] for w in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.idx2word[i] for i in ids]

    def to_label(self, ids: list[int]) -> str:
        """Chuỗi token cách nhau bởi dấu cách – dùng để so khớp ExpRate (như `indices2label`)."""
        return " ".join(self.decode(ids))

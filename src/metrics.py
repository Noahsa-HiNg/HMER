"""Metric đánh giá HMER.

* ExpRate: tỉ lệ biểu thức dự đoán khớp HOÀN TOÀN với nhãn (so chuỗi token).
* ≤k lỗi: tỉ lệ mẫu có edit distance (theo token) ≤ k, k = 1, 2, 3.
* Token error rate (TER, kiểu CER ở mức token): Σ edit distance / Σ độ dài nhãn.
* Tỉ lệ dự đoán sai cú pháp: ngoặc nhọn {} không cân (phục vụ phân tích lỗi).
* ExpRate theo nhóm độ dài nhãn: ≤10, 11–20, 21–50, >50 token.
"""

from __future__ import annotations

from collections.abc import Sequence

LENGTH_BUCKETS = ((0, 10, "<=10"), (11, 20, "11-20"), (21, 50, "21-50"), (51, 10**9, ">50"))


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Khoảng cách Levenshtein giữa hai chuỗi token (chèn/xóa/thay đều tốn 1)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def braces_balanced(tokens: Sequence[str]) -> bool:
    """Ngoặc nhọn LaTeX `{`/`}` có cân và lồng đúng thứ tự hay không (`\\{`, `\\}` là ký hiệu, bỏ qua)."""
    depth = 0
    for t in tokens:
        if t == "{":
            depth += 1
        elif t == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def length_bucket(n: int) -> str:
    for lo, hi, name in LENGTH_BUCKETS:
        if lo <= n <= hi:
            return name
    raise ValueError(n)


class ExpRateMeter:
    """Tích lũy (dự đoán, nhãn) rồi tính toàn bộ metric một lần."""

    def __init__(self, idx2word: Sequence[str] | None = None) -> None:
        self.idx2word = idx2word  # để kiểm tra cú pháp ngoặc; None thì bỏ qua metric đó
        self.dists: list[int] = []
        self.lens: list[int] = []
        self.preds: list[list[int]] = []

    def update(self, preds: list[list[int]], targets: list[list[int]]) -> None:
        for p, t in zip(preds, targets):
            self.dists.append(edit_distance(p, t))
            self.lens.append(len(t))
            self.preds.append(list(p))

    def compute(self) -> dict[str, float]:
        n = len(self.dists)
        d = max(n, 1)
        res: dict[str, float] = {"n": n, "exprate": sum(x == 0 for x in self.dists) / d}
        for k in (1, 2, 3):
            res[f"le{k}"] = sum(x <= k for x in self.dists) / d
        res["ter"] = sum(self.dists) / max(sum(self.lens), 1)
        if self.idx2word is not None:
            bad = sum(not braces_balanced([self.idx2word[i] for i in p]) for p in self.preds)
            res["unbalanced_braces"] = bad / d
        for _, _, name in LENGTH_BUCKETS:
            idx = [i for i, L in enumerate(self.lens) if length_bucket(L) == name]
            res[f"n_len{name}"] = len(idx)
            res[f"exprate_len{name}"] = sum(self.dists[i] == 0 for i in idx) / max(len(idx), 1)
        return res

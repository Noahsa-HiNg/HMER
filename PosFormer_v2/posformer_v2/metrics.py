"""Metric: ExpRate, ≤1/≤2/≤3 lỗi (edit distance theo token), token error rate, phân tích theo độ dài."""
from __future__ import annotations

from dataclasses import dataclass, field

LENGTH_BUCKETS: list[tuple[str, int, int]] = [("<=10", 0, 10), ("11-20", 11, 20), ("21-50", 21, 50), (">50", 51, 10**9)]


def edit_distance(a: list[str], b: list[str]) -> int:
    """Levenshtein theo token (thay thế / chèn / xoá đều tốn 1)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def braces_balanced(tokens: list[str]) -> bool:
    depth = 0
    for t in tokens:
        if t == "{":
            depth += 1
        elif t == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


@dataclass
class ExpRateMeter:
    n: int = 0
    correct: int = 0
    le: dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0, 3: 0})
    edits: int = 0
    ref_tokens: int = 0
    unbalanced: int = 0
    by_len: dict[str, list[int]] = field(default_factory=lambda: {k: [0, 0] for k, _, _ in LENGTH_BUCKETS})
    rows: list[dict] = field(default_factory=list)

    def update(self, name: str, pred: list[str], label: list[str]) -> None:
        d = edit_distance(pred, label)
        ok = pred == label  # ExpRate: khớp hoàn toàn chuỗi token (như so chuỗi của mã gốc)
        self.n += 1
        self.correct += int(ok)
        for k in self.le:
            self.le[k] += int(d <= k)
        self.edits += d
        self.ref_tokens += len(label)
        self.unbalanced += int(not braces_balanced(pred))
        for key, lo, hi in LENGTH_BUCKETS:
            if lo <= len(label) <= hi:
                self.by_len[key][0] += 1
                self.by_len[key][1] += int(ok)
                break
        self.rows.append({"name": name, "label": " ".join(label), "pred": " ".join(pred), "correct": int(ok),
                          "edit_distance": d, "label_len": len(label)})

    def summary(self) -> dict:
        n = max(self.n, 1)
        return {
            "n": self.n,
            "exprate": 100.0 * self.correct / n,
            "le1": 100.0 * self.le[1] / n,
            "le2": 100.0 * self.le[2] / n,
            "le3": 100.0 * self.le[3] / n,
            "token_error_rate": 100.0 * self.edits / max(self.ref_tokens, 1),
            "unbalanced_braces": 100.0 * self.unbalanced / n,
            "by_length": {k: {"n": v[0], "exprate": (100.0 * v[1] / v[0]) if v[0] else None}
                          for k, v in self.by_len.items()},
        }

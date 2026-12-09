"""Position Forest Coding (Algorithm 1 của PosFormer) – thuần Python, không cần torch.

Mỗi token LaTeX được gán một *identifier* là chuỗi gồm M / L / R:
    M = thân (root), L = phần trên (upper), R = phần dưới (lower).
Từ identifier suy ra:
    nested level   = len(identifier) - 1          (0..3)
    relative pos   = identifier[-1]               (M / L / R)

Quy ước (khớp Hình 1 và Hình 3 của paper):
  * `^`  -> nội dung của nhóm {..} là L          * `_`     -> R
  * `\\sqrt` -> nội dung là R (chỉ số căn [n] là L)
  * `\\frac` -> tử số là L, mẫu số là R
  * Các token kích hoạt (`^`, `_`, `\\frac`, `\\sqrt`) và dấu `{` mở nhóm giữ identifier của
    ngữ cảnh ngoài; nội dung nhóm và dấu `}` đóng nhóm nhận thêm 1 ký tự (L/R).
  * Cấu trúc lồng nhau -> identifier dài dần (vd. "MLLR").
"""
from typing import List, Optional, Tuple

STRUCT_SYMBOLS = {"^", "_", "{", "}", "\\limits"}   # Ω: structure symbols (không có thực thể trên ảnh)
MAX_LEVEL = 3                                          # U: số mức lồng tối đa được dự đoán


def _match_brace(t: List[str], p: int) -> int:
    depth = 0
    for i in range(p, len(t)):
        if t[i] == "{":
            depth += 1
        elif t[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _group(t: List[str], p: int, r: int) -> Optional[Tuple[int, int, int]]:
    """Nhóm bắt đầu tại p. Trả về (start, end, next): token [start, end) gồm nội dung + dấu '}' đóng."""
    if p >= r:
        return None
    if t[p] == "{":
        close = _match_brace(t, p)
        if close < 0 or close >= r:
            return None
        return p + 1, close + 1, close + 1
    if t[p] == "}":
        return None
    return p, p + 1, p + 1                               # token đơn không có ngoặc: x^2


def forest_codes(tokens: List[str]) -> List[str]:
    t = list(tokens)
    ids = ["M"] * len(t)

    def mark(s, e, ch):
        for k in range(s, e):
            ids[k] += ch

    def scan(l, r):
        i = l
        while i < r:
            tk = t[i]
            if tk in ("^", "_"):
                g = _group(t, i + 1, r)
                if g:
                    s, e, nxt = g
                    mark(s, e, "L" if tk == "^" else "R"); scan(s, e); i = nxt; continue
            elif tk == "\\sqrt":
                p = i + 1
                if p < r and t[p] == "[":                # căn bậc n: \sqrt [ n ] { x }
                    j = next((k for k in range(p, r) if t[k] == "]"), -1)
                    if j > 0:
                        mark(p + 1, j, "L"); scan(p + 1, j); p = j + 1
                g = _group(t, p, r)
                if g:
                    s, e, nxt = g
                    mark(s, e, "R"); scan(s, e); i = nxt; continue
            elif tk == "\\frac":
                g1 = _group(t, i + 1, r)
                if g1:
                    s, e, nxt = g1
                    mark(s, e, "L"); scan(s, e)
                    g2 = _group(t, nxt, r)
                    if g2:
                        s2, e2, nxt2 = g2
                        mark(s2, e2, "R"); scan(s2, e2); i = nxt2
                    else:
                        i = nxt
                    continue
            i += 1

    scan(0, len(t))
    return ids


def level_and_pos(code: str) -> Tuple[int, str]:
    return min(len(code) - 1, MAX_LEVEL), code[-1]


if __name__ == "__main__":
    # Ví dụ Hình 3 của paper
    s = r"A y ^ { 3 } _ { 1 } + \frac { y ^ { \beta _ { 1 } } _ { 2 } B } { C }".split()
    got = dict(zip(range(len(s)), forest_codes(s)))
    for tok, c in zip(s, forest_codes(s)):
        print(f"{tok:8s} {c:6s} level={level_and_pos(c)[0]} pos={level_and_pos(c)[1]}")
    exp = {"A": "M", "3": "ML", "1": None, "+": "M", "B": "ML", "C": "MR", "2": "MLR", "y": None, r"\beta": "MLL"}
    c = dict()
    for tok, code in zip(s, forest_codes(s)):
        c.setdefault(tok, []).append(code)
    assert c["A"] == ["M"] and c["3"] == ["ML"] and c["+"] == ["M"]
    assert c["B"] == ["ML"] and c["C"] == ["MR"] and c["2"] == ["MLR"] and c[r"\beta"] == ["MLL"]
    assert c["1"] == ["MR", "MLLR"] and c["y"] == ["M", "ML"]
    # ví dụ Hình 1: a x ^ { 2 } -> level 0 0 0 0 1
    s2 = "a x ^ { 2 }".split()
    print(forest_codes(s2))
    print("OK")

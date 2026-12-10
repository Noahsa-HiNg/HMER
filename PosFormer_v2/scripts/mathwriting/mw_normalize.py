"""Chuyển nhãn MathWriting (`normalizedLabel`, đối chiếu với `label` gốc) về đúng quy ước token CROHME.

Quy ước CROHME (đã khảo sát trên caption): token cách nhau bởi dấu cách, chỉ 110 token
của từ điển; `^`/`_` luôn kèm `{ }`; có cả hai chỉ số thì `_` trước `^`; `\\limits` đứng
ngay sau `\\sum`/`\\int`/`\\lim` khi (và chỉ khi) theo sau là `_`; số tách từng chữ số.

Đặc điểm `normalizedLabel` (README MathWriting): tên hàm mất dấu `\\` (`log`, `sin`),
`\\cdots` → `\\cdot\\cdot\\cdot`, `\\ldots` → `...`, `\\left`/`\\right` bị bỏ, chỉ số luôn
có ngoặc, `\\binom` → ma trận, `'` → `^{\\prime}`.

Quy tắc (chặt – thà bỏ mẫu còn hơn nhãn sai):
  - `\\le \\ge \\ne` → `\\leq \\geq \\neq`; bỏ lệnh khoảng trắng (`\\,` `\\;` `\\!` `\\quad`);
  - chuỗi chữ `sin cos tan log lim` → lệnh tương ứng, CHỈ khi số lần xuất hiện khớp đúng
    số lệnh trong `label` gốc (không khớp → bỏ mẫu);
  - `\\cdot\\cdot\\cdot` → `\\cdots`, `...` → `\\ldots` (đối chiếu số lần với `label`);
  - chèn `\\limits` sau `\\sum`/`\\int`/`\\lim` nếu ngay sau là `_`;
  - bỏ mẫu có tên hàm / lệnh ngoài từ điển (`\\ln \\exp \\max \\operatorname \\text ...`),
    ma trận, ký hiệu ngoài từ điển (chữ hoa D J K O Q U W Z, `* : ;`, `\\epsilon` ...);
  - kiểm tra cấu trúc: ngoặc cân, `^ _` theo sau bởi `{`, `\\frac {..} {..}`,
    `\\sqrt {..}` hoặc `\\sqrt [..] {..}`.
"""
from __future__ import annotations

import re
from pathlib import Path

TOKEN_RE = re.compile(r"\\[a-zA-Z]+|\\.|\S")
SPACING = {"\\,", "\\;", "\\!", "\\:", "\\ ", "\\quad", "\\qquad"}
RENAME = {"\\le": "\\leq", "\\ge": "\\geq", "\\ne": "\\neq", "\\to": "\\rightarrow", "\\lt": "<", "\\gt": ">"}
FUNCS = ["sin", "cos", "tan", "log", "lim"]
# lệnh trong `label` gốc khiến mẫu bị bỏ (tên hàm ngoài từ điển → bị biến thành chữ cái thường)
REJECT_LABEL_CMDS = {
    "ln", "exp", "max", "min", "det", "arg", "sec", "csc", "cot", "sinh", "cosh", "tanh", "coth", "arcsin",
    "arccos", "arctan", "deg", "gcd", "inf", "sup", "liminf", "limsup", "ker", "dim", "hom", "lg", "Pr", "mod",
    "bmod", "pmod", "operatorname", "text", "textrm", "textbf", "textit", "mbox", "mathcal", "mathfrak",
    "mathscr", "mathbb", "boldsymbol", "not", "displaystyle",
}
LIMITS_BEFORE_SUB = {"\\sum", "\\int", "\\lim"}


def tokenize(s: str) -> list[str]:
    return TOKEN_RE.findall(s)


def _count_cmd(label: str, name: str) -> int:
    return len(re.findall(r"\\" + name + r"(?![a-zA-Z])", label))


def _find_runs(toks: list[str], word: str) -> list[int]:
    """Vị trí bắt đầu các lần xuất hiện của chuỗi chữ `word` (mỗi chữ là một token)."""
    w = list(word)
    out, i = [], 0
    while i <= len(toks) - len(w):
        if toks[i:i + len(w)] == w:
            out.append(i)
            i += len(w)
        else:
            i += 1
    return out


def _replace_runs(toks: list[str], word: str, cmd: str) -> list[str]:
    starts = set(_find_runs(toks, word))
    out, i = [], 0
    while i < len(toks):
        if i in starts:
            out.append(cmd)
            i += len(word)
        else:
            out.append(toks[i])
            i += 1
    return out


def _group_runs(toks: list[str], unit: str, n: int, repl: str) -> tuple[list[str], int]:
    """Gộp đúng n token `unit` liên tiếp (không dài hơn) thành `repl`; trả về (token, số lần gộp)."""
    out, i, k = [], 0, 0
    while i < len(toks):
        if (toks[i:i + n] == [unit] * n and (i + n >= len(toks) or toks[i + n] != unit)
                and (i == 0 or toks[i - 1] != unit)):
            out.append(repl)
            i += n
            k += 1
        else:
            out.append(toks[i])
            i += 1
    return out, k


def _match(toks: list[str], i: int, op: str, cl: str) -> int:
    """Vị trí ngoặc đóng khớp với ngoặc mở tại i; -1 nếu không có."""
    if i >= len(toks) or toks[i] != op:
        return -1
    d = 0
    for j in range(i, len(toks)):
        if toks[j] == op:
            d += 1
        elif toks[j] == cl:
            d -= 1
            if d == 0:
                return j
    return -1


def has_bare_group(toks: list[str]) -> bool:
    """True nếu có `{` không phải đối số: hợp lệ khi đứng sau `^ _ \\frac \\sqrt`, sau `}` đóng tử số
    của `\\frac`, hoặc sau `]` đóng chỉ số của `\\sqrt [ ]`. (Giả định ngoặc nhọn đã cân.)"""
    brace_open: dict[int, int] = {}
    st: list[int] = []
    for i, t in enumerate(toks):
        if t == "{":
            st.append(i)
        elif t == "}" and st:
            brace_open[i] = st.pop()
    sq_open: dict[int, int] = {}
    st = []
    for i, t in enumerate(toks):
        if t == "[":
            st.append(i)
        elif t == "]" and st:
            sq_open[i] = st.pop()
    for i, t in enumerate(toks):
        if t != "{":
            continue
        prev = toks[i - 1] if i > 0 else None
        if prev in ("^", "_", "\\frac", "\\sqrt"):
            continue
        if prev == "}" and brace_open.get(i - 1, 0) > 0 and toks[brace_open[i - 1] - 1] == "\\frac":
            continue
        if prev == "]" and sq_open.get(i - 1, 0) > 0 and toks[sq_open[i - 1] - 1] == "\\sqrt":
            continue
        return True
    return False


def check_structure(toks: list[str]) -> str | None:
    """None nếu hợp lệ, ngược lại là lý do."""
    depth = 0
    for t in toks:
        depth += (t == "{") - (t == "}")
        if depth < 0:
            return "brace_unbalanced"
    if depth != 0:
        return "brace_unbalanced"
    # CROHME train không có nhóm `{ }` trơn (không làm đối số của ^ _ \frac \sqrt) hay nhóm rỗng
    if has_bare_group(toks):
        return "bare_group"
    for i, t in enumerate(toks):
        if t == "{" and i + 1 < len(toks) and toks[i + 1] == "}":
            return "empty_group"
    for i, t in enumerate(toks):
        if t in ("^", "_"):
            if i + 1 >= len(toks) or toks[i + 1] != "{":
                return "script_without_brace"
        elif t == "\\frac":
            e1 = _match(toks, i + 1, "{", "}")
            if e1 < 0 or _match(toks, e1 + 1, "{", "}") < 0:
                return "bad_frac"
        elif t == "\\sqrt":
            if i + 1 < len(toks) and toks[i + 1] == "[":
                e1 = _match(toks, i + 1, "[", "]")
                if e1 < 0 or _match(toks, e1 + 1, "{", "}") < 0:
                    return "bad_sqrt"
            elif _match(toks, i + 1, "{", "}") < 0:
                return "bad_sqrt"
        elif t == "\\limits":
            if i == 0 or toks[i - 1] not in LIMITS_BEFORE_SUB or i + 1 >= len(toks) or toks[i + 1] != "_":
                return "bad_limits"
    return None


def convert(normalized: str, label: str, vocab: set[str]) -> tuple[list[str] | None, str]:
    """→ (token CROHME hoặc None, lý do). Lý do 'ok' khi thành công."""
    for c in re.findall(r"\\([a-zA-Z]+)", label):
        if c in REJECT_LABEL_CMDS:
            return None, f"label_cmd:{c}"
    toks = [t for t in tokenize(normalized) if t not in SPACING]
    toks = [RENAME.get(t, t) for t in toks]
    if any(t in ("\\begin", "\\end", "&", "\\\\") for t in toks):
        return None, "matrix"
    # tên hàm: chuỗi chữ → lệnh, chỉ khi khớp số lần với label gốc
    for f in FUNCS:
        n_norm = len(_find_runs(toks, f))
        n_lab = _count_cmd(label, f)
        if n_norm != n_lab:
            return None, f"func_mismatch:{f}"
        if n_norm:
            toks = _replace_runs(toks, f, "\\" + f)
    # dấu ba chấm
    toks, n_c = _group_runs(toks, "\\cdot", 3, "\\cdots")
    if n_c != _count_cmd(label, "cdots"):
        return None, "cdots_mismatch"
    toks, n_l = _group_runs(toks, ".", 3, "\\ldots")
    n_l_lab = _count_cmd(label, "ldots") + _count_cmd(label, "dots") + len(re.findall(r"(?<!\\)\.\.\.", label))
    if n_l != n_l_lab:
        return None, "ldots_mismatch"
    # \limits như CROHME
    out: list[str] = []
    for i, t in enumerate(toks):
        out.append(t)
        if t in LIMITS_BEFORE_SUB and i + 1 < len(toks) and toks[i + 1] == "_":
            out.append("\\limits")
    toks = out
    bad = sorted({t for t in toks if t not in vocab})
    if bad:
        return None, "oov:" + bad[0]
    why = check_structure(toks)
    if why:
        return None, why
    return toks, "ok"


def load_vocab(dict_path: str | Path) -> set[str]:
    return {ln.strip() for ln in Path(dict_path).read_text(encoding="utf-8").splitlines() if ln.strip()}

"""Kiểm thử bộ chuyển nhãn MathWriting → token CROHME và bộ render (scripts/mathwriting).

Mục tiêu: quy tắc chặt (thà bỏ mẫu còn hơn nhãn sai) nhưng KHÔNG loại oan caption CROHME nào,
và ảnh render ra đúng định dạng CROHME (nhị phân, nét trắng/nền đen, lề 12/11/12/11).
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

from .conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "mathwriting"))
import mw_normalize as mn  # noqa: E402
from mw_render import MARGIN_TBLR, draw, median_cc_height, render_to_target  # noqa: E402
from style_stats import image_style  # noqa: E402

VOCAB = mn.load_vocab(ROOT / "configs" / "dictionary.txt")


def test_all_crohme_captions_pass_structure(crohme_captions):
    """12.166 caption CROHME (train/2014/2016/2019) đều qua mọi luật cấu trúc → luật không quá chặt."""
    n, bad = 0, []
    for split, rows in crohme_captions.items():
        for name, toks in rows:
            n += 1
            why = mn.check_structure(toks)
            if why is not None:
                bad.append((split, name, why, " ".join(toks)))
    assert n > 12000
    assert not bad, bad[:5]


@pytest.mark.parametrize("normalized, label, expected", [
    # \limits chỉ chèn khi ngay sau là `_` (như CROHME)
    ("\\sum_{i=1}^{n}x_{i}", "\\sum_{i=1}^n x_i", "\\sum \\limits _ { i = 1 } ^ { n } x _ { i }"),
    ("\\int_{0}^{1}f(x)dx", "\\int_0^1 f(x)dx", "\\int \\limits _ { 0 } ^ { 1 } f ( x ) d x"),
    ("\\sum x", "\\sum x", "\\sum x"),
    # tên hàm mất `\` trong normalizedLabel → khôi phục khi số lần khớp label gốc
    ("log_{2}x", "\\log_2 x", "\\log _ { 2 } x"),
    ("sin(x)+cos(x)", "\\sin(x)+\\cos(x)", "\\sin ( x ) + \\cos ( x )"),
    ("lim_{x\\to0}f(x)", "\\lim_{x\\to 0} f(x)", "\\lim \\limits _ { x \\rightarrow 0 } f ( x )"),
    # dấu ba chấm
    ("x_{1}+\\cdot\\cdot\\cdot+x_{n}", "x_1+\\cdots+x_n", "x _ { 1 } + \\cdots + x _ { n }"),
    ("x_{1},...,x_{n}", "x_1,\\ldots,x_n", "x _ { 1 } , \\ldots , x _ { n }"),
    # đổi tên + bỏ khoảng trắng
    ("a\\le b\\,\\ne c", "a\\le b\\,\\ne c", "a \\leq b \\neq c"),
    ("\\sqrt[3]{x}", "\\sqrt[3]{x}", "\\sqrt [ 3 ] { x }"),
])
def test_convert_ok(normalized, label, expected):
    toks, why = mn.convert(normalized, label, VOCAB)
    assert why == "ok"
    assert " ".join(toks) == expected


@pytest.mark.parametrize("normalized, label, reason", [
    ("sin(x)", "sin(x)", "func_mismatch:sin"),           # label viết chữ thường s i n, không phải \sin
    ("\\ln x", "\\ln x", "label_cmd:ln"),                # tên hàm ngoài từ điển
    ("\\mathbb{R}", "\\mathbb{R}", "label_cmd:mathbb"),
    ("\\partial f", "\\partial f", "oov:\\partial"),     # ký hiệu ngoài từ điển
    ("D+1", "D+1", "oov:D"),
    ("\\begin{matrix}a&b\\end{matrix}", "\\begin{matrix}a&b\\end{matrix}", "matrix"),
    ("{r_{2}}^{4}", "{r_2}^4", "bare_group"),            # CROHME không có nhóm { } trơn
    ("x^{}", "x^{}", "empty_group"),
    ("a\\cdot\\cdot\\cdot b", "a\\cdot\\cdot\\cdot b", "cdots_mismatch"),
    ("a...b", "a.b", "ldots_mismatch"),                  # label gốc không có dấu ba chấm
])
def test_convert_reject(normalized, label, reason):
    toks, why = mn.convert(normalized, label, VOCAB)
    assert toks is None
    assert why == reason


@pytest.mark.parametrize("seq, reason", [
    ("\\frac { a } { b }", None),
    ("\\frac { \\frac { a } { b } } { c }", None),
    ("\\sqrt [ 3 ] { x } + \\sqrt { y }", None),
    ("x _ { i } ^ { 2 }", None),
    ("a } {", "brace_unbalanced"),
    ("{ a } ^ { 2 }", "bare_group"),
    ("x ^ { }", "empty_group"),
    ("x ^ 2", "script_without_brace"),
    ("\\frac { a } b", "bad_frac"),
    ("\\sqrt x", "bad_sqrt"),
    ("\\sum \\limits x", "bad_limits"),
])
def test_check_structure(seq, reason):
    assert mn.check_structure(seq.split()) == reason


def _demo_traces() -> list[np.ndarray]:
    """Một nét chữ 'z', một nét chữ 'o' gần tròn và một chấm (nét một điểm), toạ độ kiểu InkML."""
    z = np.array([[0, 0], [10, 0], [0, 12], [10, 12]], dtype=float)
    a = np.linspace(0, 2 * np.pi, 40)
    o = np.stack([20 + 5 * np.cos(a), 6 + 6 * np.sin(a)], axis=1)
    dot = np.array([[32, 6]], dtype=float)
    return [z, o, dot]


def test_draw_crohme_format():
    img = draw(_demo_traces(), scale=3.0, width=3.0)
    st = image_style(img)
    assert img.dtype == np.uint8 and st["binary"]
    assert tuple(st["margin"]) == MARGIN_TBLR       # lề y hệt CROHME
    assert st["n_cc"] == 3                           # z, o, chấm đều được vẽ
    assert 2.8 <= st["thickness"] <= 4.5             # CROHME p05–p95: 3,40–4,02
    assert img[0].max() == 0 and img[-1].max() == 0  # nền đen, nét trắng


def test_render_to_target_hits_symbol_size():
    traces = _demo_traces()
    for target in (18.0, 28.0, 38.0):
        img, _ = render_to_target(traces, natural=12.0, target=target, thickness=3.0)
        assert abs(median_cc_height(img) - target) <= 1.5

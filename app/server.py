"""FastAPI backend cho Web Demo HTML/CSS/JS nhận dạng công thức toán viết tay (HMER).

Chạy:  .venv/bin/python3 -m app.server [--host 0.0.0.0] [--port 7860]
rồi mở http://localhost:7860
"""

from __future__ import annotations

import argparse
import base64
import io
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from app.web import (
    DEFAULT_COMER_8K_CKPT,
    DEFAULT_COMER_10K_CKPT,
    DEFAULT_PF_8K_DIR,
    DEFAULT_PF_10K_DIR,
    DEFAULT_PF_M1_MW4K_CKPT,
    PosFormerRecognizer,
)
from src.inference import Prediction, Recognizer

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "app" / "static"
EXAMPLES_DIR = ROOT / "app" / "examples"

MODEL_META: dict[str, dict[str, str]] = {
    "PosFormer m1_mw4k (69,5% TB)": {
        "badge": "69,50% TB · Tốt nhất",
        "detail": "CROHME 14: 70,08% · 16: 68,70% · 19: 69,72% (PosDecoder 3 lớp + MathWriting 4k)",
    },
    "PosFormer 10k (61,6% TB)": {
        "badge": "61,55% TB",
        "detail": "CROHME 14: 59,84% · 16: 60,33% · 19: 64,47% (PF v3 + 1.145 mẫu bổ sung)",
    },
    "PosFormer 8k (61,1% TB)": {
        "badge": "61,05% TB",
        "detail": "CROHME 14: 59,94% · 16: 59,81% · 19: 63,39% (PF v3 train từ đầu 240 ep)",
    },
    "CoMER 10k (60,6% TB)": {
        "badge": "60,60% TB",
        "detail": "CROHME 14: 60,34% · 16: 58,67% · 19: 62,80% (ARM Fusion + 1.145×2 mẫu)",
    },
    "CoMER 8k (60,7% TB)": {
        "badge": "60,74% TB",
        "detail": "CROHME 14: 61,46% · 16: 59,37% · 19: 61,38% (ARM Fusion train từ đầu 161 ep)",
    },
}


class RecognizeRequest(BaseModel):
    image_base64: str
    model: str
    remove_grid: bool = False


def _decode_base64_image(data_url: str) -> Image.Image:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    return Image.open(io.BytesIO(raw))


def _encode_png_base64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


_SUP_MAP = str.maketrans("0123456789+-=()in", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿ")
_SUB_MAP = str.maketrans("0123456789+-=()aeoxhklmnpst", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ")

_LATEX_SYMBOLS: dict[str, str] = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\Delta": "Δ",
    r"\epsilon": "ε", r"\theta": "θ", r"\lambda": "λ", r"\mu": "μ", r"\pi": "π",
    r"\Pi": "Π", r"\sigma": "σ", r"\phi": "φ", r"\omega": "ω", r"\infty": "∞",
    r"\pm": "±", r"\times": "×", r"\div": "÷", r"\cdot": "·", r"\cdots": "⋯",
    r"\ldots": "…", r"\leq": "≤", r"\geq": "≥", r"\neq": "≠", r"\approx": "≈",
    r"\equiv": "≡", r"\in": "∈", r"\forall": "∀", r"\exists": "∃", r"\rightarrow": "→",
    r"\leftarrow": "←", r"\Rightarrow": "⇒", r"\int": "∫", r"\sum": "∑", r"\prod": "∏",
    r"\prime": "′", r"\degree": "°", r"\{": "{", r"\}": "}", r"\limits": "",
    r"\sin": "sin", r"\cos": "cos", r"\tan": "tan", r"\cot": "cot", r"\log": "log",
    r"\ln": "ln", r"\lim": "lim", r"\exp": "exp", r"\max": "max", r"\min": "min",
    r"\quad": " ", r"\,": " ",
}


def _extract_group(s: str, pos: int) -> tuple[str, int]:
    """Lấy nội dung trong cặp ngoặc nhọn {...} bắt đầu từ pos (bỏ qua khoảng trắng)."""
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n:
        return "", pos
    if s[pos] != "{":
        end = pos
        while end < n and not s[end].isspace() and s[end] not in "{}^_":
            end += 1
        return s[pos:end], end
    depth = 0
    start = pos + 1
    i = pos
    while i < n:
        if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
            depth += 1
        elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return s[start:i].strip(), i + 1
        i += 1
    return s[start:].strip(), n


def _latex_to_plain(latex: str) -> str:
    """Chuyển chuỗi LaTeX CROHME sang biểu thức toán dạng văn bản dễ đọc (Unicode)."""
    if not latex:
        return ""
    s = latex.strip()

    # Đệ quy chuyển \frac{a}{b} → (a)/(b) và \sqrt{a} → √(a)
    def expand_cmds(expr: str, depth: int = 0) -> str:
        if depth > 8:
            return expr
        out: list[str] = []
        i = 0
        n = len(expr)
        while i < n:
            if expr.startswith(r"\frac", i) and (i + 5 == n or not expr[i + 5].isalpha()):
                num, j = _extract_group(expr, i + 5)
                den, k = _extract_group(expr, j)
                num_p = expand_cmds(num, depth + 1)
                den_p = expand_cmds(den, depth + 1)
                num_s = f"({num_p})" if any(op in num_p for op in (" + ", " - ", " / ")) else num_p
                den_s = f"({den_p})" if any(op in den_p for op in (" + ", " - ", " / ", " ")) else den_p
                out.append(f"({num_s} / {den_s})")
                i = k
            elif expr.startswith(r"\sqrt", i) and (i + 5 == n or not expr[i + 5].isalpha()):
                j = i + 5
                while j < n and expr[j].isspace():
                    j += 1
                root_idx = ""
                if j < n and expr[j] == "[":
                    end_b = expr.find("]", j)
                    if end_b != -1:
                        root_idx = expand_cmds(expr[j + 1 : end_b].strip(), depth + 1)
                        j = end_b + 1
                body, k = _extract_group(expr, j)
                body_p = expand_cmds(body, depth + 1)
                prefix = f"{root_idx.translate(_SUP_MAP)}√" if root_idx else "√"
                if body_p.startswith("(") and body_p.endswith(")"):
                    out.append(f"{prefix}{body_p}")
                else:
                    out.append(f"{prefix}({body_p})")
                i = k
            elif expr[i] in ("^", "_"):
                op = expr[i]
                arg, k = _extract_group(expr, i + 1)
                arg_p = expand_cmds(arg, depth + 1).replace(" ", "")
                if op == "^" and arg_p and all(ch in "0123456789+-=()in" for ch in arg_p):
                    out.append(arg_p.translate(_SUP_MAP))
                elif op == "_" and arg_p and all(ch in "0123456789+-=()aeoxhklmnpst" for ch in arg_p):
                    out.append(arg_p.translate(_SUB_MAP))
                else:
                    out.append(f"{op}({arg_p})" if len(arg_p) > 1 else f"{op}{arg_p}")
                i = k
            else:
                out.append(expr[i])
                i += 1
        return "".join(out)

    s = expand_cmds(s)
    # Thay các lệnh LaTeX sang ký hiệu Unicode
    for cmd in sorted(_LATEX_SYMBOLS, key=len, reverse=True):
        s = s.replace(cmd, _LATEX_SYMBOLS[cmd])
    # Làm gọn khoảng trắng trong biểu thức CROHME (ví dụ "1 2" -> "12", "( x + 1 )" -> "(x + 1)")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(?<=\d)\s+(?=\d)", "", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\[\s+", "[", s)
    s = re.sub(r"\s+\]", "]", s)
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r"\s+([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿ₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ′°])", r"\1", s)
    return s


def _render_latex_png(latex: str) -> str | None:
    """Render ảnh công thức toán (PNG nền trong suốt) làm phương án dự phòng nếu KaTeX không tải được."""
    if not latex:
        return None
    try:
        clean = latex.replace(r"\limits", "").strip()
        fig = plt.figure(figsize=(6.5, 1.15), dpi=180)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.5, 0.5, f"${clean}$", fontsize=22, color="#0f172a", ha="center", va="center")
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=180, transparent=True, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        plt.close("all")
        return None


def _build_prob_payload(pred: Prediction) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if pred.probs is None or not pred.tokens or not pred.vocab_tokens:
        return [], None
    probs = pred.probs  # [T, V]
    tokens = pred.tokens
    vocab = pred.vocab_tokens
    v2i = {tok: idx for idx, tok in enumerate(vocab)}

    steps: list[dict[str, Any]] = []
    for t, chosen in enumerate(tokens):
        row = probs[t]
        c_idx = v2i.get(chosen, int(np.argmax(row)))
        p_chosen = float(row[c_idx]) * 100.0
        top10_idx = np.argsort(row)[::-1][:10]
        top10 = [[vocab[int(i)], round(float(row[int(i)]) * 100.0, 2)] for i in top10_idx]
        entropy = -float(np.sum(row * np.log2(np.clip(row, 1e-12, 1.0))))
        steps.append(
            {
                "t": t + 1,
                "chosen": chosen,
                "p_chosen": round(p_chosen, 2),
                "entropy": round(entropy, 2),
                "top10": top10,
            }
        )

    # Chọn tối đa 18 token nổi bật nhất cho ma trận heatmap (ưu tiên token được chọn + top xác suất cao)
    seen: list[int] = []
    for tok in tokens:
        idx = v2i.get(tok)
        if idx is not None and idx not in seen:
            seen.append(idx)
    max_probs = probs.max(axis=0)
    for idx in np.argsort(max_probs)[::-1]:
        i = int(idx)
        if i not in seen:
            seen.append(i)
        if len(seen) >= 18:
            break
    seen = seen[:18]

    matrix = [[round(float(probs[t, i]) * 100.0, 1) for t in range(len(tokens))] for i in seen]
    heatmap = {
        "x_labels": [f"{t + 1}: {tok}" for t, tok in enumerate(tokens)],
        "y_labels": [vocab[i] for i in seen],
        "matrix": matrix,
    }
    return steps, heatmap


def create_app(recognizers: dict[str, Recognizer | PosFormerRecognizer]) -> FastAPI:
    app = FastAPI(title="HMER Web Demo (HTML + FastAPI)")

    if EXAMPLES_DIR.exists():
        app.mount("/examples", StaticFiles(directory=str(EXAMPLES_DIR)), name="examples")
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/models")
    def list_models():
        models = []
        for name in recognizers:
            meta = MODEL_META.get(name, {"badge": "", "detail": ""})
            models.append({"name": name, "badge": meta["badge"], "detail": meta["detail"]})
        examples = (
            [{"name": p.name, "url": f"/examples/{p.name}"} for p in sorted(EXAMPLES_DIR.glob("*.png"))]
            if EXAMPLES_DIR.exists()
            else []
        )
        return {"models": models, "examples": examples}

    @app.post("/api/recognize")
    def recognize(req: RecognizeRequest):
        rec = recognizers.get(req.model)
        if rec is None:
            raise HTTPException(status_code=400, detail=f"Không tìm thấy mô hình: {req.model}")
        try:
            pil_img = _decode_base64_image(req.image_base64)
            pred = rec(pil_img, remove_grid=req.remove_grid, return_details=True)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lỗi nhận dạng: {exc}") from exc

        steps, heatmap = _build_prob_payload(pred)
        h_in, w_in = pred.model_input.shape[:2]
        fh, fw = pred.feature_shape or (0, 0)
        return {
            "latex": pred.latex,
            "plain_math": _latex_to_plain(pred.latex),
            "rendered_image": _render_latex_png(pred.latex),
            "model": req.model,
            "timings": pred.timings or {},
            "input_shape": [int(h_in), int(w_in)],
            "feature_shape": [int(fh), int(fw)],
            "preprocessed_image": _encode_png_base64(pred.model_input),
            "tokens": pred.tokens or [],
            "steps": steps,
            "heatmap": heatmap,
        }

    return app


def load_all_models(args: argparse.Namespace) -> dict[str, Recognizer | PosFormerRecognizer]:
    torch.set_grad_enabled(False)
    warm_img = np.zeros((40, 40), dtype=np.uint8) + 255 - np.eye(40, dtype=np.uint8) * 255
    recognizers: dict[str, Recognizer | PosFormerRecognizer] = {}

    for label, ckpt in [
        ("PosFormer m1_mw4k (69,5% TB)", args.posformer_m1_mw4k_ckpt),
        ("CoMER 8k (60,7% TB)", args.comer_8k_ckpt),
        ("CoMER 10k (60,6% TB)", args.comer_10k_ckpt),
    ]:
        if Path(ckpt).exists():
            print(f"[INIT] Nạp {label} từ {ckpt} ...", flush=True)
            rec = Recognizer(ckpt, device=args.device, beam_size=args.beam_size)
            rec(warm_img)
            recognizers[label] = rec

    for label, pdir in [
        ("PosFormer 10k (61,6% TB)", args.posformer_10k_dir),
        ("PosFormer 8k (61,1% TB)", args.posformer_8k_dir),
    ]:
        if (Path(pdir) / "posformer_best.pt").exists():
            print(f"[INIT] Nạp {label} từ {pdir} ...", flush=True)
            rec = PosFormerRecognizer(pdir, device=args.device, beam_size=args.beam_size)
            rec(warm_img)
            recognizers[label] = rec

    if not recognizers:
        raise FileNotFoundError("Không tìm thấy checkpoint nào cho CoMER hoặc PosFormer.")

    # Đưa thứ tự hiển thị đẹp: m1_mw4k → PF 10k → PF 8k → CoMER 10k → CoMER 8k
    order = [
        "PosFormer m1_mw4k (69,5% TB)",
        "PosFormer 10k (61,6% TB)",
        "PosFormer 8k (61,1% TB)",
        "CoMER 10k (60,6% TB)",
        "CoMER 8k (60,7% TB)",
    ]
    return {k: recognizers[k] for k in order if k in recognizers}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comer-8k-ckpt", default=str(DEFAULT_COMER_8K_CKPT))
    ap.add_argument("--comer-10k-ckpt", default=str(DEFAULT_COMER_10K_CKPT))
    ap.add_argument("--posformer-8k-dir", default=str(DEFAULT_PF_8K_DIR))
    ap.add_argument("--posformer-10k-dir", default=str(DEFAULT_PF_10K_DIR))
    ap.add_argument("--posformer-m1-mw4k-ckpt", default=str(DEFAULT_PF_M1_MW4K_CKPT))
    ap.add_argument("--device", default=None, help="cpu / cuda (mặc định: tự chọn)")
    ap.add_argument("--beam-size", type=int, default=None, help="mặc định: 10")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    recognizers = load_all_models(args)
    app = create_app(recognizers)
    print(f"[READY] Mở trình duyệt tại http://localhost:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

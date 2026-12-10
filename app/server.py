"""FastAPI backend cho Web Demo HTML/CSS/JS nhận dạng công thức toán viết tay (HMER).

Chạy:  .venv/bin/python3 -m app.server [--host 0.0.0.0] [--port 7860]
rồi mở http://localhost:7860
"""

from __future__ import annotations

import argparse
import base64
import io
from pathlib import Path
from typing import Any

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

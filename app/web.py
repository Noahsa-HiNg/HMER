"""Web demo: vẽ lên bảng / tải ảnh → chọn CoMER hoặc PosFormer → LaTeX + Ma trận xác suất token.

Chạy:  .venv/bin/python3 -m app.web [--port 7860] [--share]
rồi mở http://localhost:7860
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps

from src.data.transforms import ScaleToLimitRange, to_tensor
from src.inference import Prediction, Recognizer, preprocess

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMER_8K_CKPT = ROOT / "outputs" / "best" / "e4_fusion_ep121_exprate61.46.pt"
DEFAULT_COMER_10K_CKPT = ROOT / "outputs" / "comer_finetune" / "best.pt"
DEFAULT_PF_8K_DIR = ROOT / "outputs" / "posformer_v3_8k"
DEFAULT_PF_10K_DIR = ROOT / "outputs" / "posformer_v3_10k_ft"
DEFAULT_PF_M1_MW4K_CKPT = ROOT / "outputs" / "PosFormer_m1_mw4k" / "best.pt"
EXAMPLES = sorted((ROOT / "app" / "examples").glob("*.png"))


class PosFormerRecognizer:
    """Nạp checkpoint PosFormer một lần để suy luận trực tiếp trên web demo."""

    def __init__(self, out_dir: str | Path, device: str | None = None, beam_size: int | None = None) -> None:
        pf_root = str(ROOT / "posFormer")
        if pf_root not in sys.path:
            sys.path.insert(0, pf_root)
        from forest import STRUCT_SYMBOLS
        from posformer import CFG, EOS, SOS, PosFormer, beam_search, greedy_batch

        out_dir = Path(out_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cfg = {**CFG, **json.loads((out_dir / "cfg.json").read_text(encoding="utf-8"))}
        self.itos: list[str] = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
        stoi = {t: i for i, t in enumerate(self.itos)}
        struct_ids = [stoi[t] for t in STRUCT_SYMBOLS if t in stoi]
        self.model = PosFormer(len(self.itos), self.cfg, struct_ids).to(self.device)
        self.model.load_state_dict(torch.load(out_dir / "posformer_best.pt", map_location=self.device, weights_only=False))
        self.model.eval()
        self.beam_size = beam_size if beam_size is not None else int(self.cfg.get("beam", 10))
        self.limit = ScaleToLimitRange(16, int(self.cfg.get("max_train_h", 256)), 16, int(self.cfg.get("max_train_w", 1024)))
        self._beam_search = beam_search
        self._greedy_batch = greedy_batch
        self._SOS = SOS
        self._EOS = EOS

    @torch.no_grad()
    def __call__(
        self,
        img: Image.Image | np.ndarray,
        already_crohme: bool = False,
        remove_grid: bool = False,
        return_details: bool = False,
    ) -> Prediction:
        t0 = time.time()
        x = img if already_crohme else preprocess(img, remove_grid=remove_grid)
        x = self.limit(np.asarray(x))
        t = to_tensor(x)[None].to(self.device)
        mask = torch.zeros(1, t.shape[2], t.shape[3], dtype=torch.bool, device=self.device)
        t1 = time.time()
        if self.beam_size <= 1:
            seq = self._greedy_batch(self.model, t, mask, int(self.cfg["max_len"]))[0]
        else:
            seq = self._beam_search(self.model, t, mask, self.beam_size, int(self.cfg["max_len"]))
        t2 = time.time()
        latex = " ".join(self.itos[i] for i in seq if 0 <= i < len(self.itos))
        if not return_details:
            return Prediction(latex, x)

        feat, fmask, hw = self.model.encode(t, mask)
        tgt_in = torch.tensor([[self._SOS] + list(seq)], dtype=torch.long, device=self.device)
        logits = self.model.decode(tgt_in, feat, fmask, hw)[0]  # [T+1, V]
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        toks = [self.itos[i] for i in seq] + [self.itos[self._EOS]]
        return Prediction(
            latex=latex,
            model_input=x,
            tokens=toks,
            probs=probs,
            vocab_tokens=list(self.itos),
            timings={
                "preprocess_s": t1 - t0,
                "decode_s": t2 - t1,
                "total_s": time.time() - t0,
            },
            feature_shape=(int(hw[0]), int(hw[1])),
        )


def _transform_editor_image(editor_val, op: str) -> Image.Image:
    """Xoay hoặc lật trực tiếp ảnh trong ImageEditor để người dùng thấy ngay kết quả."""
    img = editor_val.get("composite") if isinstance(editor_val, dict) else editor_val
    if img is None:
        raise gr.Error("Chưa có ảnh để xoay/lật.")
    pil = ImageOps.exif_transpose(img) if isinstance(img, Image.Image) else Image.fromarray(img)
    if op == "rot_l":
        return pil.transpose(Image.Transpose.ROTATE_90)
    if op == "rot_r":
        return pil.transpose(Image.Transpose.ROTATE_270)
    if op == "flip_h":
        return pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if op == "flip_v":
        return pil.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return pil


def _plot_prob_heatmap(probs: np.ndarray, tokens: list[str], vocab_tokens: list[str]):
    """Vẽ heatmap ma trận xác suất token [T × K_candidates] qua từng bước giải mã."""
    T, V = probs.shape
    cand_indices: list[int] = []
    seen: set[int] = set()
    for t in range(T):
        top_k = np.argsort(-probs[t])[:3]
        for idx in top_k.tolist():
            if idx not in seen:
                seen.add(idx)
                cand_indices.append(idx)
    if len(cand_indices) > 28:
        max_p = probs[:, cand_indices].max(axis=0)
        keep = np.argsort(-max_p)[:28]
        cand_indices = [cand_indices[i] for i in sorted(keep.tolist())]

    sub = probs[:, cand_indices]  # [T, K]
    col_labels = [vocab_tokens[i] for i in cand_indices]
    row_labels = [f"t{t + 1}: {tokens[t]}" for t in range(T)]

    fig_w = max(7.5, min(14.0, 0.48 * len(col_labels) + 2.2))
    fig_h = max(3.6, min(10.0, 0.36 * T + 1.4))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=130)
    im = ax.imshow(sub, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(T))
    ax.set_yticklabels(row_labels, fontsize=8.5)
    ax.set_xlabel("Token ứng viên trong từ điển")
    ax.set_ylabel("Bước sinh token")
    ax.set_title(f"Ma trận xác suất token tại mỗi bước giải mã ({T} bước × {len(col_labels)}/{V} token nổi bật)", fontsize=10.5, fontweight="bold")

    for r in range(T):
        for c in range(len(col_labels)):
            val = sub[r, c]
            if val >= 0.05:
                txt_col = "white" if val >= 0.55 else "#0F172A"
                ax.text(c, r, f"{val * 100:.0f}%", ha="center", va="center", fontsize=7.2, color=txt_col)

    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Xác suất P(token)")
    fig.tight_layout()
    return fig


def _plot_step_topk(probs: np.ndarray, tokens: list[str], vocab_tokens: list[str], step_1based: int):
    """Vẽ biểu đồ cột ngang Top-10 xác suất token tại bước t cụ thể."""
    T = probs.shape[0]
    t = max(0, min(T - 1, int(step_1based) - 1))
    row = probs[t]
    top_idx = np.argsort(-row)[:10][::-1]
    labels = [vocab_tokens[i] for i in top_idx]
    vals = [float(row[i]) * 100.0 for i in top_idx]
    chosen = tokens[t]
    colors = ["#0D9488" if lbl == chosen else "#94A3B8" for lbl in labels]

    entropy = -float(np.sum(row * np.log2(np.clip(row, 1e-12, 1.0))))
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=130)
    bars = ax.barh(range(len(labels)), vals, color=colors)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Xác suất (%)")
    ax.set_title(f"Bước t={t + 1}/{T} · Token chọn: '{chosen}' · Entropy = {entropy:.2f} bit", fontsize=10, fontweight="bold")
    ax.grid(True, axis="x", ls="--", alpha=0.35)
    for bar, v in zip(bars, vals):
        ax.text(v + 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)
    fig.tight_layout()
    return fig


def _build_step_table(probs: np.ndarray, tokens: list[str], vocab_tokens: list[str]) -> list[list[str]]:
    """Tạo bảng tóm tắt Top-5 ứng viên xác suất tại mỗi bước sinh token."""
    rows: list[list[str]] = []
    for t in range(probs.shape[0]):
        row = probs[t]
        chosen = tokens[t]
        chosen_idx = vocab_tokens.index(chosen) if chosen in vocab_tokens else -1
        p_chosen = float(row[chosen_idx]) * 100.0 if chosen_idx >= 0 else 0.0
        top5 = np.argsort(-row)[:5]
        top_strs = [f"{vocab_tokens[i]} ({row[i] * 100:.1f}%)" for i in top5]
        entropy = -float(np.sum(row * np.log2(np.clip(row, 1e-12, 1.0))))
        rows.append([str(t + 1), chosen, f"{p_chosen:.1f}%", *top_strs, f"{entropy:.2f}"])
    return rows


def build_ui(recognizers: dict[str, Recognizer | PosFormerRecognizer]) -> gr.Blocks:
    model_names = list(recognizers.keys())

    def recognize(image, model_name: str, remove_grid: bool):
        if isinstance(image, dict):  # Sketchpad / ImageEditor trả về {"background", "layers", "composite"}
            image = image.get("composite")
        if image is None:
            raise gr.Error("Chưa có ảnh: hãy viết lên bảng hoặc tải ảnh lên.")
        rec = recognizers.get(model_name)
        if rec is None:
            raise gr.Error(f"Không tìm thấy mô hình: {model_name}")

        try:
            pred = rec(image, remove_grid=remove_grid, return_details=True)
        except ValueError as e:  # ảnh trống
            raise gr.Error(str(e))

        rendered = f"$$\n{pred.latex}\n$$" if pred.latex else "_(không nhận dạng được)_"
        timings = pred.timings or {}
        dt = timings.get("total_s", 0.0)
        info_txt = f"{model_name} · Tổng {dt:.2f}s (Tiền xử lý {timings.get('preprocess_s', 0):.2f}s | Giải mã {timings.get('decode_s', 0):.2f}s)"

        h_in, w_in = pred.model_input.shape[:2]
        fh, fw = pred.feature_shape or (0, 0)
        summary_md = (
            f"**Luồng xử lý chi tiết:** Ảnh chuẩn hóa `{h_in}×{w_in} px` "
            f"→ DenseNet-B feature map `{fh}×{fw}` "
            f"→ Decoder sinh `{len(pred.tokens or [])}` bước (gồm `<eos>`)."
        )

        if pred.probs is not None and pred.tokens and pred.vocab_tokens:
            fig_heat = _plot_prob_heatmap(pred.probs, pred.tokens, pred.vocab_tokens)
            fig_step = _plot_step_topk(pred.probs, pred.tokens, pred.vocab_tokens, 1)
            table_rows = _build_step_table(pred.probs, pred.tokens, pred.vocab_tokens)
            state = {"probs": pred.probs, "tokens": pred.tokens, "vocab": pred.vocab_tokens}
            slider_upd = gr.Slider(minimum=1, maximum=max(2, len(pred.tokens)), step=1, value=1, interactive=True)
        else:
            fig_heat, fig_step, table_rows, state = None, None, [], None
            slider_upd = gr.Slider(minimum=1, maximum=2, step=1, value=1, interactive=False)

        return rendered, pred.latex, info_txt, pred.model_input, summary_md, fig_heat, table_rows, slider_upd, fig_step, state

    def update_step_plot(step_t: int, state: dict | None):
        if not state:
            return None
        return _plot_step_topk(state["probs"], state["tokens"], state["vocab"], step_t)

    with gr.Blocks(title="Nhận dạng công thức toán viết tay (HMER)") as demo:
        prob_state = gr.State(value=None)
        gr.Markdown(
            "# Nhận dạng công thức toán viết tay (HMER)\n"
            "Chọn một trong 5 mô hình (**PosFormer m1_mw4k**, **PosFormer 10k**, **PosFormer 8k**, **CoMER 10k**, **CoMER 8k**), "
            "viết công thức trực tiếp lên bảng hoặc tải ảnh lên — biểu thức toán học tương ứng và ma trận xác suất token sẽ hiển thị ngay bên cạnh / bên dưới."
        )
        with gr.Row():
            with gr.Column(scale=6):
                with gr.Row():
                    model_choice = gr.Radio(
                        choices=model_names,
                        value=model_names[0],
                        label="Chọn mô hình nhận dạng",
                    )
                    remove_grid = gr.Checkbox(value=False, label="Khử vạch kẻ ô li / vở kẻ ngang (tùy chọn)")
                with gr.Tabs():
                    with gr.Tab("Vẽ lên bảng (Board)"):
                        pad = gr.Sketchpad(
                            type="numpy",
                            image_mode="RGBA",
                            canvas_size=(900, 320),
                            label="Viết / vẽ công thức bằng chuột hoặc bút cảm ứng",
                        )
                        btn_pad = gr.Button("Nhận dạng", variant="primary")
                    with gr.Tab("Tải ảnh lên & Cắt / Xoay / Lật"):
                        img = gr.ImageEditor(
                            type="pil",
                            image_mode="RGBA",
                            transforms=("crop",),
                            eraser=False,
                            brush=False,
                            layers=False,
                            label="Tải ảnh lên rồi dùng công cụ Cắt (Crop) trên ảnh hoặc các nút Xoay / Lật bên dưới",
                            sources=["upload", "clipboard", "webcam"],
                        )
                        with gr.Row():
                            btn_rot_l = gr.Button("⟲ Xoay trái 90°", size="sm")
                            btn_rot_r = gr.Button("⟳ Xoay phải 90°", size="sm")
                            btn_flip_h = gr.Button("⇄ Lật ngang", size="sm")
                            btn_flip_v = gr.Button("⇅ Lật dọc", size="sm")
                            btn_clear = gr.Button("🗑 Xóa ảnh", size="sm", variant="stop")
                        btn_img = gr.Button("Nhận dạng", variant="primary")
                        if EXAMPLES:
                            gr.Examples([[str(p)] for p in EXAMPLES], inputs=img, label="Ảnh mẫu (CROHME 2019)")
            with gr.Column(scale=5):
                rendered = gr.Markdown(
                    label="Biểu thức tương ứng",
                    value="_Hãy vẽ hoặc tải ảnh lên rồi nhấn **Nhận dạng**._",
                    latex_delimiters=[{"left": "$$", "right": "$$", "display": True}],
                )
                latex = gr.Textbox(label="Chuỗi LaTeX", buttons=["copy"])
                info = gr.Textbox(label="Mô hình & Thời gian suy luận")
                with gr.Accordion("Ảnh sau tiền xử lý đưa vào mô hình", open=False):
                    model_in = gr.Image(label="Nét trắng / nền đen, đã khử vạch kẻ ô li (nếu bật)", type="numpy")

        with gr.Accordion("Chi tiết quá trình dự đoán & Ma trận xác suất token", open=True):
            pipeline_summary = gr.Markdown("_Chưa có dữ liệu dự đoán._")
            heatmap_plot = gr.Plot(label="Ma trận xác suất token qua các bước (t × token)")
            with gr.Row():
                with gr.Column(scale=4):
                    step_slider = gr.Slider(minimum=1, maximum=2, step=1, value=1, label="Chọn bước sinh token t để xem chi tiết", interactive=False)
                    step_plot = gr.Plot(label="Top-10 xác suất token tại bước t")
                with gr.Column(scale=6):
                    step_table = gr.Dataframe(
                        headers=["Bước t", "Token chọn", "P(chọn)", "Top-1", "Top-2", "Top-3", "Top-4", "Top-5", "Entropy (bit)"],
                        datatype=["str"] * 9,
                        label="Bảng xác suất Top-5 tại mỗi bước",
                        interactive=False,
                    )

        outs = [rendered, latex, info, model_in, pipeline_summary, heatmap_plot, step_table, step_slider, step_plot, prob_state]
        btn_rot_l.click(lambda x: _transform_editor_image(x, "rot_l"), img, img)
        btn_rot_r.click(lambda x: _transform_editor_image(x, "rot_r"), img, img)
        btn_flip_h.click(lambda x: _transform_editor_image(x, "flip_h"), img, img)
        btn_flip_v.click(lambda x: _transform_editor_image(x, "flip_v"), img, img)
        btn_clear.click(lambda: None, None, img)
        btn_pad.click(recognize, [pad, model_choice, remove_grid], outs)
        btn_img.click(recognize, [img, model_choice, remove_grid], outs)
        step_slider.change(update_step_plot, [step_slider, prob_state], step_plot)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comer-8k-ckpt", "--ckpt", dest="comer_8k_ckpt", default=str(DEFAULT_COMER_8K_CKPT))
    ap.add_argument("--comer-10k-ckpt", default=str(DEFAULT_COMER_10K_CKPT))
    ap.add_argument("--posformer-8k-dir", default=str(DEFAULT_PF_8K_DIR))
    ap.add_argument("--posformer-10k-dir", default=str(DEFAULT_PF_10K_DIR))
    ap.add_argument("--posformer-m1-mw4k-ckpt", default=str(DEFAULT_PF_M1_MW4K_CKPT))
    ap.add_argument("--device", default=None, help="cpu / cuda (mặc định: tự chọn)")
    ap.add_argument("--beam-size", type=int, default=None, help="mặc định: 10")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="tạo link công khai tạm thời của Gradio")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    warm_img = np.zeros((40, 40), dtype=np.uint8) + 255 - np.eye(40, dtype=np.uint8) * 255
    recognizers: dict[str, Recognizer | PosFormerRecognizer] = {}

    for label, ckpt in [
        ("PosFormer m1_mw4k (69,5% TB)", args.posformer_m1_mw4k_ckpt),
        ("CoMER 8k (60,7% TB)", args.comer_8k_ckpt),
        ("CoMER 10k (60,6% TB)", args.comer_10k_ckpt),
    ]:
        if Path(ckpt).exists():
            rec = Recognizer(ckpt, device=args.device, beam_size=args.beam_size)
            rec(warm_img)
            recognizers[label] = rec

    for label, pdir in [
        ("PosFormer 8k (61,1% TB)", args.posformer_8k_dir),
        ("PosFormer 10k (61,6% TB)", args.posformer_10k_dir),
    ]:
        if (Path(pdir) / "posformer_best.pt").exists():
            rec = PosFormerRecognizer(pdir, device=args.device, beam_size=args.beam_size)
            rec(warm_img)
            recognizers[label] = rec

    if not recognizers:
        raise FileNotFoundError("Không tìm thấy checkpoint nào cho CoMER hoặc PosFormer.")

    build_ui(recognizers).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

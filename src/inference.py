"""Suy luận trên ảnh bất kỳ (ảnh chụp, ảnh scan, nét vẽ trên web) → chuỗi LaTeX.

Mô hình chỉ thấy ảnh CROHME lúc train, nên ảnh người dùng phải được đưa về CÙNG phong cách:
  * nhị phân 0/255, NÉT TRẮNG TRÊN NỀN ĐEN;
  * nét dày ≈ 3,7 px, ký hiệu cao trung vị ≈ 27 px (đo trên 400 ảnh train);
  * lề đen ≈ 12 px quanh nội dung.
Các hằng số dưới đây lấy từ khảo sát đó (xem docs/nhat_ky.md, mục Web demo).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from .data.transforms import ScaleToLimitRange, to_tensor
from .data.vocab import Vocab
from .decoding import decode_batch
from .models.comer import CoMER

CROHME_STROKE_WIDTH = 3.7  # px, trung vị độ dày nét ảnh train
CROHME_SYMBOL_HEIGHT = 27.0  # px, trung vị chiều cao thành phần liên thông ảnh train
CROHME_MARGIN = 12  # px, lề trung vị quanh nội dung
SCALE_KEEP = (0.7, 1.4)  # tỉ lệ ước lượng trong khoảng này → không resize (đúng khoảng scale aug lúc train)


def _to_gray_on_white(img: Image.Image | np.ndarray) -> np.ndarray:
    """Ảnh bất kỳ (RGB/RGBA/L) → ảnh xám uint8; tự xoay theo EXIF và coi vùng trong suốt là nền trắng."""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    else:
        img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return np.array(img.convert("L"))


def _stroke_width(mask: np.ndarray) -> float:
    """Độ dày nét ≈ 2·diện tích / chu vi (nét dài mảnh: chu vi ≈ 2·chiều dài)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(len(c) for c in cnts)
    return 2.0 * float(mask.sum()) / max(per, 1)


def remove_grid_lines(mask: np.ndarray) -> np.ndarray:
    """Loại bỏ vạch kẻ ô li / vở kẻ ngang (kể cả hơi nghiêng hoặc đứt đoạn nhẹ) mà vẫn giữ nét chữ giao cắt."""
    h, w = mask.shape
    h_len = max(60, int(0.45 * w))
    v_len = max(40, int(0.45 * h))
    h_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, h_len), np.uint8)) if w >= h_len else np.zeros_like(mask)
    v_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((v_len, 1), np.uint8)) if h >= v_len else np.zeros_like(mask)

    # Dùng HoughLinesP bắt các đường kẻ dài hơi nghiêng hoặc đứt đoạn, rồi kéo dài hết chiều ngang/dọc
    min_len = max(50, int(0.22 * max(h, w)))
    lines = cv2.HoughLinesP(
        (mask * 255).astype(np.uint8),
        rho=1,
        theta=np.pi / 180,
        threshold=max(40, int(0.12 * min(h, w))),
        minLineLength=min_len,
        maxLineGap=35,
    )
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            length = float(np.hypot(dx, dy))
            if dx >= 4 * dy and length >= 0.25 * w:
                slope = (y2 - y1) / (x2 - x1)
                y_l = int(round(y1 - slope * x1))
                y_r = int(round(y1 + slope * (w - 1 - x1)))
                cv2.line(h_lines, (0, y_l), (w - 1, y_r), 1, thickness=5)
            elif dy >= 4 * dx and length >= 0.25 * h:
                slope = (x2 - x1) / (y2 - y1)
                x_t = int(round(x1 - slope * y1))
                x_b = int(round(x1 + slope * (h - 1 - y1)))
                cv2.line(v_lines, (x_t, 0), (x_b, h - 1), 1, thickness=5)

    if not h_lines.any() and not v_lines.any():
        return mask

    # Mở rộng nhẹ mặt nạ đường kẻ theo hướng vuông góc để bắt hết viền mờ quanh vạch kẻ
    h_band = cv2.dilate(h_lines, np.ones((3, 1), np.uint8)) & mask if h_lines.any() else h_lines
    v_band = cv2.dilate(v_lines, np.ones((1, 3), np.uint8)) & mask if v_lines.any() else v_lines

    # Khôi phục phần nét chữ nằm giao cắt trên đường kẻ để không bị đứt nét
    no_h = mask & (1 - h_band)
    restore_h = cv2.dilate(no_h, np.ones((5, 1), np.uint8)) & h_band
    clean = no_h | restore_h

    no_v = clean & (1 - v_band)
    restore_v = cv2.dilate(no_v, np.ones((1, 5), np.uint8)) & v_band
    return (no_v | restore_v).astype(np.uint8)


def binarize(gray: np.ndarray, remove_grid: bool = False) -> np.ndarray:
    """Ảnh xám → mask nét (uint8 0/1, 1 = mực).

    Tự nhận cực tính: nền sáng (giấy) thì chuẩn hóa ánh sáng để khử bóng đổ rồi đảo thành nét sáng;
    nền tối thì trừ nền bằng top-hat, sau đó lấy ngưỡng Otsu.
    """
    is_light = np.median(gray) > 127
    raw_ink = 255 - gray if is_light else gray.copy()
    if int(raw_ink.max()) - int(np.median(raw_ink)) < 30:  # ảnh trống / gần như không có mực
        return np.zeros_like(gray, dtype=np.uint8)

    if is_light:
        h, w = gray.shape
        sigma = max(15, min(h, w) // 30)
        bg = cv2.GaussianBlur(gray, (0, 0), sigma)
        norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
        ink = 255 - norm
    else:
        ink = cv2.GaussianBlur(raw_ink, (3, 3), 0)
        _, rough = cv2.threshold(ink, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        k = int(max(15, min(51, 5 * _stroke_width(rough)))) | 1
        ink = cv2.morphologyEx(ink, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    _, mask = cv2.threshold(ink, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if remove_grid:
        mask = remove_grid_lines(mask)
    # Bỏ đốm nhiễu nhỏ so với nét lớn nhất (bụi, hạt giấy, mảnh đường kẻ sót ở mép)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        ratio = 0.015 if remove_grid else 0.002
        min_area = max(4, ratio * st[1:, cv2.CC_STAT_AREA].max())
        keep = np.zeros(n, dtype=np.uint8)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
        mask = keep[lab]
    return mask.astype(np.uint8)


def normalize_like_crohme(mask: np.ndarray) -> np.ndarray:
    """Mask nét → ảnh uint8 kiểu CROHME (nét 255 trên nền 0, đúng cỡ chữ, độ dày nét và lề)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("Không tìm thấy nét chữ trong ảnh")
    mask = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]  # cắt sát nội dung

    # 1) Cỡ chữ. Hai ước lượng tỉ lệ, đều nhiễu khi ảnh có ít ký hiệu:
    #    s_h: đưa chiều cao trung vị các ký hiệu (thành phần liên thông) về ≈ 27 px;
    #    s_w: đưa độ dày nét về ≈ 3,7 px (đúng với nét kiểu CROHME, nhưng bút thật thường mảnh hơn).
    #    → lấy trung bình nhân. Model đã train với scale augmentation 0,7–1,4 nên nếu tỉ lệ nằm trong
    #    vùng đó thì GIỮ NGUYÊN ảnh (resize ảnh nhị phân chỉ thêm nhiễu răng cưa).
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    s_h = CROHME_SYMBOL_HEIGHT / max(float(np.median(st[1:, cv2.CC_STAT_HEIGHT])), 1.0)
    s_w = CROHME_STROKE_WIDTH / max(_stroke_width(mask), 0.5)
    scale = float(np.sqrt(s_h * s_w))
    if SCALE_KEEP[0] <= scale <= SCALE_KEEP[1]:
        m = mask
    else:
        h, w = mask.shape
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        img = cv2.resize(mask * 255, (nw, nh), interpolation=cv2.INTER_AREA)
        m = (img > 127).astype(np.uint8)

    # 2) Độ dày nét: dày lên / mỏng đi từng 1 px (mỗi lần dilate/erode 3×3 đổi độ dày ≈ 2 px).
    cross = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(4):
        sw = _stroke_width(m)
        if sw < CROHME_STROKE_WIDTH - 1.0:
            m = cv2.dilate(m, cross)
        elif sw > CROHME_STROKE_WIDTH + 1.5:
            eroded = cv2.erode(m, cross)
            if eroded.sum() < 0.3 * m.sum():  # đừng xóa mất nét
                break
            m = eroded
        else:
            break

    # 3) Thêm lề đen như ảnh CROHME
    return cv2.copyMakeBorder(m * 255, *(CROHME_MARGIN,) * 4, cv2.BORDER_CONSTANT, value=0)


def preprocess(img: Image.Image | np.ndarray, remove_grid: bool = False) -> np.ndarray:
    """Ảnh người dùng → ảnh uint8 [H, W] giống ảnh CROHME (chưa qua ScaleToLimitRange)."""
    return normalize_like_crohme(binarize(_to_gray_on_white(img), remove_grid=remove_grid))


@dataclass
class Prediction:
    latex: str  # chuỗi token cách nhau bởi dấu cách, đúng định dạng nhãn CROHME
    model_input: np.ndarray  # ảnh thực sự đưa vào mô hình (để người dùng kiểm tra tiền xử lý)
    tokens: list[str] | None = None
    probs: np.ndarray | None = None  # [T, V] phân phối xác suất tại từng bước sinh token
    vocab_tokens: list[str] | None = None
    timings: dict[str, float] | None = None
    feature_shape: tuple[int, int] | None = None


class Recognizer:
    """Nạp checkpoint một lần, nhận dạng nhiều ảnh. Dùng đúng cấu hình giải mã lúc đánh giá."""

    def __init__(self, ckpt: str | Path, device: str | None = None, beam_size: int | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ckpt, map_location=self.device, weights_only=False)
        self.cfg = ck["config"]
        self.epoch = ck.get("epoch")
        self.vocab = Vocab(Path(__file__).resolve().parents[1] / "configs" / "dictionary.txt")
        raw_mcfg = dict(self.cfg["model"])
        # PosFormer v2 (m1_mw4k): iac & pos_decoder chỉ dùng trong posdecoder lúc train, bỏ khi suy luận.
        raw_mcfg.pop("iac", None)
        raw_mcfg.pop("pos_decoder", None)
        raw_mcfg.setdefault("reduction", 0.5)
        raw_mcfg.setdefault("encoder_dropout", 0.2)
        self.model = CoMER.from_config(raw_mcfg, len(self.vocab), Vocab.PAD_IDX).to(self.device)

        raw_sd = ck["model"]
        # Hỗ trợ tự động ánh xạ checkpoint PosFormer v2 (có encoder.model / decoder.model / posdecoder)
        if any(k.startswith("encoder.model.") or k.startswith("posdecoder.") for k in raw_sd):
            remapped = {}
            for k, v in raw_sd.items():
                if k.startswith("posdecoder.") or k == "decoder.pos_enc.pe":
                    continue
                if k.startswith("encoder.model."):
                    nk = "encoder.densenet." + k[len("encoder.model."):]
                elif k.startswith("decoder.model."):
                    nk = "decoder." + k[len("decoder.model."):]
                else:
                    nk = k
                remapped[nk] = v
            self.model.load_state_dict(remapped, strict=True)
        else:
            self.model.load_state_dict(raw_sd)
        self.model.eval()
        self.eval_cfg = dict(self.cfg["eval"])
        if beam_size is not None:
            self.eval_cfg["beam_size"] = beam_size
        d = self.cfg.get("data", {})
        lim = self.cfg.get("aug", {}).get("limit", {})
        self.limit = ScaleToLimitRange(
            d.get("h_lo", lim.get("h_lo", 16)),
            d.get("h_hi", lim.get("h_hi", 256)),
            d.get("w_lo", lim.get("w_lo", 16)),
            d.get("w_hi", lim.get("w_hi", 1024)),
        )

    @torch.no_grad()
    def __call__(
        self,
        img: Image.Image | np.ndarray,
        already_crohme: bool = False,
        remove_grid: bool = False,
        return_details: bool = False,
    ) -> Prediction:
        import time

        t0 = time.time()
        x = img if already_crohme else preprocess(img, remove_grid=remove_grid)
        x = self.limit(np.asarray(x))  # giống hệt lúc đánh giá: giới hạn H∈[16,256], W∈[16,1024]
        t = to_tensor(x)[None].to(self.device)  # [1, 1, H, W]
        mask = torch.zeros(1, t.shape[2], t.shape[3], dtype=torch.bool, device=self.device)  # không có pad
        t1 = time.time()
        seq = decode_batch(self.model, t, mask, self.eval_cfg)[0]
        t2 = time.time()
        if not return_details:
            return Prediction(self.vocab.to_label(seq), x)

        feat, fmask = self.model.encoder(t, mask)
        tgt_in = torch.tensor([[Vocab.SOS_IDX] + list(seq)], dtype=torch.long, device=self.device)
        logits = self.model.decoder(feat, fmask, tgt_in)[0]  # [T+1, V]
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        toks = [self.vocab.idx2word[i] for i in seq] + [self.vocab.idx2word[Vocab.EOS_IDX]]
        return Prediction(
            latex=self.vocab.to_label(seq),
            model_input=x,
            tokens=toks,
            probs=probs,
            vocab_tokens=list(self.vocab.idx2word),
            timings={
                "preprocess_s": t1 - t0,
                "decode_s": t2 - t1,
                "total_s": time.time() - t0,
            },
            feature_shape=(int(feat.shape[1]), int(feat.shape[2])),
        )

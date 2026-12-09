# HMER — Nhận dạng Biểu thức Toán học Viết tay (CoMER & PosFormer)

Dự án nghiên cứu và cài đặt lại từ đầu (**train from scratch**, không sử dụng pretrained weights) các kiến trúc nhận dạng biểu thức toán học viết tay (**Handwritten Mathematical Expression Recognition — HMER**) trên bộ dữ liệu chuẩn **CROHME** bằng **PyTorch 2.x**.

Mục tiêu của dự án là biến ảnh xám chứa công thức toán học viết tay thành chuỗi token **LaTeX** tương ứng (ví dụ: ảnh `√48` $\rightarrow$ `\sqrt { 4 8 }`), đồng thời đối chiếu trực tiếp hai kiến trúc tiêu biểu: **CoMER (ECCV 2022)** và **PosFormer (2024)**.

---

## 1. Kiến trúc mô hình

### 1.1 CoMER (`src/models/`)
Viết lại sạch bằng PyTorch 2.x dựa trên bài báo *CoMER: Modeling Coverage for Transformer-based Handwritten Mathematical Expression Recognition* (Zhao & Gao, ECCV 2022):
- **Backbone Encoder (`src/models/densenet.py`)**: DenseNet-B gồm Stem (`Conv7×7` + `MaxPool`) và 3 Dense Blocks (`growth_rate = 24`, `16` lớp Bottleneck/block, `reduction = 0.5`), giảm kích thước ảnh 16 lần (`/16`) và chiếu về `d_model = 256`.
- **2D Normalized Positional Encoding (`src/models/pos_enc.py`)**: Mã hóa tọa độ 2D `sin/cos` chuẩn hóa theo kích thước **thật** (bỏ qua padding) của từng ảnh, giúp Transformer nhận biết quan hệ không gian (trên/dưới, mũ/chỉ số dưới, phân số).
- **Bidirectional Transformer Decoder (`src/models/decoder.py`)**: 3 lớp Post-LN (`nhead = 8`, `dim_feedforward = 1024`), huấn luyện đồng thời 2 chiều **Trái $\rightarrow$ Phải (L2R)** và **Phải $\rightarrow$ Trái (R2L)** (kế thừa từ BTTR), hỗ trợ **KV-cache** và **Coverage cache** khi suy luận bằng Approximate Joint Search.
- **Attention Refinement Module — ARM (`src/models/arm.py`)**: Cộng dồn lịch sử attention của các bước trước (`exclusive_cumsum`), lọc không gian 2D qua `Conv 5×5 → ReLU → Conv 1×1 → MaskBatchNorm`, rồi trừ vào attention logit trước `softmax` để tránh đọc lặp (*over-parsing*) hoặc bỏ sót (*under-parsing*). Hỗ trợ 3 biến thể: `self`, `cross`, `fusion` (và `arm=None` tương ứng với baseline **BTTR**).

### 1.2 PosFormer (`posFormer/`)
Mở rộng từ CoMER với hai cải tiến chính nhằm mô hình hóa cấu trúc vị trí tường minh:
- **Position Forest (`posFormer/forest.py`)**: Mã hóa cấu trúc cây công thức LaTeX thành định danh vị trí `M/L/R` và bổ sung 2 head phụ lúc train dự đoán **nested level** (4 lớp) và **relative position** (6 lớp), loại bỏ các head phụ này khi suy luận.
- **Implicit Attention Correction (IAC)**: Triệt tiêu trọng số attention của các ký hiệu cấu trúc (`^`, `_`, `{`, `}`, `\limits`) khi cộng dồn bản đồ coverage.

---

## 2. Cấu trúc thư mục

```text
HMER/
├── app/                     # Web demo tương tác bằng Gradio
│   ├── web.py               # Giao diện vẽ tay / tải ảnh, chọn CoMER hoặc PosFormer
│   └── examples/            # Ảnh công thức mẫu
├── configs/                 # File cấu hình YAML cho CoMER & BTTR
│   ├── base.yaml            # Cấu hình chung (CROHME, SGD, LR scheduler, AJS...)
│   ├── bttr.yaml            # E1: BTTR baseline (tắt ARM)
│   ├── comer_self.yaml      # E2: CoMER Self-Coverage
│   ├── comer_cross.yaml     # E3: CoMER Cross-Coverage
│   ├── comer_fusion.yaml    # E4: CoMER Fusion (Self + Cross)
│   └── dictionary.txt       # Bộ từ điển 110 token LaTeX chuẩn CROHME (+3 special tokens = 113)
├── posFormer/               # Cài đặt PosFormer (Position Forest + IAC + Modal runner)
│   ├── posformer.py
│   ├── forest.py
│   └── modal_app.py
├── src/                     # Mã nguồn chính của CoMER (PyTorch 2.x)
│   ├── data/                # Dataset, Vocab, Transforms, Bucket/Area-based Collate
│   ├── decoding/            # Greedy, Beam Search & Approximate Joint Search (AJS)
│   ├── models/              # DenseNet, ImgPosEnc, Attention, ARM, Decoder, CoMER
│   ├── train.py             # Vòng lặp train, resume checkpoint, AMP, TensorBoard
│   ├── evaluate.py          # Đánh giá ExpRate, ≤k lỗi, TER, phân tích độ dài
│   ├── inference.py         # Recognizer cho suy luận ảnh đơn
│   ├── losses.py            # Bidirectional Cross-Entropy loss
│   └── metrics.py           # Edit distance, ExpRateMeter, kiểm tra cân bằng ngoặc
├── scripts/                 # Tiện ích khảo sát dữ liệu, profile tốc độ, đóng gói Kaggle
├── tests/                   # Unit tests & kiểm tra đối chiếu số học với CoMER gốc
├── docs/                    # Báo cáo, nhật ký thực nghiệm và bảng so sánh chi tiết
├── pyproject.toml
└── requirements.txt
```

---

## 3. Cài đặt môi trường & Dữ liệu

### 3.1 Cài đặt thư viện
Yêu cầu **Python >= 3.10** và **PyTorch >= 2.1**:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3.2 Chuẩn bị dữ liệu CROHME
Đặt bộ dữ liệu CROHME vào thư mục `data/crohme/` theo cấu trúc:
```text
data/crohme/
├── train/   # 8.834 mẫu huấn luyện (img/, caption.txt, symLg/)
├── 2014/    # 986 mẫu (Validation & Test 2014)
├── 2016/    # 1.147 mẫu (Test 2016)
└── 2019/    # 1.199 mẫu (Test 2019)
```

---

## 4. Hướng dẫn sử dụng

### 4.1 Huấn luyện CoMER
```bash
# Huấn luyện CoMER Fusion (E4) từ đầu
python -m src.train --config configs/comer_fusion.yaml --out outputs/e4_fusion

# Resume từ checkpoint gần nhất (hỗ trợ giới hạn thời gian phiên Kaggle)
python -m src.train --config configs/comer_fusion.yaml --out outputs/e4_fusion --resume auto --time-limit-h 11.0
```

### 4.2 Đánh giá mô hình CoMER
```bash
python -m src.evaluate --ckpt outputs/best/e4_fusion_ep121_exprate61.46.pt --out outputs/e4_eval
```

### 4.3 Huấn luyện & Đánh giá PosFormer
```bash
python posFormer/posformer.py
```

### 4.4 Chạy Web Demo (Gradio)
```bash
.venv/bin/python3 -m app.web --port 7860
```
Sau đó truy cập `http://localhost:7860` để vẽ trực tiếp công thức toán học hoặc tải ảnh lên, xem kết quả LaTeX và biểu đồ ma trận xác suất từng token.

### 4.5 Chạy kiểm thử (Unit Tests)
```bash
pytest
```

---

## 5. Kết quả thực nghiệm (CROHME)

Đánh giá bằng chỉ số **ExpRate (%)** (tỉ lệ biểu thức khớp hoàn toàn 100% ở mức token LaTeX) với Beam Search (`beam = 10`, `max_len = 200`):

| Mô hình | CROHME 2014 (`n=986`) | CROHME 2016 (`n=1147`) | CROHME 2019 (`n=1199`) | Trung bình 3 tập |
| :--- | :---: | :---: | :---: | :---: |
| **CoMER Fusion** *(ep 121 / 161)* | **61,46%** | **59,37%** | **61,38%** | **60,74%** |
| **PosFormer v1** *(ep 114 / 120)* | 56,39% | 55,19% | 60,97% | 57,52% |
| **PosFormer v2** *(180 epochs)* | 55,48% | 57,19% | 61,13% | 57,93% |

Chi tiết phân tích kiến trúc, thông số huấn luyện và so sánh giữa các phiên bản có thể xem tại [docs/so_sanh_comer_vs_posformer.md](docs/so_sanh_comer_vs_posformer.md) và [docs/nhat_ky.md](docs/nhat_ky.md).

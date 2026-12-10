# AI_SPEC_4_MODELS.md — Đặc tả Kỹ thuật 4 Mô hình HMER & Quy trình Huấn luyện

> **Mục đích tài liệu:** Cung cấp đặc tả kỹ thuật chuẩn xác, có cấu trúc rõ ràng (đường dẫn file, tên class/hàm, shape tensor, siêu tham số, lịch sử huấn luyện, checkpoint và bài học vận hành) để **AI Agent** có thể đọc hiểu toàn bộ hệ thống và tiếp tục phát triển, đánh giá hoặc tái lập thí nghiệm mà không cần suy đoán.

---

## 1. Định nghĩa Bài toán & Dữ liệu

- **Bài toán:** Handwritten Mathematical Expression Recognition (HMER).
  - **Input:** Ảnh grayscale `img [B, 1, H, W]` (nét trắng `255` trên nền đen `0`, chuẩn hóa `[0, 1]`) kèm `img_mask [B, H, W]` (`True` = vùng padding).
  - **Output:** Chuỗi token LaTeX phân tách bởi dấu cách (ví dụ `\sqrt { 4 8 }`).
- **Quy tắc bắt buộc:** Train **từ đầu (random initialization)**, tuyệt đối **không** dùng pretrained weights.

### 1.1 Bộ dữ liệu chuẩn (8k): `data/crohme/`
| Split | Số mẫu | Vai trò | Đường dẫn |
| :--- | :---: | :--- | :--- |
| `train` | `8.834` | Huấn luyện gốc (8k) | `data/crohme/train/{img/*.bmp,caption.txt,symLg/*.lg}` |
| `2014` | `986` | Validation (chọn `best`) & Test | `data/crohme/2014/{img/*.bmp,caption.txt,symLg/*.lg}` |
| `2016` | `1.147` | Test ẩn | `data/crohme/2016/{img/*.bmp,caption.txt,symLg/*.lg}` |
| `2019` | `1.199` | Test ẩn | `data/crohme/2019/{img/*.bmp,caption.txt,symLg/*.lg}` |

### 1.2 Bộ dữ liệu bổ sung (10k): `data/extra_train/`
- **Số mẫu:** `1.145` ảnh hợp lệ (`scripts/prepare_extra_dataset.py`).
- **Nguồn:** `deepcopy/MathWriting-human`, `andito/mathwriting-google`, `VLM-Perception/HME100k-400`.
- **Tiêu chí lọc:** Chuỗi LaTeX có độ dài `3 <= len(tokens) <= 100`, 100% token nằm trong `configs/dictionary.txt`, và chứa ít nhất một token thuộc 23 `TARGET_TOKENS` hay sai/hiếm (`o`, `\{`, `\}`, `\prime`, `P`, `l`, `X`, `S`, `V`, `\sigma`, `\gamma`, `C`, `r`, `.`, `|`, `c`, `z`, `n`, `\ldots`, `\cdots`, `]`, `Y`, `p`, `,`). Tiền xử lý về phong cách CROHME (nét trắng nền đen).

### 1.3 Từ điển (Vocabulary)
- File chuẩn: `configs/dictionary.txt` (`110` token LaTeX gốc CROHME).
- Khi load: thêm `3` token đặc biệt ở đầu (`<pad>=0`, `<sos>=1`, `<eos>=2`) $\rightarrow$ tổng **`113` tokens** (có `\Pi` dù không xuất hiện trong `train`).
- Tất cả 4 mô hình chính (`CoMER 8k`, `CoMER 10k`, `PosFormer 8k`, `PosFormer 10k`) đều dùng chung bộ **`113` tokens** này.

---

## 2. Kiến trúc 2 Dòng Mô hình

### 2.1 CoMER (`src/models/`)
- **Class chính:** `CoMER` (`src/models/comer.py`)
- **Encoder (`src/models/densenet.py`):**
  - `DenseNet-B` (**post-activation**: `Conv → BN → ReLU`), `growth_rate = 24`, `3` dense blocks × `16` bottleneck layers, transition `reduction θ = 0.5`, `encoder_dropout = 0.2`.
  - Stem: `Conv7×7 s2 (1→48) → BN → ReLU → MaxPool2` (`/4`), block1 (`/8`, `216` ch), block2 (`/16`, `300` ch), block3 (`684` ch) → `post_norm`.
  - `Conv1×1 (684 → 256)` + `ImgPosEnc` (`src/models/pos_enc.py`, 2D sin/cos chuẩn hóa theo kích thước **thật** `~mask`: `128` chiều X + `128` chiều Y) + `LayerNorm` $\rightarrow$ `[B, H', W', 256]`.
- **Huấn luyện 2 chiều:** Encoder chạy 1 lần trên `B` ảnh, nhân đôi `feat`/`mask` thành `2B` (`L2R: <sos> y <eos>` ở nửa đầu, `R2L: <eos> rev(y) <sos>` ở nửa sau).
- **Decoder (`src/models/decoder.py`, `src/models/attention.py`):**
  - `3` lớp Post-LN Transformer Decoder (`d_model = 256`, `nhead = 8`, `dim_feedforward = 1024`, `dropout = 0.3`).
  - `WordPosEnc`: 1D sin/cos.
  - **ARM (`src/models/arm.py`):** Áp dụng từ lớp decoder thứ 2 trở đi (dùng chung trọng số). Biến thể **`fusion`** ghép `[Â^(j-1); A^(j)]` (`16` kênh) $\rightarrow$ `exclusive_cumsum` theo trục thời gian $\rightarrow$ reshape `[B·T, 16, H', W']` $\rightarrow$ `Conv 5×5 (→32) → ReLU → mask_pad(0) → Conv 1×1 (→8) → MaskBatchNorm` $\rightarrow$ trừ vào attention logit `Ê = E - R` trước `softmax`.
- **Tham số:** **`6.375.937` (~6,38M)** (train = infer).

### 2.2 PosFormer (`posFormer/posformer.py`, `posFormer/forest.py`)
- **Class chính:** `PosFormer` (`posFormer/posformer.py`), phát triển trên nền CoMER (Guan et al., ECCV 2024).
- **Khác biệt kiến trúc so với CoMER:**
  1. **DenseNet Encoder:** Dùng thứ tự **pre-activation** (`BN → ReLU → Conv`), cùng `growth=24`, `depth=16`, `theta=0.5`, `d_model=256`.
  2. **Position Forest (PF, `posFormer/forest.py`):**
     - Mã hóa chuỗi LaTeX thành `identifier` gồm các ký tự `M/L/R` (độ dài tối đa `MAX_LEVEL + 1 = 4`, thêm `[sos]`, `[eos]`, `[pad]` $\rightarrow$ `CHAR_V = 6`, `IDENT_LEN = 6`).
     - Khi train (`pos_input="identifier"`), truyền `embed_ident` qua cùng 3 lớp Decoder để 2 head phụ (`lvl_head`: `4` lớp nested level `0..3`; `rel_head`: `6` lớp relative position) dự đoán cấu trúc không gian.
     - Loss tổng: `L = 1.0 * L_rec + 1.0 * L_pos`.
     - **Khi suy luận:** Loại bỏ hoàn toàn nhánh PF (`~13K` tham số), không tốn thêm latency.
  3. **Implicit Attention Correction (IAC):** Khi cộng dồn coverage ở ARM, nhân mặt nạ `0.0` cho 5 structure symbols `{'^', '_', '{', '}', '\limits'}` (vì chúng không có thực thể nét vẽ trực tiếp trên ảnh).
- **Tham số:** **`6,43M`** lúc train $\rightarrow$ **`6,42M`** lúc infer.

### 2.3 Chiến lược Giải mã (Inference)
- Tất cả 4 mô hình đánh giá test bằng **Approximate Joint Search (AJS) 2 chiều**:
  - Chạy beam search (`beam = 10`, `max_len = 200`) ở **cả 2 chiều L2R và R2L**, thu tối đa `2 × beam` ứng viên, chấm lại chéo bằng teacher forcing cả 2 chiều với chuẩn hóa độ dài `alpha = 1.0`.
  - Code CoMER: `src/decoding/beam_search.py` (batched KV-cache).
  - Code PosFormer: `_beam_one_dir` + `beam_search` trong `posFormer/posformer.py` (KV-cache + Coverage cache).

---

## 3. Chi tiết 4 Mô hình & Quá trình Huấn luyện

| Thuộc tính | Model 1: **CoMER — 8k** | Model 2: **CoMER — 10k** | Model 3: **PosFormer — 8k** | Model 4: **PosFormer — 10k** |
| :--- | :--- | :--- | :--- | :--- |
| **Tên run / ID** | `e4_fusion` | `comer_finetune` | `posformer_v3_8k` | `posformer_v3_10k_ft` |
| **Khởi tạo** | Random init (from scratch) | Từ `CoMER-8k` best (`ep121`) | Random init (from scratch) | Từ `PosFormer-8k` best (`ep228`) |
| **Dữ liệu train / ep** | `8.834` (CROHME train) | `11.124` (`8.834 + 1.145×2`) | `8.834` (CROHME train) | `9.979` (`8.834 + 1.145×1`) |
| **Seed** | `7` | `7` | `42` | `42` |
| **Batching** | `AreaBatch` (`320k px`, `bs≤8`, `accum=4`, `1.501` batch/ep) | `AreaBatch` (`320k px`, `bs≤8`, `accum=4`) | `AreaBatchSampler` (`640k px`, `bs≤16`, `accum=2`, `721` batch/ep) | `AreaBatchSampler` (`640k px`, `bs≤16`, `accum=2`, `887` batch/ep) |
| **Optimizer** | `SGD(lr=0.08, mom=0.9, wd=1e-4)` | `SGD(lr=0.003, mom=0.9, wd=1e-4)` | `SGD(lr=0.08, mom=0.9, wd=1e-4)` | `SGD(lr=0.003, mom=0.9, wd=1e-4)` |
| **Grad Clip** | `None` | `None` | `1.0` *(bắt buộc cho `L_rec+L_pos`)* | `1.0` |
| **LR Scheduler** | `ReduceLROnPlateau(factor=0.25, patience=20 ep)` | `ReduceLROnPlateau(factor=0.5, patience=4 ep)` | `ReduceLROnPlateau(factor=0.25, patience=10 val = 20 ep)` | `ReduceLROnPlateau(factor=0.5, patience=4 ep)` |
| **Diễn biến LR** | `0.08 → 0.02 (ep 110) → 0.005 (ep 144)` | `0.003` | `0.08 → 0.02 (ep 179) → 0.005 (ep 209)` | `0.003 → 0.0015 (ep 8) → 0.00038 (ep 25)` |
| **Epochs (plan / best)** | `161` / best **`121`** *(dừng sớm từ 300)* | `15` / best **`13`** | `240` / best **`228`** | `25` / best `58.82%` (val greedy) |
| **Val trong lúc train** | AJS `beam=10` (mỗi `2` ep) | AJS `beam=10` (mỗi `1` ep) | `greedy` (mỗi `2` ep) | `greedy` (mỗi `1` ep) |
| **Precision & GPU** | `fp32` — Kaggle **Tesla T4** | `fp32` — Modal **A100** | `bf16` — Modal **A100** | `bf16` — Modal **A100** |
| **Thời lượng tổng** | **~21,4 giờ** (`~6,8p/ep` + eval) | **~1,42 giờ** (`~5,4p/ep` + eval) | **~10,0 giờ** (`~2,45p/ep` + eval) | **~1,31 giờ** (`~2,7p/ep` + eval) |
| **Credit / Chi phí** | `0 USD` (`29,1/30h` Kaggle) | `~$3,0 – $3,6` *(ước tính A100)* | `~$21 – $25` *(ước tính A100)* | `~$2,8 – $3,3` *(ước tính A100)* |
| **Best Checkpoint** | `outputs/best/e4_fusion_ep121_exprate61.46.pt` | `outputs/comer_finetune/best.pt` | `outputs/posformer_v3_8k/posformer_best.pt` | `outputs/posformer_v3_10k_ft/posformer_best.pt` (`posformer_infer.pt`) |

---

## 4. Bảng Kết quả Chuẩn (`beam = 10`, AJS 2 chiều)

| Mô hình | CROHME 2014 (`n=986`) | CROHME 2016 (`n=1147`) | CROHME 2019 (`n=1199`) | Trung bình 3 tập | File kết quả |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CoMER — 8k** | **61,46%** *(75,96 / 82,56 / 86,31)* | 59,37% *(75,59 / 82,39 / 87,18)* | 61,38% *(78,40 / 84,57 / 88,24)* | 60,74% | `outputs/kaggle/e4-eval/outputs/e4_eval/metrics.json` |
| **CoMER — 10k** | 60,34% *(74,95 / 81,85 / 86,21)* | 58,67% *(74,80 / 81,78 / 85,79)* | 62,80% *(78,15 / 82,82 / 86,99)* | 60,60% | `outputs/comer_finetune/results.json` |
| **PosFormer — 8k** | 59,94% *(76,88 / 84,58 / 88,74)* | 59,81% *(77,59 / 85,00 / 89,45)* | 63,39% *(80,98 / 86,99 / 90,58)* | 61,05% | `outputs/posformer_v3_8k/results.json` |
| **PosFormer — 10k** | 59,84% *(75,86 / 83,16 / 88,84)* | **60,33%** *(77,07 / 84,66 / 89,89)* | **64,47%** *(80,48 / 86,99 / 90,24)* | **61,55%** | `outputs/posformer_v3_10k_ft/results.json` |

*(Giá trị trong ngoặc là tỉ lệ tích lũy `≤1 / ≤2 / ≤3` lỗi token).*

---

## 5. Quy tắc Vận hành & Bài học Kỹ thuật (Dành cho AI Agent)

1. **Gradient Clipping ở PosFormer:** Tuyệt đối giữ `clip = 1.0` khi train PosFormer từ đầu với `SGD lr = 0.08`. Thử nghiệm thực tế với `clip = None` làm gradient nổ ở epoch 1 và loss kẹt cứng ở `5,89` (`ExpRate = 0%`).
2. **Giải mã 2 chiều cho PosFormer:** Luôn dùng `beam_search` AJS 2 chiều (chạy `_beam_one_dir` cho cả `SOS→EOS` và `EOS→SOS`, rồi rescore chéo). Phiên bản cũ chỉ chạy beam L2R khiến mất `0,3–0,9%` ExpRate.
3. **Precision theo phần cứng:**
   - CoMER trên T4/A100 giữ `amp: false` (`fp32`) và `cudnn_benchmark: false` (vì kích thước ảnh đổi mỗi batch; `fp16` chậm hơn trên DenseNet).
   - PosFormer trên A100 dùng `amp = True` tự động chọn **`bfloat16`** (ổn định số học như `fp32` và nhanh ~`2,45 phút/epoch`).
4. **Chạy job dài trên Modal (`posFormer/modal_app.py`):**
   - Dùng `--mode spawn_train` hoặc `--mode spawn_10k_ft` (gọi `train.spawn(...)` bên trong entrypoint) để tránh lỗi `AuthError: Jwt is expired` khi client local giữ kết nối chờ lâu.
   - Khi cần đổi tài khoản Modal giữa chừng: chờ kết thúc một **epoch chẵn** (`val_every=2` kích hoạt lưu `posformer_last.pt` + `out_vol.commit()`), chạy `modal app stop <app_id> --yes`, tải `/posformer_v3_8k` về bằng `modal volume get`, đẩy sang volume của tài khoản mới và chạy lại cùng `run_name` để tự resume.
5. **Tỉ lệ trộn dữ liệu 10k:** `extra_repeat = 1` (`9.979` mẫu/epoch ở PosFormer 10k) giúp giữ vững hiệu năng CROHME 2014 (`59,84%`) trong khi tăng mạnh 2016 (`60,33%`) và 2019 (`64,47%`). Dùng `extra_repeat = 2` (như CoMER 10k) có thể gây lệch phân phối nhẹ khỏi 2014/2016.

---

## 6. Lệnh tham khảo nhanh

```bash
# Chạy unit tests local (CPU)
.venv/bin/python -m pytest -q
cd posFormer && ../.venv/bin/python posformer.py --selftest

# Chạy Web Demo (Gradio)
.venv/bin/python -m app.web --port 7860

# Đánh giá CoMER
python -m src.evaluate --ckpt outputs/best/e4_fusion_ep121_exprate61.46.pt --out outputs/e4_eval

# Train PosFormer 8k & 10k trên Modal A100 (detached spawn)
cd posFormer
POSFORMER_GPU=A100 modal run --detach modal_app.py --mode spawn_train --run-name posformer_v3_8k
POSFORMER_GPU=A100 modal run --detach modal_app.py --mode spawn_10k_ft --run-name posformer_v3_10k_ft --epochs 25 --lr 0.003 --extra-repeat 1
```

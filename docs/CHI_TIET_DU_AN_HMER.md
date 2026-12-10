# Tài liệu Chi tiết Dự án HMER (CoMER & PosFormer — 4 Phiên bản 8k & 10k)

Tài liệu này tổng hợp toàn bộ đặc tả kỹ thuật, nhận xét so sánh 4 mô hình (CoMER 8k, CoMER 10k, PosFormer 8k, PosFormer 10k), hướng dẫn dữ liệu 10k, các báo cáo giai đoạn trước và nhật ký thực nghiệm của dự án.

## Mục lục
1. [Phần 1: Đặc tả kỹ thuật 4 mô hình (Dành cho AI & Kỹ sư)](#phần-1-đặc-tả-kỹ-thuật-4-mô-hình-dành-cho-ai--kỹ-sư)
2. [Phần 2: Nhận xét & So sánh chi tiết 4 mô hình (CoMER 8k/10k, PosFormer 8k/10k)](#phần-2-nhận-xét--so-sánh-chi-tiết-4-mô-hình-comer-8k10k-posformer-8k10k)
3. [Phần 3: Hướng dẫn bổ sung dữ liệu 10k mẫu & Tiền xử lý](#phần-3-hướng-dẫn-bổ-sung-dữ-liệu-10k-mẫu--tiền-xử-lý)
4. [Phần 4: Báo cáo thực nghiệm PosFormer v1 (Baseline 180 epoch)](#phần-4-báo-cáo-thực-nghiệm-posformer-v1-baseline-180-epoch)
5. [Phần 5: So sánh CoMER vs PosFormer v1 (Giai đoạn đầu)](#phần-5-so-sánh-comer-vs-posformer-v1-giai-đoạn-đầu)
6. [Phần 6: Nhật ký thực nghiệm toàn dự án](#phần-6-nhật-ký-thực-nghiệm-toàn-dự-án)

---


## Phần 1: Đặc tả kỹ thuật 4 mô hình (Dành cho AI & Kỹ sư)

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

---


## Phần 2: Nhận xét & So sánh chi tiết 4 mô hình (CoMER 8k/10k, PosFormer 8k/10k)

# Nhận xét & Đánh giá Chi tiết 4 Mô hình HMER: CoMER (8k / 10k) vs PosFormer (8k / 10k)

Tài liệu này tổng hợp và phân tích chi tiết hiệu năng, hành vi hội tụ và tác động của dữ liệu bổ sung trên **4 phiên bản mô hình** đã huấn luyện và đánh giá trên cùng bộ chuẩn **CROHME 2014 / 2016 / 2019** (tổng cộng `3.332` mẫu test, giải mã bằng **Approximate Joint Search — AJS 2 chiều**, `beam = 10`, `max_len = 200`):

1. **CoMER — 8k (`e4_fusion_ep121`)**: Train từ đầu trên `8.834` mẫu CROHME (`fp32`, `161` epochs, best ep `121`).
2. **CoMER — 10k (`comer_finetune`)**: Fine-tune tiếp từ `e4_fusion_ep121` trên `8.834 + 1.145×2 = 11.124` mẫu/epoch (`15` epochs, `lr=0.003`, `fp32`).
3. **PosFormer — 8k (`posformer_v3_8k`)**: Train từ đầu trên `8.834` mẫu CROHME (`bf16`, `240` epochs, `dictionary.txt` 113 tokens, `AreaBatchSampler`, AJS 2 chiều).
4. **PosFormer — 10k (`posformer_v3_10k_ft`)**: Fine-tune tiếp từ `posformer_v3_8k` best trên `8.834 + 1.145×1 = 9.979` mẫu/epoch (`25` epochs, `lr=0.003`, `bf16`, AJS 2 chiều).

---

## 1. Bảng So sánh Cấu hình Huấn luyện

| Hạng mục | CoMER (8k) | CoMER (10k) | PosFormer (8k) | PosFormer (10k) |
| :--- | :--- | :--- | :--- | :--- |
| **Tham số (Train / Infer)** | `6,38M` / `6,38M` | `6,38M` / `6,38M` | `6,43M` / `6,42M` | `6,43M` / `6,42M` |
| **Từ điển (Vocab)** | `113` token | `113` token | `113` token | `113` token |
| **Dữ liệu train / epoch** | `8.834` | `11.124` (`extra_repeat=2`) | `8.834` | `9.979` (`extra_repeat=1`) |
| **Số Epoch** | `161` *(best ep 121)* | `15` *(best ep 13)* | `240` *(best ep 228)* | `25` |
| **Learning Rate** | `0.08 → 0.02 → 0.005` | `0.003` (Plateau `0.5`) | `0.08 → 0.02 → 0.005` | `0.003 → 0.0015 → ...` |
| **Batching** | `AreaBatch` (`320k px`, `bs≤8`, `accum=4`) | `AreaBatch` (`320k px`, `bs≤8`, `accum=4`) | `AreaBatch` (`640k px`, `bs≤16`, `accum=2`) | `AreaBatch` (`640k px`, `bs≤16`, `accum=2`) |
| **Precision & Phần cứng** | `fp32` (Kaggle T4) | `fp32` (Modal A100) | `bf16` (Modal A100) | `bf16` (Modal A100) |
| **Validation trong lúc train** | AJS `beam=10` (mỗi 2 ep) | AJS `beam=10` (mỗi 1 ep) | `greedy` (mỗi 2 ep) | `greedy` (mỗi 1 ep) |

---

## 2. Quá trình Train, Thời lượng & Credit tiêu tốn

| Hạng mục | CoMER (8k) | CoMER (10k) | PosFormer (8k) | PosFormer (10k) |
| :--- | :--- | :--- | :--- | :--- |
| **Phần cứng** | Kaggle **Tesla T4 (16 GB)** | Modal **NVIDIA A100** | Modal **NVIDIA A100** | Modal **NVIDIA A100** |
| **Quá trình chạy** | 2 phiên Kaggle liên tiếp (`e4-s1`: ep 0–80; `e4-s2`: ep 81–161), dừng sớm ở ep 161 | 1 phiên Modal từ checkpoint `e4_fusion_ep121` (15 epochs) | Train từ đầu 240 epochs (resume qua 3 tài khoản Modal: ep 1–3 $\rightarrow$ 4–181 $\rightarrow$ 182–240) | 1 phiên Modal từ `posformer_v3_8k` best (25 epochs) |
| **Diễn biến LR** | `0.08` $\rightarrow$ `0.02` (ep 110) $\rightarrow$ `0.005` (ep 144) | `0.003` (Plateau `factor=0.5`) | `0.08` $\rightarrow$ `0.02` (ep 179) $\rightarrow$ `0.005` (ep 209) | `0.003` $\rightarrow$ `0.0015` (ep 8) $\rightarrow$ `0.00038` (ep 25) |
| **Tốc độ / epoch** | `~6,8 phút/epoch` *(train)* | `~5,4 phút/epoch` *(train + AJS val)* | `~2,45 phút/epoch` *(train + greedy val)* | `~2,7 phút/epoch` *(train + greedy val)* |
| **Tổng thời lượng (Train + Eval)** | **~21,4 giờ** (`10,87h + 10,34h + 9,4p eval`) | **~1,42 giờ** (`~81p train + ~4p eval`) | **~10,0 giờ** (`~9,8h train + ~11p eval`) | **~1,31 giờ** (`~67,5p train + ~11p eval`) |
| **Chi phí / Credit tiêu tốn** | **0 USD** *(Miễn phí Kaggle, dùng `29,1/30h` quota tuần)* | **~$3,0 – $3,6** *(ước tính theo đơn giá Modal A100 `$2,10–$2,50/giờ`)* | **~$21 – $25** *(ước tính theo đơn giá Modal A100 `$2,10–$2,50/giờ`, dùng Free Tier)* | **~$2,8 – $3,3** *(ước tính theo đơn giá Modal A100 `$2,10–$2,50/giờ`)* |

> *Ghi chú về chi phí Modal:* Các con số USD trên được ước tính từ thời lượng GPU thực tế nhân với đơn giá công bố của NVIDIA A100 trên Modal (`~$2,10/giờ` cho A100-40GB đến `~$2,50/giờ` cho A100-80GB), vì CLI không xuất hóa đơn chi tiết theo từng job. Tổng credit Modal cho cả 3 lần chạy A100 (**CoMER 10k + PosFormer 8k + PosFormer 10k**) vào khoảng **`~$27 – $32`**.

---

## 3. Kết quả Định lượng trên CROHME 2014 / 2016 / 2019

| Mô hình | CROHME 2014 (`n=986`)<br>`ExpRate` *(≤1 / ≤2 / ≤3)* | CROHME 2016 (`n=1147`)<br>`ExpRate` *(≤1 / ≤2 / ≤3)* | CROHME 2019 (`n=1199`)<br>`ExpRate` *(≤1 / ≤2 / ≤3)* | **Trung bình 3 tập** (`ExpRate`) |
| :--- | :---: | :---: | :---: | :---: |
| **CoMER — 8k** | **61,46%** *(75,96 / 82,56 / 86,31)* | 59,37% *(75,59 / 82,39 / 87,18)* | 61,38% *(78,40 / 84,57 / 88,24)* | 60,74% |
| **CoMER — 10k** | 60,34% *(74,95 / 81,85 / 86,21)* | 58,67% *(74,80 / 81,78 / 85,79)* | 62,80% *(78,15 / 82,82 / 86,99)* | 60,60% |
| **PosFormer — 8k** | 59,94% *(76,88 / 84,58 / 88,74)* | 59,81% *(77,59 / 85,00 / 89,45)* | 63,39% *(80,98 / 86,99 / 90,58)* | 61,05% |
| **PosFormer — 10k** | 59,84% *(75,86 / 83,16 / 88,84)* | **60,33%** *(77,07 / 84,66 / 89,89)* | **64,47%** *(80,48 / 86,99 / 90,24)* | **61,55%** |
| *Paper: CoMER Fusion* | *59,33%* | *59,81%* | *62,97%* | *60,70%* |
| *Paper: PosFormer* | *62,68%* | *61,03%* | *64,97%* | *62,89%* |

---

## 4. Nhận xét Chi tiết Từng Mô hình & Đối chiếu Chuyên sâu

### 3.1 CoMER — 8k (Baseline chuẩn rất vững)
- **Điểm mạnh:**
  - Đạt **`61,46%`** trên CROHME 2014 (cao nhất trong cả 4 mô hình trên tập 2014, và vượt cả con số `59,33%` công bố trong paper CoMER).
  - Do được chấm validation bằng chính **AJS (`beam=10`)** trong suốt quá trình train, checkpoint `ep121` khớp tuyệt đối với chiến lược suy luận lúc test.
- **Hạn chế:**
  - Trên các biểu thức dài/lồng nhau nhiều tầng (CROHME 2016 & 2019), chỉ số `≤1 / ≤2 / ≤3` lỗi của CoMER 8k thấp hơn PosFormer khoảng **1,5% – 2,5%** do không có Position Forest để học tường minh cấu trúc cây LaTeX.
  - Dễ mắc lỗi trên nhóm **token hiếm và dễ nhầm lẫn hình dạng** (`o → 0`, `r → \gamma`, `\{`, `\}`, `\prime`, `P`, `l`, `X`, `\sigma`).

### 3.2 CoMER — 10k (Giảm mạnh lỗi token hiếm, bứt phá trên 2019 nhưng hơi lệch phân phối 2014/2016)
- **Điểm mạnh:**
  - Trên **CROHME 2019**, `ExpRate` tăng vọt **`+1,42%`** (`61,38% → 62,80%`), Token Error Rate (TER) giảm từ `8,68% → 8,19%`, và tỉ lệ ngoặc sai cú pháp (`unbalanced_braces`) giảm trên cả 2016 (`3,49% → 3,05%`) lẫn 2019 (`2,75% → 2,42%`).
  - Phân tích lỗi trên 23 `TARGET_TOKENS` cho thấy tổng số lỗi giảm **`24,5%`** (từ `995 → 751` lỗi, giảm mạnh ở `\prime` `73,0% → 18,9%`, `|` `34,0% → 13,3%`, `\sigma` `50,0% → 20,0%`, `o` `80,0% → 50,0%`).
- **Hạn chế:**
  - CROHME 2014 giảm `-1,12%` (`61,46% → 60,34%`) và 2016 giảm `-0,70%` (`59,37% → 58,67%`), kéo trung bình 3 tập giảm nhẹ `-0,14%` (`60,74% → 60,60%`).
  - **Nguyên nhân:** Tập `extra_train` lấy từ **MathWriting & HME100K** có phong cách nét viết và phân bố độ dày nét hơi khác CROHME 2014/2016, kết hợp với việc nhân đôi `extra_repeat = 2` (`~20,6%` batch là dữ liệu ngoài CROHME) làm mô hình dịch nhẹ phân phối khỏi 2014/2016.

### 3.3 PosFormer — 8k (Vượt CoMER nhờ Position Forest + IAC + AJS 2 chiều)
- **Điểm mạnh:**
  - Sau khi sửa giải mã sang **AJS 2 chiều**, đồng bộ từ điển `113` token, gom batch theo `AreaBatchSampler`, và chạy `240` epochs (`bf16` trên A100), PosFormer 8k đạt trung bình **`61,05%`** — **vượt CoMER 8k (`60,74%`)** và tăng **`+3,12%`** so với bản `v2` trước đó (`57,93%`).
  - Vượt CoMER rõ rệt ở khả năng giữ cấu trúc tổng thể trên cả 3 tập:
    - `≤1 lỗi`: `76,88% / 77,59% / 80,98%` (cao hơn CoMER 8k từ `+0,9%` đến `+2,6%`).
    - `≤3 lỗi`: `88,74% / 89,45% / 90,58%` (vượt ngưỡng `90%` trên CROHME 2019).
  - Trên **CROHME 2019**, đạt **`63,39%`** (`+2,01%` so với CoMER 8k, vượt cả CoMER paper `62,97%`).
- **Hạn chế:**
  - Điểm trên CROHME 2014 (`59,94%`) vẫn thấp hơn CoMER 8k (`61,46%`), một phần vì validation trong lúc train dùng **`greedy`** thay vì **AJS `beam=10`** nên checkpoint được chọn chưa tối ưu tuyệt đối cho beam search trên 2014.

### 3.4 PosFormer — 10k (Mô hình tốt nhất toàn diện: `61,55%` trung bình)
- **Điểm mạnh:**
  - Đây là **mô hình đạt hiệu năng cao nhất** trong cả 4 mô hình: trung bình **`61,55%`** (`+0,50%` so với PosFormer 8k, **`+0,81%`** so với CoMER 8k).
  - Khắc phục được nhược điểm sụt điểm của CoMER 10k trên CROHME 2014/2016:
    - **CROHME 2014**: gần như giữ nguyên (`59,94% → 59,84%`, chỉ `-0,10%`).
    - **CROHME 2016**: tăng lên **`60,33%`** (`+0,52%` so với PosFormer 8k, `+0,96%` so với CoMER 8k).
    - **CROHME 2019**: đạt **`64,47%`** (`+1,08%` so với PosFormer 8k, **`+3,09%`** so với CoMER 8k), tiệm cận rất sát kết quả công bố của paper PosFormer (`64,97%`).
- **Lý do PosFormer hấp thụ dữ liệu 10k tốt hơn CoMER:**
  1. **Tỉ lệ trộn cân bằng hơn (`extra_repeat = 1`, ~`11,5%` tập train)** giúp giảm hiện tượng domain shift trên CROHME 2014/2016.
  2. **Position Forest + IAC** giúp mô hình tận dụng dữ liệu mới để học tốt hơn cấu trúc không gian tương đối của các ký hiệu hiếm mà không bị nhiễu khi cộng dồn coverage.

---

## 5. Kết luận & Khuyến nghị Sử dụng

| Mục đích | Mô hình khuyên dùng | Lý do |
| :--- | :--- | :--- |
| **Triển khai thực tế / Demo (tổng quát tốt nhất)** | **PosFormer — 10k** (`posformer_v3_10k_ft`) | Trung bình cao nhất (**`61,55%`**), mạnh nhất trên CROHME 2016 (`60,33%`) và 2019 (`64,47%`), nhận dạng tốt cả công thức phức tạp lẫn ký hiệu hiếm, không tốn thêm chi phí suy luận (`6,42M`). |
| **Đối chứng kiến trúc chuẩn trên tập gốc (8k)** | **PosFormer — 8k** vs **CoMER — 8k** | Cặp so sánh công bằng 1-1 trên đúng `8.834` mẫu CROHME: **PosFormer 8k (`61,05%`)** vượt **CoMER 8k (`60,74%`)**, đặc biệt mạnh về `≤1/≤2/≤3` lỗi và tập 2019 (`+2,01%`). |
| **Minh họa tác động dữ liệu bổ sung** | **CoMER (8k → 10k)** & **PosFormer (8k → 10k)** | Cùng chứng minh dữ liệu mục tiêu `10k` giúp tăng mạnh trên tập hiện đại/đa dạng (CROHME 2019 tăng `+1,42%` ở CoMER và `+1,08%` ở PosFormer), đồng thời cho thấy PosFormer ít bị lệch phân phối hơn khi đặt `extra_repeat = 1`. |

---


## Phần 3: Hướng dẫn bổ sung dữ liệu 10k mẫu & Tiền xử lý

# Đặc tả Bổ sung Dữ liệu Huấn luyện HMER (Nhóm Token Dễ Nhầm & Token Hiếm)

## 1. Mục tiêu
Bổ sung dữ liệu huấn luyện có mục tiêu nhằm giảm lỗi nhận dạng trên hai nhóm token có tỉ lệ sai cao nhất (đo trên 3.332 mẫu test CROHME 2014 + 2016 + 2019):

- **Nhóm 2 — Token dễ nhầm lẫn hình dạng theo ngữ cảnh:**
  - Các cặp hay nhầm: `X ↔ x`, `c ↔ C`, `P ↔ p`, `Y ↔ y`, `o → 0`, `z → 2`, `| → 1`, `r → \gamma`, `n → m`, `\ldots → \cdots`, `] → )`, `. → ,`.
  - **Yêu cầu:** Mẫu bổ sung phải là **biểu thức toán học hoàn chỉnh có ngữ cảnh** (không lấy ký tự đứng đơn lẻ), để mô hình học được tỉ lệ kích thước tương đối và ngữ cảnh xung quanh.
- **Nhóm 3 — Token hiếm có tỉ lệ sai cao (`occ ≥ 20`):**
  - Danh sách ưu tiên: `o` (82,5%), `\}` (79,3%), `\{` (75,9%), `\prime` (73,0%), `P` (62,5%), `l` (57,1%), `X` (53,3%), `S` (52,3%), `V` (51,1%), `\sigma` (50,0%), `\gamma` (47,5%), `C` (46,7%), `r` (43,3%), `.` (40,3%), `|` (34,0%).

## 2. Danh sách Token Mục tiêu (Target Set)
```text
TARGET_TOKENS = {
  "o", "\\}", "\\{", "\\prime", "P", "l", "X", "S", "V",
  "\\sigma", "\\gamma", "C", "r", ".", "|", "c", "z", "n",
  "\\ldots", "\\cdots", "]", "Y", "p", ","
}
```

## 3. Ràng buộc Từ điển & Chuẩn hóa Nhãn
1. **Từ điển chuẩn:** Phải khớp 100% với `configs/dictionary.txt` (113 token của CoMER, gồm `<pad>`, `<sos>`, `<eos>` + 110 token ký hiệu).
2. **Loại bỏ mẫu có token lạ:** Sau khi chuẩn hóa chuỗi LaTeX thành danh sách token cách nhau bởi dấu cách, **toàn bộ token** trong chuỗi phải thuộc `configs/dictionary.txt`. Nếu chứa token ngoài từ điển (ví dụ `\mathbb`, `\mathcal`, `\mathbf`, tên hàm lạ), loại bỏ hoặc chỉ giữ nếu chuẩn hóa được an toàn.
3. **Chuẩn hóa tối thiểu được phép:**
   - Tách dấu `{`, `}`, `^`, `_`, ký hiệu toán và lệnh LaTeX thành các token cách nhau bởi dấu cách (giống định dạng CROHME).
   - Quy chuẩn các biến thể tương đương nếu cần (ví dụ `\operatorname{sin}` → `\sin`, `\left(` → `(`, `\right)` → `)`).
4. **Giới hạn độ dài & kích thước:**
   - Độ dài chuỗi: `3 ≤ len(tokens) ≤ 100` (tránh mẫu quá ngắn mất ngữ cảnh hoặc quá dài gây OOM).
   - Khi đưa vào train, ảnh sẽ được tiền xử lý về phong cách CROHME (`uint8`, nét trắng `255` trên nền đen `0`, độ dày nét `~3,7 px`, chiều cao ký hiệu trung vị `~27 px`, `H ≤ 256`, `W ≤ 1024`).

## 4. Nguồn Dữ liệu Ưu tiên
1. **MathWriting (Google Research):**
   - Hugging Face: `deepcopy/MathWriting-human` (ảnh + LaTeX viết tay thật), `andito/mathwriting-google` (Parquet).
   - GitHub: `google-research/google-research/tree/master/mathwriting`.
2. **HME100K:**
   - Tập ảnh viết tay thực tế (~74,5K train), phù hợp bổ sung biến thể chữ viết tay ngoài đời thực.
3. **CROHME 2023 (ICDAR 2023):**
   - Dữ liệu mở rộng cùng chuẩn CROHME.

## 5. Quy cách Đầu ra Tìm kiếm Mẫu (`data/extra_candidates/`)
- Không sửa đổi hoặc ghi đè thư mục `data/crohme/`.
- Lưu kết quả tìm kiếm/lọc mẫu vào `data/extra_candidates/`:
  - `manifest.json` hoặc `samples.jsonl`: danh sách các mẫu tìm được kèm `source`, `id`, `raw_latex`, `normalized_tokens`, `matched_target_tokens`, và đường dẫn ảnh (nếu tải về mẫu thử).
  - `summary.json`: thống kê số mẫu phù hợp tìm được theo từng nguồn và độ phủ từng token trong `TARGET_TOKENS`.

---


## Phần 4: Báo cáo thực nghiệm PosFormer v1 (Baseline 180 epoch)

# Báo cáo Kết quả Thực nghiệm: PosFormer trên CROHME

## 1. Tổng quan
- **Mô hình:** **PosFormer** (*Position Forest Transformer*, Guan et al., ECCV 2024) — phát triển trên nền kiến trúc **CoMER** (DenseNet encoder + Transformer decoder + ARM coverage).
- **Mục tiêu:** Huấn luyện từ đầu (random initialization) trên cùng bộ dữ liệu CROHME đã dùng để đánh giá CoMER, chạy trên cloud **Modal** với GPU **NVIDIA A10G**, và đánh giá trên 3 tập chuẩn CROHME 2014 / 2016 / 2019.
- **Mã nguồn & log:** [posformer.py](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\posFormer\posformer.py), [forest.py](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\posFormer\forest.py), [modal_app.py](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\posFormer\modal_app.py), [cfg.json](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\outputs\posformer\cfg.json), [history.json](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\outputs\posformer\history.json), [results.json](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\outputs\posformer\results.json).

---

## 2. Dữ liệu và Cấu hình Huấn luyện

### 2.1 Dữ liệu (`data/crohme`)
- **Train:** 8.834 ảnh (đọc đủ 8.834 mẫu hợp lệ, không thiếu ảnh).
- **Validation (chọn checkpoint tốt nhất):** CROHME 2014 (986 ảnh).
- **Test:** CROHME 2014 (986 ảnh), CROHME 2016 (1.147 ảnh), CROHME 2019 (1.199 ảnh).
- **Từ điển (vocab):** 112 token (tạo từ tập train + 3 token đặc biệt `<pad>`, `<sos>`, `<eos>`). Tập structure symbols cho IAC gồm 5 ký hiệu: `^`, `_`, `{`, `}`, `\limits`.

### 2.2 Cấu hình mô hình & siêu tham số
| Thành phần | Giá trị |
|---|---|
| **Encoder** | DenseNet (`growth_rate=24`, `dense_depth=16`, `theta=0.5`, `enc_dropout=0.2`) |
| **Decoder** | Transformer 3 lớp (`d_model=256`, `nhead=8`, `dim_ff=1024`, `dec_dropout=0.3`) |
| **Coverage (ARM)** | `fusion` (self + cross coverage), `arm_kernel=5`, `arm_dim=32` |
| **PosFormer modules** | `pos_forest=True` (`pos_input="identifier"`, `lambda1=1.0`, `lambda2=1.0`), `iac=True` |
| **Tham số** | **6,43M** khi train (Position Forest chiếm **13K**) → **6,42M** khi suy luận |
| **Augmentation & Batching** | `scale_aug=(0.7, 1.4)`, `max_train_pixels=320.000`, `max_len=200`, `batch_size=8`, `accum=4` (batch hiệu dụng = 32), 1.105 batch/epoch |
| **Optimizer & Scheduler** | SGD (`lr=0.08`, `momentum=0.9`, `weight_decay=1e-4`, `clip=1.0`), `ReduceLROnPlateau` (`mode="max"`, `factor=0.1`, `patience=6` lần val = 12 epoch) |
| **Precision & Phần cứng** | `amp=True` (fp16 autocast), **NVIDIA A10G (24 GB)** trên Modal, `seed=42`, `epochs=120` |
| **Đánh giá** | Validation mỗi 2 epoch bằng `greedy` trên CROHME 2014; Test cuối bằng `beam_search` (`beam=10`, rescoring hai chiều L2R + R2L) |

---

## 3. Diễn biến Quá trình Huấn luyện
- **Tốc độ:** trung bình **~4,0–4,3 phút/epoch** trên A10G (~8 giờ tổng cộng cho 120 epoch).
- **Lịch Learning Rate thực tế:**
  - Epoch 1 → 74: `lr = 0.08`
  - Epoch 75 → 120: `lr = 0.008` (giảm 1 lần duy nhất sau khi plateau theo val ExpRate)
- **Best checkpoint:** đạt tại **Epoch 114** với `val_exprate (2014, greedy) = 54,26%` (`loss = 0.1137`, `loss_rec = 0.0589`, `loss_pos = 0.0548`).

| Epoch | `lr` | `loss` | `loss_rec` | `loss_pos` | Val ExpRate (2014, greedy) | Ghi chú |
|---|---|---|---|---|---|---|
| 2 | 0,08 | 4,4842 | 3,3389 | 1,1453 | 0,00 % | Giai đoạn khởi đầu |
| 10 | 0,08 | 1,8568 | 1,2657 | 0,5911 | 6,09 % | Loss giảm nhanh |
| 20 | 0,08 | 0,9395 | 0,5749 | 0,3646 | 21,91 % | — |
| 40 | 0,08 | 0,5171 | 0,2966 | 0,2205 | 35,70 % | — |
| 60 | 0,08 | 0,3741 | 0,2109 | 0,1632 | 41,78 % | Gần bão hòa ở `lr = 0,08` |
| 80 | 0,008 | 0,1585 | 0,0861 | 0,0724 | 50,20 % | Tăng vọt sau khi giảm `lr` ở epoch 75 |
| 100 | 0,008 | 0,1229 | 0,0632 | 0,0598 | 52,74 % | — |
| 102 | 0,008 | 0,1249 | 0,0655 | 0,0594 | 53,04 % | — |
| 110 | 0,008 | 0,1164 | 0,0597 | 0,0567 | 53,14 % | — |
| **114** | **0,008** | **0,1137** | **0,0589** | **0,0548** | **54,26 %** | **★ Best checkpoint** |
| 118 | 0,008 | 0,0856 | 0,0426 | 0,0430 | 53,75 % | — |
| 120 | 0,008 | 0,1112 | 0,0559 | 0,0553 | 52,64 % | Kết thúc 120 epoch |

> **Ghi chú kỹ thuật trong quá trình chạy:**
> - Một số rất ít batch train có ảnh sau `scale_aug` quá rộng (ví dụ `373×2219` hoặc `399×2178` px) gây OOM đã được bỏ qua an toàn theo cơ chế trong `posformer.py`.
> - Tại epoch 118, bước validation `greedy_batch` với `batch_size=8` bị `CUDA out of memory`, đã xử lý bằng cách giảm `val_loader` batch size xuống `4` và gọi `torch.cuda.empty_cache()` trước mỗi lần validation.

---

## 4. Kết quả Đánh giá Chính thức (`beam = 10`)

Đánh giá bằng checkpoint tốt nhất (`posformer_best.pt`, epoch 114) với `beam_search` (`beam = 10`, `max_len = 200`, rescoring L2R + R2L):

| Tập dữ liệu | Số mẫu (`n`) | ExpRate (%) | ≤ 1 lỗi (%) | ≤ 2 lỗi (%) | ≤ 3 lỗi (%) |
|---|---|---|---|---|---|
| **CROHME 2014** *(val/test)* | 986 | **56,39 %** | 73,53 % | 80,83 % | 85,70 % |
| **CROHME 2016** *(test)* | 1.147 | **55,19 %** | 73,50 % | 81,87 % | 86,57 % |
| **CROHME 2019** *(test)* | 1.199 | **60,97 %** | 78,57 % | 83,57 % | 88,07 % |
| **Trung bình 3 tập** | 3.332 | **57,52 %** | 75,20 % | 82,09 % | 86,78 % |

---

## 5. Nhận xét & Đánh giá
1. **Tác dụng của giảm Learning Rate:** Tương tự CoMER, khi `lr` giảm từ `0.08` xuống `0.008` tại epoch 75, `val_exprate` tăng mạnh từ ~41,8% (epoch 60) lên `50,20%` (epoch 80) và tiếp tục nhích lên `54,26%` (epoch 114).
2. **Chưa khai thác hết chu kỳ hội tụ:** Với `120` epoch, scheduler chỉ mới giảm LR **1 lần** (`0.08 → 0.008`), chưa kịp giảm lần 2 (`0.0008`). Do đó `loss_rec` và `loss_pos` vẫn đang giảm ở vùng 0,04–0,05 và chưa bão hòa hoàn toàn.
3. **Chi phí suy luận không đổi:** Hai head của Position Forest (13K tham số) bị loại bỏ hoàn toàn khi xuất bản mô hình suy luận (`posformer_infer.pt`, 6,42M tham số), giúp giữ nguyên kích thước và tốc độ tương đương CoMER.

---


## Phần 5: So sánh CoMER vs PosFormer v1 (Giai đoạn đầu)

# So sánh Cấu hình & Kết quả: CoMER (Fusion) vs PosFormer

Tài liệu này đối chiếu chi tiết giữa hai thực nghiệm đã chạy trên cùng bộ dữ liệu **CROHME** (`data/crohme`):
- **CoMER (E4 – Fusion):** cài đặt trong `src/` ([base.yaml](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\configs\base.yaml), [comer_fusion.yaml](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\configs\comer_fusion.yaml)), nhật ký tại [nhat_ky.md](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\docs\nhat_ky.md), kết quả tại [metrics.json](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\outputs\kaggle\e4-eval\outputs\e4_eval\metrics.json).
- **PosFormer:** cài đặt trong [posformer.py](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\posFormer\posformer.py) và [forest.py](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\posFormer\forest.py), cấu hình tại [cfg.json](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\outputs\posformer\cfg.json), kết quả tại [results.json](file:///\\wsl.localhost\Ubuntu\home\hieu\personal\semeter7\machinelearning\HMER\outputs\posformer\results.json).

---

## 1. So sánh Kiến trúc Mô hình

| Thành phần | CoMER (E4 – Fusion) | PosFormer |
|---|---|---|
| **Backbone (Encoder)** | DenseNet-B (`growth=24`, 3 block × 16 bottleneck, `theta=0.5`, `dropout=0.2`) → Conv 1×1 (`d_model=256`) | Giống hệt CoMER |
| **Positional Encoding** | 2D sin/cos cho ảnh (128+128) + 1D sin/cos cho token | Giống hệt CoMER |
| **Decoder** | Transformer 3 lớp (`d_model=256`, `nhead=8`, `dim_ff=1024`, `dropout=0.3`), huấn luyện 2 chiều L2R + R2L | Giống hệt CoMER |
| **Coverage (ARM)** | `fusion` (self + cross coverage), `kernel=5`, `d_c=32` | `fusion` + **IAC** *(Implicit Attention Correction)*: đặt attention của structure symbols (`^ _ { } \limits`) về 0 khi cộng dồn coverage |
| **Học vị trí tường minh** | Không có (chỉ học ngầm định qua chuỗi LaTeX) | **Position Forest (PF):** mã hóa chuỗi thành identifier `M/L/R` (Algorithm 1), thêm 2 head phụ dự đoán `nested level` (4 lớp) & `relative position` (6 lớp) khi train |
| **Số tham số (Train / Infer)** | **6,38M** (`6.375.937`) / **6,38M** | **6,43M** / **6,42M** *(bỏ 13K của PF khi suy luận)* |

---

## 2. So sánh Cấu hình Dữ liệu & Huấn luyện

| Hạng mục | CoMER (E4 – Fusion) | PosFormer |
|---|---|---|
| **Dataset** | `data/crohme` (8.834 train / 986 val 2014 / 1.147 test 2016 / 1.199 test 2019) | Dùng chung `data/crohme` (8.834 / 986 / 1.147 / 1.199) |
| **Vocabulary** | Cố định theo `configs/dictionary.txt`: **113 token** (gồm cả `\Pi` không có ở train) | Xây dựng từ tập train: **112 token** |
| **Scale Augmentation** | `U[0.7, 1.4]`, giới hạn `H ∈ [16, 256]`, `W ∈ [16, 1024]` | `U[0.7, 1.4]`, giới hạn `nw × nh ≤ 320.000` (không chặn cứng W ≤ 1024) |
| **Gom Batch (Batching)** | Theo `max_batch_pixels = 320.000` (≤ 8 ảnh/batch → 1.501 batch/epoch, tb 5,9 ảnh/batch) | `BucketBatchSampler` sort theo diện tích, `batch_size = 8` cố định → **1.105 batch/epoch** |
| **Lọc mẫu khi train** | Bỏ 2 ảnh train có `H·W > 320.000` | Giữ đủ 8.834 mẫu (bỏ qua batch nếu gặp OOM) |
| **Optimizer** | SGD (`lr=0.08`, `momentum=0.9`, `wd=1e-4`), **không clip grad** | SGD (`lr=0.08`, `momentum=0.9`, `wd=1e-4`), **clip grad norm = 1.0** |
| **Grad Accumulation** | `4` (376 bước cập nhật/epoch) | `4` (277 bước cập nhật/epoch) |
| **Loss** | Cross-entropy trung bình 2 chiều `L_rec` | `1.0 · L_rec + 1.0 · L_pos` (`L_pos` = CE của nested level + relative pos) |
| **LR Scheduler** | `ReduceLROnPlateau` theo val ExpRate: **`factor=0.25`**, `patience=20 epoch` (10 lần val) | `ReduceLROnPlateau` theo val ExpRate: **`factor=0.1`**, `patience=12 epoch` (6 lần val) |
| **Số Epoch thực tế** | **161 epoch** (dừng sớm từ kế hoạch 300; best tại **epoch 121**) | **120 epoch** (best tại **epoch 114**) |
| **Diễn biến LR thực tế** | `0.08` → `0.02` (ep 110) → `0.005` (ep 144) *(giảm 2 lần)* | `0.08` → `0.008` (ep 75) *(mới giảm 1 lần)* |
| **Precision & Phần cứng** | `fp32` (`amp=false`), **Kaggle T4 (16 GB)** (~6,8–7,1 phút/epoch) | `amp=True` (fp16), **Modal A10G (24 GB)** (~4,0–4,3 phút/epoch) |
| **Seed** | `7` | `42` |

---

## 3. So sánh Cấu hình Validation & Suy luận

| Hạng mục | CoMER (E4 – Fusion) | PosFormer |
|---|---|---|
| **Validation (trong lúc train)** | Mỗi 2 epoch trên CROHME 2014 bằng **Approximate Joint Search (`beam=10`)** | Mỗi 2 epoch trên CROHME 2014 bằng **`greedy` decode** (nhanh hơn nhưng điểm thô hơn beam) |
| **Test Decode** | Approximate Joint Search (`beam=10`, `max_len=200`, `alpha=1.0`), có **KV-cache** | Beam Search (`beam=10`, `max_len=200`) + rescoring L2R & R2L (chia `len + 1`), không KV-cache |

---

## 4. So sánh Kết quả Thực nghiệm (ExpRate %)

### 4.1 Kết quả chạy thực tế trên hệ thống hiện tại
| Tập dữ liệu | CoMER Fusion *(ep 121, 161 ep)* | PosFormer *(ep 114, 120 ep)* | Chênh lệch (PosFormer − CoMER) |
|---|---|---|---|
| **CROHME 2014** *(n=986)* | **61,46 %** *(≤1: 75,96 / ≤2: 82,56 / ≤3: 86,31)* | **56,39 %** *(≤1: 73,53 / ≤2: 80,83 / ≤3: 85,70)* | −5,07 % |
| **CROHME 2016** *(n=1147)* | **59,37 %** *(≤1: 75,59 / ≤2: 82,39 / ≤3: 87,18)* | **55,19 %** *(≤1: 73,50 / ≤2: 81,87 / ≤3: 86,57)* | −4,18 % |
| **CROHME 2019** *(n=1199)* | **61,38 %** *(≤1: 78,40 / ≤2: 84,57 / ≤3: 88,24)* | **60,97 %** *(≤1: 78,57 / ≤2: 83,57 / ≤3: 88,07)* | −0,41 % |
| **Trung bình 3 tập** | **60,74 %** | **57,52 %** | −3,22 % |

### 4.2 Đối chiếu với số liệu công bố trong Paper gốc
| Mô hình | CROHME 2014 | CROHME 2016 | CROHME 2019 |
|---|---|---|---|
| CoMER Fusion *(paper)* | 59,33 % | 59,81 % | 62,97 % |
| PosFormer *(paper, scale-aug)* | 62,68 % | 61,03 % | 64,97 % |

---

## 5. Phân tích Nguyên nhân Chênh lệch & Khuyến nghị

Mặc dù theo lý thuyết và paper gốc, PosFormer vượt CoMER khoảng `+1,2%` đến `+3,3%`, nhưng trong lần chạy thực nghiệm này **PosFormer (`57,52%`) đang thấp hơn CoMER (`60,74%`)**, đặc biệt trên CROHME 2014/2016, trong khi trên CROHME 2019 đã tiệm cận (`60,97%` vs `61,38%`, và `≤1 lỗi` thậm chí nhỉnh hơn: `78,57%` vs `78,40%`). Các nguyên nhân chính từ cấu hình:

1. **Số epoch và số lần giảm Learning Rate:**
   - CoMER chạy 161 epoch, `lr` giảm 2 lần (`0.08 → 0.02 → 0.005`), giúp hội tụ sâu và ổn định hơn.
   - PosFormer chạy **120 epoch**, `lr` mới giảm **1 lần** (`0.08 → 0.008` ở epoch 75) với bước nhảy quá gắt (`factor=0.1` thay vì `0.25`), chưa có giai đoạn tinh chỉnh ở `lr` nhỏ hơn.
2. **Tiêu chí chọn checkpoint (Validation method):**
   - CoMER chọn `best.pt` theo chính **Approximate Joint Search (`beam=10`)**, khớp hoàn toàn với lúc test.
   - PosFormer chọn `posformer_best.pt` theo **`greedy`**, nên checkpoint tốt nhất theo greedy chưa chắc là checkpoint tối ưu nhất cho `beam=10`.
3. **Khác biệt trong chiến lược gom batch & cắt kích thước:**
   - CoMER giới hạn chặt `(max_area × n) ≤ 320.000` và `W ≤ 1024`, không bao giờ bị OOM/bỏ batch.
   - PosFormer dùng `batch_size=8` cố định, nên một số batch có ảnh rất rộng sau `scale_aug` bị OOM và bị bỏ qua trong khi train.
4. **Hành động đề xuất nếu muốn nâng kết quả PosFormer vượt CoMER:**
   - Tăng `epochs` lên **180–200** và đổi `sched_factor` từ `0.1` thành `0.25` (giống CoMER) để mô hình có giai đoạn `lr = 0.02` và `0.005` mượt hơn.
   - Chọn checkpoint tốt nhất trên validation bằng `beam_search` (hoặc tích hợp KV-cache để val beam nhanh như CoMER).
   - Đồng bộ bộ lọc/gom batch theo diện tích tối đa (`max_batch_pixels = 320.000`) và dùng chung `configs/dictionary.txt` (113 token) để loại bỏ hoàn toàn sai khác dữ liệu đầu vào.

---


## Phần 6: Nhật ký thực nghiệm toàn dự án

# Nhật ký thực nghiệm – HMER với CoMER (train từ đầu)

Ghi lại theo từng mốc: đã làm gì, kiểm thử nào, kết quả, nhận xét và các quyết định.
Số liệu lấy trực tiếp từ log chạy thật (local CPU hoặc Kaggle GPU T4). Đường dẫn tương đối tính từ thư mục gốc dự án.

---

## Mốc 1 – Khảo sát dữ liệu (2026-11-15)

**Nguồn:** `data.zip` trong repo CoMER chính thức (`reference/CoMER/data.zip`, 29,5 MB), giải nén vào `data/crohme/`.
Script: `scripts/survey_data.py`.

**Định dạng:** mỗi split có `caption.txt` (`tên<TAB>token token …`), `img/<tên>.bmp`, `symLg/` (cho công cụ chấm lgeval).
Ảnh BMP 8-bit, chỉ có giá trị {0, 255}, **nét trắng trên nền đen** (100% mẫu).
Từ điển nằm trong code (`comer/datamodule/dictionary.txt`): 110 token + 3 token đặc biệt = 113.

| Split | Số mẫu | H trung vị (max) | W trung vị (max) | Độ dài trung vị / max | ≤10 / 11–20 / 21–50 / >50 |
|---|---|---|---|---|---|
| train | 8.834 | 93 (481) | 268 (2116) | 13 / 97 | 3808 / 2332 / 2547 / 147 |
| 2014 | 986 | 94 (311) | 256 (1734) | 13 / 204 | 400 / 287 / 274 / 25 |
| 2016 | 1.147 | 96 (297) | 276 (1399) | 14 / 113 | 421 / 335 / 352 / 39 |
| 2019 | 1.199 | 100 (443) | 301 (1480) | 14 / 90 | 431 / 404 / 342 / 22 |

**Nhận xét:**
- Train có 8.834 mẫu (các bài báo ghi 8.836). Không có token ngoài từ điển, không nhãn rỗng, ngoặc `{}` luôn cân.
- `\Pi` có trong từ điển nhưng không xuất hiện ở train (chỉ ở CROHME 2014) → mô hình không thể học token này.
- Code gốc lọc mẫu có H·W > 32e4 hoặc nhãn > 200 token **ở cả tập đánh giá**: bỏ 2 ảnh train và mẫu `505_em_51` (2014, 204 token).

**Quyết định:** dùng 8.834 mẫu; giữ từ điển 113 token; lọc như CoMER khi train; khi đánh giá giữ đủ 986 mẫu và báo thêm số trên 985 mẫu (tập con của CoMER).

---

## Mốc 2 – Data pipeline (2026-11-15)

**Đã làm:** `src/data/{vocab,dataset,transforms,collate,targets}.py`, `configs/base.yaml`.
Scale augmentation k ~ U[0.7, 1.4] → đưa về H ∈ [16, 256], W ∈ [16, 1024] (cv2, như gốc); pad bằng 0 (= nền), mask True = pad.
Gom batch như CoMER: sort theo diện tích, ≤ 8 ảnh (eval ≤ 4) và (diện tích lớn nhất × số ảnh) ≤ 32e4; batch cố định, chỉ xáo thứ tự mỗi epoch theo (seed, epoch).

**Kiểm thử (tests/test_data.py, 23 test, pass):**
- Chuỗi R2L tạo đúng từ L2R (test bắt buộc #7); `<eos>` mở đầu và `<sos>` kết thúc ở chiều R2L.
- Gom batch **trùng 100%** với vòng lặp `data_iterator` gốc (chép lại làm chuẩn) trên train thật; ở 2014 chỉ khác `505_em_51` (ta giữ thành batch riêng).
- Vùng pad = 0, mask đúng; mọi tỉ lệ h/w hợp lệ; augmentation tái lập được theo (seed, epoch) kể cả có worker.

**Số liệu:** train → 1.501 batch (trung bình 5,9 ảnh/batch; chỉ 725 batch đủ 8 ảnh) → batch hiệu dụng của bản gốc 4 GPU ≈ 23,5 chứ không phải 32. Đọc 1 epoch dữ liệu: ~6–14 s (không phải nút thắt).

---

## Mốc 3 – Mô hình BTTR (encoder + decoder, chưa ARM) (2026-11-15)

**Đã làm:** `src/models/{densenet,pos_enc,attention,decoder,comer}.py`, `src/losses.py`, `configs/bttr.yaml`.
DenseNet-B theo code gốc: stem Conv7×7/2 (48) → BN → ReLU → MaxPool; kênh 48 → 432 → 216 → 600 → 300 → 684; Conv1×1 → 256; + 2D PE chuẩn hóa theo kích thước thật; LayerNorm. Decoder 3 lớp post-LN, cross-attention viết tay.

**Loss (theo paper):** CoMER §4.1 dẫn về BTTR Eq. 14: L = 1/(2ZL) Σ_z Σ_j (L→ + L←) → cross-entropy **trung bình** trên mọi token không phải pad của cả hai chiều (trùng code gốc).

**Kiểm thử (tests/test_model.py, 11 test, pass):**
- **Khớp số học với code gốc** khi nạp cùng trọng số: sai lệch logit tối đa 1,2e-6 ở kích thước đầy đủ; cùng **6.375.937** tham số.
- Shape đúng với batch ảnh khác kích thước (#1); causal mask (#2); attention trên pad = 0 (#6); thêm `<pad>` không đổi logit; PE 2D bất biến với lượng pad; loss = trung bình token.

**Chênh lệch paper ↔ code gốc (theo code để tái tạo kết quả):** DenseNet dùng Conv→BN→ReLU (paper mô tả BN→ReLU→Conv); có LayerNorm sau PE ảnh, Embedding+LayerNorm, dropout 0,3 trên xác suất attention.

---

## Mốc 4 – Vòng lặp train + E0 (2026-11-15 → 16)

**Đã làm:** `src/train.py` (SGD paper, grad accumulation 4, ReduceLROnPlateau theo val ExpRate, AMP tùy chọn, checkpoint last/best + RNG, resume, CSV + TensorBoard, tự dừng trước giới hạn phiên, watchdog in stack trace khi treo, DataLoader timeout), `src/metrics.py`, `src/decoding/greedy.py`, `configs/e0_overfit.yaml`, `scripts/kaggle/` (đóng gói kernel), `scripts/profile_speed.py`.

**Kiểm thử (tests/test_train.py, pass):** resume cho trọng số **giống hệt từng bit** so với chạy liền; greedy từng bước = teacher forcing song song; metric đúng (#8); smoke train loss giảm.

**Xác nhận lịch train:** checkpoint gốc `epoch=151-step=57151` ⇒ 376 bước/epoch; của ta: 1.501 batch / accumulation 4 = 376 bước/epoch. ✔

**Đo tốc độ trên Kaggle T4 (BTTR, 1 GPU, `scripts/profile_speed.py`):**

| Cấu hình | ms/batch | phút/epoch |
|---|---|---|
| cudnn.benchmark=True, AMP | 1.923 | 48,1 |
| cudnn.benchmark=True, fp32 | 9.191 | 229,9 |
| cudnn.benchmark=False, AMP | 486 | 12,2 |
| **cudnn.benchmark=False, fp32 (mặc định)** | **223** | **5,6** |

Nhận xét: kích thước ảnh đổi ở mỗi batch nên cudnn.benchmark phải dò thuật toán liên tục → rất chậm; AMP fp16 trên T4 cũng chậm hơn fp32 (DenseNet nhiều phép nhỏ, chi phí ép kiểu lớn). Bộ nhớ ~3 GB. Lần chạy đầu bị treo ở epoch 2 (không có stack trace) → đã thêm watchdog, timeout, `forkserver`, `cv2.setNumThreads(0)`; các lần sau không treo.

**E0 – overfit 32 mẫu train ngẫu nhiên (seed cố định), 400 epoch, không aug:**

| Lần chạy | Train loss cuối | ExpRate tốt nhất (eval, trên chính 32 mẫu) |
|---|---|---|
| SGD lr 0.08, seed 7 | 2,44 (kẹt plateau ~3,4 tới epoch ~200) | 0% |
| SGD lr 0.08, seed 8 | 0,003 | 84,4% |
| Adam lr 3e-4 | 0,010 | 84,4% |

Phân tích checkpoint SGD seed 8 (`outputs/kaggle/m4-v2-version3/`):

| Cách đánh giá | ExpRate |
|---|---|
| batch như lúc train + BN thống kê batch (đúng điều kiện train) | **32/32 = 100%** |
| batch như lúc train + BN eval | 31/32 |
| batch ≤ 4 (như validation) | 27/32 |
| từng ảnh riêng (không pad) | 22/32 |

**Kết luận E0:** pipeline đúng (đạt 100% khi đánh giá đúng điều kiện train). Phần còn lại là "học tủ" theo vùng pad: với 32 mẫu cố định, mô hình nhận diện mẫu qua lượng pad / ngữ cảnh batch (sai thì in ra *nhãn của mẫu khác cùng batch*). Pad lan vào đặc trưng qua conv/BN của encoder — code gốc cũng vậy. → **Ứng viên cải tiến:** encoder che vùng pad sau mỗi conv/BN.
SGD lr 0.08 có thể kẹt plateau lâu trên dữ liệu rất nhỏ (phụ thuộc seed); kết quả tái lập chính xác giữa các lần chạy cùng seed.

---

## Mốc 5 – Beam search, approximate joint search, metric đầy đủ (2026-11-16)

**Đã làm:**
- `src/decoding/beam_search.py`: beam search hai chiều chạy chung một batch + approximate joint search, viết lại theo `generation_utils.py`/`beam_search.py` gốc: điểm giả thuyết = Σlog p / (độ dài kể cả token mở đầu)^α; dừng khi đủ n-best và không beam mở nào vượt được; chấm lại bằng chiều ngược (teacher forcing) rồi cộng điểm, chọn tốt nhất trong 2×beam ứng viên. (Khác gốc chỉ ở hiệu năng: chọn beam trên CPU, một lần đồng bộ GPU mỗi bước.)
- `src/metrics.py`: thêm TER (Σ edit distance / Σ độ dài nhãn), tỉ lệ dự đoán có ngoặc `{}` không cân, ExpRate theo nhóm độ dài.
- `src/evaluate.py`: đánh giá checkpoint trên 2014/2016/2019, ghi `<split>_predictions.csv` + `metrics.json`, kèm số trên tập con của CoMER (985/986 với 2014).
- `src/train.py`: validation dùng `eval.decode: ajs` (như code gốc); `greedy` vẫn chọn được để chẩn đoán.

**Kiểm thử (tests/test_decoding.py + metric, pass):**
- **Joint search trùng code gốc** trên cùng trọng số: cùng chuỗi dự đoán và cùng điểm (|Δ| < 1e-4) với beam 3, 5, 10.
- beam = 1 = argmax từng bước; điểm beam = điểm chấm lại bằng teacher forcing.
- Metric mở rộng (ngoặc cân, nhóm độ dài, TER) đúng trên ví dụ tự tạo.

**Đo trên Kaggle T4 (kernel `hmer-m5-6-profile`, mô hình khởi tạo ngẫu nhiên, fp32):**

| | BTTR | CoMER Fusion |
|---|---|---|
| Bước train | 220 ms/batch → 5,5 phút/epoch | 254 ms/batch → 6,4 phút/epoch |
| Bộ nhớ GPU tối đa | 4,5 GB | 6,1 GB |
| Joint search (mô hình ngẫu nhiên, dự đoán ngắn ~4 token) | ~1,4 phút / lần validation | ~0,7 phút |

**Vấn đề phát hiện:** mô hình mới train ít (checkpoint BTTR 2 epoch) sinh chuỗi dài tới max_len = 200 cho mọi ảnh → joint search kiểu gốc (chạy lại decoder trên cả tiền tố mỗi bước, chi phí ~bình phương độ dài) mất 121–183 s/batch trên CPU → ước tính hàng chục phút mỗi lần validation trên GPU ở giai đoạn đầu.

**Giải pháp – KV-cache (`Decoder.init_state` / `Decoder.step`, `DecodeState`):** cache K/V self-attention; K/V của memory ảnh tính một lần; với ARM chỉ giữ TỔNG cộng dồn của attention (coverage ở bước t chỉ phụ thuộc các bước < t). Kết quả giải mã không đổi, chỉ nhanh hơn:

| (CPU, checkpoint 2 epoch, dự đoán 199 token) | Không cache | Có cache |
|---|---|---|
| BTTR, batch (58×60) | 121 s | 12,5 s |
| BTTR, batch (126×389) | 183 s | 18,2 s |
| Fusion, batch (126×389) | – | 25,0 s |

**Kiểm thử cache:** `step` từng bước = `forward` song song (BTTR + 3 biến thể, có `<pad>` giữa chuỗi); sắp lại beam trong cache = forward trên tiền tố đã sắp lại; joint search có cache = không cache (cùng chuỗi, cùng điểm); các test khớp code gốc chạy qua đường cache vẫn pass.

**Lỗi được test bắt:** bản cache đầu tiên cộng Â của lớp j−1 ở bước t vào coverage của lớp j *ngay trong cùng bước* (thành Σ_{k≤t} thay vì Σ_{k<t}). Test cross/fusion báo sai lệch (self coverage không bị ảnh hưởng) → sửa: chỉ cộng sau khi xử lý xong mọi lớp. Nếu không có test so với `forward`, lỗi này sẽ âm thầm làm sai giải mã của E3/E4.

---

## Mốc 6 – ARM (self / cross / fusion coverage) (2026-11-16)

**Đã làm:** `src/models/arm.py` + gắn vào cross-attention từ lớp decoder thứ 2, dùng chung trọng số; `configs/comer_{self,cross,fusion}.yaml` (chỉ khác `bttr.yaml` ở hai cờ coverage).
Theo code gốc: fusion ghép [cross; self] (2h kênh); Conv 5×5 (d_c = 32) → ReLU → gán 0 ở vùng pad → Conv1×1 không bias (d_c → h) → BatchNorm chỉ trên ô không pad; Ê = E − R rồi softmax lại có mask.

**Kiểm thử (tests/test_arm.py, 23 test, pass):**
- #3 exclusive cumsum: coverage bước đầu = 0, bước t = Σ attention 0..t−1.
- #1 shape ARM và mô hình cho cả 3 biến thể; R = 0 ở vùng pad.
- #4 tắt ARM = BTTR: MHA viết tay trùng `nn.MultiheadAttention` (kể cả mask); không coverage ⇒ không có ARM, tham số trùng BTTR; ARM là phần thêm duy nhất.
- ARM bắt đầu từ lớp 2 (đổi trọng số ARM không đổi attention lớp 1) và chỉ có một ARM dùng chung.
- #6 attention đã tinh chỉnh = 0 trên vùng pad (train và eval).
- Không rò pad: R trên vùng ảnh thật không đổi khi ảnh bị pad thêm.
- #5 **song song = tuần tự, có ARM**, cho BTTR và cả 3 biến thể.
- **Khớp số học với code gốc** cho cả 3 biến thể: eval mode, train mode (BN của ARM dùng thống kê batch trên ô không pad, running stats cập nhật giống hệt), và joint search có ARM.

**Tổng số test hiện tại:** 76 pass (`.venv/bin/python -m pytest -q`), gồm 3 test KV-cache ở Mốc 5.

**Chuẩn bị chạy E1–E4:** runner Kaggle tự chép `last.pt` của phiên trước (output kernel trước gắn làm kernel source) để `--resume auto` chạy tiếp qua nhiều phiên 12 giờ.

---

## Chạy thí nghiệm

### E4 – CoMER Fusion, phiên 1 (khởi chạy 2026-11-16)
- Kernel Kaggle: `noahsatrysomething/hmer-e4-fusion-s1` (T4, fp32, 1 GPU), giới hạn 12 h, train tự dừng ở 11 h.
- Lệnh: `python -m src.train --config configs/comer_fusion.yaml --out {OUT}/e4_fusion --resume auto --time-limit-h 11.0 train.save_every=50`
- Cấu hình: đúng paper/code gốc (300 epoch, SGD lr 0.08, momentum 0.9, wd 1e-4, grad accumulation 4 → 376 bước/epoch, ReduceLROnPlateau theo val ExpRate CROHME 2014, validation bằng approximate joint search beam 10 mỗi 2 epoch), seed 7.
- Phiên sau: tạo kernel `hmer-e4-fusion-s2` với `--kernel-source noahsatrysomething/hmer-e4-fusion-s1` (runner tự chép `last.pt` để resume).
- **Kết quả phiên 1:** chạy hết 81 epoch (0–80), tự dừng ở 10,87 h, EXIT 0 (tổng phiên 11,07 h GPU). Không treo, không lỗi. Output tải về `outputs/kaggle/e4-s1/`.
  - Trung bình 7,1 phút/epoch train (chậm hơn ước tính 6,4 phút), validation 110–140 s, bộ nhớ đỉnh 7,4–9,3 GB.
  - lr vẫn 0,08 suốt phiên (ReduceLROnPlateau chưa kích hoạt; sau epoch 80 đã 3/10 lần validation không cải thiện).
  - **Best val ExpRate CROHME 2014 = 51,52 % ở epoch 73** (≤1 lỗi 68,96 %, ≤2 lỗi 76,06 %, ≤3 lỗi 80,83 %).

  | Epoch | Val ExpRate | ≤1 lỗi | Val loss | Train loss |
  |---|---|---|---|---|
  | 1 | 0,0 % | 0,9 % | 2,086 | 1,866 |
  | 9 | 22,5 % | 38,2 % | 0,921 | 0,515 |
  | 19 | 40,9 % | 61,3 % | 0,586 | 0,225 |
  | 29 | 47,1 % | 64,9 % | 0,545 | 0,167 |
  | 39 | 43,5 % | 61,7 % | 0,544 | 0,136 |
  | 49 | 49,3 % | 66,0 % | 0,482 | 0,129 |
  | 59 | 48,4 % | 66,1 % | 0,490 | 0,124 |
  | 69 | 45,6 % | 65,6 % | 0,521 | 0,121 |
  | **73** | **51,5 %** | **69,0 %** | 0,488 | 0,116 |
  | 79 | 48,3 % | 64,8 % | 0,474 | 0,121 |

  - Nhận xét: ExpRate dao động mạnh giữa các lần validation (±3–5 điểm, ví dụ 51,5 % → 45,6 % → 48,3 %), điển hình khi lr còn lớn (0,08). Val loss gần như phẳng (~0,47–0,55) từ epoch 25 trong khi train loss vẫn giảm → mô hình đã bắt đầu khớp tập train; kỳ vọng ExpRate tăng rõ khi lr giảm (×0,25). Checkpoint gốc của CoMER đạt best ở epoch 151, nên còn đủ dư địa.

### E4 – phiên 2 (khởi chạy 2026-11-17)
- Quota trước khi chạy: đã dùng 18,6 / 30 h (làm mới 2026-11-21) → đặt `--time-limit-h 10.5` để chừa biên (phiên tốn thêm ~0,2 h ngoài thời gian train).
- **Lỗi lần đầu (version 1):** resume thất bại sau 4 phút với `TypeError: RNG state must be a torch.ByteTensor`. Nguyên nhân: `torch.load(map_location="cuda")` đưa cả ByteTensor trạng thái RNG lên GPU, còn `torch.set_rng_state` chỉ nhận tensor CPU. Test resume ở local không bắt được vì máy local chạy CPU. Sửa trong `src/utils.py::set_rng_state` (`.cpu()` trước khi khôi phục) + thêm test hồi quy `test_set_rng_state_moves_tensors_to_cpu` → 77 test pass. Kiểm tra nạp `last.pt` thật của phiên 1: epoch 81, step 30456, best 0,5152.
- Version 2: resume thành công từ epoch 81. Chạy epoch 81–161, tự dừng ở 10,34 h, EXIT 0 (tổng 627 phút). Trung bình 6,8 phút/epoch train. Output: `outputs/kaggle/e4-s2/` (best.pt, last.pt, epoch100.pt, epoch150.pt). Sau phiên: quota đã dùng 29,1 / 30 h.
- **Lịch lr thực tế (ReduceLROnPlateau, patience 10 lần validation, ×0,25):** 0,08 (epoch 0–109) → **0,02 từ epoch 110** (sau 11 lần validation 89–109 không vượt 53,25 % của epoch 87) → **0,005 từ epoch 144** (không vượt 61,46 % trong 123–143).
- **Best val ExpRate CROHME 2014 = 61,46 % ở epoch 121** (≤1 lỗi 75,96 %, ≤2 lỗi 82,56 %, ≤3 lỗi 86,31 %), lưu `outputs/best/e4_fusion_ep121_exprate61.46.pt`.

  | Epoch | lr | Train loss | Val loss | ExpRate | ≤1 | ≤2 | ≤3 |
  |---|---|---|---|---|---|---|---|
  | 81 | 0,08 | 0,107 | 0,435 | 52,23 % | 69,37 % | 76,07 % | 80,43 % |
  | 87 | 0,08 | 0,107 | 0,439 | 53,25 % | 69,57 % | – | – |
  | 101 | 0,08 | 0,109 | 0,809 | 33,77 % | 47,16 % | – | – |
  | 109 | 0,08 | 0,095 | 0,456 | 51,83 % | 69,88 % | – | – |
  | 111 | 0,02 | 0,038 | 0,350 | 60,04 % | 74,54 % | – | – |
  | **121** | 0,02 | 0,024 | 0,349 | **61,46 %** | 75,96 % | 82,56 % | 86,31 % |
  | 141 | 0,02 | 0,023 | 0,373 | 60,45 % | 74,54 % | 81,95 % | 85,60 % |
  | 149 | 0,005 | 0,016 | 0,356 | 61,26 % | 76,27 % | 82,15 % | 86,92 % |
  | 161 | 0,005 | 0,015 | 0,355 | 60,85 % | 75,86 % | 83,37 % | 88,13 % |

- Nhận xét:
  - Giảm lr lần 1 là bước ngoặt: chỉ sau 1 lần validation ExpRate tăng ~8 điểm (51,8 → 60,0 %), train loss giảm 0,095 → 0,038, dao động giữa các lần validation thu hẹp từ ±5 xuống ±1 điểm.
  - Giảm lr lần 2 (0,005) không tăng thêm ExpRate (60–61,3 %) nhưng ≤2/≤3 lỗi vẫn nhích lên (≤3: 86,3 → 88,1 %) → mô hình gần bão hòa, chủ yếu sửa các lỗi nhỏ.
  - Từ epoch 117 val loss tăng nhẹ (0,345 → 0,37) trong khi train loss vẫn giảm → bắt đầu overfit nhẹ; ExpRate không giảm theo vì loss nhạy với độ tự tin, còn ExpRate chỉ đếm khớp hoàn toàn.
  - So sánh: 61,46 % (val, chọn checkpoint trên chính CROHME 2014) > 59,33 % CoMER Fusion trong paper; checkpoint gốc ghi val_ExpRate 0,6365 ở epoch 151. Lưu ý con số của ta là validation dùng để chọn model, cần chạy `src.evaluate` để có số báo cáo trên 2014/2016/2019.

### E4 – đánh giá chính thức (2026-11-21)
- Kernel `noahsatrysomething/hmer-e4-eval` (T4, 9,4 phút): `python -m src.evaluate --ckpt {OUT}/e4_fusion/best.pt --out {OUT}/e4_eval data.root={DATA}` với checkpoint best (epoch 121, chọn theo val ExpRate CROHME 2014). Giải mã: approximate joint search, beam 10, max_len 200, α = 1.
- Kết quả tải về `outputs/kaggle/e4-eval/outputs/e4_eval/` (`metrics.json`, `{2014,2016,2019}_predictions.csv` gồm tên ảnh, nhãn, dự đoán, đúng/sai, edit distance).

| Tập | n | ExpRate | ≤1 lỗi | ≤2 lỗi | ≤3 lỗi | Token error rate | Ngoặc `{}` không cân | Paper CoMER Fusion |
|---|---|---|---|---|---|---|---|---|
| CROHME 2014 | 986 | **61,46 %** | 75,96 % | 82,56 % | 86,31 % | 9,76 % | 3,14 % | 59,33 % |
| CROHME 2014 (985 mẫu như CoMER, bỏ `505_em_51`) | 985 | 61,52 % | – | – | – | – | – | 59,33 % |
| CROHME 2016 | 1147 | **59,37 %** | 75,59 % | 82,39 % | 87,18 % | 9,03 % | 3,49 % | 59,81 % |
| CROHME 2019 | 1199 | **61,38 %** | 78,40 % | 84,57 % | 88,24 % | 8,68 % | 2,75 % | 62,97 % |

ExpRate theo độ dài nhãn (số token):

| Tập | ≤10 | 11–20 | 21–50 | >50 |
|---|---|---|---|---|
| 2014 | 72,75 % (n=400) | 62,02 % (287) | 49,27 % (274) | 8,00 % (25) |
| 2016 | 74,82 % (421) | 57,01 % (335) | 48,58 % (352) | 10,26 % (39) |
| 2019 | 77,26 % (431) | 64,85 % (404) | 40,64 % (342) | 9,09 % (22) |

- Nhận xét:
  - Tái tạo thành công CoMER Fusion train từ đầu trên 1 GPU T4: 2014 cao hơn paper 2,1 điểm; 2016 thấp hơn 0,4 điểm và 2019 thấp hơn 1,6 điểm (chênh lệch nhỏ, cỡ dao động giữa các lần validation; ta mới chạy 1 seed nên chưa ước lượng được phương sai). Trung bình 3 tập: 60,7 % so với 60,7 % của paper.
  - Số 2014 có thiên lệch lạc quan vì checkpoint được chọn trên chính CROHME 2014 (đúng giao thức của paper/code gốc); 2016/2019 là tập test độc lập hoàn toàn.
  - ExpRate giảm mạnh theo độ dài: ~75 % với biểu thức ≤10 token nhưng chỉ ~9 % với >50 token — đúng xu hướng paper phân tích (lỗi tích lũy theo chuỗi dài). Đây là chỗ đáng cải tiến.
  - Khoảng 3 % dự đoán có ngoặc `{}` không cân → chắc chắn sai cú pháp LaTeX; ứng viên cải tiến "decoding có ràng buộc cú pháp" có thể sửa trực tiếp nhóm này.
  - E4 dừng ở epoch 161/300 (lr đã giảm 2 lần, ExpRate bão hòa 60–61 % từ epoch 111), tiết kiệm ~16 h GPU cho các thí nghiệm khác.

## Web demo (2026-11-21)
- `src/inference.py`: `preprocess()` đưa ảnh người dùng về kiểu CROHME + `Recognizer` (nạp checkpoint, giải mã approximate joint search beam 10 như lúc đánh giá). `app/web.py`: giao diện Gradio (tải ảnh / dán / webcam / vẽ trực tiếp) → LaTeX + công thức hiển thị bằng KaTeX + ảnh thực sự đưa vào model. Chạy: `.venv/bin/python -m app.web` → http://localhost:7860. Suy luận ≈ 0,3–0,8 s/ảnh trên CPU.
- Khảo sát 400 ảnh train để thiết kế tiền xử lý: ảnh nhị phân 0/255, nét trắng trên nền đen, lề ≈ 12 px, nét dày ≈ 3,7 px (gần như cố định — ảnh được render từ nét bút InkML), chiều cao ký hiệu trung vị 27 px (theo từng ảnh: 17–39 px ở bách phân vị 5–95 %).
- Tiền xử lý: nhận cực tính tự động → trừ nền bằng top-hat (kernel ≈ 5× độ dày nét, đo sơ bộ bằng Otsu — kernel nhỏ hơn nét sẽ ăn mất nét, đã gặp lỗi này) → Otsu → bỏ đốm nhiễu → cắt sát → ước lượng tỉ lệ = trung bình nhân (27/chiều cao ký hiệu, 3,7/độ dày nét); **chỉ resize nếu tỉ lệ ngoài [0,7; 1,4]** (khoảng scale augmentation lúc train) → chỉnh độ dày nét bằng dilate/erode → thêm lề 12 px.
- Kiểm tra (28 ảnh CROHME 2016 model đoán đúng, giả lập thành ảnh giấy: đảo màu, giấy xám): giữ nguyên cỡ 24/28; phóng ×2,5 + nét dày 20/28; phóng ×4 nét mảnh 25/28; phóng ×3 + bóng đổ 26/28. 5 ảnh mẫu CROHME 2019 (mực đen/giấy trắng) đúng 5/5.
- Nhận xét quan trọng: model **rất nhạy với nhiễu pixel nhỏ** ở các mẫu sát ranh giới — ví dụ nhị phân hóa lệch 18/1308 pixel (1,4 %) đã đổi `\frac{8}{9}` thành `\frac{8}{3}`; resize ảnh nhị phân ×1,08 đổi `8` thành `h`. Nguyên nhân hợp lý: dữ liệu train ít (8.834 ảnh) và cùng một kiểu render nét → độ bền kém với ảnh ngoài phân phối (ảnh chụp thật). Đây là động lực cho các thí nghiệm augmentation (xoay nhẹ, elastic, thay độ dày nét) và thêm dữ liệu MathWriting.
- Test: `tests/test_inference.py` (6 test: bất biến cực tính, chịu bóng đổ, đầu ra giống CROHME, ảnh kiểu CROHME giữ nguyên, canvas trong suốt, ảnh trống) → tổng 83 test pass.


## Finetune bổ sung dữ liệu Nhóm 2 & 3 trên Modal A100 (2026-12-09)
- **Mục tiêu:** Giảm lỗi ở nhóm token dễ nhầm theo ngữ cảnh (Nhóm 2: `X/x`, `c/C`, `P/p`, `o/0`, `z/2`, `|/1`, `r/\gamma`, `]`, `n`, `.`, `,`) và nhóm token hiếm sai nhiều (Nhóm 3: `\{`, `\}`, `\prime`, `\sigma`, `\gamma`, `P`, `S`, `V`, `l`, `o`).
- **Dữ liệu bổ sung (`scripts/prepare_extra_dataset.py` → `data/extra_train/`):**
  - Nguồn: `deepcopy/MathWriting-human`, `andito/mathwriting-google`, `VLM-Perception/HME100k-400`.
  - Lọc 1.154 mẫu khớp từ điển `configs/dictionary.txt` (`3 ≤ len ≤ 100`) và chứa `TARGET_TOKENS`; tiền xử lý về định dạng CROHME (`preprocess()`, nét trắng nền đen) → **1.145 ảnh hợp lệ** (`n=247, c=174, r=146, ,=144, p=123, .=114, l=89, o=89, ]=84, P=84, z=77, |=75, S=66, \prime=65, C=65, V=53, X=48, \sigma=34, \{=23, \}=23, Y=18, \gamma=17, \cdots=17`).
  - Trộn vào tập train CROHME (8.834 mẫu) với `extra_repeat = 2` → tổng **11.124 mẫu/epoch**.
- **Cấu hình Modal:** GPU **NVIDIA A100** (`POSFORMER_GPU=A100`), 15 epoch, `lr = 0.003`, `sched_factor = 0.5`, `sched_patience = 4`, `val_every = 1`, `beam = 10`.
  - **PosFormer (`posformer_finetune`, app `ap-7VbdQ7j4Oy9Ze9hwlEQ4Yt`):** khởi tạo từ `posformer_best.pt` (ep 172), `bfloat16`, `batch=16, accum=2`, `~3,3 phút/epoch`, best val greedy `54,56%` tại epoch 1, loss cuối `0,2625`.
  - **CoMER (`comer_finetune`, app `ap-dxluDFa2qrv25GvUAnOjbt`):** khởi tạo từ `e4_fusion_ep121_exprate61.46.pt`, `fp32`, `~325,7s/epoch` (`~5,4 phút/ep`), best val AJS `60,34%` tại epoch 13, train loss cuối `0,1028`, đỉnh VRAM `9,47 GB`.

### Kết quả Beam=10 trước và sau Finetune
| Mô hình | CROHME 2014 | CROHME 2016 | CROHME 2019 | Ghi chú |
|---|---|---|---|---|
| CoMER (trước FT) | **61,46 %** | **59,37 %** | 61,38 % | TER 19: 8,68 % |
| **CoMER Finetune** | 60,34 % | 58,67 % | **62,80 %** (+1,42 %) | TER 19: **8,19 %** · `unbalanced_braces` giảm ở 16 & 19 |
| PosFormer (trước FT) | **55,48 %** | **57,19 %** | **61,13 %** | Best ep 172 |
| **PosFormer Finetune** | 54,46 % | 56,58 % | 59,88 % | CROHME 19: `≤1: 78,73 %`, `≤2: 85,74 %`, `≤3: 90,08 %` |

- **Phân tích lỗi trên 23 `TARGET_TOKENS` (CoMER, 3.332 mẫu test 2014+2016+2019):**
  - Tổng số lỗi trên nhóm token mục tiêu giảm từ **995 → 751 lỗi (`-244` lỗi, giảm `24,5%`)**:
    - `\prime`: `73,0% → 18,9%` (`-20`), `|`: `34,0% → 13,3%` (`-39`), `\sigma`: `50,0% → 20,0%` (`-9`), `o`: `80,0% → 50,0%` (`-12`), `\{`: `72,4% → 44,8%` (`-8`), `\}`: `79,3% → 58,6%` (`-6`), `P`: `62,5% → 37,5%` (`-12`), `r`: `43,3% → 30,6%` (`-23`), `.`: `40,3% → 27,4%` (`-16`), `]`: `24,2% → 14,1%` (`-15`).
  - Nhận xét: Dữ liệu bổ sung giúp CoMER giảm mạnh lỗi trên nhóm token hiếm/nhập nhằng và lập đỉnh mới **62,80%** trên CROHME 2019; tuy nhiên với PosFormer (`val greedy`), do tập bổ sung đến từ phân phối MathWriting/HME100K khác nhẹ nét vẽ CROHME 2014 nên checkpoint chọn theo greedy 2014 giảm nhẹ ExpRate (~1%) dù dung sai `≤1/≤2/≤3` trên 2019 tăng lên `90,08%`.

---

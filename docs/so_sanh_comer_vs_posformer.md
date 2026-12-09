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

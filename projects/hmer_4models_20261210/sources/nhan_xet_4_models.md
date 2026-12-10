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

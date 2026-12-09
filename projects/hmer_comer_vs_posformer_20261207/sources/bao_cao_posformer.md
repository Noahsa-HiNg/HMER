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

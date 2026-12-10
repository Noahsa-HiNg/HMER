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

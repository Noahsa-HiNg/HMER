# Nhật ký thực nghiệm – PosFormer_v2

Ghi theo thứ tự thời gian. Số liệu là số đo thật; chỗ nào là ước lượng đều ghi rõ.

## 2026-12-09 – Nghiên cứu và chốt kế hoạch

- Đọc PosFormer (ECCV 2024) và CoMER (ECCV 2022) cùng mã nguồn chính thức. **Mã chính thức là chuẩn**
  (`reference/PosFormer`), bài báo chỉ dùng để hiểu ý tưởng. Kế hoạch: `docs/nghien_cuu_va_ke_hoach.md`.
- Các quyết định đã chốt với người dùng:
  - không dùng lại mã hay checkpoint CoMER / PosFormer cũ của nhóm;
  - bỏ C1 (constrained decoding) và C2 (EMA); không phóng to mô hình; baseline tính sau;
  - thêm khoảng 4K mẫu MathWriting giống CROHME, nhắm vào các lỗi đã biết;
  - augmentation online: mỗi epoch, mỗi ảnh có xác suất 30% bị xoay ±10° kèm blur nhẹ, ngẫu nhiên lại mỗi epoch;
    scale aug 0,7–1,4 của mã gốc vẫn giữ;
  - checkpoint: `last.pt` mỗi epoch, `best.pt` theo AJS beam 10 trên CROHME 2014, snapshot mỗi 20 epoch;
  - lịch LR multistep [55, 75] ×0,25 trong 90 epoch (từ log CoMER của nhóm: lần giảm LR đầu cho +8 điểm
    ExpRate, lần thứ hai không thêm gì).

## 2026-12-09 → 10 – Mã v2 và kiểm thử khớp mã chính thức

Viết lại bằng PyTorch thuần trong `posformer_v2/`, tên module giống mã gốc. 9.632.236 tham số.

| Kiểm thử | Kết quả |
|---|---|
| Nhãn vị trí (PosForest) | khớp mã gốc trên toàn bộ 12.166 caption, cả 2 chiều |
| Gom batch (`data_iterator`) | khớp mã gốc trên train / 2014 / 2019; train bỏ 2 ảnh như gốc |
| Scale aug, giới hạn kích thước | khớp mã gốc |
| Forward ở eval mode | **khớp tuyệt đối** (sai lệch tối đa 0,0) với mã gốc, cùng trọng số ngẫu nhiên |
| Train mode (tắt dropout) | output, loss và gradient khớp |
| Giải mã | giải mã từng bước = song song; AJS có KV cache = không cache = `beam_search` của mã gốc |
| Resume | 2 epoch liên tục = 1 epoch + resume, trọng số **trùng từng bit** |

Tổng cộng 62 test, đều qua (`../.venv/Scripts/python.exe -m pytest -q`, khoảng 45 s trên CPU).

## 2026-12-10 – Dữ liệu MathWriting 4K

Chi tiết trong `data/mathwriting_4k/README.md`.

- Từ 229.864 mẫu train, chuyển nhãn theo luật chặt được 101.356 ứng viên.
- Chọn 4.000 mẫu: 2.129 mẫu bù token hiếm, 6 mẫu cho cặp dễ nhầm, 2.865 mẫu lấp đầy.
- Render khớp phong cách CROHME:

  | Chỉ số (trung vị) | MathWriting 4K | CROHME |
  |---|---|---|
  | Độ dày nét | 3,67 px | 3,68 px |
  | Cỡ ký hiệu | 28 px | 28 px |
  | Lề trên/dưới/trái/phải | 12/11/12/11 | 12/11/12/11 |

- `mw_check`: 0 lỗi trên cả 4.000 ảnh. Có 34 test cho bộ chuyển nhãn và bộ render; luật cấu trúc không loại oan
  caption CROHME nào.

## 2026-12-10 – Hạ tầng GPU cloud

- **Modal** (`modal_app.py`):
  - dữ liệu đã lên Volume `posformer-v2-data` (24,5 MiB), image đã build;
  - các chế độ: upload / smoke / bench / train / eval; commit Volume sau mỗi epoch; tự resume khi bị
    preempt hoặc chạy lại;
  - **chưa train trên Modal.** `modal billing summary` cho thấy đã dùng $15,92 của khoảng $30 credit, vì app
    cũ `posformer-crohme` (mã nhóm cũ, đang ở epoch ~118/240 trên A100, ~$2,8/giờ) chạy từ 23:00 ngày 09/12.
    Phần còn lại của run đó cần khoảng $13,8 ≈ toàn bộ credit còn lại. Chạy thêm v2 trên Modal sẽ làm một
    trong hai run hết credit giữa chừng (hoặc phát sinh phí thật nếu tài khoản có thẻ) → không chạy.
- **Kaggle** (tài khoản `duytr27`, đăng nhập bằng access token `~/.kaggle/access_token`):
  - dataset private `duytr27/posformer-v2-data` (Kaggle tự giải nén file tar.gz);
  - `scripts/kaggle/make_kernel.py` nhúng mã nguồn vào `run.py`. Kernel tự tìm `last.pt` của đúng run
    (theo `out` ghi trong checkpoint, chọn epoch lớn nhất) trong `/kaggle/input` rồi train tiếp với
    `--resume auto`. Dừng êm ở 11,3 giờ (Kaggle cắt phiên ở 12 giờ).
  - Đã chạy thử runner ở máy local: giải nén + kiểm tra dữ liệu, nối tiếp từ checkpoint "lạ", train, val.
  - Trạng thái RNG numpy trong checkpoint lưu bằng kiểu Python thuần, để checkpoint từ numpy 2.x (Modal) nạp
    được ở numpy 1.x.

## Run M1 – `m1_mw4k`

- Cấu hình:
  - `configs/posformer_v2.yaml`: 90 epoch, SGD 0,08, multistep [55, 75], batch 8;
  - dữ liệu: CROHME train + MathWriting 4K = 12.834 mẫu → 2.168 batch/epoch (bỏ 2 ảnh như mã gốc);
    augmentation xoay/blur 30%;
  - `--set eval.ajs_start_epoch=20`: trước epoch 20 val bằng greedy (rẻ, chỉ để theo dõi); từ epoch 20 trở
    đi dùng AJS beam 10 để chọn `best.pt`.
- **Modal A100-40GB, tf32** (theo yêu cầu "train trên Modal ngay"):
  - app `ap-UE1l9rN0HEM3FXYrn7uvgv`, bắt đầu 2026-12-10 04:54;
  - ~145 ms/bước, **5,2 phút/epoch**;
  - loss train: epoch 1 = 1,796, epoch 2 = 1,434, epoch 3 = 1,230; val greedy ở epoch 2: ExpRate 0,0%.
- Credit Modal dùng chung với app cũ `posformer-crohme` (~$2,8/giờ). Lúc 05:00 đã dùng $17,24 / ~$30
  → dự kiến hết credit khoảng 07:00–07:30, M1 tới khoảng epoch 22–26.
- Tốc độ đo được trên Kaggle T4 (fp32): ~365 ms/bước, **13,2 phút/epoch**, chậm hơn A100 khoảng 2,5 lần.
- Quota GPU Kaggle của tài khoản: **6 giờ/tuần** (làm mới 12/12 lúc 07:00 giờ VN); TPU 20 giờ/tuần.
- Đọc 14k file nhỏ từ `/kaggle/input` mất 11 đến hơn 30 phút. Đã chuyển sang `pfv2_data.bin` (cùng file
  tar.gz nhưng đổi đuôi để Kaggle không tự giải nén), giải nén ra `/tmp` chỉ mất 9 giây. Smoke test trên
  Kaggle (CPU) nối tiếp từ checkpoint tạo ở máy khác chạy trọn trong 41 giây.
- **Chuyển giao tự động** (`scripts/handoff_modal_to_kaggle.py`, chạy nền trên máy local, log ở
  `outputs/handoff/handoff.log`):
  1. Sau mỗi epoch Modal, tải `last.pt` / `best.pt` / `log.csv` về `outputs/modal/m1_mw4k/`.
  2. Khi app Modal dừng (hoặc 45 phút không có epoch mới), cập nhật dataset `duytr27/posformer-v2-ckpt-m1-mw4k`
     và đẩy kernel `duytr27/posformer-v2-m1-mw4k-cont` (T4) với giới hạn thời gian = quota còn lại − 0,5 giờ.
  3. Phiên Kaggle kết thúc thì tải output về `outputs/kaggle/m1_mw4k/`. Còn quota (hoặc sau khi quota làm mới)
     thì đẩy phiên tiếp theo, nối tiếp từ output phiên trước, cho tới khi đủ 90 epoch.

### Kết quả chặng Modal (epoch 1–26, val CROHME 2014, 986 mẫu)

| Epoch | Giải mã | ExpRate (%) | ≤1 lỗi (%) | Loss train |
|---|---|---|---|---|
| 2 | greedy | 0,00 | 1,42 | 1,434 |
| 4 | greedy | 5,27 | 14,20 | 1,002 |
| 6 | greedy | 18,97 | 34,69 | 0,692 |
| 8 | greedy | 26,77 | 44,93 | 0,547 |
| 10 | greedy | 25,96 | 42,90 | 0,492 |
| 12 | greedy | 31,24 | 48,99 | 0,454 |
| 14 | greedy | 35,60 | 51,62 | 0,439 |
| 16 | greedy | 31,14 | 49,09 | 0,420 |
| 18 | greedy | 38,03 | 56,90 | 0,399 |
| 20 | AJS beam 10 | 45,13 | 63,69 | 0,395 |
| 22 | AJS beam 10 | 44,62 | 64,71 | 0,405 |
| 24 | AJS beam 10 | **45,74** | 64,60 | 0,383 |
| 26 | AJS beam 10 | 41,99 | 60,04 | 0,373 |

- Một epoch mất ~6 phút gồm cả val: 357–368 s khi val greedy, 381–390 s khi val AJS.
- LR vẫn là 0,08 (lần giảm đầu ở epoch 55), nên val còn dao động mạnh là bình thường.
- Modal hết credit lúc 07:26:01 (`workspace ... is disabled`), ngay sau khi lưu epoch 26.
- `best.pt` = epoch 24, đã tải về `outputs/modal/m1_mw4k/`.
- **Chuyển giao tự động thành công:**
  - 07:28 phát hiện Modal dừng; 07:29 cập nhật dataset checkpoint và đẩy kernel `posformer-v2-m1-mw4k-cont`
    (giới hạn 5,2 giờ);
  - Kaggle nạp `last.pt` epoch 26 và train tiếp từ **epoch 27** trên T4 (fp32).

### Chặng Kaggle 1 (T4 fp32, kiểm tra lúc 09:00 ngày 10/12)

| Epoch | Giải mã | ExpRate (%) | ≤1 lỗi (%) | ≤2 lỗi (%) | Loss train | Thời gian epoch |
|---|---|---|---|---|---|---|
| 27 | – | – | – | – | 0,370 | 10,9 phút |
| 28 | AJS beam 10 | 42,29 | 65,62 | 75,56 | 0,371 | 13,0 phút |
| 29 | – | – | – | – | 0,360 | 11,1 phút |
| 30 | AJS beam 10 | 41,08 | 61,56 | 72,82 | 0,390 | 13,1 phút |
| 31 | – | – | – | – | 0,369 | 11,1 phút |
| 32 | AJS beam 10 | 42,90 | 62,78 | 72,82 | 0,361 | 13,5 phút |
| 33 | – | – | – | – | 0,365 | 11,3 phút |

Nhận xét:
- Resume đúng:
  - loss nối liền (0,373 ở epoch 26 trên Modal, 0,370 ở epoch 27 trên Kaggle);
  - val cùng mức với Modal, dù đổi tf32 (A100) sang fp32 (T4) và đổi Python/torch;
  - không có bước loss lỗi (`bad_steps = 0`).
- LR cố định 0,08 nên mô hình đang đi ngang từ epoch ~20:
  - loss train chỉ giảm từ 0,395 xuống 0,36–0,37;
  - ExpRate AJS dao động trong khoảng 41–46 %;
  - ≤1 lỗi giữ quanh 61–66 %: khoảng 20 % số mẫu chỉ sai 1 token. Nhóm này thường được kéo lên khi giảm LR (epoch 55).
- Tốc độ trên T4:
  - ~305 ms/bước (A100 tf32: ~140 ms);
  - trung bình ~12,2 phút/epoch kể cả val (val AJS ~2 phút mỗi 2 epoch).
- Lịch dự kiến với quota 6 giờ/tuần:
  - phiên này dừng ở khoảng epoch 50–51 (~12:40 ngày 10/12);
  - phiên ngày 12/12 lên tới khoảng epoch 77–78;
  - phiên ngày 19/12 xong 90 epoch và chạy đánh giá cuối.
- Máy Kaggle cấp **2 × T4**, nhưng train mới dùng 1 GPU.

### 2026-12-10 (09:00–10:00) – Train 2 × T4 trên Kaggle, giảm augmentation, chuẩn bị quay lại Modal

**Yêu cầu của người dùng:**

- Dùng cả 2 GPU T4 của Kaggle (phương án 1).
- Giảm tỉ lệ augmentation xoay + làm mờ từ 30 % xuống 20 % mỗi epoch để xem độ chính xác có tốt hơn không.
- Lát nữa train tiếp bằng một tài khoản Modal khác, nên chuyển sang Modal không được lỗi.

**Train nhiều GPU mà vẫn giữ phép toán của 1 GPU, batch 8** (`posformer_v2/distributed.py`):

- Chia MỖI batch 8 ảnh cho 2 GPU, xen kẽ (vị trí 0,2,4,6 và 1,3,5,7) để hai nửa cân tải. Không cho mỗi GPU
  chạy một batch riêng, vì như vậy batch hiệu dụng thành 16, tức đổi công thức train ngay trước mốc giảm LR.
- Pad ảnh về (H, W) lớn nhất của cả batch (trao đổi qua gloo trên CPU, không đồng bộ GPU) và pad chuỗi đích
  về độ dài của cả batch. Độ dài này cũng quyết định nhãn PF ở token kết thúc.
- BatchNorm được đổi thành SyncBatchNorm, kể cả MaskBatchNorm của ARM, nên thống kê tính trên cả 8 ảnh.
- Loss của GPU r được nhân với n_r × 2 / N (n_r là số token của GPU r, N là số token cả batch). DDP lấy trung
  bình gradient → ra đúng gradient của CE trung bình trên N token, như 1 GPU.
- Batch 1 ảnh: cả hai GPU cùng xử lý ảnh đó, mỗi bản góp 1/2.
- Augmentation lấy ngẫu nhiên theo từng ảnh `[seed, epoch, batch, vị trí]`, nên cách chia GPU không đổi ảnh.
  Dropout: mỗi GPU một dòng ngẫu nhiên, seed theo (seed, epoch, rank) → resume tái lập được.
- Đánh giá cũng chia batch cho 2 GPU rồi ghép kết quả về đúng thứ tự chạy 1 GPU.
- Trước khi đánh giá, buffer BN được chép từ GPU chính để cả hai GPU dùng cùng trọng số với checkpoint.
- Lưu checkpoint, ghi log và chọn best chỉ ở GPU chính. Quyết định dừng vì hết giờ do GPU chính phát cho tất cả.
- Runner Kaggle (`make_kernel.py --ddp`) chạy `torchrun` khi máy có từ 2 GPU. Nếu lỗi thì tự chạy lại 1 GPU
  với thời gian còn lại.

**Test (`tests/test_ddp.py`, 4 test mới; toàn bộ 66/66 qua):**

- Phần batch của mỗi GPU, sau khi pad, trùng từng giá trị với các hàng của batch 1 GPU (ảnh, mask, tgt/out,
  nhãn PF), với mọi cỡ batch từ 1 đến 8.
- DDP 2 tiến trình (gloo, CPU) cho gradient bằng 1 tiến trình, sai số tương đối dưới 1e-4. Mô hình để ở eval
  mode vì CPU không có SyncBatchNorm.
- Vòng lặp train 2 tiến trình chạy hết 2 epoch không treo. Đánh giá chia 2 tiến trình cho ExpRate, val loss
  và dự đoán từng mẫu trùng với đánh giá 1 tiến trình.
- Test resume 1 GPU trùng bit vẫn qua, tức đường chạy 1 GPU trên Modal không đổi.

**Augmentation:** từ phiên kế tiếp (khoảng epoch 52), `--set aug.rotate_blur.p=0.2` (trước đó là 0,3).

- Lưu ý khi đọc kết quả: thay đổi này trùng thời điểm giảm LR ở epoch 55, nên không tách được ảnh hưởng riêng
  của nó trong run M1. Muốn kết luận chắc thì cần một run đối chứng.

**Watcher và chuyển sang Modal:**

- Watcher đã khởi động lại ở chế độ `--follow-kaggle` với `--ddp` và tham số mới; trạng thái ghi ở
  `outputs/handoff/state.json`.
- Thấy app Modal chạy từ 20 phút trở lên thì watcher không đẩy phiên Kaggle nữa và chuyển sang theo dõi Modal.
- `modal_app.py --mode continue`:
  - không chạy khi phiên Kaggle còn đang train;
  - chọn checkpoint mới nhất ở máy;
  - tải dữ liệu lên nếu tài khoản mới chưa có;
  - tải checkpoint lên nhưng không ghi đè epoch mới hơn;
  - rồi train tiếp.
- Ràng buộc: output Kaggle chỉ tải được khi phiên kết thúc (khoảng 12:40, epoch ~50–51). Modal phải chờ tới
  lúc đó, nếu không sẽ train lại từ epoch 26.

**Chạy thử 2 × T4:**

- Kernel `posformer-v2-ddp-smoke` nạp output của phiên chính, chạy các epoch ngắn 300 bước, tự dừng sau
  0,2 giờ.
- Nó dùng phần quota còn thừa sau phiên chính (phần này sẽ mất khi quota làm mới) và chạy sau khi phiên chính
  kết thúc.
- Kết quả đo tốc độ sẽ ghi vào đây.

### Chặng Kaggle 1 – kết thúc (epoch 27–39, T4 fp32)

| Epoch | Giải mã | ExpRate (%) | ≤1 (%) | ≤2 (%) | ≤3 (%) | Loss val | Loss train |
|---|---|---|---|---|---|---|---|
| 34 | ajs | 44,73 | 63,39 | 72,31 | 79,01 | 0,3634 | 0,3642 |
| 35 | – | – | – | – | – | – | 0,3532 |
| 36 | ajs | 42,90 | 63,39 | 73,33 | 79,51 | 0,3990 | 0,3658 |
| 37 | – | – | – | – | – | – | 0,3434 |
| 38 | ajs | 49,59 | 69,27 | 76,88 | 82,25 | 0,3461 | 0,3516 |
| 39 | – | – | – | – | – | – | 0,3560 |

- **Epoch 38 đạt ExpRate 49,59 %, kỷ lục mới** (trước đó 45,74 % ở epoch 24), dù LR vẫn là 0,08. `best.pt` = epoch 38.
- 10:10: người dùng huỷ phiên ngay sau epoch 39 để chuyển nơi train.
  - Đã kiểm tra trước bằng kernel CPU `pfv2-cancel-probe`: huỷ phiên trên web Kaggle vẫn giữ nguyên `/kaggle/working` làm output.
  - Khi phiên còn chạy, `/kaggle/working` trông trống trên web và qua API (0 file), vì Kaggle chỉ công bố output khi phiên kết thúc.
- Watcher tải output về `outputs/kaggle/m1_mw4k/m1_mw4k/` (`last.pt` epoch 39). File `outputs/handoff/hold_kaggle` chặn mở phiên Kaggle mới vì bước tiếp theo là train trên tài khoản Modal mới.
- Đã sửa watcher sau sự cố này:
  - mỗi phiên Kaggle tối đa 2,5 giờ;
  - trạng thái `CANCEL_REQUESTED` được coi là còn chạy;
  - output trống thì tải lại, không mở phiên mới;
  - giữ epoch đã tải trong `state.json`.
- `modal_app.py --mode continue` tự tạo file giữ khi Kaggle còn chạy, và xoá nó sau khi đã khởi động Modal.

### Chặng Modal 2 – tài khoản Modal thứ hai (từ epoch 40, 10/12 10:27)

- Người dùng huỷ phiên Kaggle sau epoch 39 và đăng nhập một tài khoản Modal khác (tài khoản đầu đã hết credit).
- Lệnh: `modal run --detach PosFormer_v2/modal_app.py --mode continue --run m1_mw4k --args="--precision tf32 --set eval.ajs_start_epoch=20 --set aug.rotate_blur.p=0.2"`.
  - Bước 1: tải dữ liệu (24,5 MiB) và checkpoint epoch 39 (`outputs/kaggle/m1_mw4k/m1_mw4k/`) lên Volume của tài khoản mới.
  - Lần chạy đầu (app `ap-eKUAp12fuqKRInBNZ04I4Z`) lỗi ngay khi resume: `IndexError` trong
    `torch.cuda.set_rng_state_all`. Nguyên nhân: máy Kaggle có 2 GPU nên checkpoint lưu 2 trạng thái RNG CUDA,
    còn Modal chỉ có 1 A100.
  - Đã sửa `checkpoint.restore_rng`: chỉ khôi phục RNG cho số GPU đang có (`restore_cuda_rng`). Test mới:
    `test_restore_cuda_rng_tolerates_different_gpu_count`.
  - Lần chạy lại (app `ap-fcTzoD3gVE6jtHQrpEB8IQ`, 10:27) in ra
    `[resume] từ /vol_runs/m1_mw4k/last.pt → bắt đầu epoch 40`.
    - Phần cứng: A100-40GB, tf32.
    - Tốc độ: ~122 ms/bước (2.000 bước trong 244 s), tức ~4,5 phút train mỗi epoch, cộng 73 s val AJS ở epoch chẵn.
  - Epoch 40: loss train ~0,35; val AJS ExpRate **49,39 %**, ≤1 67,95 %, ≤2 76,27 %, ≤3 81,74 %, val loss 0,3631.
    Kết quả này sát kỷ lục 49,59 % ở epoch 38, nên resume giữa hai máy (T4 fp32 → A100 tf32) không làm mất gì.
| Epoch | Giải mã | ExpRate (%) | ≤1 (%) | ≤2 (%) | ≤3 (%) | Loss val | Loss train |
|---|---|---|---|---|---|---|---|
| 40 | ajs | 49,39 | 67,95 | 76,27 | 81,74 | 0,3631 | 0,3516 |
| 41 | – | – | – | – | – | – | 0,3563 |
| 42 | ajs | 46,15 | 67,34 | 76,37 | 82,76 | 0,3703 | 0,3563 |
| 43 | – | – | – | – | – | – | 0,3443 |

- `best.pt` vẫn là epoch 38 (49,59 %). Với LR 0,08, ExpRate còn dao động vài điểm giữa các lần val, như ở chặng trước.
- 10:49: watcher thấy app Modal đã chạy 20 phút, chuyển sang theo dõi Modal và tải epoch 43 về `outputs/modal/m1_mw4k/`.

- **Augmentation xoay/blur 20 % bắt đầu từ epoch 40**, không phải epoch ~52 như dự tính, vì phiên Kaggle được huỷ sớm.
  - Epoch 40–54 (LR 0,08, p = 0,2) có thể so thô với epoch 27–39 (LR 0,08, p = 0,3).
  - So sánh này vẫn lẫn với việc mô hình học thêm theo thời gian. Lần giảm LR ở epoch 55 không còn trùng với thay đổi augmentation.
- Watcher:
  - file giữ `hold_kaggle` đã được xoá;
  - khi app Modal chạy từ 20 phút, watcher chuyển sang theo dõi Modal và tải từng epoch về `outputs/modal/m1_mw4k/`;
  - nếu Modal hết credit giữa chừng, watcher chuyển sang Kaggle (quota còn ~3 giờ, làm mới 12/12).
- Chi phí ước tính:
  - giá: A100-40GB $2,19/giờ, cộng 4 CPU và 16 GiB RAM, tổng ≈ $2,5/giờ;
  - còn 50 epoch sau epoch 40, ≈ 4,5 giờ kể cả val và đánh giá cuối, tức ≈ $11 (xong khoảng 15:00 ngày 10/12);
  - app `posformer-crohme` cũng đang chạy trên tài khoản này (~$2,8/giờ) và dùng chung credit.

### Chặng Modal 2 – epoch 44–77 và lần dừng giữa chừng

| Giai đoạn | LR | Loss train | ExpRate val (AJS) |
|---|---|---|---|
| Epoch 44–54 | 0,08 | 0,34–0,36 | 44,83–53,55 % (dao động mạnh) |
| Epoch 56–74 | 0,02 | 0,14–0,21 | 58,72–65,62 % |
| **Epoch 76** | 0,005 | 0,112 | **68,46 %** (≤1 82,45 %, ≤2 88,03 %, ≤3 92,39 %, val loss 0,179) |

- Mỗi lần giảm LR (epoch 55 và 75), ExpRate nhảy lên rõ rệt. Epoch 76 đã vượt con số 62,68 % của paper PosFormer trên CROHME 2014.
- 13:45 app bị huỷ giữa epoch 78. Log chỉ ghi "Received a cancellation signal", không phải hết credit. Watcher bị treo từ 13:41.
- 14:13 chạy lại `--mode continue` (app `ap-4Xt58ylAa2E8WirDvdJmhy`), resume từ epoch 78. Watcher đã khởi động lại và đang theo dõi app mới.

### Dấu hiệu cần lưu ý: khoảng cách train/val loss sau khi giảm LR (người dùng nhận xét, 10/12 15:15)

So cùng một đại lượng: train CE (`train_rec`, đo khi train, có dropout và augmentation) với val loss (CE trên CROHME 2014, eval mode).

| Giai đoạn | Train CE | Val loss | ExpRate val |
|---|---|---|---|
| LR 0,08 (epoch 20–54) | 0,41–0,47 | 0,35–0,45 | 41–54 % |
| LR 0,02 (epoch 56–75) | 0,16–0,18 | 0,23–0,27 | 59–66 % |
| LR 0,005 (epoch 76–87) | 0,122 → 0,086, giảm đều | 0,173–0,190, đi ngang | 66,5–70,1 % |

- Ở LR 0,08, train CE còn cao hơn val loss, vì dropout và augmentation chỉ bật khi train.
- Khoảng cách bắt đầu từ LR 0,02. Đến LR 0,005, train CE giảm khoảng 30 % trong khi val loss không giảm thêm, nên train CE chỉ còn khoảng một nửa val loss.
- Đây là dấu hiệu mô hình bắt đầu học thuộc tập train (overfit sớm). Nó chưa gây hại: ExpRate và ≤1 lỗi (81–83 %) vẫn đi ngang, không giảm.
- Hệ quả:
  - các epoch cuối ở LR 0,005 gần như không thêm gì;
  - `best.pt` (epoch 80, 70,08 %) được chọn là điểm cao nhất trong một chuỗi dao động khoảng 66,5–70 %, nên con số này hơi lạc quan; cần báo cáo thêm CROHME 2016/2019;
  - các run sau KHÔNG nên tắt augmentation ở giai đoạn cuối. Nên giữ hoặc tăng regularization (thêm dữ liệu, augmentation) và rút ngắn giai đoạn LR thấp.

### Kết quả cuối run M1 (xong 90 epoch, 10/12 15:35)

- Epoch 88: ExpRate val 67,55 % (val loss 0,1908). Epoch 90: **64,81 %** (val loss 0,2054).
  - Ở hai epoch cuối, val loss tăng và ExpRate giảm. Dấu hiệu overfit ghi ở mục trên đã bắt đầu gây hại, nên chọn best theo val là cần thiết.
- `best.pt` = epoch 80. Đánh giá cuối bằng AJS beam 10:

| Tập | n | ExpRate | ≤1 | ≤2 | ≤3 | Token error rate | Ngoặc `{}` lệch | Paper PosFormer |
|---|---|---|---|---|---|---|---|---|
| CROHME 2014 (val) | 986 | **70,08** | 82,45 | 88,13 | 92,19 | 6,39 | 1,22 | 62,68 |
| CROHME 2016 | 1.147 | **68,70** | 82,30 | 88,93 | 92,50 | 5,05 | 1,83 | 61,03 |
| CROHME 2019 | 1.199 | **69,72** | 85,40 | 89,57 | 92,91 | 4,92 | 0,92 | 64,97 |

- So với paper: +7,40 / +7,67 / +4,75 điểm.
  - CROHME 2016 và 2019 không dùng để chọn checkpoint, nên đây là kết quả khách quan.
  - Run này có thêm 4K mẫu MathWriting, còn paper chỉ train trên CROHME. Cần run M0 (chỉ CROHME) để tách đóng góp của dữ liệu thêm.
- ExpRate theo độ dài công thức (số token):

| Tập | ≤10 | 11–20 | 21–50 | >50 |
|---|---|---|---|---|
| 2014 | 80,8 (400) | 70,7 (287) | 58,4 (274) | 20,0 (25) |
| 2016 | 83,1 (421) | 67,2 (335) | 58,8 (352) | 15,4 (39) |
| 2019 | 79,8 (431) | 75,0 (404) | 54,1 (342) | 18,2 (22) |

- File: `outputs/modal/m1_mw4k/` (`best.pt`, `last.pt`, `log.csv`, `final_eval/summary.json`, `final_eval/pred_{2014,2016,2019}.csv` dự đoán từng mẫu).

## Run M1-FT – `m1_mw6k`: fine-tune từ `best.pt` của M1 với 6K MathWriting

### Chọn thêm 2.000 mẫu MathWriting theo lỗi val 2014 (10/12, 15:40–16:10)

- Phân tích lỗi của M1 (`best.pt` epoch 80) trên **CROHME 2014** (295/986 mẫu sai). Không dùng dự đoán trên 2016/2019.
  - Lỗi chủ yếu là cấu trúc: thiếu hoặc thừa `{ } _ ^`.
  - Tỉ lệ sai theo số chỉ số trên/dưới: ≥ 3 → 50 %, không có → 22 %. Có `\frac` → khoảng 35 %, không có → 28 %.
  - Nhầm chữ hoa/thường và hình dạng: x→X (25 lần), c→C, V→v, S→s, o→0, 2→z, `\sigma`→`\theta`, `\ldots`→`\cdots`.
- `scripts/mathwriting/mw_select_more.py` chọn từ 101.356 ứng viên cũ, loại id/nhãn đã có trong 4K, nhãn trùng test, độ dài
  ngoài 11–70 token → còn 48.200 ứng viên. Trọng số ưu tiên công thức dài, nhiều chỉ số, có `\frac`, và chứa token có tỉ lệ
  lỗi val ≥ 15 %. Chi tiết công thức ở `data/mathwriting_2k/README.md`.
- Render cùng tham số bộ 4K: bỏ 168 mẫu quá khổ (162 quá cao, 6 quá rộng), lấy bù từ danh sách dự phòng.
  `mw_check`: **0 lỗi** trên 2.000 ảnh.

| | 2K mới | Kho ứng viên |
|---|---|---|
| 11–20 / 21–50 / > 50 token | 745 / 1.241 / 14 | 27.275 / 20.574 / 351 |
| Độ dài trung bình | 23,2 | 20,8 |
| ≥ 3 chỉ số trên/dưới | 39,5 % | 24,3 % |
| Có `\frac` | 66,2 % | 65 % |

- **Kiểm tra trùng cả 6.000 mẫu MathWriting** (`scripts/mathwriting/mw_overlap.py`, kết quả `data/mathwriting_2k/overlap.json`):
  0 nhãn trùng với CROHME 2014/2016/2019, kể cả khi so lỏng (bỏ dấu cách và `\limits`); 0 id trùng và 0 nhãn dùng chung
  giữa 4K và 2K; mọi mẫu thuộc tập train của MathWriting.
- Giới hạn: kho ứng viên gần như không có `\cdots` (1 mẫu), nên vòng này không bù được lỗi `\cdots`.

### Cấu hình fine-tune (chốt với người dùng)

- Khởi tạo: **chỉ nạp trọng số** `m1_mw4k/best.pt` (epoch 80, checkpoint của chính ta). Optimizer và lịch LR mới.
- Dữ liệu: toàn bộ **14.834 mẫu** = 8.834 CROHME + 4.000 MW (4K) + 2.000 MW (2K).
- LR: **0,02 ở epoch 1–8, 0,005 ở epoch 9–14** (SGD momentum 0,9, wd 1e-4). Giai đoạn LR thấp cố ý ngắn vì dấu hiệu
  overfit của M1.
- Augmentation: scale 0,7–1,4 + xoay/làm mờ **p = 0,3** (không tăng thêm, để dữ liệu mới là thay đổi chính).
- Đánh giá: AJS beam 10 trên CROHME 2014 **mỗi epoch**, `best.pt` theo val 2014; cuối cùng đánh giá 2014/2016/2019.
- Không chạy run đối chứng (người dùng chọn).
- Output: `posformer-v2-runs/m1_mw6k` trên Modal, `outputs/modal/m1_mw6k` ở máy. **Toàn bộ `m1_mw4k` giữ nguyên.**
- Nơi chạy: Modal A100 (tf32) với $3,78 credit còn lại. Ước tính epoch ≈ 6 phút train + 1,3 phút val → đủ khoảng
  11–12 epoch; hết credit thì watcher chuyển sang Kaggle 2×T4 (run và dataset checkpoint riêng của `m1_mw6k`).

Thay đổi mã cho run này:
- `engine.load_train_samples`: tên tập bổ sung không có đường dẫn (vd `mathwriting_2k`) được tìm cạnh thư mục `crohme/`,
  nên `--extra mathwriting_4k mathwriting_2k` dùng được trên Modal, Kaggle và máy local. Test mới:
  `tests/test_data.py::test_extra_sets_resolve_next_to_crohme`.
- `modal_app.py`: đóng gói thêm `mathwriting_2k` (`PACK_SETS`); mặc định train vẫn chỉ thêm `mathwriting_4k`.
  `scripts/pack_data.py`: mặc định đóng gói cả hai tập.
- Dữ liệu trên Modal Volume và dataset Kaggle `duytr27/posformer-v2-data` (version mới) đều đã có `mathwriting_2k`
  (gói 28,6 MiB, manifest kiểm tra đủ 2.000 mẫu).

Lệnh:
```
modal run --detach PosFormer_v2/modal_app.py --mode train --run m1_mw6k --args="--precision tf32 \
    --init-from /vol_runs/m1_mw4k/best.pt --extra mathwriting_4k mathwriting_2k --epochs 14 --lr 0.02 \
    --milestones 8 --set aug.rotate_blur.p=0.3 --set eval.every_n_epochs=1 --set eval.ajs_start_epoch=0"
```

Kiểm thử: **68/68 test đạt** (thêm `test_extra_sets_resolve_next_to_crohme`).
- Lần chạy đầu, `test_ddp_train_loop_and_sharded_eval` treo 30 phút rồi lỗi. Nguyên nhân: chạy pytest trên Windows mà không bật
  UTF-8, nên tiến trình DDP con in dòng tiếng Việt bị `UnicodeEncodeError` (cp1258); tiến trình còn lại chờ ở barrier tới hết
  timeout 30 phút của gloo. Cảnh báo socket `kubernetes.docker.internal` trong log chỉ là nhiễu, không phải nguyên nhân.
- Đã thêm `os.environ.setdefault("PYTHONUTF8", "1")` vào `tests/conftest.py`; 4 test DDP đạt trong 35 giây với lệnh `pytest -q` thường.

### Tiến trình trên Modal (A100-40GB tf32, app `ap-Hl6rUqSGnBniwlt0GUpLJs`, bắt đầu 16:43 ngày 10/12)

- Container nạp đúng dữ liệu: 14.834 mẫu → 2.535 batch/epoch (bỏ 2 ảnh CROHME quá khổ như mọi run), val 986 mẫu.
  Log ghi `[init] nạp trọng số từ /vol_runs/m1_mw4k/best.pt`.
- Mỗi epoch ≈ 6,3–6,6 phút (≈ 5,1–5,3 phút train + 1,2–1,3 phút val AJS).
- Watcher (`--epochs 14 --ddp --max-session-h 2.5`, cùng `--args`) tải mỗi epoch về `outputs/modal/m1_mw6k/`.
- Giai đoạn LR 0,02 (epoch 1–8): ExpRate tụt từ 70,08 % xuống 61–64 %, đúng như dự kiến khi LR tăng lại từ 0,005 lên 0,02
  (ở M1, các epoch LR 0,02 cũng chỉ đạt 59–66 %). Train CE và val loss lại gần nhau (≈ 0,20 / 0,21), khác với khoảng cách
  0,09 / 0,18 ở cuối M1. Bảng đầy đủ ở mục sau.

### Hết credit Modal ở epoch 14, chuyển sang Kaggle 2×T4 (10/12, 18:14–18:19)

Kết quả 13 epoch trên Modal (val CROHME 2014, 986 mẫu; Train CE = `train_rec`):

| Epoch | LR | Train CE | Val loss | ExpRate val | ≤1 lỗi |
|---|---|---|---|---|---|
| 1 | 0,02 | 0,216 | 0,229 | 61,97 | 77,48 |
| 2 | 0,02 | 0,210 | 0,224 | 63,29 | 78,40 |
| 3 | 0,02 | 0,201 | 0,211 | 63,79 | 79,41 |
| 4 | 0,02 | 0,201 | 0,210 | 63,08 | 80,43 |
| 5 | 0,02 | 0,204 | 0,235 | 61,05 | 75,86 |
| 6 | 0,02 | 0,204 | 0,241 | 60,95 | 77,38 |
| 7 | 0,02 | 0,201 | 0,224 | 60,85 | 77,69 |
| 8 | 0,02 | 0,195 | 0,216 | 62,88 | 78,50 |
| 9 | 0,005 | 0,132 | 0,172 | 67,04 | 83,47 |
| 10 | 0,005 | 0,115 | 0,173 | 66,53 | 82,35 |
| 11 | 0,005 | 0,111 | 0,180 | 67,44 | 81,74 |
| 12 | 0,005 | 0,108 | **0,165** | **69,37** | **84,18** |
| 13 | 0,005 | 0,105 | 0,169 | 69,27 | 82,86 |

- Best tới epoch 13 là epoch 12: ExpRate 69,37 % (M1: 70,08 %), nhưng val loss 0,165 và ≤1 lỗi 84,18 % là tốt nhất từ
  trước tới giờ (M1 ở LR 0,005: val loss thấp nhất 0,173, ≤1 lỗi cao nhất 83,36 %).
- Ở LR 0,005 khoảng cách train CE / val loss vẫn xuất hiện lại (0,105 so với 0,169), nhưng nhỏ hơn M1 (0,09 so với 0,18).
- 18:14:14, workspace Modal `noobita-vn` bị khoá vì hết credit (`ConflictError: workspace ... is disabled`), khi epoch 14
  đã train khoảng 2.400/2.535 bước. Phần epoch 14 này mất; Kaggle chạy lại epoch 14 từ `last.pt` epoch 13.
  Chặng Modal 16:43–18:14 (≈ 91 phút) dùng hết $3,78.
- Sự cố watcher: tôi khởi động watcher bằng Python hệ thống 3.11, vốn không có gói `kaggle`, nên bước chuyển giao báo
  `No module named 'kaggle.api'` (18:15). Khởi động lại bằng `.venv\Scripts\python.exe` lúc 18:16 thì chuyển giao chạy bình thường.
- 18:18: tạo dataset private `duytr27/posformer-v2-ckpt-m1-mw6k` (checkpoint epoch 13), đẩy kernel
  `duytr27/posformer-v2-m1-mw6k-cont` (2×T4 DDP chia batch, giới hạn 2,5 h, tự đánh giá cuối 2014/2016/2019 khi xong epoch 14).
  Quota GPU Kaggle trước phiên: 3,04 h.

### Kết quả cuối run `m1_mw6k` (xong 14 epoch, 10/12 18:44)

- Epoch 14 chạy trên Kaggle 2×T4: ExpRate val 69,37 % (bằng đúng epoch 12), ≤1 lỗi 84,07 %, val loss 0,1644.
  Hoà ExpRate thì không thay best → `best.pt` = **epoch 12**.
- 2×T4 DDP (chia batch 8 thành 4 + 4, SyncBatchNorm) chạy thật lần đầu, không lỗi. Nhưng mỗi bước mất ≈ 0,36 s (epoch 921 s),
  **chậm hơn 1×T4 của M1** (0,30–0,31 s/bước): mỗi GPU chỉ có 4 ảnh, chi phí đồng bộ lấn hết phần tăng tốc.
- Đánh giá cuối `best.pt` (epoch 12) bằng AJS beam 10, so với M1 (`m1_mw4k/best.pt`, epoch 80):

| Tập | n | ExpRate | ≤1 | ≤2 | ≤3 | Token error rate | Ngoặc `{}` lệch | ExpRate M1 | Δ |
|---|---|---|---|---|---|---|---|---|---|
| CROHME 2014 (val) | 986 | 69,37 | 84,18 | 89,25 | 92,80 | 6,15 | 1,62 | 70,08 | −0,71 |
| CROHME 2016 | 1.147 | 68,53 | 82,13 | 88,93 | 92,68 | 5,24 | 1,74 | 68,70 | −0,17 |
| CROHME 2019 | 1.199 | 68,31 | 84,74 | 89,32 | 92,24 | 5,25 | 1,17 | 69,72 | −1,41 |

- Kiểm định McNemar trên từng mẫu (M1 so với fine-tune):

| Tập | Cả hai đúng | Chỉ M1 đúng | Chỉ fine-tune đúng | p |
|---|---|---|---|---|
| 2014 | 631 | 60 | 53 | 0,57 |
| 2016 | 728 | 60 | 58 | 0,93 |
| 2019 | 770 | 66 | 49 | 0,14 |
| Gộp | – | 186 | 160 | 0,18 |

- ExpRate theo độ dài, M1 → fine-tune (số mẫu):

| Tập | ≤10 | 11–20 | 21–50 | >50 | ≥ 3 chỉ số trên/dưới |
|---|---|---|---|---|---|
| 2014 | 80,8 → 81,2 (400) | 70,7 → 70,4 (287) | 58,4 → 55,1 (274) | 20,0 → 24,0 (25) | 50,0 → 46,8 (188) |
| 2016 | 83,1 → 81,5 (421) | 67,2 → 68,7 (335) | 58,8 → 59,1 (352) | 15,4 → 12,8 (39) | 50,9 → 52,9 (291) |
| 2019 | 79,8 → 80,3 (431) | 75,0 → 72,3 (404) | 54,1 → 52,0 (342) | 18,2 → 13,6 (22) | 54,7 → 52,0 (254) |

Nhận xét:
- **Fine-tune với 6K MathWriting không cải thiện được M1.** ExpRate thấp hơn một chút ở cả ba tập, nhưng không tập nào khác
  biệt có ý nghĩa thống kê (p ≥ 0,14). Kết luận đúng là: "không thấy cải thiện", không phải "kém hơn".
- Mục tiêu của bộ 2K (công thức dài, nhiều chỉ số) **không đạt**: nhóm 21–50 token và nhóm ≥ 3 chỉ số không tăng đều trên
  2016/2019.
- Hai mô hình sai ở những mẫu khác nhau (mỗi bên đúng riêng 50–66 mẫu mỗi tập).
- Cải thiện thấy được chỉ ở val 2014 (≤1/≤2/≤3 lỗi, val loss), đúng tập dùng để chọn 2K mẫu và chọn checkpoint, nên không
  khái quát sang 2016/2019. Nhiều khả năng đây là thiên lệch do chọn dữ liệu theo val.
- Các nguyên nhân có thể (chưa tách được vì không có run đối chứng):
  1. 8 epoch LR 0,02 kéo ExpRate từ 70 % xuống 61–64 %, và 6 epoch LR 0,005 chỉ vừa đủ để hồi lại;
  2. 2K mẫu dài, ảnh cao hơn và nét mượt hơn CROHME, nhãn MathWriting có nhiễu đúng ở các cặp dễ nhầm (x/X, c/C, v/V);
  3. đỉnh 70,08 % của M1 là giá trị cao nhất trong một chuỗi dao động 66,5–70,1 %, vốn đã hơi lạc quan.
- **Mô hình chính vẫn là `m1_mw4k/best.pt` (epoch 80).** Run này là một thí nghiệm "thêm 2K dữ liệu chọn theo lỗi + khởi động
  lại LR" cho kết quả âm tính.
- File: `outputs/modal/m1_mw6k/` (`best.pt` epoch 12, `last.pt` epoch 14, `log.csv`, `final_eval/`, `kaggle_session_ep14.log`);
  output gốc của phiên Kaggle ở `outputs/kaggle/m1_mw6k/m1_mw6k/`.

## Đối chiếu cấu hình huấn luyện với repo PosFormer gốc (trả lời câu hỏi của người dùng, 10/12)

| Mục | Repo gốc (`reference/PosFormer`) | PosFormer_v2 |
|---|---|---|
| GPU, batch | 1 GPU, 8 ảnh/batch (`config.yaml`: `gpus: 1`; README: 1 A800, ~25 giờ) | 1 GPU (A100), 8 ảnh/batch; Kaggle 2×T4 chia một batch 8 thành 4 + 4 (cùng phép toán) |
| Optimizer | SGD, lr 0,08, momentum 0,9, weight decay 1e-4 | Giống hệt |
| Lịch LR | ReduceLROnPlateau theo val ExpRate 2014: không tăng trong `patience` epoch thì ×0,25 (`config.yaml` 20, `hparams.yaml` của checkpoint công bố 40); tối đa 300 epoch | Mốc cố định ×0,25: M1 0,08 (epoch 1–55) → 0,02 (56–75) → 0,005 (76–90); fine-tune `m1_mw6k` 0,02 (1–8) → 0,005 (9–14) |
| Augmentation | Scale ngẫu nhiên [0,7; 1,4], online | Scale [0,7; 1,4] + [v2] xoay ±10° và làm mờ Gaussian σ ∈ [0,3; 1,0] với xác suất p, online |

- Cấu hình 8 ảnh/GPU × 4 GPU là của repo **CoMER**, không phải PosFormer. Tốc độ của ta không chậm hơn bản gốc:
  repo ≈ 5 phút/epoch cho 8.834 mẫu (25 giờ / 300 epoch), ta ≈ 5,2 phút train cho 14.834 mẫu trên A100.
- Mỗi epoch mất vài phút vì batch 8 ảnh nhỏ không lấp đầy GPU (2.535 bước nhỏ/epoch, chi phí gọi kernel chiếm phần lớn),
  và val AJS sinh từng token (~72 giây/lần).
- Augmentation online: ảnh gốc nạp vào RAM một lần, batch gom cố định (mỗi epoch chỉ xáo thứ tự). 4 worker CPU biến đổi ảnh
  ngay khi lấy batch, song song với GPU; không lưu file nào. Seed ngẫu nhiên = (seed, epoch, số thứ tự batch), nên mỗi epoch
  mỗi ảnh có phiên bản khác và resume tái lập đúng.
- Lý do đổi sang mốc LR cố định: ngân sách GPU (90 epoch thay vì tới 300), biết trước thời điểm đổi LR khi chia phiên
  Modal / Kaggle, và val ExpRate dao động 2–3 điểm giữa các epoch khiến thời điểm giảm theo plateau khá ngẫu nhiên.

# PosFormer_v2

Tái dựng PosFormer (ECCV 2024) bằng PyTorch thuần, **khớp số học với mã chính thức** (đã kiểm thử).
Hai thay đổi so với mã gốc, đều đặt trong cấu hình:

- thêm 4K mẫu MathWriting render theo phong cách CROHME;
- augmentation xoay ±10° kèm blur nhẹ cho 30% số ảnh mỗi epoch.

Train từ đầu, không dùng trọng số pretrained nào. Kế hoạch và lý do: `docs/nghien_cuu_va_ke_hoach.md`.
Nhật ký thực nghiệm: `docs/nhat_ky.md`.

## Cài đặt và kiểm thử (local)

```
uv venv ../.venv --python 3.11 && uv pip install --python ../.venv/Scripts/python.exe -r requirements.txt
cd PosFormer_v2 && ../.venv/Scripts/python.exe -m pytest -q        # 62 test
```

Dữ liệu: `../data/crohme/{train,2014,2016,2019}` (caption.txt + img/), `../data/mathwriting_4k` và `../data/mathwriting_2k`
(xem README trong từng thư mục; cách tạo: `scripts/mathwriting/`).

## Train / đánh giá

```
python -m posformer_v2.train --config configs/posformer_v2.yaml --data-root ../data/crohme \
    --extra ../data/mathwriting_4k --out ../outputs/m1 [--resume auto] [--precision tf32] [--set eval.ajs_start_epoch=20]
python -m posformer_v2.evaluate --ckpt ../outputs/m1/best.pt --data-root ../data/crohme --out ../outputs/m1/eval
python -m posformer_v2.bench --config configs/posformer_v2.yaml --data-root ../data/crohme --extra ../data/mathwriting_4k
```

- Khi train, `--out` chứa:
  - `last.pt`: ghi mỗi epoch, đủ để resume;
  - `best.pt`: chọn theo AJS beam 10 trên CROHME 2014;
  - `snap_epXXX.pt`: mỗi 20 epoch;
  - `log.csv`, `preds/val_epXXX_<decode>.csv` (dự đoán từng mẫu), `best_val_predictions.csv`.
- `--extra` nhận nhiều thư mục. Tên trần được tìm cạnh thư mục của `--data-root`, ví dụ
  `--extra mathwriting_4k mathwriting_2k` → `../data/mathwriting_4k`, `../data/mathwriting_2k` (dùng được cả trên Modal / Kaggle).
- Fine-tune từ checkpoint của chính ta: `--init-from <ckpt>` (chỉ nạp trọng số; optimizer / lịch LR mới; bị bỏ qua khi `--out`
  đã có `last.pt` để resume). Ví dụ run `m1_mw6k` (6K MathWriting, 14 epoch, LR 0,02 → 0,005 từ epoch 9): xem docstring `modal_app.py`.

## GPU cloud

**Modal** (`modal_app.py`, chạy từ thư mục `HMER/`):

```
modal run PosFormer_v2/modal_app.py --mode upload                      # dữ liệu → Volume (không dùng GPU)
modal run PosFormer_v2/modal_app.py --mode smoke                       # ~5 phút GPU, có kiểm tra resume
modal run PosFormer_v2/modal_app.py --mode bench [--gpu L4]            # đo tốc độ fp32/tf32/bf16
modal run --detach PosFormer_v2/modal_app.py --mode train --run m1_mw4k [--args="--precision tf32"]
modal volume get posformer-v2-runs /m1_mw4k ../outputs/modal/
```

Trong Git Bash, đặt `MSYS_NO_PATHCONV=1` trước các lệnh `modal volume ...` có đường dẫn bắt đầu bằng `/`. Nếu không,
Git Bash đổi `/m1_mw4k` thành đường dẫn Windows và Modal báo `No such file or directory`.

**Kaggle** (dataset private chứa `pfv2_data.tar.gz` + `pfv2_manifest.json`, tạo bằng `scripts/pack_data.py`):

```
python scripts/kaggle/make_kernel.py --user <u> --slug posformer-v2-m1 --run m1_mw4k \
    --data-dataset <u>/posformer-v2-data --args "--set eval.ajs_start_epoch=20" --build-dir ../outputs/_kaggle/k_m1
cd ../outputs/_kaggle/k_m1 && kaggle kernels push -p . --accelerator NvidiaTeslaT4
kaggle kernels logs -f <u>/posformer-v2-m1 ; kaggle kernels output <u>/posformer-v2-m1 -p ../../kaggle/m1
```

Phiên Kaggle dừng êm ở 11,3 giờ. Để train tiếp, dựng lại kernel với `--self-source`: kernel nạp output phiên
trước rồi resume từ `last.pt` có epoch lớn nhất.

**Nhiều GPU trên Kaggle (2 × T4):** thêm `--ddp` khi dựng kernel. Runner chạy `torchrun` trên mọi GPU của máy;
nếu chạy nhiều GPU bị lỗi thì tự chạy lại 1 GPU với thời gian còn lại. Mỗi batch 8 ảnh được chia cho các GPU
(4 + 4), dùng SyncBatchNorm, loss chia theo tỉ lệ token, ảnh và chuỗi được pad theo cả batch → phép toán như
train 1 GPU batch 8 (`posformer_v2/distributed.py`, kiểm thử ở `tests/test_ddp.py`). Quota Kaggle tính theo
thời gian phiên, không theo số GPU.

**Watcher** (`scripts/handoff_modal_to_kaggle.py`, chạy nền, log ở `../outputs/handoff/handoff.log`):

```
# theo dõi run Modal (auto = app posformer-v2 đang chạy mới nhất); Modal dừng giữa chừng → tự chuyển sang Kaggle
python scripts/handoff_modal_to_kaggle.py --app-id auto --run m1_mw4k --user <u> \
    --data-dataset <u>/posformer-v2-data --ddp --args "--set eval.ajs_start_epoch=20 --set aug.rotate_blur.p=0.2"
# chỉ theo dõi chuỗi phiên Kaggle (tải output, hết quota thì chờ làm mới rồi đẩy phiên tiếp)
python scripts/handoff_modal_to_kaggle.py --follow-kaggle --run m1_mw4k --user <u> --data-dataset ... --ddp --args "..."
```

- Chuyển giao luôn lấy checkpoint mới nhất ở máy (`../outputs/modal/<run>` hoặc `../outputs/kaggle/<run>/<run>`).
- Đang theo dõi Kaggle mà thấy app Modal `posformer-v2` chạy ≥ 20 phút → không đẩy phiên Kaggle nữa và chuyển
  sang theo dõi Modal (không bao giờ train trùng hai nơi).
- Trạng thái hiện tại ở `../outputs/handoff/state.json`.

**Kaggle → Modal (kể cả tài khoản Modal mới):**

```
modal token new                       # đăng nhập tài khoản mới (hoặc modal profile activate <tên>)
modal run --detach PosFormer_v2/modal_app.py --mode continue --run m1_mw4k \
    --args="--precision tf32 --set eval.ajs_start_epoch=20 --set aug.rotate_blur.p=0.2"
```

`--mode continue` làm các bước sau:

1. Từ chối chạy nếu phiên Kaggle còn đang train. Output Kaggle chỉ tải được sau khi phiên kết thúc, nên phải chờ
   watcher tải về máy.
2. Chọn checkpoint mới nhất ở máy (hoặc `--src <thư mục>`).
3. Tải dữ liệu lên nếu Volume của tài khoản mới còn trống.
4. Tải checkpoint lên. Không ghi đè nếu Volume đã có epoch mới hơn.
5. Train tiếp từ `last.pt`.

Watcher tự nhận app mới.

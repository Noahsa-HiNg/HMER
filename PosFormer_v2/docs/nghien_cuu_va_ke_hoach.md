# PosFormer_v2 – Nghiên cứu và kế hoạch (bản nháp để thảo luận, chưa có code)

Ngày: 2026-12-10. Ràng buộc: train từ đầu (không pretrained), dataset có sẵn, GPU Modal với ~30 USD credit.

---

## 1. Hiện trạng dự án (số liệu thật, từ `docs/`)

| Mô hình (của nhóm) | 2014 | 2016 | 2019 | TB | Ghi chú |
|---|---|---|---|---|---|
| CoMER Fusion (`src/`, Kaggle T4, 161 ep) | 61,46 | 59,37 | 61,38 | **60,74** | đã kiểm chứng khớp số học với code gốc |
| PosFormer cũ (`posFormer/posformer.py`, A10G, 120 ep) | 56,39 | 55,19 | 60,97 | 57,52 | thấp hơn CoMER 3,2 điểm |
| *PosFormer paper* | 62,68 | 61,03 | 64,97 | 62,89 | 300 ep, A800, ~25 h |

## 2. Bài báo PosFormer vs mã nguồn chính thức (`reference/PosFormer`)

Đọc mã chính thức phát hiện nhiều điểm **khác bài báo** (bản cũ của nhóm khác cả hai):

| Hạng mục | Bài báo | Mã chính thức | Bản cũ của nhóm |
|---|---|---|---|
| Position Forest | §3.2: identifier embedding được đưa vào "a three-layer Transformer-based decoder" rồi 2 head; nhưng phụ lục B ghi PF chỉ 69K tham số (mâu thuẫn) | **`PosDecoder` riêng**: Transformer decoder 3 lớp + ARM riêng (~3,2M tham số, ước tính), chỉ dùng chung **encoder**; bỏ khi suy luận | 2 head `Linear` gắn trên decoder chung (13K tham số) |
| Đầu vào nhánh PF | ma trận identifier có `[sos]/[eos]/[pad]` → ξ | vector 5 chiều (cờ M/L/R theo từng cấp, cắt 5 cấp) → `Linear(5,256)+GELU+LN`, **không có token** | identifier embedding |
| Head nested level / relative pos | 2 Linear | MLP `256→128→5` và `256→128→6` | Linear |
| Trọng số loss | λ1 = λ2 = 1 | `(L_rec + 0,25·L_level + 0,25·L_pos) / 1,5` | λ1 = λ2 = 1 |
| IAC – tập structure symbol | `^ _ { }` (Hình 4) | chỉ `{ ^ _` (index 110, 82, 83), không có `}` | `^ _ { } \limits` |
| IAC – token nào quyết định che | token **đầu ra** y_c^(i) (Eq. 6) | token **đầu vào** của bước i (lệch 1 bước); IAC áp cho cả decoder chính lẫn PosDecoder | — |
| Lịch LR | "theo CoMER" | SGD 0,08, ReduceLROnPlateau ×0,25, patience 20 ep (`hparams.yaml` của checkpoint: 40), 300 ep, val AJS beam 10 mỗi 2 ep | ×0,1, patience 12 ep, 120 ep, val greedy |
| Gom batch / lọc | — | giống CoMER (≤8 ảnh, max_area×n ≤ 32e4, bỏ ảnh > 32e4 px) | batch 8 cố định, có OOM bỏ batch |

**Kết luận:** khoảng cách 57,5 vs 60,7 của bản cũ nhiều khả năng đến từ (a) PF quá nhẹ so với mã gốc, (b) λ quá lớn, (c) LR giảm gắt và quá sớm dừng, (d) chọn checkpoint bằng greedy. Đây là các sửa lỗi *bắt buộc* trước khi nói tới cải tiến.

### Vì sao mã gốc khác bài báo? (đã kiểm tra lịch sử repo)

- **Không phải do cập nhật sau này.** Bài báo lên arXiv 2024-07-10; mã mô hình + checkpoint CROHME được đẩy lên cùng một commit ngày 2024-07-21 và **không bị sửa lại lần nào** (các commit sau chỉ dọn file rác, README, và thêm M2E năm 2025).
- **Checkpoint công bố chứa đủ `PosDecoder`** (77 tensor `model.posdecoder.*`, gồm cả ARM riêng; chỉ đọc tên lớp, không dùng trọng số) → con số trong bài báo được tạo ra bằng đúng thiết kế trong mã.
- Nguyên nhân hợp lý: bài báo **mô tả giản lược** và bỏ qua các chi tiết đã tinh chỉnh (trọng số loss 0,25, head MLP, tập ký hiệu IAC). Trong mã còn các phương án bị comment (che thêm `}` / `\frac`, loss có trọng số theo cấp) → nhóm tác giả đã thử nhiều biến thể và mã là cấu hình cuối. `hparams.yaml` đi kèm checkpoint ghi `patience: 40`, khác `config.yaml` (20) → checkpoint công bố được train với patience 40.
- Quy tắc cho v2: **mã gốc là chuẩn để tái tạo** (vì nó sinh ra kết quả), bài báo dùng để hiểu ý tưởng.

Lưu ý: repo chính thức có kèm checkpoint đã train (`lightning_logs/.../best.ckpt`) — **không được dùng** để train (quy định môn học).

## 3. Các bài báo liên quan

| Bài báo | Ý tưởng | CROHME 14/16/19 (ExpRate %) | Dùng được gì cho v2 |
|---|---|---|---|
| CoMER (ECCV'22) | ARM coverage | 59,33 / 59,81 / 62,97 | nền, đã có trong `src/` |
| CAN (ECCV'22) | head **đếm ký hiệu** (weakly supervised) làm loss phụ | 57,26 / 56,15 / 55,96 (nền ABM) | loss phụ rẻ, bổ trợ PF (PF = vị trí, CAN = có những ký hiệu gì) |
| ICAL (2024, arXiv 2405.09032) | dự đoán chuỗi "ký tự ngầm" (bỏ token cấu trúc) làm loss phụ trên CoMER | ~60,6 / 58,8 / 60,5 *(nhớ lại, cần đối chiếu)* | loss phụ cùng họ với PF |
| PosFormer (ECCV'24) | PF + IAC | 62,68 / 61,03 / 64,97 | mô hình cần tái dựng |
| TAMER (AAAI'25) | module nhận biết cây + **chấm điểm cấu trúc trong beam search** | 61,23±0,42 / 60,26±0,78 / 61,97±0,54 | ý tưởng chấm điểm/ràng buộc cú pháp lúc giải mã |
| MMHMER (2025) | đa nhánh + đa nhiệm | 63,96 / 62,51 / 65,46 | xác nhận hướng multi-task |
| Augmentation sinh (DDPM, IEEE Access 2024) | sinh ảnh viết tay từ LaTeX | +1,6–4,6 % trên 2016/2019 | quá đắt cho ngân sách → chỉ tham khảo |

Nhận xét quan trọng: độ lệch chuẩn giữa các seed khoảng **±0,4–0,8 điểm** (TAMER báo cáo). Với 1 seed mỗi cấu hình, chênh lệch < 1 điểm **không đủ kết luận**.

## 4. Đề xuất cải tiến (xếp theo lợi ích / chi phí GPU)

| # | Cải tiến | Chi phí suy luận | Chi phí GPU để kiểm chứng | Kỳ vọng |
|---|---|---|---|---|
| C1 | **Giải mã có ràng buộc cú pháp**: cấm `}` khi chưa mở, ép đóng ngoặc trước `<eos>`, `\frac` đủ 2 đối số, `^`/`_` phải theo sau `{` | ~0 | chỉ cần chạy eval (~0,3 USD/lần) | ~3 % dự đoán của CoMER có `{}` không cân → sửa trực tiếp một phần |
| C2 | **EMA trọng số** (decay ~0,999) + chọn checkpoint bằng AJS | 0 | đi kèm run chính | ổn định val, thường +0,3–1 |
| C3 | **Lịch LR cố định** (warmup ngắn, 0,08 → ×0,25 tại mốc cố định) thay cho plateau patience 20 | 0 | tiết kiệm 30–40 % epoch | cùng mức chính xác, rẻ hơn |
| C4 | **Head đếm ký hiệu kiểu CAN** trên encoder (loss phụ MSE) | 0 (bỏ khi suy luận) | đi kèm run chính | bổ trợ PF |
| C5 | Augmentation hình học/nét nhẹ: xoay ±5°, shear, elastic, dày/mảnh nét | 0 | đi kèm run chính | tăng độ bền (demo web nhạy nhiễu) |
| C6 | Encoder che vùng pad sau conv/BN (vấn đề phát hiện ở E0) | 0 | cần run riêng | chưa chắc → để sau |

Cập nhật 2026-12-10: người dùng **bỏ C1, C2**. **C4 không có tính mới**: lấy từ CAN (ECCV'22); CP-Former (J. Electronic Imaging, 2025) đã ghép đếm ký hiệu + mô hình vị trí trên nền CoMER và báo cáo rằng *chỉ riêng giám sát đếm không cải thiện ExpRate ổn định*; TAMER (AAAI'25) cũng dùng đếm làm loss phụ. → Đóng góp riêng nên được chọn **từ phân tích lỗi** (mục 11), không chọn trước.

## 5. Làm giàu dữ liệu "vừa phải"

- **Nguồn chính: MathWriting (Google, 2024)** – dataset có sẵn, dạng InkML (nét bút). Ảnh CROHME offline cũng được render từ nét bút (nét ~3,7 px, ký hiệu ~27 px), nên render MathWriting theo đúng thông số đó sẽ **cùng phong cách**.
- Lọc: chuẩn hoá token về đúng 110 token của `configs/dictionary.txt`, bỏ mẫu có token lạ, độ dài 3–100 token, kích thước ≤ 32e4 px.
- Lượng: **10–20K mẫu** (≈ 1–2× CROHME), ưu tiên mẫu chứa token yếu theo `docs/huong_dan_bo_sung_du_lieu.md`.
- Giữ nguyên tập 2014/2016/2019 làm val/test, không lẫn dữ liệu test.
- Chi phí: dữ liệu ×2 thì thời gian mỗi epoch ×2 → dùng **fine-tune ngắn** hoặc giữ tổng số bước cập nhật không đổi.
- Giấy phép MathWriting: CC BY-NC-SA 4.0 (dùng học thuật được).

## 6. Ngân sách 30 USD – ước tính chi phí

Giá Modal (cuối 2026, tính theo giây): L4 0,80 USD/h; A10 1,10; L40S 1,95; A100-40GB 2,10; H100 3,95. CPU 0,047 USD/core/h, RAM 0,008 USD/GiB/h, tính thêm.

| GPU (+4 core, 16 GiB) | USD/h | Giờ có được với 30 USD |
|---|---|---|
| L4 | ~1,12 | ~27 h |
| A10 | ~1,42 | ~21 h |
| A100-40GB | ~2,42 | ~12 h |

(`modal_app.py` hiện xin `cpu=8, memory=32768` → +0,63 USD/h không cần thiết.)

Ước tính thời gian (cần đo lại): PosFormer cũ 4,0–4,3 phút/epoch trên A10G; PosFormer theo mã gốc nặng hơn ~30 % (thêm PosDecoder) → ~5–5,5 phút/epoch → **130 epoch ≈ 11–12 h ≈ 16 USD trên A10**. Vì vậy **30 USD chỉ đủ cho đúng 1 lần train từ đầu**, cộng thêm vài lần fine-tune/eval.


## 7. Quyết định đã chốt (2026-12-10)

- **Không dùng lại** mã `src/` (CoMER) và `posFormer/` (PosFormer cũ), cũng không dùng checkpoint cũ của nhóm. PosFormer_v2 viết mới hoàn toàn; tính đúng được kiểm chứng bằng test **so khớp số học với mã chính thức** (`reference/PosFormer`) trên trọng số ngẫu nhiên.
- Dùng thêm **Kaggle T4 của người dùng** (miễn phí 30 h/tuần, có 2×T4) cho các run dài; Modal (~30 USD) cho đo tốc độ, thí nghiệm ngắn, chạy song song và đánh giá.
- **Ưu tiên tối đa ExpRate**, không bắt buộc tái tạo trung thành 100 %.
- IAC: mặc định theo **mã gốc** (vì mã gốc sinh ra kết quả của bài báo).

## 8. Kế hoạch theo giai đoạn

| Giai đoạn | Nội dung | Nơi chạy | Chi phí |
|---|---|---|---|
| P0 | Viết PosFormer_v2 mới: encoder, decoder + ARM + IAC, PosDecoder, nhãn position forest, beam search hai chiều (AJS) có KV-cache, train loop có resume. Test: nhãn PF khớp `label_make_muti.py` gốc trên toàn bộ caption; từng module khớp số học với module gốc; song song = tuần tự; resume giống từng bit | local CPU | 0 |
| P1 | Smoke test + **đo tốc độ**: Kaggle T4 (1 GPU / 2 GPU DDP) và Modal L4 / A10 / A100 (fp32 / bf16) → chọn cấu hình rẻ nhất tính theo USD/epoch | Kaggle + Modal | ~1 USD |
| P2 | Chuẩn bị dữ liệu MathWriting (render theo phong cách CROHME + lọc từ điển), đóng gói thành dataset Kaggle + Modal Volume | local | 0 |
| P3 | **B0 – PosFormer theo mã gốc**, train từ đầu → baseline của chính v2. **Do bạn của người dùng đang thực hiện**; v2 cần checkpoint + file dự đoán của B0 | (bạn cùng nhóm) | 0 |
| P4 | **M1 – PosFormer_v2** = B0 + các cải tiến đã chọn + dữ liệu bổ sung, train từ đầu | Kaggle (tuần sau) hoặc Modal | 0–16 USD |
| P5 | Ablation rẻ: dữ liệu bổ sung / augmentation bằng fine-tune ngắn từ B0 | Modal | 4–8 USD |
| P6 | Đánh giá cuối 2014/2016/2019 (AJS beam 10) + dự phòng preempt | Modal | 3–5 USD |

Ước tính thời gian trên T4 (số đo cũ của nhóm chỉ dùng làm mốc tốc độ): CoMER ~7 phút/epoch → PosFormer gốc ~9 phút/epoch → 130 epoch ≈ 20 h trên 1 T4, ≈ 11–12 h nếu chạy DDP trên 2 T4 (cần đo).

## 9. Thiết kế mã (đã viết, cập nhật 2026-12-10)

- Cấu hình YAML + **argparse** ghi đè: `python -m posformer_v2.train --config configs/posformer_v2.yaml [--epochs N] [--lr X] [--milestones 55 75] [--precision fp32|tf32|bf16|fp16] [--extra ../data/mathwriting_4k] [--set KHOÁ=GIÁ_TRỊ] [--resume auto|none|<ckpt>] [--init-from <ckpt>]`. Không có EMA (C2 đã bỏ).
- Cùng một CLI chạy được ở local, Kaggle (`scripts/kaggle/make_kernel.py` nhúng mã vào kernel) và Modal (`modal_app.py`: `cpu=4, memory=16384`, commit Volume sau mỗi epoch, `retries` để tự resume).
- Validation mỗi 2 epoch. `eval.ajs_start_epoch` cho phép dùng greedy trước một epoch nhất định rồi AJS beam 10 (chọn `best.pt`). M1 dùng 20.

## 10. Câu hỏi còn mở

1. Cần file dự đoán theo từng mẫu (`*_predictions.csv`: tên ảnh, nhãn, dự đoán) để phân tích lỗi đầy đủ (mục 11).
2. Chọn đóng góp riêng sau khi có phân tích lỗi.

## 11. Phân tích lỗi (từ số liệu tổng hợp có trong repo)

Nguồn: CoMER E4 (`docs/nhat_ky.md`, báo cáo `.docx`), 3.332 mẫu test 2014+2016+2019, **1.309 mẫu sai**. File dự đoán từng mẫu nằm trong `outputs/` (gitignore) nên **chưa phân loại được** thay thế / thiếu / thừa / lỗi cấu trúc.

**a) Theo số token sai (edit distance)** — tính từ ExpRate và ≤1/≤2/≤3:

| Số token sai | Số mẫu | % trong mẫu sai |
|---|---|---|
| 1 | 533 | 40,7 % |
| 2 | 217 | 16,6 % |
| 3 | 136 | 10,4 % |
| > 3 | 423 | 32,3 % |

→ 41 % mẫu sai chỉ lệch đúng **1 token** (gần đúng); 1/3 sai nặng (> 3 token).

**b) Theo độ dài nhãn:**

| Độ dài | Số mẫu sai | % trong mẫu sai | ExpRate |
|---|---|---|---|
| ≤ 10 | 313 | 23,9 % | 73–77 % |
| 11–20 | 395 | 30,2 % | 57–65 % |
| 21–50 | 523 | **40,0 %** | 41–49 % |
| > 50 | 78 | 6,0 % | 8–10 % |

**c) Lỗi cú pháp chắc chắn:** dự đoán có `{}` không cân: 104 mẫu (≈ 8 % mẫu sai).

**d) Theo token** (`docs/huong_dan_bo_sung_du_lieu.md`): tỉ lệ sai cao nhất ở `o` 82,5 %, `\}` 79,3 %, `\{` 75,9 %, `\prime` 73 %, `P` 62,5 %, `l` 57,1 %, `X` 53,3 %, `S` 52,3 %, `V` 51,1 %, `\sigma` 50 %; cặp hay nhầm: `X↔x`, `c↔C`, `P↔p`, `Y↔y`, `o→0`, `z→2`, `|→1`, `r→\gamma`, `n→m`, `\ldots→\cdots`, `]→)`, `.→,` — chủ yếu **hoa/thường và ký hiệu giống hình**.

**Giả thuyết cần kiểm chứng khi có file dự đoán:** nhóm "sai 1 token" chủ yếu là **thay thế ký hiệu giống nhau** (đếm ký hiệu không giúp được); nhóm "sai > 3 token" tập trung ở biểu thức dài 21–50 token và là lỗi **cấu trúc / bỏ sót** (đây là chỗ PF, đếm ký hiệu, dữ liệu bổ sung có thể giúp).

## 12. Cân đối dữ liệu bổ sung và augmentation

- **Augmentation online** (biến đổi ngẫu nhiên mỗi lần nạp ảnh, như scale aug hiện có) **không tăng số mẫu/epoch** nên không tăng thời gian mỗi epoch; nhưng dữ liệu "khó" hơn có thể cần thêm epoch để hội tụ. **Đã chốt với người dùng:** mỗi epoch, mỗi ảnh có xác suất 30% bị xoay ngẫu nhiên ±10° kèm Gaussian blur nhẹ (sigma 0,3–1,0), ngẫu nhiên lại mỗi epoch (RNG theo seed / epoch / batch). Scale aug 0,7–1,4 của mã gốc giữ nguyên; không đổi độ dày nét.
- **MathWriting** tăng số mẫu/epoch → tăng thời gian tỉ lệ thuận. Đề xuất **giữ tổng số bước cập nhật cố định** (≈ ngân sách 130 epoch CROHME) và trộn ít: **2–4K mẫu** (≈ 25–45 % CROHME), ưu tiên mẫu chứa token yếu.
- Bằng chứng sẵn có (pipeline cũ, chỉ tham khảo): fine-tune CoMER với 1.145 mẫu bổ sung (×2) → lỗi trên 23 token mục tiêu giảm 24,5 %, CROHME 2019 +1,4 điểm, nhưng 2014 −1,1 điểm → lệch phân phối, cần render đúng phong cách CROHME và trộn có kiểm soát.

## 13. Code PosFormer của nhóm (commit `1a87c17`) so với mã gốc

| Hạng mục | Code nhóm (mới nhất) | Mã gốc |
|---|---|---|
| Train 2 chiều | **Có** từ trước (`build_targets` tạo L2R + R2L) | Có |
| Beam search | trước: chỉ L2R; nay đã sửa thành AJS 2 chiều | AJS 2 chiều |
| Nhánh PF | dùng **chung** các lớp decoder với nhánh ký hiệu | `PosDecoder` **riêng** (3 lớp + ARM riêng) |
| Trọng số loss | λ1 = λ2 = 1 | (1 + 0,25 + 0,25) / 1,5 |
| IAC | che `^ _ { } \limits`, theo token đầu ra | che `{ ^ _`, theo token đầu vào |
| Số mức lồng | 3 | 5 lớp (0–4) |
| Gom batch | ≤ 16 ảnh, ≤ 640K px, clip grad 1.0, bf16 | ≤ 8 ảnh, ≤ 320K px, không clip, fp32 |
| Chọn checkpoint | greedy | AJS beam 10 |

## 14. Tăng số lớp / số tham số? (2026-12-10)

- Bằng chứng trong chính log của nhóm: CoMER cuối train có train loss 0,015 nhưng val loss tăng từ 0,345 lên 0,37 sau epoch 117; PosFormer cũ train loss 0,029 → mô hình 6,4M tham số **đã thừa sức học thuộc 8,8K ảnh**. Nút thắt là **dữ liệu / tổng quát hoá**, không phải dung lượng mô hình.
- Tài liệu: các bài trên CROHME (BTTR, CoMER, PosFormer, TAMER, ICAL) đều giữ d_model 256, 3 lớp decoder; tăng kích thước chỉ thấy lợi khi có dữ liệu lớn (TexTeller: data lớn + model lớn). Ding et al. (ICDAR'21) có lợi từ decoder xếp chồng nhưng là trên nền RNN.
- Chi phí: DenseNet encoder chiếm phần lớn tính toán; tăng encoder → mỗi epoch chậm hơn rõ; tăng decoder rẻ hơn nhưng PosFormer gốc đã có 2 decoder lúc train.
- Kết luận: **chưa tăng** trong run chính. Nếu sau khi thêm dữ liệu mà train loss vẫn thấp xa val loss thì không tăng; nếu cả hai cùng cao (underfit) mới thử tăng nhẹ decoder 3 → 4 lớp, như một thí nghiệm riêng.

## 15. Kế hoạch đã điều chỉnh (người dùng đề xuất, 2026-12-10)

Bạn cùng nhóm không chạy được baseline bằng repo chính thức → v2 tự lo.

1. **P0 – viết code v2** (local, chưa tốn GPU): theo mã gốc + test khớp số học.
2. **Dữ liệu +4K mẫu** (P2):
   - Nguồn: **MathWriting**, render **từ nét InkML** bằng chính quy trình giống CROHME (ảnh CROHME offline cũng render từ nét bút): nét ~3,7 px, ký hiệu ~27 px, trắng trên đen, lề ~12 px. Không dùng ảnh PNG render sẵn trên HuggingFace; không dùng HME100K (ảnh chụp, khác phân phối); không dùng CROHME 2023 cho tới khi xác minh nó không chứa tập test 2014/2016/2019.
   - Chuẩn hoá nhãn về đúng định dạng CROHME (token cách nhau, `^`/`_` luôn có `{ }`, chỉ 110 token) để nhãn position forest đúng.
   - Chọn mẫu theo **thống kê trên tập train** (token hiếm, cặp dễ nhầm hoa/thường) và **ưu tiên độ dài 11–50 token** (nhóm chiếm 70 % lỗi), tránh chọn theo lỗi trên tập test 2016/2019.
3. **Train M1** = PosFormer theo mã gốc + 4K mẫu + augmentation nhẹ. Nếu đủ quota, chạy song song **B0** (không thêm dữ liệu) trên Kaggle làm baseline.
4. **Checkpoint**: mỗi epoch ghi `last.pt` (đủ để resume: model, optimizer, scheduler, epoch, RNG, cấu hình, danh sách dữ liệu) + `best.pt` (theo AJS beam 10 trên 2014) + bản chụp mỗi 20 epoch. Tải về máy sau mỗi lần validation (Modal volume thuộc tài khoản; hết credit có thể không tải được) → giữ dư ~2 USD.
5. **Đổi tài khoản / chuyển Kaggle**: resume từ `last.pt` (không phải `best.pt`); lịch LR theo epoch cố định nên không phụ thuộc phần cứng.
6. **Ngày mai**: phân tích lỗi trên file dự đoán → bổ sung dữ liệu nhắm đúng lỗi → **fine-tune** từ checkpoint (ghi rõ là giai đoạn 2). Phân tích lỗi nên làm trên **CROHME 2014 (val)**; 2016/2019 giữ làm test độc lập.

Ước tính thời gian (12,8K mẫu ≈ 1,45× CROHME): A100 bf16 ~3–4,5 phút/epoch; T4 ~13 phút/epoch. Giữ tổng số bước ≈ 130 epoch CROHME → ~90 epoch trên dữ liệu đã trộn.

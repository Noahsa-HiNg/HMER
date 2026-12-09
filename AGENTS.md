# AGENTS.md – Đề tài: Nhận dạng biểu thức toán học viết tay (HMER) bằng CoMER, train từ đầu

> AI Agent (Claude, Gemini, Codex, ...): hãy đọc hết file này trước khi viết bất kỳ dòng code nào, và tuân thủ mục "Cách làm việc" ở cuối.

---

## 1. Bối cảnh và mục tiêu

- **Môn học:** Học máy (Machine Learning), Đại học Bách Khoa – Đại học Đà Nẵng.
- **Bài toán:** Handwritten Mathematical Expression Recognition (HMER) – nhận dạng biểu thức toán học viết tay.
  - **Đầu vào:** ảnh xám (grayscale) của một công thức toán viết tay.
  - **Đầu ra:** chuỗi token LaTeX, ví dụ ảnh "√48" → `\sqrt { 4 8 }`.
- **Kiến trúc chính:** CoMER (ECCV 2022) = DenseNet encoder (CNN) + Transformer decoder + coverage attention (ARM). Không có RNN.
- **Yêu cầu bắt buộc của môn học:**
  1. **Train model từ đầu** (random init). KHÔNG dùng pretrained weights dưới bất kỳ hình thức nào (kể cả ImageNet cho DenseNet).
  2. Được phép phát triển, cải tiến kiến trúc.
  3. Dùng dataset có sẵn (không tự thu thập).
- **Mục tiêu kết quả:** tái tạo được kết quả gần với paper (ExpRate CROHME 2014 khoảng 55–59%), sau đó thử ít nhất một cải tiến kiến trúc và làm ablation.

### Tài liệu tham khảo
- CoMER paper: https://arxiv.org/abs/2207.04410
- CoMER code chính thức (tham khảo, đã archive, dùng PyTorch 1.8 cũ): https://github.com/Green-Wood/CoMER
- BTTR paper (model nền của CoMER): https://arxiv.org/abs/2105.02412
- BTTR code: https://github.com/Green-Wood/BTTR
- MathWriting dataset (giai đoạn mở rộng): https://github.com/google-research/google-research/tree/master/mathwriting

**Nguyên tắc:** viết lại code bằng PyTorch hiện đại (2.x), sạch và dễ đọc. Dùng repo chính thức làm **tài liệu tham chiếu** để đối chiếu chi tiết, không copy nguyên repo (repo cũ khó chạy trên môi trường hiện tại).

---

## 2. Môi trường và ràng buộc phần cứng

- **GPU:** Sử dụng **NVIDIA A100 trên Modal** (`POSFORMER_GPU=A100` mặc định trong `posFormer/modal_app.py`). *(Các thực nghiệm CoMER trước đó từng chạy trên Kaggle T4 16GB với giới hạn phiên 12 giờ).*
- **Yêu cầu vận hành trên GPU cloud (Modal / Kaggle):** bắt buộc:
  - Lưu checkpoint định kỳ (mỗi N epoch và checkpoint tốt nhất theo validation).
  - **Resume training** được từ checkpoint (model, optimizer, scheduler, epoch, RNG state).
  - Hỗ trợ **mixed precision (AMP)** để tiết kiệm bộ nhớ và tăng tốc.
- **Python 3.10+, PyTorch 2.x.** Có thể dùng PyTorch Lightning, nhưng ưu tiên PyTorch thuần với vòng lặp train tự viết để dễ hiểu và dễ debug.
- **Reproducibility:** cố định seed (python, numpy, torch), log đầy đủ config của mỗi lần chạy.

---

## 3. Dữ liệu

### 3.1 Dataset chính: CROHME (offline, ảnh)
- Nguồn: file `data.zip` trong repo CoMER/BTTR (ảnh CROHME offline đã xử lý sẵn).
- Phân chia chuẩn:
  - **Train:** CROHME train, 8.836 mẫu.
  - **Validation (chọn model):** CROHME 2014 test, 986 mẫu.
  - **Test:** CROHME 2016 (1.147 mẫu) và CROHME 2019 (1.199 mẫu).
- **Việc cần làm đầu tiên:** giải nén và **khảo sát định dạng thực tế** (ảnh lưu dạng file hay pickle, file nhãn tên gì, phân tách bằng gì, từ điển token nằm ở đâu). Không đoán định dạng; in ra vài mẫu để kiểm tra, rồi mới viết Dataset.
- **Vocabulary:** khoảng 110 token LaTeX (từ file dictionary đi kèm) + các token đặc biệt `<pad>`, `<sos>`, `<eos>`. Nhãn đã được tokenize sẵn, các token cách nhau bởi dấu cách.

### 3.2 Tiền xử lý và augmentation
- Ảnh xám, chuẩn hóa về [0, 1]. Kiểm tra xem ảnh là nét trắng trên nền đen hay ngược lại, và giữ nhất quán.
- **Scale augmentation** (theo paper): khi train, resize ảnh với hệ số ngẫu nhiên trong [0.7, 1.4].
- Giới hạn kích thước ảnh (ví dụ diện tích tối đa và chiều cao/rộng tối đa) để tránh tràn bộ nhớ; ghi rõ ngưỡng trong config.
- **Batching theo kích thước:** ảnh có kích thước rất khác nhau. Sắp xếp/gom các ảnh có kích thước gần nhau vào cùng batch, pad về kích thước lớn nhất trong batch, và tạo **image mask** đánh dấu vùng pad.
- Có thể đề xuất thêm augmentation (xoay nhẹ, elastic distortion, thay đổi độ dày nét) nhưng **chỉ bật sau khi đã tái tạo được baseline**, và phải là một thí nghiệm riêng.

### 3.3 Dataset mở rộng (giai đoạn sau, KHÔNG làm ngay)
- MathWriting (230k mẫu viết tay thật + 400k tổng hợp), định dạng InkML (nét bút) → phải **render thành ảnh** cùng phong cách với CROHME.
- Cần chuẩn hóa token LaTeX của MathWriting về cùng vocabulary với CROHME (xử lý token ngoài từ điển).
- Mục tiêu: thí nghiệm "thêm dữ liệu có giúp CoMER không".

---

## 4. Đặc tả kiến trúc

### 4.1 Tổng quan
```
Ảnh xám [B, 1, H, W]
  → DenseNet encoder → feature map [B, C, H', W']   (H' ≈ H/16, W' ≈ W/16)
  → Conv 1×1 → [B, 256, H', W']
  → + 2D image positional encoding
  → flatten → [B, H'·W', 256]  (memory: key/value cho cross-attention)
  → kèm memory mask từ image mask (downsample tương ứng)

Token LaTeX (shifted right) → embedding (256) + 1D positional encoding
  → Transformer decoder × 3 lớp:
       masked self-attention → cross-attention có ARM → FFN
  → Linear → softmax trên vocabulary
```

### 4.2 DenseNet encoder (theo paper)
- 3 dense block, mỗi block **16 lớp bottleneck** (BN → ReLU → Conv 1×1 → BN → ReLU → Conv 3×3).
- **Growth rate k = 24**.
- Transition layer giữa các block với **compression θ = 0.5** (BN → ReLU → Conv 1×1 → AvgPool 2×2).
- **Dropout 0.2** trong encoder.
- Phần stem (conv đầu + pooling) và số kênh đầu ra cuối cùng: **đối chiếu với code chính thức** để khớp (tổng hệ số downsample là 16).
- Cuối encoder: Conv 1×1 chiếu về d_model = 256.

### 4.3 Positional encoding
- **Ảnh (2D):** với mỗi ô (x, y) trên feature map, chuẩn hóa tọa độ theo chiều rộng/chiều cao **thực** (không tính vùng pad) của từng ảnh. Mã hóa sin/cos 1D cho trục x với 128 chiều, cho trục y với 128 chiều, rồi nối lại thành 256 chiều.
- **Token (1D):** sin/cos chuẩn như Transformer gốc.

### 4.4 Transformer decoder
- **3 lớp, d_model = 256, 8 head, FFN = 1024, dropout 0.3.**
- Causal mask cho self-attention, padding mask cho token, memory mask cho vùng pad của ảnh.
- Cross-attention phải được **viết tay** (không dùng `nn.MultiheadAttention`), vì cần can thiệp vào logit trước softmax để gắn ARM.

### 4.5 ARM – Attention Refinement Module (đóng góp chính của CoMER)
Gắn vào **cross-attention**, giữa bước tính logit và softmax:

1. Logit thô: `E = Q·Kᵀ / sqrt(d_k)`, shape `[B, h, T, L]` với `L = H'·W'`.
2. Attention chưa tinh chỉnh: `A = softmax(E)` (có áp memory mask).
3. **Coverage** = tổng attention của các bước TRƯỚC (exclusive cumsum theo trục thời gian T):
   `C = cumsum(A, dim=T) - A`
   → tính một lần cho mọi bước, **giữ được tính song song khi train**.
4. Reshape `C` thành bản đồ 2D `[B·T, h_in, H', W']`.
5. `R = BatchNorm( Linear_{d_c→h}( ReLU( Conv_{k×k}(C) ) ) )` với **kernel k_c = 5, d_c = 32**.
   Reshape `R` về `[B, h, T, L]`.
6. **Logit tinh chỉnh:** `Ê = E − R`; `Â = softmax(Ê)` (áp lại memory mask).
7. Output attention = `Â · V`.

**Ba biến thể coverage** (đặt bằng config):
| Biến thể | Đầu vào coverage ở lớp j | Số kênh h_in |
|---|---|---|
| Self | `A^(j)`: attention chưa tinh chỉnh của chính lớp j | h |
| Cross | `Â^(j−1)`: attention đã tinh chỉnh của lớp trước | h |
| **Fusion** (mặc định, tốt nhất) | concat `[A^(j); Â^(j−1)]` theo trục head | 2h |

- ARM **bắt đầu từ lớp decoder thứ 2** và **chia sẻ trọng số giữa các lớp**.
- Khi tắt cả self và cross coverage → model phải trở thành **đúng BTTR** (baseline).
- Cẩn thận với vùng pad của ảnh: coverage và conv không được làm "rò" giá trị vào vùng pad; masking phải đúng ở cả hai lần softmax.
- Khi **suy luận tuần tự** (từng token), coverage phải được tính tương đương với lúc train (ví dụ lưu lại attention của các bước trước). Viết test so sánh hai cách.

### 4.6 Huấn luyện hai chiều (từ BTTR)
- Mỗi mẫu tạo hai chuỗi đích:
  - L2R: `<sos> y1 y2 ... yn <eos>`
  - R2L: `<eos> yn ... y2 y1 <sos>`
- **Cùng một decoder, cùng trọng số.** Mỗi ảnh xuất hiện 2 lần trong batch (một lần mỗi chiều). Loss = cross-entropy tổng của cả hai chiều (bỏ qua `<pad>`).

### 4.7 Suy luận: approximate joint search
1. Beam search theo L2R và theo R2L (beam size mặc định 10, max length khoảng 200).
2. Với mỗi ứng viên, tính log-probability theo chiều còn lại bằng teacher forcing.
3. Kết hợp điểm hai chiều (có chuẩn hóa theo độ dài), chọn ứng viên tốt nhất.
4. Đối chiếu chi tiết với code chính thức (cách chuẩn hóa độ dài, hệ số).

### 4.8 Huấn luyện
- **Optimizer:** SGD, lr = 0.08, momentum = 0.9, weight decay = 1e-4 (theo paper).
- **Số epoch, batch size, lịch learning rate:** paper không ghi trong phần chính → **đọc `config.yaml` của repo chính thức** và dùng làm mặc định. Nếu batch nhỏ hơn bản gốc do bộ nhớ, dùng gradient accumulation và ghi chú lại.
- Chọn checkpoint tốt nhất theo **ExpRate trên CROHME 2014**.

---

## 5. Đánh giá

- **ExpRate:** tỉ lệ biểu thức dự đoán khớp hoàn toàn với nhãn (so sánh chuỗi token).
- **≤1, ≤2, ≤3 lỗi:** tỉ lệ mẫu có edit distance (theo token) ≤ 1, 2, 3.
- **CER / token error rate** (bổ sung).
- **Tỉ lệ LaTeX sai cú pháp** (ngoặc `{}` không cân) – dùng cho phân tích.
- **Phân tích theo độ dài công thức** (ví dụ các nhóm ≤10, 11–20, 21–50, >50 token) để tái hiện phân tích của paper.
- Báo cáo kết quả trên CROHME 2014 / 2016 / 2019.

### Kết quả tham chiếu từ paper (ExpRate %)
| Model | CROHME 14 | CROHME 16 | CROHME 19 |
|---|---|---|---|
| BTTR (có scale aug) | 55.17 | 56.58 | 59.55 |
| CoMER (Self) – CROHME 14 | 57.51 | – | – |
| CoMER (Cross) – CROHME 14 | 58.11 | – | – |
| CoMER (Fusion) | 59.33 | 59.81 | 62.97 |

---

## 6. Kế hoạch thí nghiệm

| # | Thí nghiệm | Mục đích |
|---|---|---|
| E0 | Overfit 1 batch nhỏ (~32 mẫu) | Kiểm tra pipeline: loss phải về gần 0, dự đoán đúng 100% |
| E1 | BTTR (tắt ARM) | Baseline Transformer |
| E2 | CoMER Self | Ablation |
| E3 | CoMER Cross | Ablation |
| E4 | **CoMER Fusion** | Model chính |
| E5 (tùy chọn) | DWAP (DenseNet + GRU + coverage) | Baseline RNN để so sánh Transformer vs RNN |
| E6+ | Cải tiến kiến trúc (sẽ chọn sau) | Đóng góp riêng của đề tài |

Ứng viên cho cải tiến (chưa làm, chỉ để thiết kế code dễ mở rộng):
- Counting module (ý tưởng từ CAN, ECCV 2022) làm loss phụ.
- Decoding có ràng buộc cú pháp LaTeX (cân ngoặc, đủ đối số cho `\frac`).
- Thêm dữ liệu MathWriting.
- Thay hoặc bổ sung encoder (thêm vài lớp Transformer encoder sau DenseNet).

Mỗi thí nghiệm **chỉ thay đổi một yếu tố** so với thí nghiệm đối chứng.

---

## 7. Cấu trúc dự án mong muốn

```
hmer-comer/
├── AGENTS.md
├── README.md                 # hướng dẫn cài đặt, train, đánh giá
├── requirements.txt
├── configs/
│   ├── bttr.yaml
│   ├── comer_self.yaml
│   ├── comer_cross.yaml
│   └── comer_fusion.yaml
├── data/                     # (gitignore) dữ liệu giải nén
├── src/
│   ├── data/
│   │   ├── vocab.py          # đọc dictionary, encode/decode token
│   │   ├── dataset.py        # Dataset CROHME
│   │   ├── transforms.py     # scale augmentation, chuẩn hóa
│   │   └── collate.py        # gom batch theo kích thước, pad, tạo mask
│   ├── models/
│   │   ├── densenet.py
│   │   ├── pos_enc.py        # 1D và 2D positional encoding
│   │   ├── arm.py            # Attention Refinement Module
│   │   ├── attention.py      # cross-attention viết tay có ARM
│   │   ├── decoder.py
│   │   └── comer.py          # ghép encoder + decoder
│   ├── decoding/
│   │   └── beam_search.py    # beam search + approximate joint search
│   ├── metrics.py            # ExpRate, ≤k lỗi, CER, phân tích theo độ dài
│   ├── train.py              # vòng lặp train, AMP, checkpoint, resume
│   └── evaluate.py           # đánh giá trên CROHME 14/16/19
├── tests/                    # pytest
├── notebooks/
│   └── kaggle_train.ipynb    # notebook chạy trên Kaggle
└── outputs/                  # (gitignore) checkpoint, log, kết quả
```

Mọi siêu tham số nằm trong file YAML, không hard-code.

---

## 8. Kiểm thử bắt buộc (tests/)

1. **Shape:** đầu ra của encoder, decoder, ARM đúng shape với batch có ảnh kích thước khác nhau.
2. **Causal mask:** thay đổi token ở vị trí t không làm thay đổi output ở các vị trí < t.
3. **Exclusive cumsum:** coverage ở bước đầu tiên bằng 0; coverage ở bước t bằng tổng attention các bước 0..t−1.
4. **Tắt ARM = BTTR:** khi tắt self và cross coverage, output cross-attention trùng với attention thông thường.
5. **Train song song vs suy luận tuần tự:** với cùng chuỗi đầu vào, logit tính theo kiểu song song (teacher forcing) khớp với logit tính tuần tự từng bước (sai số nhỏ), **bao gồm cả ARM**.
6. **Masking:** attention trên vùng pad của ảnh luôn bằng 0.
7. **Hai chiều:** chuỗi R2L được tạo đúng từ chuỗi L2R.
8. **Metric:** ExpRate và edit distance đúng trên vài ví dụ tự tạo.

---

## 9. Logging và báo cáo

- Log mỗi epoch: train loss, val loss, val ExpRate, learning rate, thời gian; lưu ra CSV và TensorBoard (hoặc W&B nếu được cấu hình).
- Lưu dự đoán trên tập test ra file (tên ảnh, nhãn, dự đoán, đúng/sai) để phân tích lỗi.
- Script vẽ biểu đồ: đường loss, ExpRate theo epoch, ExpRate theo độ dài công thức, so sánh các biến thể.
- Script trực quan hóa attention map (có và không có ARM) trên vài ảnh mẫu, phục vụ báo cáo.

---

## 10. Cách làm việc (dành cho AI Agent)

1. **Làm theo từng mốc, không viết toàn bộ một lần.** Thứ tự:
   1. Khảo sát dữ liệu → báo cáo định dạng và thống kê (số mẫu, phân bố kích thước ảnh, độ dài chuỗi, vocabulary).
   2. Data pipeline + test.
   3. Encoder + positional encoding + decoder (chưa có ARM) = BTTR + test.
   4. Vòng lặp train + E0 (overfit 1 batch).
   5. Beam search + approximate joint search + metric.
   6. ARM (self/cross/fusion) + test.
   7. Notebook Kaggle + hướng dẫn chạy E1–E4.
2. **Sau mỗi mốc:** tóm tắt đã làm gì, chạy test, nêu rõ điểm nào chưa chắc chắn, rồi chờ tôi xác nhận trước khi sang mốc tiếp.
3. **Khi đặc tả trong file này không rõ hoặc mâu thuẫn với paper/code chính thức:** đọc paper và code chính thức để đối chiếu, nêu rõ chênh lệch và hỏi tôi trước khi quyết định. Không tự bịa siêu tham số.
4. **Tuyệt đối không dùng pretrained weights.**
5. Code có type hints, docstring ngắn gọn; **comment giải thích bằng tiếng Việt** ở những chỗ quan trọng (ARM, cumsum, masking, huấn luyện hai chiều, joint search) để tôi dùng cho báo cáo.
6. Ghi chú shape tensor bên cạnh các phép biến đổi quan trọng, ví dụ `# [B, h, T, L]`.
7. Trả lời và giải thích bằng **tiếng Việt**; thuật ngữ kỹ thuật giữ nguyên tiếng Anh.

---

## Ghi chú môi trường local
- Dự án nằm trực tiếp tại thư mục gốc này (không có thư mục con `hmer-comer/`).
- `reference/CoMER`, `reference/BTTR`: bản clone repo chính thức, chỉ để đối chiếu (gitignore).
- Dữ liệu đã giải nén: `data/crohme/{train,2014,2016,2019}/{caption.txt,img/*.bmp,symLg/*.lg}`. Từ điển: `configs/dictionary.txt` (copy nguyên từ `reference/CoMER/comer/datamodule/dictionary.txt`).
- Venv: `.venv` (Python 3.12, tạo bằng `uv`, torch CPU). Máy local không có GPU → chỉ viết code + chạy test; **train GPU thực hiện trên Modal (NVIDIA A100)** qua `posFormer/modal_app.py` (mặc định `POSFORMER_GPU="A100"`), bên cạnh pipeline Kaggle trước đó (`scripts/kaggle/`).
- Chạy test: `.venv/bin/python -m pytest -q`.
- Kaggle: dataset private `noahsatrysomething/crohme-comer` (data.zip, Kaggle tự giải nén thành `data/...`). Chạy: `python scripts/kaggle/make_kernel.py --slug <slug> --title <t> --cmd "python -m src.train ... --out {OUT}/<run>" --build-dir <dir>` rồi `kaggle kernels push -p <dir> --accelerator NvidiaTeslaT4` (T4 ×2; P100 đã ngừng). Code `src/`+`configs/` được nhúng vào `run.py`; output ở `/kaggle/working/outputs`, lấy về bằng `kaggle kernels output <user>/<slug> -p <dir>`.
- Khảo sát dữ liệu: `scripts/survey_data.py`.
- Web demo: `.venv/bin/python -m app.web [--ckpt ...] [--share]` (Gradio, http://localhost:7860); suy luận + tiền xử lý ảnh người dùng ở `src/inference.py`. Checkpoint tốt nhất E4: `outputs/best/e4_fusion_ep121_exprate61.46.pt` (ExpRate 61,46 / 59,37 / 61,38 % trên 2014/16/19).
- **Nhật ký thực nghiệm: `docs/nhat_ky.md`** — sau mỗi mốc / mỗi lần chạy, ghi lại đã làm gì, test nào, kết quả (số liệu thật) và nhận xét, để người dùng dùng cho báo cáo.
- Đánh giá checkpoint: `python -m src.evaluate --ckpt <ckpt> --out <dir>`; validation khi train dùng `eval.decode: ajs` (approximate joint search, đã test trùng code gốc).

### Quyết định đã chốt với người dùng (Mốc 1)
- Train dùng 8.834 mẫu thực có (không phải 8.836). Giữ từ điển 113 token của CoMER (`\Pi` không có ở train).
- Train: lọc như CoMER (H*W gốc > 32e4 hoặc nhãn > 200 token → bỏ 2 ảnh). Đánh giá: giữ đủ mẫu (CROHME 2014 = 986; báo cáo thêm số trên 985 mẫu để so với CoMER, vốn bỏ `505_em_51`).
- Gom batch giống CoMER: sort theo diện tích, batch ≤ 8 ảnh (eval ≤ 4) và (diện tích lớn nhất × số ảnh) ≤ 32e4; batch cố định, chỉ xáo thứ tự mỗi epoch.
- Loss (Mốc 3, theo yêu cầu "tính theo bài báo"): CoMER §4.1 dẫn về BTTR Eq. 14, L = 1/(2ZL) Σ_z Σ_j (L→ + L←) → cross-entropy **trung bình** trên mọi vị trí token không phải pad của cả hai chiều (trùng `ce_loss` của code gốc). Cài ở `src/losses.py`.
- Kiến trúc theo code chính thức (đã test khớp số học, sai số ~1e-6, cùng 6.375.937 tham số): DenseNet dùng Conv→BN→ReLU (code) thay vì BN→ReLU→Conv (paper mô tả).
- Mốc 4 (đo trên Kaggle T4): `cudnn_benchmark` PHẢI tắt (ảnh đổi kích thước mỗi batch → 48 phút/epoch thay vì 12) và AMP fp16 CHẬM hơn fp32 (486 vs 223 ms/batch) → mặc định `amp: false`; fp32 ≈ 5,6 phút/epoch trên 1 T4. Checkpoint gốc `epoch=151-step=57151` ⇒ 376 bước/epoch, khớp với ta (grad_accum 4).
- E0: pipeline đúng — đánh giá đúng điều kiện train (cùng batch, BN batch-stats) đạt 32/32; eval mode + batch khác chỉ 27/32 vì mô hình "học tủ" theo vùng pad (pad lan vào đặc trưng qua conv/BN của encoder, giống code gốc). SGD lr 0.08 seed 7 kẹt plateau trên 32 mẫu (seed 8 / Adam thì không). Ứng viên cải tiến: encoder che vùng pad sau mỗi conv/BN.
- Lịch train theo `config.yaml` gốc: 300 epoch, val mỗi 2 epoch, SGD lr 0.08 / momentum 0.9 / wd 1e-4, ReduceLROnPlateau(max, factor 0.25, patience 20 epoch) theo val ExpRate; gốc là 8/GPU × 4 GPU → 1 GPU dùng batch 8 + gradient accumulation 4.

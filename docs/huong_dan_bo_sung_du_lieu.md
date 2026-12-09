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

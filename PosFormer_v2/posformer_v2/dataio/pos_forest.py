"""Nhãn Position Forest – viết lại `datamodule/label_make_muti.py` của mã gốc.

Mỗi token nhận một "đường đi" (list cờ) từ gốc tới nó trong cây cấu trúc:
  0 = pad, 1 = sos, 2 = eos, 3 = M (cùng mức / ký hiệu cấu trúc), 4 = L, 5 = R.
- nội dung `^ { ... }`   : thêm cờ 4 rồi đệ quy vào trong;
- nội dung `_ { ... }`   : thêm cờ 5;
- `\\frac { tử } { mẫu }` : tử 4, mẫu 5;
- `\\sqrt [ chỉ số ] { lõi }`: chỉ số 4, lõi 5; `\\sqrt { lõi }`: lõi 5;
- token thường và các token cấu trúc (`^ _ { } [ ] \\frac \\sqrt`) nhận 3 ở mức của nó
  (mã gốc đặt `special=True`).
Vì vậy độ dài đường đi − 1 = độ sâu lồng (layer), phần tử áp chót = vị trí tương đối.

Mã gốc dùng id cứng (82 `^`, 83 `_`, 53 `\\frac`, 74 `\\sqrt`, 42 `[`, 81 `]`, 110 `{`,
112 `}`); ở đây tra theo token để không phụ thuộc thứ tự từ điển (test kiểm tra trùng).
"""
from __future__ import annotations

from .vocab import Vocab

FLAG_PAD, FLAG_SOS, FLAG_EOS, FLAG_M, FLAG_L, FLAG_R = 0, 1, 2, 3, 4, 5
PF_DIM = 5        # số phần tử đầu vào PosDecoder (đường đi cắt/đệm về 5)
NUM_LAYER_CLS = 5  # độ sâu 0..4
NUM_POS_CLS = 6    # cờ 0..5


class PosForest:
    def __init__(self, vocab: Vocab) -> None:
        self.pad, self.sos, self.eos = vocab.PAD_IDX, vocab.SOS_IDX, vocab.EOS_IDX
        self.sup = vocab.id("^")
        self.sub = vocab.id("_")
        self.frac = vocab.id("\\frac")
        self.sqrt = vocab.id("\\sqrt")
        self.lsq = vocab.id("[")
        self.rsq = vocab.id("]")
        self.lb = vocab.id("{")
        self.rb = vocab.id("}")

    # ------------------------------------------------------------------ core
    @staticmethod
    def _match(ids: list[int], start: int, end: int, open_id: int, close_id: int) -> int:
        """Vị trí ngoặc đóng khớp với ngoặc mở tại `start` (giống find_end_* của mã gốc).

        Mã gốc trả 0 khi không tìm thấy (có thể lặp vô hạn); ở đây báo lỗi luôn.
        """
        count = 1
        i = start + 1
        while count > 0 and i < end:
            if ids[i] == open_id:
                count += 1
            elif ids[i] == close_id:
                count -= 1
            i += 1
        if count != 0:
            raise ValueError("ngoặc không cân trong nhãn")
        return i - 1

    def _helper(self, ids: list[int], start: int, end: int, res: list[list[int]]) -> None:
        """Duyệt các token trong (start, end) – chép đúng thứ tự gán cờ của `helper` gốc."""
        i = start + 1
        while i < end:
            t = ids[i]
            if t == self.sup or t == self.sub:
                end1 = self._match(ids, i + 1, end, self.lb, self.rb)
                res[i].append(FLAG_M)
                res[i + 1].append(FLAG_M)
                res[end1].append(FLAG_M)
                flag = FLAG_L if t == self.sup else FLAG_R
                for j in range(i + 2, end1):
                    res[j].append(flag)
                self._helper(ids, i + 1, end1, res)
                i = end1 + 1
            elif t == self.frac:
                res[i].append(FLAG_M)
                end1 = self._match(ids, i + 1, end, self.lb, self.rb)
                for j in range(i + 2, end1):
                    res[j].append(FLAG_L)
                end2 = self._match(ids, end1 + 1, end, self.lb, self.rb)
                for j in range(end1 + 2, end2):
                    res[j].append(FLAG_R)
                res[i + 1].append(FLAG_M)
                res[end1].append(FLAG_M)
                res[end1 + 1].append(FLAG_M)
                res[end2].append(FLAG_M)
                self._helper(ids, i + 1, end1, res)
                self._helper(ids, end1 + 1, end2, res)
                i = end2 + 1
            elif t == self.sqrt:
                res[i].append(FLAG_M)
                if ids[i + 1] == self.lsq:
                    end1 = self._match(ids, i + 1, end, self.lsq, self.rsq)
                    for j in range(i + 2, end1):
                        res[j].append(FLAG_L)
                    end2 = self._match(ids, end1 + 1, end, self.lb, self.rb)
                    for j in range(end1 + 2, end2):
                        res[j].append(FLAG_R)
                    res[i + 1].append(FLAG_M)
                    res[end1].append(FLAG_M)
                    res[end1 + 1].append(FLAG_M)
                    res[end2].append(FLAG_M)
                    self._helper(ids, i + 1, end1, res)
                    self._helper(ids, end1 + 1, end2, res)
                    i = end2 + 1
                else:
                    end1 = self._match(ids, i + 1, end, self.lb, self.rb)
                    for j in range(i + 2, end1):
                        res[j].append(FLAG_R)
                    res[i + 1].append(FLAG_M)
                    res[end1].append(FLAG_M)
                    self._helper(ids, i + 1, end1, res)
                    i = end1 + 1
            elif t == self.pad:
                res[i].append(FLAG_PAD)
                i += 1
            elif t == self.sos:
                res[i].append(FLAG_SOS)
                i += 1
            elif t == self.eos:
                res[i].append(FLAG_EOS)
                i += 1
            else:
                res[i].append(FLAG_M)
                i += 1

    # ------------------------------------------------------------------ API
    def paths(self, ids: list[int]) -> list[list[int]]:
        """Đường đi PF cho một chuỗi id (không đảo chiều)."""
        res: list[list[int]] = [[] for _ in range(len(ids))]
        self._helper(list(ids), -1, len(ids), res)
        return res

    def indices2muti_label(self, indices: list[int]) -> list[list[int]]:
        """Như hàm gốc: chuỗi R2L (bắt đầu bằng EOS) được đảo về L2R để gán nhãn rồi đảo lại.

        Khác mã gốc: không sửa danh sách đầu vào (mã gốc `reverse()` tại chỗ).
        """
        ids = list(indices)
        rev = len(ids) > 0 and ids[0] == self.eos
        if rev:
            ids.reverse()
        res = self.paths(ids)
        if rev:
            res.reverse()
        return res


def path_to_flags(path: list[int], dim: int = PF_DIM) -> list[int]:
    """Đệm 0 / cắt về `dim` phần tử – đầu vào PosDecoder (như `tgt2muti_label`)."""
    if len(path) <= dim:
        return path + [0] * (dim - len(path))
    return path[:dim]


def path_to_layer_pos(path: list[int]) -> tuple[int, int]:
    """(độ sâu, vị trí) như `out2layernum_and_pos` gốc."""
    if len(path) == 1:
        return 0, path[0]
    if len(path) <= 5:
        return len(path) - 1, path[-2]
    return 4, path[3]


# ---------------------------------------------------------------------------
# Bản chép các hàm mức-batch của mã gốc (dùng trong test để đối chiếu)
# ---------------------------------------------------------------------------
def tgt2muti_label(pf: PosForest, tgt: list[list[int]]) -> list[list[list[int]]]:
    return [[path_to_flags(p) for p in pf.indices2muti_label(row)] for row in tgt]


def out2layernum_and_pos(pf: PosForest, tgt: list[list[int]]) -> tuple[list[list[int]], list[list[int]]]:
    layer_num, final_pos = [], []
    for row in tgt:
        label = pf.indices2muti_label(row)
        label = label[1:] + label[:1]  # xoay trái 1 bước để thẳng hàng với đầu ra
        lp = [path_to_layer_pos(p) for p in label]
        layer_num.append([a for a, _ in lp])
        final_pos.append([b for _, b in lp])
    return layer_num, final_pos

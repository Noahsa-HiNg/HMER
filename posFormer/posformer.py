"""PosFormer (Guan et al., ECCV 2024) cài đặt PyTorch thuần trên nền CoMER (notebook Kaggle của bạn).

Thêm so với CoMER:
  1) Position Forest (PF): mã hoá chuỗi LaTeX thành identifier M/L/R cho từng token (xem forest.py),
     huấn luyện thêm 2 head phụ: nested level (0..3) và relative position (6 lớp: pad/sos/eos/M/L/R).
     PF chỉ dùng khi huấn luyện -> suy luận không tốn thêm tham số/độ trễ.
  2) Implicit Attention Correction (IAC): khi cộng dồn attention quá khứ cho ARM, bỏ (đặt 0) attention
     ở các bước đang giải mã *structure symbol* (^ _ { } \\limits), vì chỉ entity symbol mới có mặt trên ảnh.

Chạy thử không cần dữ liệu:  python posformer.py --selftest
"""
import os, re, json, math, random, time, glob
from pathlib import Path
import numpy as np
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler

from forest import forest_codes, level_and_pos, STRUCT_SYMBOLS, MAX_LEVEL

# ----------------------------------------------------------------------------------------------
# Cấu hình
# ----------------------------------------------------------------------------------------------
CFG = dict(
    seed=42,
    # model (như CoMER)
    d_model=256, nhead=8, num_layers=3, dim_ff=1024, dec_dropout=0.3,
    growth=24, dense_depth=16, theta=0.5, enc_dropout=0.2,
    arm_kernel=5, arm_dim=32, coverage="fusion",            # "fusion" | "self" | "cross" | "none"
    # PosFormer
    pos_forest=True,            # bật Position Forest (head phụ nested level + relative position)
    iac=True,                   # bật Implicit Attention Correction
    pos_input="identifier",     # "identifier": đúng paper (identifier embedding -> decoder dùng chung)
                                # "symbol"    : head phụ đặt thẳng lên output decoder của nhánh symbol (rẻ hơn)
    lambda1=1.0, lambda2=1.0,
    # data
    dict_path="/root/configs/dictionary.txt",
    scale_aug=(0.7, 1.4), max_train_pixels=320_000, max_train_h=256, max_train_w=1024, max_len=200,
    max_batch_pixels=640_000,
    # train (đồng bộ CoMER / PosFormer paper; giữ clip=1.0 để tránh nổ gradient do L_rec + L_pos)
    epochs=240, batch_size=16, accum=2,                      # max 16 ảnh/batch × accum 2 (=32, nhanh 2× trên A100)
    lr=0.08, momentum=0.9, weight_decay=1e-4, clip=1.0,
    val_every=2, sched_patience=10, sched_factor=0.25,      # patience=10 lần val = 20 epoch
    num_workers=4, amp=True,                                # bf16 trên A100 (nhanh & ổn định như fp32)
    # test
    beam=10, beam_test=True, test_limit=None, train_limit=None,
)

PAD, SOS, EOS = 0, 1, 2

# bảng ký tự cho identifier: 0 pad, 1 sos, 2 eos, 3 M, 4 L, 5 R
CHAR_V, IDENT_LEN = 6, MAX_LEVEL + 3          # [sos] + tối đa 4 ký tự + [eos]
CH = {"M": 3, "L": 4, "R": 5}
REL_V, LVL_V = 6, MAX_LEVEL + 1               # head relative position 6 lớp, nested level 4 lớp
IGN = -100


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------------------------
# Dữ liệu
# ----------------------------------------------------------------------------------------------
def find_data_root(base):
    """Tìm thư mục chứa các split train/2014/2016/2019 bên trong `base`."""
    for dp, dn, _ in os.walk(base):
        if {"train", "2014"} <= set(dn):
            return dp
        dn[:] = [d for d in dn if d != "img"]
    raise FileNotFoundError(f"Không thấy thư mục có train/ và 2014/ trong {base}")


TOKEN_RE = re.compile(r"\\[a-zA-Z]+|\\.|\S")


def retokenize(s):
    return TOKEN_RE.findall(s.replace(" ", ""))


def find_caption_file(split_dir):
    for name in ["caption.txt", "captions.txt", "label.txt", "labels.txt", "caption.csv", "labels.csv"]:
        p = os.path.join(split_dir, name)
        if os.path.exists(p):
            return p
    cands = [f for f in sorted(glob.glob(split_dir + "/*")) if f.lower().endswith((".txt", ".csv", ".tsv"))]
    return cands[0] if cands else None


def load_split(root, split):
    sdir = os.path.join(root, split)
    img_dir = os.path.join(sdir, "img")
    img_map = {Path(e.name).stem: e.path for e in os.scandir(img_dir) if e.is_file()}
    cap_file = find_caption_file(sdir)
    assert cap_file is not None, f"Không tìm thấy file caption trong {sdir}"
    rows = []
    with open(cap_file, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t", 1) if "\t" in line else line.split(None, 1)
            if len(parts) < 2:
                continue
            rows.append((Path(parts[0].strip()).stem, parts[1].strip().split()))
    if rows and np.mean([len(t) for _, t in rows]) < 3:
        rows = [(n, retokenize("".join(t))) for n, t in rows]
    samples = [(n, img_map[n], t) for n, t in rows if n in img_map]
    log(f"[{split}] caption={os.path.basename(cap_file)} | ảnh={len(img_map)} | mẫu hợp lệ={len(samples)} "
        f"| thiếu ảnh={len(rows) - len(samples)}")
    return samples


class HMERDataset(Dataset):
    def __init__(self, samples, stoi, cfg, train=False):
        self.samples, self.stoi, self.cfg, self.train = samples, stoi, cfg, train
        self.sizes = []
        for _, p, _ in samples:
            with Image.open(p) as im:
                w, h = im.size
            self.sizes.append(h * w)
        # identifier của Position Forest (tính một lần trên chuỗi gốc)
        self.codes = [forest_codes(t) for _, _, t in samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        name, path, toks = self.samples[i]
        im = Image.open(path).convert("L")
        if self.train:
            s = random.uniform(*self.cfg["scale_aug"])
            w, h = im.size
            nw = min(max(16, int(w * s)), self.cfg.get("max_train_w", 1024))
            nh = min(max(16, int(h * s)), self.cfg.get("max_train_h", 256))
            if nw * nh > self.cfg["max_train_pixels"]:
                r = math.sqrt(self.cfg["max_train_pixels"] / (nw * nh))
                nw, nh = max(16, int(nw * r)), max(16, int(nh * r))
            im = im.resize((nw, nh), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).unsqueeze(0)
        keep = [k for k, t in enumerate(toks) if t in self.stoi]
        ids = [self.stoi[toks[k]] for k in keep]
        codes = [self.codes[i][k] for k in keep]
        return x, ids, codes, name


def collate(batch):
    imgs, toks, codes, names = zip(*batch)
    B = len(imgs)
    H = max(i.shape[1] for i in imgs); W = max(i.shape[2] for i in imgs)
    x = torch.zeros(B, 1, H, W)
    mask = torch.ones(B, H, W, dtype=torch.bool)               # True = padding
    for b, im in enumerate(imgs):
        h, w = im.shape[1:]
        x[b, :, :h, :w] = im
        mask[b, :h, :w] = False
    return x, mask, list(toks), list(codes), list(names)


class BucketBatchSampler(Sampler):
    def __init__(self, sizes, batch_size, shuffle):
        self.sizes, self.bs, self.shuffle = sizes, batch_size, shuffle

    def __iter__(self):
        idx = list(range(len(self.sizes)))
        if self.shuffle:
            keys = [self.sizes[i] * random.uniform(0.85, 1.15) for i in idx]
            idx.sort(key=lambda i: keys[i])
        else:
            idx.sort(key=lambda i: self.sizes[i])
        batches = [idx[i:i + self.bs] for i in range(0, len(idx), self.bs)]
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.sizes) / self.bs)


class AreaBatchSampler(Sampler):
    """Gom batch giống CoMER: sort theo diện tích, mỗi batch <= max_bs ảnh và (max_area * n) <= max_pixels."""

    def __init__(self, sizes, max_bs, max_pixels, shuffle):
        self.shuffle = shuffle
        order = sorted(range(len(sizes)), key=lambda i: sizes[i])
        batches, cur, cur_max = [], [], 0
        for i in order:
            s = sizes[i]
            nxt_max = max(cur_max, s)
            if cur and (len(cur) >= max_bs or nxt_max * (len(cur) + 1) > max_pixels):
                batches.append(cur)
                cur, cur_max = [i], s
            else:
                cur.append(i)
                cur_max = nxt_max
        if cur:
            batches.append(cur)
        self.batches = batches

    def __iter__(self):
        batches = list(self.batches)
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return len(self.batches)


def make_loader(samples, stoi, cfg, train, batch_size, device):
    if not train and cfg["test_limit"]:
        samples = samples[:cfg["test_limit"]]
    ds = HMERDataset(samples, stoi, cfg, train=train)
    max_px = cfg.get("max_batch_pixels")
    if max_px:
        sampler = AreaBatchSampler(ds.sizes, batch_size, max_px, shuffle=train)
    else:
        sampler = BucketBatchSampler(ds.sizes, batch_size, shuffle=train)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=collate,
                      num_workers=cfg["num_workers"], pin_memory=device.type == "cuda",
                      persistent_workers=cfg["num_workers"] > 0)


# ----------------------------------------------------------------------------------------------
# Nhãn cho Position Forest heads
# ----------------------------------------------------------------------------------------------
_SOS_ROW = [1, 2] + [0] * (IDENT_LEN - 2)
_EOS_ROW = [2, 1] + [0] * (IDENT_LEN - 2)
_PAD_ROW = [0] * IDENT_LEN


def _pos_row(tok_id, code):
    """(hàng identifier, nhãn nested level, nhãn relative position) cho một vị trí."""
    if code is None:
        if tok_id == SOS:
            return _SOS_ROW, IGN, 1
        if tok_id == EOS:
            return _EOS_ROW, IGN, 2
        return _PAD_ROW, IGN, IGN
    lvl, rp = level_and_pos(code)
    row = [1] + [CH[c] for c in code[:MAX_LEVEL + 1]] + [2]
    row += [0] * (IDENT_LEN - len(row))
    return row, lvl, CH[rp]


def build_targets(toks, codes):
    """Dựng batch 2 chiều (l2r + r2l). Trả về seq (2B,T), ident (2B,T,Υ), lvl (2B,T), rel (2B,T)."""
    seqs, cods = [], []
    for t, c in zip(toks, codes):
        seqs.append([SOS] + t + [EOS]);          cods.append([None] + c + [None])
    for t, c in zip(toks, codes):
        seqs.append([EOS] + t[::-1] + [SOS]);    cods.append([None] + c[::-1] + [None])
    T = max(len(s) for s in seqs)
    S, I, L, R = [], [], [], []
    for s, c in zip(seqs, cods):
        rows = [_pos_row(a, b) for a, b in zip(s, c)]
        pad = T - len(s)
        S.append(s + [PAD] * pad)
        I.append([r[0] for r in rows] + [_PAD_ROW] * pad)
        L.append([r[1] for r in rows] + [IGN] * pad)
        R.append([r[2] for r in rows] + [IGN] * pad)
    return (torch.tensor(S), torch.tensor(I), torch.tensor(L), torch.tensor(R))


# ----------------------------------------------------------------------------------------------
# Mô hình: CoMER + Position Forest heads + IAC
# ----------------------------------------------------------------------------------------------
class Bottleneck(nn.Module):
    def __init__(self, cin, growth, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin);        self.conv1 = nn.Conv2d(cin, 4 * growth, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(4 * growth); self.conv2 = nn.Conv2d(4 * growth, growth, 3, padding=1, bias=False)
        self.drop = drop

    def forward(self, x):
        o = F.dropout(self.conv1(F.relu(self.bn1(x))), self.drop, self.training)
        o = F.dropout(self.conv2(F.relu(self.bn2(o))), self.drop, self.training)
        return torch.cat([x, o], 1)


class Transition(nn.Module):
    def __init__(self, cin, cout, drop):
        super().__init__()
        self.bn = nn.BatchNorm2d(cin); self.conv = nn.Conv2d(cin, cout, 1, bias=False); self.drop = drop

    def forward(self, x):
        o = F.dropout(self.conv(F.relu(self.bn(x))), self.drop, self.training)
        return F.avg_pool2d(o, 2, ceil_mode=True)


class DenseNetEncoder(nn.Module):
    def __init__(self, growth, depth, theta, drop, d_model):
        super().__init__()
        c = 2 * growth
        self.conv0 = nn.Conv2d(1, c, 7, stride=2, padding=3, bias=False)
        self.bn0 = nn.BatchNorm2d(c)
        layers = []
        for b in range(3):
            for _ in range(depth):
                layers.append(Bottleneck(c, growth, drop)); c += growth
            if b < 2:
                out = int(c * theta); layers.append(Transition(c, out, drop)); c = out
        self.blocks = nn.Sequential(*layers)
        self.bn_out = nn.BatchNorm2d(c)
        self.proj = nn.Conv2d(c, d_model, 1)

    def forward(self, x, mask):
        x = F.max_pool2d(F.relu(self.bn0(self.conv0(x))), 2, ceil_mode=True)
        x = self.proj(F.relu(self.bn_out(self.blocks(x))))
        for _ in range(4):
            mask = mask[:, ::2, ::2]
        return x, mask[:, :x.size(2), :x.size(3)]


class ImgPosEnc(nn.Module):
    def __init__(self, d, temperature=10000.0):
        super().__init__()
        half = d // 2
        self.half = half
        self.register_buffer("dim_t", temperature ** (2 * (torch.arange(half) // 2) / half), persistent=False)

    def _pe(self, p):
        pos = p[..., None] / self.dim_t
        return torch.stack([pos[..., 0::2].sin(), pos[..., 1::2].cos()], dim=-1).flatten(-2)

    def forward(self, mask):
        nm = (~mask).float()
        y = nm.cumsum(1); x = nm.cumsum(2)
        y = y / (y[:, -1:, :].clamp(min=1)) * 2 * math.pi
        x = x / (x[:, :, -1:].clamp(min=1)) * 2 * math.pi
        return torch.cat([self._pe(y), self._pe(x)], dim=-1)


class WordPosEnc(nn.Module):
    def __init__(self, d, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).float()[:, None]
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[: x.size(1)]

    def step(self, x, pos_idx):
        return x + self.pe[pos_idx: pos_idx + 1]


class ARM(nn.Module):
    """Attention Refinement Module: R = norm(ReLU(conv(cumsum(A))) W). Hỗ trợ trọng số IAC `w` theo bước."""
    def __init__(self, in_ch, out_ch, kc=5, dc=32):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, dc, kc, padding=kc // 2)
        self.proj = nn.Conv2d(dc, out_ch, 1, bias=False)
        self.norm = nn.BatchNorm2d(out_ch)
        self.out_ch = out_ch

    def forward(self, A, hw, w=None):                           # A: (B, c, T, L); w: (B, T) hoặc None
        B, c, T, L = A.shape
        h, wd = hw
        if w is not None:                                       # IAC: attention của bước structure symbol -> 0
            A = A * w[:, None, :, None]
        cum = A.cumsum(2) - A                                   # tổng exclusive: chỉ các bước t' < t
        cum = cum.permute(0, 2, 1, 3).reshape(B * T, c, h, wd)
        r = self.norm(self.proj(F.relu(self.conv(cum))))
        return r.reshape(B, T, self.out_ch, L).permute(0, 2, 1, 3)

    def step(self, cov, hw):                                    # cov: (B, c, L) đã cộng dồn cho các bước < t
        B, c, L = cov.shape
        h, wd = hw
        r = self.norm(self.proj(F.relu(self.conv(cov.reshape(B, c, h, wd)))))
        return r.reshape(B, self.out_ch, L)


class CoverageCrossAttention(nn.Module):
    def __init__(self, d, nhead, drop):
        super().__init__()
        self.h, self.dk = nhead, d // nhead
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mem, pad, arm, hw, prev_A, mode, w):
        B, T, _ = x.shape; L = mem.size(1)
        q = self.q(x).view(B, T, self.h, self.dk).transpose(1, 2)
        k = self.k(mem).view(B, L, self.h, self.dk).transpose(1, 2)
        v = self.v(mem).view(B, L, self.h, self.dk).transpose(1, 2)
        E = q @ k.transpose(-2, -1) / math.sqrt(self.dk)
        pad = pad[:, None, None, :]
        if arm is not None:
            A = torch.softmax(E.masked_fill(pad, float("-inf")).float(), -1)
            if mode == "self" or prev_A is None:  cov = A
            elif mode == "cross":                 cov = prev_A
            else:                                 cov = torch.cat([A, prev_A], 1)
            E = E - arm(cov, hw, w).to(E.dtype)                 # Ê = E - φ(A_IAC)
        A_hat = torch.softmax(E.masked_fill(pad, float("-inf")).float(), -1)
        out = (self.drop(A_hat).to(v.dtype) @ v).transpose(1, 2).reshape(B, T, -1)
        return self.o(out), A_hat

    def proj_mem(self, mem):
        B, L, _ = mem.shape
        k = self.k(mem).view(B, L, self.h, self.dk).transpose(1, 2)
        v = self.v(mem).view(B, L, self.h, self.dk).transpose(1, 2)
        return k, v

    def step(self, x1, k_mem, v_mem, pad, arm, hw, cov_self, cov_cross, mode):
        B, _, _ = x1.shape
        q = self.q(x1).view(B, 1, self.h, self.dk).transpose(1, 2)
        E = (q @ k_mem.transpose(-2, -1) / math.sqrt(self.dk)).squeeze(2)   # (B, h, L)
        A = None
        if arm is not None:
            A = torch.softmax(E.masked_fill(pad[:, None, :], float("-inf")).float(), -1)
            if mode == "self" or cov_cross is None:  cov = cov_self
            elif mode == "cross":                    cov = cov_cross
            else:                                    cov = torch.cat([cov_self, cov_cross], 1)
            E = E - arm.step(cov, hw).to(E.dtype)
        A_hat = torch.softmax(E.masked_fill(pad[:, None, :], float("-inf")).float(), -1)
        out = (self.drop(A_hat).to(v_mem.dtype)[:, :, None, :] @ v_mem).squeeze(2).reshape(B, 1, -1)
        return self.o(out), A, A_hat


class DecoderLayer(nn.Module):
    def __init__(self, d, nhead, dff, drop):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, nhead, dropout=drop, batch_first=True)
        self.cross = CoverageCrossAttention(d, nhead, drop)
        self.ffn = nn.Sequential(nn.Linear(d, dff), nn.ReLU(), nn.Dropout(drop), nn.Linear(dff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mem, pad, causal, arm, hw, prev_A, mode, w):
        x = self.n1(x + self.drop(self.self_attn(x, x, x, attn_mask=causal, need_weights=False)[0]))
        c, A = self.cross(x, mem, pad, arm, hw, prev_A, mode, w)
        x = self.n2(x + self.drop(c))
        x = self.n3(x + self.drop(self.ffn(x)))
        return x, A

    def step(self, x1, k_mem, v_mem, pad, k_self, v_self, arm, hw, cov_self, cov_cross, mode):
        B = x1.size(0)
        qkv = F.linear(x1, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        h, dk = self.cross.h, self.cross.dk
        q = q.view(B, 1, h, dk).transpose(1, 2)
        k = k.view(B, 1, h, dk).transpose(1, 2)
        v = v.view(B, 1, h, dk).transpose(1, 2)
        k_all = k if k_self is None else torch.cat([k_self, k], 2)
        v_all = v if v_self is None else torch.cat([v_self, v], 2)
        sa = F.scaled_dot_product_attention(q, k_all, v_all).transpose(1, 2).reshape(B, 1, -1)
        sa = F.linear(sa, self.self_attn.out_proj.weight, self.self_attn.out_proj.bias)
        x1 = self.n1(x1 + self.drop(sa))
        c, A, A_hat = self.cross.step(x1, k_mem, v_mem, pad, arm, hw, cov_self, cov_cross, mode)
        x1 = self.n2(x1 + self.drop(c))
        x1 = self.n3(x1 + self.drop(self.ffn(x1)))
        return x1, k_all, v_all, A, A_hat


class PosFormer(nn.Module):
    def __init__(self, vocab, cfg, struct_ids=()):
        super().__init__()
        d = cfg["d_model"]
        self.vocab, self.d, self.mode = vocab, d, cfg["coverage"]
        self.use_iac, self.use_pf, self.pos_input = cfg["iac"], cfg["pos_forest"], cfg["pos_input"]
        self.encoder = DenseNetEncoder(cfg["growth"], cfg["dense_depth"], cfg["theta"], cfg["enc_dropout"], d)
        self.img_pos = ImgPosEnc(d)
        self.enc_norm = nn.LayerNorm(d)
        self.emb = nn.Embedding(vocab, d)
        self.word_pos = WordPosEnc(d)
        self.drop = nn.Dropout(cfg["dec_dropout"])
        self.layers = nn.ModuleList(
            [DecoderLayer(d, cfg["nhead"], cfg["dim_ff"], cfg["dec_dropout"]) for _ in range(cfg["num_layers"])])
        in_ch = 2 * cfg["nhead"] if self.mode == "fusion" else cfg["nhead"]
        self.arm = ARM(in_ch, cfg["nhead"], cfg["arm_kernel"], cfg["arm_dim"]) if self.mode != "none" else None
        self.out = nn.Linear(d, vocab)
        # --- Position Forest (chỉ dùng khi huấn luyện) ---
        is_struct = torch.zeros(vocab, dtype=torch.bool)
        for i in struct_ids:
            is_struct[i] = True
        self.register_buffer("is_struct", is_struct, persistent=False)
        self.id_enc = nn.Sequential(nn.Linear(IDENT_LEN * CHAR_V, d), nn.GELU(), nn.LayerNorm(d))   # ξ
        self.lvl_head = nn.Linear(d, LVL_V)
        self.rel_head = nn.Linear(d, REL_V)
        for n, p in self.named_parameters():
            if p.dim() > 1 and not n.startswith("encoder."):
                nn.init.xavier_uniform_(p)

    PF_PREFIXES = ("id_enc.", "lvl_head.", "rel_head.")

    def pf_params(self):
        return sum(p.numel() for n, p in self.named_parameters() if n.startswith(self.PF_PREFIXES))

    def inference_state_dict(self):
        """State dict bỏ phần Position Forest (không cần lúc suy luận)."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith(self.PF_PREFIXES)}

    # ---- encoder ----
    def encode(self, img, mask):
        f, m = self.encoder(img, mask)
        f = f.permute(0, 2, 3, 1)
        f = self.enc_norm(f + self.img_pos(m))
        B, h, w, d = f.shape
        return f.reshape(B, h * w, d), m.reshape(B, h * w), (h, w)

    # ---- IAC: trọng số theo bước cho refinement term ----
    def struct_weight(self, tgt):
        """w[:, j] = 0 nếu token được giải mã ở bước j (= tgt[j+1]) là structure symbol, ngược lại 1.
        Chỉ phụ thuộc token đã biết ở các bước < t nên dùng được cả lúc suy luận."""
        B, T = tgt.shape
        w = torch.ones(B, T, device=tgt.device)
        if self.use_iac and T > 1:
            w[:, :-1] = 1.0 - self.is_struct[tgt[:, 1:]].float()
        return w

    # ---- decoder dùng chung ----
    def _run(self, x, feat, fmask, hw, w):
        T = x.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        prev = None
        for i, layer in enumerate(self.layers):
            arm = self.arm if i >= 1 else None                  # ARM từ lớp thứ 2, dùng chung
            x, prev = layer(x, feat, fmask, causal, arm, hw, prev, self.mode, w)
        return x

    def embed_tokens(self, tgt):
        return self.drop(self.word_pos(self.emb(tgt)))

    def embed_ident(self, ident):                               # ident: (B,T,Υ) -> (B,T,d)
        oh = F.one_hot(ident, CHAR_V).flatten(-2).float()
        return self.drop(self.word_pos(self.id_enc(oh)))

    def decode(self, tgt, feat, fmask, hw):
        h = self._run(self.embed_tokens(tgt), feat, fmask, hw, self.struct_weight(tgt))
        return self.out(h)

    def init_state(self, feat, fmask, hw):
        B, L, _ = feat.shape
        nh = self.layers[0].cross.h
        nl = len(self.layers)
        mem_kv = [layer.cross.proj_mem(feat) for layer in self.layers]
        cov_self = [feat.new_zeros(B, nh, L, dtype=torch.float32) if i >= 1 and self.arm is not None else None for i in range(nl)]
        cov_prev = [feat.new_zeros(B, nh, L, dtype=torch.float32) if i >= 1 and self.arm is not None else None for i in range(nl)]
        return {
            "fmask": fmask, "hw": hw, "mem_kv": mem_kv,
            "k_self": [None] * nl, "v_self": [None] * nl,
            "cov_self": cov_self, "cov_prev": cov_prev,
            "pos": 0, "last_A": [None] * nl, "last_A_hat": [None] * nl,
        }

    def decode_step(self, tok, state):
        x1 = self.drop(self.word_pos.step(self.emb(tok[:, None]), state["pos"]))
        fmask, hw = state["fmask"], state["hw"]
        last_A, last_A_hat = [], []
        for i, layer in enumerate(self.layers):
            arm = self.arm if i >= 1 else None
            km, vm = state["mem_kv"][i]
            x1, ks, vs, A, A_hat = layer.step(
                x1, km, vm, fmask, state["k_self"][i], state["v_self"][i],
                arm, hw, state["cov_self"][i], state["cov_prev"][i], self.mode
            )
            state["k_self"][i], state["v_self"][i] = ks, vs
            last_A.append(A); last_A_hat.append(A_hat)
        state["last_A"] = last_A
        state["last_A_hat"] = last_A_hat
        state["pos"] += 1
        return self.out(x1.squeeze(1))

    def update_cov(self, state, next_tok):
        if self.arm is None:
            return
        w = (1.0 - self.is_struct[next_tok].float())[:, None, None] if self.use_iac else 1.0
        for i in range(1, len(self.layers)):
            if state["last_A"][i] is not None:
                state["cov_self"][i] = state["cov_self"][i] + state["last_A"][i] * w
            if state["last_A_hat"][i - 1] is not None:
                state["cov_prev"][i] = state["cov_prev"][i] + state["last_A_hat"][i - 1] * w

    def reorder_state(self, state, idx):
        for i in range(len(self.layers)):
            if state["k_self"][i] is not None:
                state["k_self"][i] = state["k_self"][i][idx]
                state["v_self"][i] = state["v_self"][i][idx]
            if state["cov_self"][i] is not None:
                state["cov_self"][i] = state["cov_self"][i][idx]
                state["cov_prev"][i] = state["cov_prev"][i][idx]
            if state["last_A"][i] is not None:
                state["last_A"][i] = state["last_A"][i][idx]
            if state["last_A_hat"][i] is not None:
                state["last_A_hat"][i] = state["last_A_hat"][i][idx]
        state["fmask"] = state["fmask"][idx]
        state["mem_kv"] = [(km[idx], vm[idx]) for km, vm in state["mem_kv"]]

    def forward(self, img, mask, tgt, ident=None):
        feat, fmask, hw = self.encode(img, mask)
        r = tgt.size(0) // feat.size(0)                         # =2 khi huấn luyện hai chiều
        if r > 1:
            feat, fmask = feat.repeat(r, 1, 1), fmask.repeat(r, 1)
        w = self.struct_weight(tgt)
        h = self._run(self.embed_tokens(tgt), feat, fmask, hw, w)
        logits = self.out(h)
        if not self.use_pf or ident is None:
            return logits, None, None
        hp = self._run(self.embed_ident(ident), feat, fmask, hw, w) if self.pos_input == "identifier" else h
        return logits, self.lvl_head(hp), self.rel_head(hp)


# ----------------------------------------------------------------------------------------------
# Giải mã & đánh giá (như CoMER)
# ----------------------------------------------------------------------------------------------
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def make_autocast(device, enabled):
    use_bf16 = enabled and device.type == "cuda" and torch.cuda.is_bf16_supported()
    dt = torch.bfloat16 if use_bf16 else torch.float16
    return lambda: torch.autocast(device_type=device.type, dtype=dt, enabled=enabled and device.type == "cuda")


@torch.no_grad()
def greedy_batch(model, x, mask, max_len):
    feat, fmask, hw = model.encode(x, mask)
    B = x.size(0)
    state = model.init_state(feat, fmask, hw)
    tok = torch.full((B,), SOS, dtype=torch.long, device=x.device)
    ys = [tok]
    done = torch.zeros(B, dtype=torch.bool, device=x.device)
    for _ in range(max_len):
        nxt = model.decode_step(tok, state).argmax(-1)
        nxt = nxt.masked_fill(done, PAD)
        model.update_cov(state, nxt)
        ys.append(nxt)
        tok = nxt
        done |= nxt == EOS
        if done.all():
            break
    ys = torch.stack(ys, 1)
    out = []
    for row in ys[:, 1:].tolist():
        seq = []
        for t in row:
            if t in (EOS, PAD):
                break
            seq.append(t)
        out.append(seq)
    return out


@torch.no_grad()
def seq_logprob(model, feat, fmask, hw, seqs):
    T = max(len(s) for s in seqs)
    t = torch.tensor([s + [PAD] * (T - len(s)) for s in seqs], device=feat.device)
    n = t.size(0)
    logits = model.decode(t[:, :-1], feat.expand(n, -1, -1), fmask.expand(n, -1), hw)
    lp = torch.log_softmax(logits.float(), -1).gather(-1, t[:, 1:, None]).squeeze(-1)
    return (lp * (t[:, 1:] != PAD)).sum(1).tolist()


def _beam_one_dir(model, feat, fmask, hw, start_tok, stop_tok, beam, max_len, alpha=1.0):
    """Beam search 1 chiều cho 1 ảnh (L2R: SOS->EOS, R2L: EOS->SOS), trả về list chuỗi token (không gồm start/stop)."""
    V = model.vocab
    state = model.init_state(feat, fmask, hw)
    tok = torch.full((1,), start_tok, dtype=torch.long, device=feat.device)
    hyps = tok[:, None]
    scores = torch.zeros(1, device=feat.device)
    finished = []  # (norm_score, seq_without_start_stop)
    worst_score = 1e9
    for step in range(max_len):
        logits = model.decode_step(tok, state)
        logp = torch.log_softmax(logits.float(), -1)
        logp[:, PAD] = float("-inf")
        logp[:, start_tok] = float("-inf")
        cand = (scores[:, None] + logp).view(-1)
        top, idx = cand.topk(min(2 * beam, cand.numel()))
        new_h, new_s, keep_b, keep_t = [], [], [], []
        cur_len = hyps.shape[1]
        for rank, (s, b, t) in enumerate(zip(top.tolist(), (idx // V).tolist(), (idx % V).tolist())):
            if s == float("-inf"):
                continue
            if t == stop_tok:
                if rank < beam:
                    norm_s = s / (cur_len ** alpha)
                    if len(finished) < beam or norm_s > worst_score:
                        finished.append((norm_s, hyps[b, 1:].tolist()))
                        if len(finished) > beam:
                            finished.sort(key=lambda x: x[0])
                            finished.pop(0)
                        worst_score = min(x[0] for x in finished)
            else:
                new_h.append(torch.cat([hyps[b], torch.tensor([t], device=feat.device)]))
                new_s.append(s); keep_b.append(b); keep_t.append(t)
                if len(new_h) == beam:
                    break
        if not new_h:
            break
        if len(finished) >= beam and worst_score >= max(new_s) / (cur_len ** alpha):
            break
        b_idx = torch.tensor(keep_b, dtype=torch.long, device=feat.device)
        t_ten = torch.tensor(keep_t, dtype=torch.long, device=feat.device)
        model.reorder_state(state, b_idx)
        model.update_cov(state, t_ten)
        hyps = torch.stack(new_h); scores = torch.tensor(new_s, device=feat.device); tok = t_ten
    if not finished:
        return [h[1:].tolist() for h in hyps]
    return [seq for _, seq in finished]


@torch.no_grad()
def beam_search(model, x, mask, beam, max_len, alpha=1.0):
    """Approximate Joint Search (AJS) hai chiều (L2R + R2L) giống CoMER/PosFormer."""
    feat, fmask, hw = model.encode(x, mask)
    l2r_cands = _beam_one_dir(model, feat, fmask, hw, SOS, EOS, beam, max_len, alpha)
    r2l_cands = [s[::-1] for s in _beam_one_dir(model, feat, fmask, hw, EOS, SOS, beam, max_len, alpha)]
    finished = [list(t) for t in {tuple(f) for f in (l2r_cands + r2l_cands)}]
    l2r = seq_logprob(model, feat, fmask, hw, [[SOS] + f + [EOS] for f in finished])
    r2l = seq_logprob(model, feat, fmask, hw, [[EOS] + f[::-1] + [SOS] for f in finished])
    best = max(range(len(finished)), key=lambda i: (l2r[i] + r2l[i]) / ((len(finished[i]) + 1) ** alpha))
    return finished[best]


@torch.no_grad()
def evaluate(model, loader, cfg, device, autocast, decode="greedy", desc=""):
    model.eval()
    n = ok = le1 = le2 = le3 = 0
    for x, mask, toks, _, _ in loader:
        x, mask = x.to(device), mask.to(device)
        with autocast():
            if decode == "greedy":
                preds = greedy_batch(model, x, mask, cfg["max_len"])
            else:
                preds = [beam_search(model, x[i:i + 1], mask[i:i + 1], cfg["beam"], cfg["max_len"])
                         for i in range(x.size(0))]
        for p, t in zip(preds, toks):
            d = edit_distance(p, t)
            n += 1; ok += d == 0; le1 += d <= 1; le2 += d <= 2; le3 += d <= 3
    r = dict(ExpRate=100 * ok / n, le1=100 * le1 / n, le2=100 * le2 / n, le3=100 * le3 / n, n=n)
    if desc:
        log(f"{desc}: ExpRate {r['ExpRate']:.2f} | ≤1 {r['le1']:.2f} | ≤2 {r['le2']:.2f} | ≤3 {r['le3']:.2f}  (n={n})")
    return r


# ----------------------------------------------------------------------------------------------
# Huấn luyện / đánh giá (điểm vào cho Modal hoặc chạy thẳng)
# ----------------------------------------------------------------------------------------------
def _setup(data_root, cfg, splits):
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg["amp"] and device.type == "cuda"
    data = {k: load_split(data_root, k) for k in splits}
    return device, use_amp, data


def _build_vocab(train_samples):
    tok_set = sorted({t for _, _, toks in train_samples for t in toks})
    return ["<pad>", "<sos>", "<eos>"] + tok_set


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run_training(data_root, out_dir, overrides=None, on_checkpoint=None):
    cfg = {**CFG, **(overrides or {})}
    os.makedirs(out_dir, exist_ok=True)
    device, use_amp, data = _setup(data_root, cfg, ["train", "2014"])
    if cfg["train_limit"]:
        data["train"] = data["train"][:cfg["train_limit"]]
    extra_dir = cfg.get("extra_dir")
    if extra_dir and os.path.isdir(extra_dir):
        extra_samples = load_split(os.path.dirname(extra_dir), os.path.basename(extra_dir))
        rep = int(cfg.get("extra_repeat", 2))
        data["train"] = data["train"] + extra_samples * rep
        log(f"Extra train: +{len(extra_samples)}x{rep} -> total train={len(data['train'])}")
    autocast = make_autocast(device, use_amp)
    log("device:", device, "| torch", torch.__version__, "| cfg:", json.dumps({k: v for k, v in cfg.items()}, default=str))

    init_ckpt = cfg.get("init_ckpt")
    init_vocab = os.path.join(os.path.dirname(init_ckpt), "vocab.json") if init_ckpt else None
    dict_path = cfg.get("dict_path")
    if init_vocab and os.path.exists(init_vocab):
        itos = json.load(open(init_vocab))
    elif dict_path and os.path.exists(dict_path):
        words = [w.strip() for w in Path(dict_path).read_text(encoding="utf-8").splitlines() if w.strip()]
        itos = ["<pad>", "<sos>", "<eos>"] + words
    else:
        itos = _build_vocab(data["train"])
    stoi = {t: i for i, t in enumerate(itos)}
    V = len(itos)
    json.dump(itos, open(f"{out_dir}/vocab.json", "w"), ensure_ascii=False)
    json.dump(cfg, open(f"{out_dir}/cfg.json", "w"), default=str, indent=2)
    struct_ids = [stoi[t] for t in STRUCT_SYMBOLS if t in stoi]
    log(f"vocab={V} | structure symbols trong vocab: {[itos[i] for i in struct_ids]}")

    train_loader = make_loader(data["train"], stoi, cfg, True, cfg["batch_size"], device)
    val_loader = make_loader(data["2014"], stoi, cfg, False, 4, device)
    log("train batches:", len(train_loader), "| val batches:", len(val_loader))

    model = PosFormer(V, cfg, struct_ids).to(device)
    total = sum(p.numel() for p in model.parameters())
    log(f"Tham số: {total/1e6:.2f}M (PF {model.pf_params()/1e3:.0f}K – bỏ khi suy luận → "
        f"{(total - model.pf_params())/1e6:.2f}M)")

    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                                weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=cfg["sched_factor"],
                                                           patience=cfg["sched_patience"])
    use_scaler = use_amp and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    LAST, BEST = f"{out_dir}/posformer_last.pt", f"{out_dir}/posformer_best.pt"
    history, best_val, start_epoch = [], -1.0, 0
    if os.path.exists(LAST):                                    # resume (hữu ích khi Modal restart/preempt)
        ck = torch.load(LAST, map_location=device)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["opt"]); scheduler.load_state_dict(ck["sched"])
        history, best_val, start_epoch = ck["history"], ck["best_val"], ck["epoch"] + 1
        log(f"Resume từ epoch {start_epoch} (best val ExpRate {best_val:.2f})")
    elif init_ckpt and os.path.exists(init_ckpt):
        model.load_state_dict(torch.load(init_ckpt, map_location=device))
        log(f"Finetune init từ {init_ckpt} (lr={cfg['lr']}, epochs={cfg['epochs']})")

    def train_one_epoch(epoch):
        model.train(); optimizer.zero_grad(set_to_none=True)
        tot = tot_rec = tot_pos = 0.0; cnt = 0; t0 = time.time(); nb = len(train_loader)
        for i, (x, mask, toks, codes, _) in enumerate(train_loader):
            x, mask = x.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            seq, ident, lvl, rel = (t.to(device) for t in build_targets(toks, codes))
            inp, tgt = seq[:, :-1], seq[:, 1:]
            try:
                with autocast():
                    logits, lvl_l, rel_l = model(x, mask, inp, ident[:, :-1])
                l_rec = F.cross_entropy(logits.float().reshape(-1, V), tgt.reshape(-1), ignore_index=PAD)
                if lvl_l is not None:
                    l_pos = (F.cross_entropy(lvl_l.float().reshape(-1, LVL_V), lvl[:, 1:].reshape(-1), ignore_index=IGN)
                             + F.cross_entropy(rel_l.float().reshape(-1, REL_V), rel[:, 1:].reshape(-1), ignore_index=IGN))
                else:
                    l_pos = torch.zeros((), device=device)
                loss = cfg["lambda1"] * l_rec + cfg["lambda2"] * l_pos
                scaler.scale(loss / cfg["accum"]).backward()
            except torch.cuda.OutOfMemoryError:
                log(f"  OOM ở batch {i} (ảnh {tuple(x.shape)}), bỏ qua"); optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache(); continue
            if (i + 1) % cfg["accum"] == 0 or i + 1 == nb:
                scaler.unscale_(optimizer)
                if cfg.get("clip") is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            tot += loss.item(); tot_rec += l_rec.item(); tot_pos += l_pos.item(); cnt += 1
            if (i + 1) % 200 == 0:
                log(f"  epoch {epoch+1} [{i+1}/{nb}] loss {tot/cnt:.4f} (rec {tot_rec/cnt:.4f}, pos {tot_pos/cnt:.4f})")
        c = max(cnt, 1)
        return tot / c, tot_rec / c, tot_pos / c, time.time() - t0

    for epoch in range(start_epoch, cfg["epochs"]):
        loss, l_rec, l_pos, dt = train_one_epoch(epoch)
        rec = dict(epoch=epoch + 1, loss=loss, loss_rec=l_rec, loss_pos=l_pos, lr=optimizer.param_groups[0]["lr"])
        msg = (f"Epoch {epoch+1}/{cfg['epochs']} | loss {loss:.4f} (rec {l_rec:.4f}, pos {l_pos:.4f}) "
               f"| lr {rec['lr']:.5f} | {dt/60:.1f} phút")
        if (epoch + 1) % cfg["val_every"] == 0 or epoch + 1 == cfg["epochs"]:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            r = evaluate(model, val_loader, cfg, device, autocast, "greedy")
            rec["val_exprate"] = r["ExpRate"]; scheduler.step(r["ExpRate"])
            msg += f" | val(2014, greedy) ExpRate {r['ExpRate']:.2f} ≤1 {r['le1']:.2f}"
            if r["ExpRate"] > best_val:
                best_val = r["ExpRate"]
                _atomic_save(model.state_dict(), BEST); msg += "  ★ best"
        history.append(rec); log(msg)
        _atomic_save(dict(model=model.state_dict(), opt=optimizer.state_dict(), sched=scheduler.state_dict(),
                          history=history, best_val=best_val, epoch=epoch), LAST)
        json.dump(history, open(f"{out_dir}/history.json", "w"), indent=1)
        if on_checkpoint:
            on_checkpoint()
    log("Xong. Best val ExpRate:", best_val)
    if os.path.exists(BEST):                                    # xuất bản nhẹ cho suy luận (không có PF)
        model.load_state_dict(torch.load(BEST, map_location=device))
        _atomic_save(model.inference_state_dict(), f"{out_dir}/posformer_infer.pt")
        if on_checkpoint:
            on_checkpoint()
    return best_val


def run_eval(data_root, out_dir, overrides=None, years=("2014", "2016", "2019"), on_done=None):
    cfg = {**CFG, **(overrides or {})}
    device, use_amp, data = _setup(data_root, cfg, list(years))
    autocast = make_autocast(device, use_amp)
    itos = json.load(open(f"{out_dir}/vocab.json"))
    stoi = {t: i for i, t in enumerate(itos)}
    struct_ids = [stoi[t] for t in STRUCT_SYMBOLS if t in stoi]
    model = PosFormer(len(itos), cfg, struct_ids).to(device)
    model.load_state_dict(torch.load(f"{out_dir}/posformer_best.pt", map_location=device))
    results = {}
    for y in years:
        bs = 1 if cfg["beam_test"] else 8
        loader = make_loader(data[y], stoi, cfg, False, bs, device)
        results[y] = evaluate(model, loader, cfg, device, autocast, "beam" if cfg["beam_test"] else "greedy",
                              desc=f"CROHME {y}")
    json.dump(results, open(f"{out_dir}/results.json", "w"), indent=2)
    if on_done:
        on_done()
    return results


# ----------------------------------------------------------------------------------------------
# Selftest: chạy được trên CPU, không cần dữ liệu
# ----------------------------------------------------------------------------------------------
def selftest():
    cfg = {**CFG, "d_model": 64, "dense_depth": 2, "dim_ff": 128, "amp": False}
    itos = ["<pad>", "<sos>", "<eos>", "a", "x", "^", "_", "{", "}", "2", "1", "+", r"\frac"]
    stoi = {t: i for i, t in enumerate(itos)}
    struct_ids = [stoi[t] for t in STRUCT_SYMBOLS if t in stoi]
    raw = [r"a ^ { 2 } + \frac { x } { 1 }".split(), "x _ { 1 }".split()]
    codes = [forest_codes(t) for t in raw]
    toks = [[stoi[t] for t in r] for r in raw]
    seq, ident, lvl, rel = build_targets(toks, codes)
    log("seq", seq.shape, "ident", ident.shape, "lvl", lvl[0].tolist(), "rel", rel[0].tolist())
    for pin in ("identifier", "symbol"):
        for iac in (True, False):
            c = {**cfg, "pos_input": pin, "iac": iac}
            m = PosFormer(len(itos), c, struct_ids)
            x = torch.rand(2, 1, 48, 96); mask = torch.zeros(2, 48, 96, dtype=torch.bool)
            inp, tgt = seq[:, :-1], seq[:, 1:]
            logits, lvl_l, rel_l = m(x, mask, inp, ident[:, :-1])
            loss = (F.cross_entropy(logits.reshape(-1, len(itos)), tgt.reshape(-1), ignore_index=PAD)
                    + F.cross_entropy(lvl_l.reshape(-1, LVL_V), lvl[:, 1:].reshape(-1), ignore_index=IGN)
                    + F.cross_entropy(rel_l.reshape(-1, REL_V), rel[:, 1:].reshape(-1), ignore_index=IGN))
            loss.backward()
            m.eval()
            with torch.no_grad():
                f_enc, fm_enc, hw_enc = m.encode(x, mask)
                inp_l2r = inp[:x.size(0)]
                full_logits = m.decode(inp_l2r, f_enc, fm_enc, hw_enc)
                st = m.init_state(f_enc, fm_enc, hw_enc)
                step_logits = []
                for t_idx in range(inp_l2r.size(1)):
                    lg = m.decode_step(inp_l2r[:, t_idx], st)
                    step_logits.append(lg)
                    if t_idx + 1 < inp_l2r.size(1):
                        m.update_cov(st, inp_l2r[:, t_idx + 1])
                step_logits = torch.stack(step_logits, 1)
                diff = (full_logits - step_logits).abs().max().item()
                assert diff < 1e-4, f"KV-cache mismatch: {diff}"
            g = greedy_batch(m, x, mask, 10)
            b = beam_search(m, x[:1], mask[:1], 3, 10)
            log(f"pos_input={pin:10s} iac={iac!s:5s} loss={loss.item():.3f} kv_diff={diff:.2e} greedy_len={[len(s) for s in g]} "
                f"beam_len={len(b)} PF params={m.pf_params()}")
    w = PosFormer(len(itos), cfg, struct_ids).struct_weight(seq[:1, :-1])
    log("IAC weights l2r:", [itos[i] for i in seq[0, 1:].tolist()], "->", w[0].tolist())
    log("SELFTEST OK")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        selftest()
    else:
        root = find_data_root(sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input")
        run_training(root, sys.argv[2] if len(sys.argv) > 2 else "./out")

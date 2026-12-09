"""Đánh giá checkpoint trên CROHME 2014/2016/2019.

    python -m src.evaluate --ckpt outputs/e4/best.pt --out outputs/e4/eval [data.root=...]

Với mỗi split ghi ra:
  <out>/<split>_predictions.csv  (tên ảnh, nhãn, dự đoán, đúng/sai, edit distance, độ dài)
  <out>/metrics.json             (ExpRate, ≤1/2/3 lỗi, TER, ngoặc sai, ExpRate theo độ dài)
Ngoài số trên toàn bộ split, còn báo `comer_subset`: chỉ tính các mẫu mà code CoMER gốc giữ lại
(H·W ảnh gốc ≤ train_max_pixels và nhãn ≤ train_max_len) — với 2014 là 985/986 mẫu.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from .config import load_config
from .data import Vocab, build_dataloader
from .decoding import decode_batch
from .metrics import ExpRateMeter, edit_distance
from .models import CoMER


def _apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    import yaml

    for ov in overrides:
        key, _, raw = ov.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(raw)
    return cfg


@torch.no_grad()
def evaluate_split(model, cfg: dict, vocab: Vocab, split: str, device: torch.device, out_dir: Path) -> dict:
    loader = build_dataloader(cfg["data"], split, vocab, train=False, seed=cfg["seed"])
    ds = loader.dataset
    sizes = {s.name: s.height * s.width for s in ds.samples}
    meter_all, meter_sub = ExpRateMeter(vocab.idx2word), ExpRateMeter(vocab.idx2word)
    rows = []
    t0 = time.time()
    for batch in loader:
        batch = batch.to(device)
        preds = decode_batch(model, batch.imgs, batch.mask, cfg["eval"])
        meter_all.update(preds, batch.indices)
        for name, p, t in zip(batch.names, preds, batch.indices):
            in_sub = sizes[name] <= cfg["data"]["train_max_pixels"] and len(t) <= cfg["data"]["train_max_len"]
            if in_sub:
                meter_sub.update([p], [t])
            d = edit_distance(p, t)
            rows.append({"name": name, "label": vocab.to_label(t), "pred": vocab.to_label(p),
                         "correct": int(d == 0), "edit_distance": d, "label_len": len(t),
                         "in_comer_subset": int(in_sub)})
    with (out_dir / f"{split}_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    res = meter_all.compute()
    res["comer_subset"] = {k: meter_sub.compute()[k] for k in ("n", "exprate", "le1", "le2", "le3")}
    res["time_s"] = time.time() - t0
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="*", default=None, help="mặc định: data.test_splits trong config")
    ap.add_argument("overrides", nargs="*", help="ghi đè config, ví dụ data.root=... eval.beam_size=5")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = _apply_overrides(ck["config"], args.overrides)
    if "decode" not in cfg["eval"]:  # checkpoint cũ (trước Mốc 5) → dùng mặc định của base.yaml
        base = load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")["eval"]
        cfg["eval"] = {**base, **cfg["eval"]}
    vocab = Vocab(cfg["data"]["dict_path"])
    model = CoMER.from_config(cfg["model"], len(vocab), Vocab.PAD_IDX).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"ckpt": str(args.ckpt), "epoch": ck.get("epoch"), "eval": cfg["eval"]}
    for split in args.splits or cfg["data"]["test_splits"]:
        res = evaluate_split(model, cfg, vocab, str(split), device, out)
        results[str(split)] = res
        print(f"[{split}] n={res['n']} ExpRate={res['exprate']:.4f} ≤1={res['le1']:.4f} ≤2={res['le2']:.4f} "
              f"≤3={res['le3']:.4f} TER={res['ter']:.4f} | CoMER-subset n={res['comer_subset']['n']} "
              f"ExpRate={res['comer_subset']['exprate']:.4f} | {res['time_s'] / 60:.1f} phút", flush=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

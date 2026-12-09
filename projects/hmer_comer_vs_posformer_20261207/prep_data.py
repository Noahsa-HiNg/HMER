import csv
import json
import os
from PIL import Image, ImageOps

base = "/home/hieu/personal/semeter7/machinelearning/HMER"
proj_img = f"{base}/projects/hmer_comer_vs_posformer_20261207/images"
os.makedirs(proj_img, exist_ok=True)

comer_rows = list(csv.DictReader(open(f"{base}/outputs/kaggle/e4-s2/outputs/e4_fusion/log.csv")))
print("=== CoMER epochs:", len(comer_rows))
for r in comer_rows:
    ep = int(r["epoch"])
    if r["val_exprate"] and ep in (1, 9, 19, 29, 39, 49, 59, 69, 73, 81, 91, 101, 109, 111, 121, 131, 141, 149, 161):
        print(
            f"CoMER ep={ep:3d} lr={float(r['lr']):.4f} "
            f"train_loss={float(r['train_loss']):.4f} val_loss={float(r['val_loss']):.4f} "
            f"val_exp={float(r['val_exprate']) * 100:.2f}%"
        )

pf_rows = json.load(open(f"{base}/outputs/posformer/history.json"))
print("=== PosFormer epochs:", len(pf_rows))
for r in pf_rows:
    ep = r["epoch"]
    if "val_exprate" in r and ep in (2, 10, 20, 30, 40, 50, 60, 70, 74, 76, 80, 90, 100, 110, 114, 120):
        print(
            f"PF ep={ep:3d} lr={r['lr']:.4f} loss={r['loss']:.4f} "
            f"rec={r['loss_rec']:.4f} pos={r['loss_pos']:.4f} val_exp={r['val_exprate']:.2f}%"
        )

preds = list(csv.DictReader(open(f"{base}/outputs/kaggle/e4-eval/outputs/e4_eval/2014_predictions.csv")))
cands = []
for r in preds:
    L = int(r["label_len"])
    ok = int(r["correct"])
    ed = int(r["edit_distance"])
    lbl = r["label"]
    if ok == 1 and 5 <= L <= 9 and "\\sqrt" in lbl and len([c for c in cands if c[0] == "simple"]) < 1:
        cands.append(("simple", r))
    elif ok == 1 and 12 <= L <= 22 and "\\frac" in lbl and ("^" in lbl or "_" in lbl) and len([c for c in cands if c[0] == "nested"]) < 2:
        cands.append(("nested", r))
    elif ok == 0 and 22 <= L <= 45 and ed <= 3 and "\\frac" in lbl and len([c for c in cands if c[0] == "error"]) < 1:
        cands.append(("error", r))

for tag, r in cands:
    src = f"{base}/data/crohme/2014/img/{r['name']}.bmp"
    dst = f"{proj_img}/ex_{tag}_{r['name']}.png"
    im = Image.open(src).convert("L")
    inv = ImageOps.invert(im)
    inv.save(dst)
    print(f"EX [{tag}] {r['name']} size={im.size} len={r['label_len']} ok={r['correct']} ed={r['edit_distance']} | label={r['label']} | pred={r['pred']}")

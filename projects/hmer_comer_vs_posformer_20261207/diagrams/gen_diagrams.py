import csv
import json
import os

base = "/home/hieu/personal/semeter7/machinelearning/HMER"
proj = f"{base}/projects/hmer_comer_vs_posformer_20261207"
diag_dir = f"{proj}/diagrams"
os.makedirs(diag_dir, exist_ok=True)

comer_rows = list(csv.DictReader(open(f"{base}/outputs/kaggle/e4-s2/outputs/e4_fusion/log.csv")))
pf_rows = json.load(open(f"{base}/outputs/posformer/history.json"))

# 1. Val ExpRate (%) data
c_val = [(int(r["epoch"]), float(r["val_exprate"]) * 100.0) for r in comer_rows if r["val_exprate"]]
p_val = [(int(r["epoch"]), float(r["val_exprate"])) for r in pf_rows if "val_exprate" in r]

# Plot box inside 0..1000 x 0..500: x in [80, 960], y in [40, 420]
# X: epoch 0..165 -> 80..960
# Y: 0..70% -> 420..40
def x_ep(ep, max_ep=165):
    return round(80 + (ep / max_ep) * 880, 1)

def y_pct(val, max_v=70.0):
    return round(420 - (val / max_v) * 380, 1)

c_val_pts = " ".join(f"{x_ep(e)},{y_pct(v)}" for e, v in c_val)
p_val_pts = " ".join(f"{x_ep(e)},{y_pct(v)}" for e, v in p_val)

val_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 500" width="1000" height="500">
  <rect width="1000" height="500" fill="#f5f5f5"/>
  <text x="80" y="24" fill="#2d3142" font-size="14" font-weight="600" font-family="Segoe UI, sans-serif">Validation ExpRate (%) theo Epoch (CROHME 2014)</text>
  <!-- Y-axis gridlines 0..70 step 10 -->
  {"".join(f'<line x1="80" y1="{y_pct(v)}" x2="960" y2="{y_pct(v)}" stroke="rgba(45,49,66,0.08)" stroke-width="0.8"/>' + f'<text x="72" y="{y_pct(v)+3}" fill="#4f5d75" font-size="9" font-family="Consolas, monospace" text-anchor="end">{v}%</text>' for v in [10,20,30,40,50,60,70])}
  <line x1="80" y1="420" x2="960" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
  <line x1="80" y1="40" x2="80" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
  <text x="72" y="423" fill="#4f5d75" font-size="9" font-family="Consolas, monospace" text-anchor="end">0%</text>
  <!-- X-axis ticks -->
  {"".join(f'<line x1="{x_ep(e)}" y1="420" x2="{x_ep(e)}" y2="425" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>' + f'<text x="{x_ep(e)}" y="440" fill="#4f5d75" font-size="9" font-family="Consolas, monospace" text-anchor="middle">ep {e}</text>' for e in [0,20,40,60,80,100,120,140,160])}
  <!-- LR drop vertical markers -->
  <line x1="{x_ep(75)}" y1="40" x2="{x_ep(75)}" y2="420" stroke="#2e5aa8" stroke-width="1" stroke-dasharray="4,3"/>
  <text x="{x_ep(75)-6}" y="58" fill="#2e5aa8" font-size="9" font-family="Consolas, monospace" text-anchor="end">PF LR: 0.08 → 0.008 (ep 75)</text>
  <line x1="{x_ep(110)}" y1="40" x2="{x_ep(110)}" y2="420" stroke="#bf4520" stroke-width="1" stroke-dasharray="4,3"/>
  <text x="{x_ep(110)-6}" y="58" fill="#bf4520" font-size="9" font-family="Consolas, monospace" text-anchor="end">CoMER LR: 0.08 → 0.02 (ep 110)</text>
  <line x1="{x_ep(144)}" y1="40" x2="{x_ep(144)}" y2="420" stroke="#bf4520" stroke-width="1" stroke-dasharray="3,3" opacity="0.7"/>
  <text x="{x_ep(144)+4}" y="74" fill="#bf4520" font-size="9" font-family="Consolas, monospace">LR → 0.005 (ep 144)</text>
  <!-- Polylines -->
  <polyline points="{p_val_pts}" fill="none" stroke="#2e5aa8" stroke-width="1.8" stroke-linejoin="round"/>
  <polyline points="{c_val_pts}" fill="none" stroke="#bf4520" stroke-width="2.2" stroke-linejoin="round"/>
  <!-- Peak markers -->
  <circle cx="{x_ep(121)}" cy="{y_pct(61.46)}" r="5" fill="#bf4520" stroke="#f5f5f5" stroke-width="1.5"/>
  <text x="{x_ep(121)}" y="{y_pct(61.46)-10}" fill="#bf4520" font-size="10" font-weight="700" font-family="Consolas, monospace" text-anchor="middle">61.46% (ep 121)</text>
  <circle cx="{x_ep(114)}" cy="{y_pct(54.26)}" r="5" fill="#2e5aa8" stroke="#f5f5f5" stroke-width="1.5"/>
  <text x="{x_ep(114)}" y="{y_pct(54.26)+16}" fill="#2e5aa8" font-size="10" font-weight="700" font-family="Consolas, monospace" text-anchor="middle">54.26% (ep 114)</text>
  <!-- Legend -->
  <line x1="80" y1="462" x2="960" y2="462" stroke="rgba(45,49,66,0.12)" stroke-width="1"/>
  <rect x="80" y="478" width="16" height="8" fill="#bf4520"/>
  <text x="104" y="486" fill="#2d3142" font-size="10" font-family="Segoe UI, sans-serif">CoMER Fusion (AJS beam=10, 161 epoch)</text>
  <rect x="380" y="478" width="16" height="8" fill="#2e5aa8"/>
  <text x="404" y="486" fill="#2d3142" font-size="10" font-family="Segoe UI, sans-serif">PosFormer (Greedy decode, 120 epoch)</text>
</svg>"""

open(f"{diag_dir}/chart_val_exprate.html", "w").write(f"<!doctype html><html><body style='background:#f5f5f5;margin:0'>{val_svg}</body></html>")

# 2. Train Loss data (0..5.0 or 0..3.5, let's check max=4.6 or clamp/scale 0..4.8)
c_loss = [(int(r["epoch"]), float(r["train_loss"])) for r in comer_rows if int(r["epoch"]) % 2 == 1 or int(r["epoch"]) in (0, 110, 111, 144, 161)]
p_loss = [(int(r["epoch"]), float(r["loss"])) for r in pf_rows if int(r["epoch"]) % 2 == 0 or int(r["epoch"]) in (1, 75, 114, 120)]
p_rec = [(int(r["epoch"]), float(r["loss_rec"])) for r in pf_rows if int(r["epoch"]) % 2 == 0 or int(r["epoch"]) in (1, 75, 114, 120)]
p_pos = [(int(r["epoch"]), float(r["loss_pos"])) for r in pf_rows if int(r["epoch"]) % 2 == 0 or int(r["epoch"]) in (1, 75, 114, 120)]

def y_loss(val, max_l=4.8):
    v = min(val, max_l)
    return round(420 - (v / max_l) * 380, 1)

loss_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 500" width="1000" height="500">
  <rect width="1000" height="500" fill="#f5f5f5"/>
  <text x="80" y="24" fill="#2d3142" font-size="14" font-weight="600" font-family="Segoe UI, sans-serif">Train Loss theo Epoch (CoMER vs PosFormer &amp; Tách nhánh loss_rec / loss_pos)</text>
  {"".join(f'<line x1="80" y1="{y_loss(v)}" x2="960" y2="{y_loss(v)}" stroke="rgba(45,49,66,0.08)" stroke-width="0.8"/>' + f'<text x="72" y="{y_loss(v)+3}" fill="#4f5d75" font-size="9" font-family="Consolas, monospace" text-anchor="end">{v:.1f}</text>' for v in [1.0,2.0,3.0,4.0])}
  <line x1="80" y1="420" x2="960" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
  <line x1="80" y1="40" x2="80" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
  <text x="72" y="423" fill="#4f5d75" font-size="9" font-family="Consolas, monospace" text-anchor="end">0.0</text>
  {"".join(f'<line x1="{x_ep(e)}" y1="420" x2="{x_ep(e)}" y2="425" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>' + f'<text x="{x_ep(e)}" y="440" fill="#4f5d75" font-size="9" font-family="Consolas, monospace" text-anchor="middle">ep {e}</text>' for e in [0,20,40,60,80,100,120,140,160])}
  <polyline points="{" ".join(f"{x_ep(e)},{y_loss(v)}" for e,v in p_loss)}" fill="none" stroke="#2e5aa8" stroke-width="1.8" stroke-linejoin="round"/>
  <polyline points="{" ".join(f"{x_ep(e)},{y_loss(v)}" for e,v in p_rec)}" fill="none" stroke="#7c8f6f" stroke-width="1.4" stroke-dasharray="5,3" stroke-linejoin="round"/>
  <polyline points="{" ".join(f"{x_ep(e)},{y_loss(v)}" for e,v in p_pos)}" fill="none" stroke="#b8915a" stroke-width="1.4" stroke-dasharray="2,2" stroke-linejoin="round"/>
  <polyline points="{" ".join(f"{x_ep(e)},{y_loss(v)}" for e,v in c_loss)}" fill="none" stroke="#bf4520" stroke-width="2.0" stroke-linejoin="round"/>
  <line x1="80" y1="462" x2="960" y2="462" stroke="rgba(45,49,66,0.12)" stroke-width="1"/>
  <rect x="80" y="478" width="16" height="8" fill="#bf4520"/><text x="104" y="486" fill="#2d3142" font-size="10">CoMER train_loss (cuối: 0.015)</text>
  <rect x="310" y="478" width="16" height="8" fill="#2e5aa8"/><text x="334" y="486" fill="#2d3142" font-size="10">PosFormer loss tổng (0.111)</text>
  <rect x="530" y="478" width="16" height="8" fill="#7c8f6f"/><text x="554" y="486" fill="#2d3142" font-size="10">PF loss_rec (0.056)</text>
  <rect x="730" y="478" width="16" height="8" fill="#b8915a"/><text x="754" y="486" fill="#2d3142" font-size="10">PF loss_pos (0.055)</text>
</svg>"""

open(f"{diag_dir}/chart_train_loss.html", "w").write(f"<!doctype html><html><body style='background:#f5f5f5;margin:0'>{loss_svg}</body></html>")

# 3. Bar chart: CROHME 2014 / 2016 / 2019 (CoMER Exp, PF Exp, CoMER Paper, PF Paper)
groups = [
    ("CROHME 2014", [("CoMER Exp", 61.46, "#bf4520"), ("PF Exp", 56.39, "#2e5aa8"), ("CoMER Paper", 59.33, "#94a3b8"), ("PF Paper", 62.68, "#cbd5e1")]),
    ("CROHME 2016", [("CoMER Exp", 59.37, "#bf4520"), ("PF Exp", 55.19, "#2e5aa8"), ("CoMER Paper", 59.81, "#94a3b8"), ("PF Paper", 61.03, "#cbd5e1")]),
    ("CROHME 2019", [("CoMER Exp", 61.38, "#bf4520"), ("PF Exp", 60.97, "#2e5aa8"), ("CoMER Paper", 62.97, "#94a3b8"), ("PF Paper", 64.97, "#cbd5e1")]),
]
def y_bar(v):
    return round(420 - (v / 70.0) * 380, 1)

bars_svg = []
group_x = [130, 420, 710]
for gi, (gname, items) in enumerate(groups):
    gx = group_x[gi]
    for bi, (lbl, val, col) in enumerate(items):
        bx = gx + bi * 54
        by = y_bar(val)
        bh = round(420 - by, 1)
        bars_svg.append(f'<rect x="{bx}" y="{by}" width="46" height="{bh}" fill="{col}" rx="2"/>')
        bars_svg.append(f'<text x="{bx+23}" y="{by-6}" fill="#2d3142" font-size="9" font-weight="600" font-family="Consolas, monospace" text-anchor="middle">{val:.2f}</text>')
    bars_svg.append(f'<text x="{gx+102}" y="442" fill="#2d3142" font-size="11" font-weight="600" font-family="Segoe UI, sans-serif" text-anchor="middle">{gname}</text>')

bar_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 500" width="1000" height="500">
  <rect width="1000" height="500" fill="#f5f5f5"/>
  <text x="80" y="24" fill="#2d3142" font-size="14" font-weight="600" font-family="Segoe UI, sans-serif">Kết quả ExpRate (%) trên CROHME 2014 / 2016 / 2019 (Thực nghiệm vs Paper)</text>
  {"".join(f'<line x1="80" y1="{y_bar(v)}" x2="960" y2="{y_bar(v)}" stroke="rgba(45,49,66,0.08)" stroke-width="0.8"/>' + f'<text x="72" y="{y_bar(v)+3}" fill="#4f5d75" font-size="9" font-family="Consolas, monospace" text-anchor="end">{v}%</text>' for v in [10,20,30,40,50,60,70])}
  <line x1="80" y1="420" x2="960" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
  <line x1="80" y1="40" x2="80" y2="420" stroke="rgba(45,49,66,0.25)" stroke-width="1"/>
  {"".join(bars_svg)}
  <line x1="80" y1="462" x2="960" y2="462" stroke="rgba(45,49,66,0.12)" stroke-width="1"/>
  <rect x="80" y="478" width="16" height="8" fill="#bf4520"/><text x="104" y="486" fill="#2d3142" font-size="10">CoMER Thực nghiệm</text>
  <rect x="270" y="478" width="16" height="8" fill="#2e5aa8"/><text x="294" y="486" fill="#2d3142" font-size="10">PosFormer Thực nghiệm</text>
  <rect x="480" y="478" width="16" height="8" fill="#94a3b8"/><text x="504" y="486" fill="#2d3142" font-size="10">CoMER Paper</text>
  <rect x="650" y="478" width="16" height="8" fill="#cbd5e1"/><text x="674" y="486" fill="#2d3142" font-size="10">PosFormer Paper</text>
</svg>"""

open(f"{diag_dir}/chart_results_bar.html", "w").write(f"<!doctype html><html><body style='background:#f5f5f5;margin:0'>{bar_svg}</body></html>")

# Also dump JSON of precomputed points so our slide generator can embed exact coordinates cleanly
data_out = {
    "c_val": c_val,
    "p_val": p_val,
    "c_loss": c_loss,
    "p_loss": p_loss,
    "p_rec": p_rec,
    "p_pos": p_pos,
}
json.dump(data_out, open(f"{diag_dir}/chart_data.json", "w"))
print("Generated 3 HTML diagrams and chart_data.json successfully!")

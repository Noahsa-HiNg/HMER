import csv
import json
import os

base = "/home/hieu/personal/semeter7/machinelearning/HMER"
proj = f"{base}/projects/hmer_4models_20261210"
diag_dir = f"{proj}/diagrams"
os.makedirs(diag_dir, exist_ok=True)

comer_rows = list(csv.DictReader(open(f"{base}/outputs/kaggle/e4-s2/outputs/e4_fusion/log.csv")))
pf8_rows = json.load(open(f"{base}/outputs/posformer_v3_8k/history.json"))
pf10_rows = json.load(open(f"{base}/outputs/posformer_v3_10k_ft/history.json"))

c_val = [(int(r["epoch"]), round(float(r["val_exprate"]) * 100.0, 2)) for r in comer_rows if r["val_exprate"]]
p8_val = [(int(r["epoch"]), round(float(r["val_exprate"]), 2)) for r in pf8_rows if "val_exprate" in r]
p10_val = [(int(r["epoch"]), round(float(r["val_exprate"]), 2)) for r in pf10_rows if "val_exprate" in r]

c_loss = [(int(r["epoch"]), round(float(r["train_loss"]), 4)) for r in comer_rows if int(r["epoch"]) % 2 == 1 or int(r["epoch"]) in (0, 110, 121, 144, 161)]
p8_loss = [(int(r["epoch"]), round(float(r["loss"]), 4)) for r in pf8_rows if int(r["epoch"]) % 2 == 0 or int(r["epoch"]) in (1, 179, 209, 228, 240)]
p8_rec = [(int(r["epoch"]), round(float(r["loss_rec"]), 4)) for r in pf8_rows if int(r["epoch"]) % 2 == 0 or int(r["epoch"]) in (1, 179, 209, 228, 240)]
p8_pos = [(int(r["epoch"]), round(float(r["loss_pos"]), 4)) for r in pf8_rows if int(r["epoch"]) % 2 == 0 or int(r["epoch"]) in (1, 179, 209, 228, 240)]

def x_ep(ep, max_ep=245.0):
    return round(80 + (ep / max_ep) * 880, 1)

def y_pct(val, max_v=70.0):
    return round(420 - (val / max_v) * 380, 1)

# 1. Validation ExpRate (%) chart (CoMER 8k vs PosFormer 8k)
val_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 500" width="1000" height="500">
  <rect width="1000" height="500" fill="#f8fafc"/>
  <text x="80" y="24" fill="#1e293b" font-size="14" font-weight="700" font-family="Segoe UI, sans-serif">Validation ExpRate (%) theo Epoch (CROHME 2014): CoMER 8k vs PosFormer 8k</text>
  {"".join(f'<line x1="80" y1="{y_pct(v)}" x2="960" y2="{y_pct(v)}" stroke="rgba(30,41,59,0.08)" stroke-width="0.8"/>' + f'<text x="72" y="{y_pct(v)+3}" fill="#64748b" font-size="9" font-family="Consolas, monospace" text-anchor="end">{v}%</text>' for v in [10,20,30,40,50,60,70])}
  <line x1="80" y1="420" x2="960" y2="420" stroke="rgba(30,41,59,0.25)" stroke-width="1"/>
  <line x1="80" y1="40" x2="80" y2="420" stroke="rgba(30,41,59,0.25)" stroke-width="1"/>
  <text x="72" y="423" fill="#64748b" font-size="9" font-family="Consolas, monospace" text-anchor="end">0%</text>
  {"".join(f'<line x1="{x_ep(e)}" y1="420" x2="{x_ep(e)}" y2="425" stroke="rgba(30,41,59,0.25)" stroke-width="1"/>' + f'<text x="{x_ep(e)}" y="440" fill="#64748b" font-size="9" font-family="Consolas, monospace" text-anchor="middle">ep {e}</text>' for e in [0,40,80,120,160,200,240])}
  <line x1="{x_ep(110)}" y1="40" x2="{x_ep(110)}" y2="420" stroke="#bf4520" stroke-width="1" stroke-dasharray="4,3" opacity="0.7"/>
  <text x="{x_ep(110)-5}" y="58" fill="#bf4520" font-size="9" font-family="Consolas, monospace" text-anchor="end">CoMER LR→0.02 (ep 110)</text>
  <line x1="{x_ep(179)}" y1="40" x2="{x_ep(179)}" y2="420" stroke="#2e5aa8" stroke-width="1" stroke-dasharray="4,3" opacity="0.7"/>
  <text x="{x_ep(179)-5}" y="58" fill="#2e5aa8" font-size="9" font-family="Consolas, monospace" text-anchor="end">PF LR→0.02 (ep 179)</text>
  <line x1="{x_ep(209)}" y1="40" x2="{x_ep(209)}" y2="420" stroke="#2e5aa8" stroke-width="1" stroke-dasharray="2,3" opacity="0.6"/>
  <text x="{x_ep(209)+4}" y="74" fill="#2e5aa8" font-size="9" font-family="Consolas, monospace">LR→0.005 (ep 209)</text>
  <polyline points="{" ".join(f"{x_ep(e)},{y_pct(v)}" for e,v in p8_val)}" fill="none" stroke="#2e5aa8" stroke-width="2.0" stroke-linejoin="round"/>
  <polyline points="{" ".join(f"{x_ep(e)},{y_pct(v)}" for e,v in c_val)}" fill="none" stroke="#bf4520" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="{x_ep(121)}" cy="{y_pct(61.46)}" r="5" fill="#bf4520" stroke="#f8fafc" stroke-width="1.5"/>
  <text x="{x_ep(121)}" y="{y_pct(61.46)-10}" fill="#bf4520" font-size="10" font-weight="700" font-family="Consolas, monospace" text-anchor="middle">61.46% (ep 121)</text>
  <circle cx="{x_ep(228)}" cy="{y_pct(59.43)}" r="5" fill="#2e5aa8" stroke="#f8fafc" stroke-width="1.5"/>
  <text x="{x_ep(228)}" y="{y_pct(59.43)-10}" fill="#2e5aa8" font-size="10" font-weight="700" font-family="Consolas, monospace" text-anchor="middle">59.43% (ep 228)</text>
  <line x1="80" y1="462" x2="960" y2="462" stroke="rgba(30,41,59,0.12)" stroke-width="1"/>
  <rect x="80" y="478" width="16" height="8" fill="#bf4520"/>
  <text x="104" y="486" fill="#1e293b" font-size="10" font-family="Segoe UI, sans-serif">CoMER 8k (AJS beam=10, 161 ep)</text>
  <rect x="380" y="478" width="16" height="8" fill="#2e5aa8"/>
  <text x="404" y="486" fill="#1e293b" font-size="10" font-family="Segoe UI, sans-serif">PosFormer 8k (Greedy val, 240 ep -> Test AJS 59.94% / 63.39%)</text>
</svg>"""
open(f"{diag_dir}/chart_val_exprate_4models.html", "w", encoding="utf-8").write(f"<!doctype html><html><body style='background:#f8fafc;margin:0'>{val_svg}</body></html>")

# 2. Grouped bar chart for 4 models + Paper
groups = [
    ("CROHME 2014", [("CoMER 8k", 61.46, "#bf4520"), ("CoMER 10k", 60.34, "#ea580c"), ("PF 8k", 59.94, "#2e5aa8"), ("PF 10k", 59.84, "#15803d"), ("PF Paper", 62.68, "#94a3b8")]),
    ("CROHME 2016", [("CoMER 8k", 59.37, "#bf4520"), ("CoMER 10k", 58.67, "#ea580c"), ("PF 8k", 59.81, "#2e5aa8"), ("PF 10k", 60.33, "#15803d"), ("PF Paper", 61.03, "#94a3b8")]),
    ("CROHME 2019", [("CoMER 8k", 61.38, "#bf4520"), ("CoMER 10k", 62.80, "#ea580c"), ("PF 8k", 63.39, "#2e5aa8"), ("PF 10k", 64.47, "#15803d"), ("PF Paper", 64.97, "#94a3b8")]),
    ("Trung bình", [("CoMER 8k", 60.74, "#bf4520"), ("CoMER 10k", 60.60, "#ea580c"), ("PF 8k", 61.05, "#2e5aa8"), ("PF 10k", 61.55, "#15803d"), ("PF Paper", 62.89, "#94a3b8")]),
]
def y_bar(v):
    return round(400 - ((v - 50.0) / 20.0) * 330, 1)

bars_svg = ""
for gi, (gname, items) in enumerate(groups):
    gx = 95 + gi * 225
    bars_svg += f'<text x="{gx + 85}" y="425" fill="#1e293b" font-size="11" font-weight="700" text-anchor="middle" font-family="Segoe UI, sans-serif">{gname}</text>'
    for bi, (lbl, val, col) in enumerate(items):
        bx = gx + bi * 35
        by = y_bar(val)
        bh = round(400 - by, 1)
        bars_svg += f'<rect x="{bx}" y="{by}" width="28" height="{bh}" rx="3" fill="{col}"/>'
        bars_svg += f'<text x="{bx+14}" y="{by-5}" fill="{col}" font-size="8.5" font-weight="700" text-anchor="middle" font-family="Consolas, monospace">{val:.2f}</text>'

bar_html = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 480" width="1000" height="480">
  <rect width="1000" height="480" fill="#f8fafc"/>
  <text x="80" y="26" fill="#1e293b" font-size="14" font-weight="700" font-family="Segoe UI, sans-serif">ExpRate (%) trên 3 tập CROHME &amp; Trung bình: 4 Mô hình vs Paper gốc</text>
  {"".join(f'<line x1="70" y1="{y_bar(v)}" x2="970" y2="{y_bar(v)}" stroke="rgba(30,41,59,0.08)" stroke-width="0.8"/>' + f'<text x="62" y="{y_bar(v)+3}" fill="#64748b" font-size="9" font-family="Consolas, monospace" text-anchor="end">{v}%</text>' for v in [50,55,60,65,70])}
  <line x1="70" y1="400" x2="970" y2="400" stroke="rgba(30,41,59,0.3)" stroke-width="1"/>
  {bars_svg}
  <rect x="80" y="452" width="14" height="8" fill="#bf4520"/><text x="100" y="460" fill="#1e293b" font-size="10">CoMER 8k (60.74%)</text>
  <rect x="240" y="452" width="14" height="8" fill="#ea580c"/><text x="260" y="460" fill="#1e293b" font-size="10">CoMER 10k (60.60%)</text>
  <rect x="410" y="452" width="14" height="8" fill="#2e5aa8"/><text x="430" y="460" fill="#1e293b" font-size="10">PosFormer 8k (61.05%)</text>
  <rect x="595" y="452" width="14" height="8" fill="#15803d"/><text x="615" y="460" fill="#1e293b" font-size="10">PosFormer 10k (61.55%)</text>
  <rect x="785" y="452" width="14" height="8" fill="#94a3b8"/><text x="805" y="460" fill="#1e293b" font-size="10">PosFormer Paper (62.89%)</text>
</svg>"""
open(f"{diag_dir}/chart_results_4models_bar.html", "w", encoding="utf-8").write(f"<!doctype html><html><body style='background:#f8fafc;margin:0'>{bar_html}</body></html>")

chart_data = {
    "comer_val": c_val,
    "pf8_val": p8_val,
    "pf10_val": p10_val,
    "comer_loss": c_loss,
    "pf8_loss": p8_loss,
    "pf8_rec": p8_rec,
    "pf8_pos": p8_pos,
}
json.dump(chart_data, open(f"{diag_dir}/chart_data.json", "w"), indent=2)
print("Generated 4-model charts & chart_data.json successfully!")

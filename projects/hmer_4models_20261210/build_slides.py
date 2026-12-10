import json
import os

base = "/home/hieu/personal/semeter7/machinelearning/HMER"
proj = f"{base}/projects/hmer_4models_20261210"
out_dir = f"{proj}/svg_output"
os.makedirs(out_dir, exist_ok=True)

data = json.load(open(f"{proj}/diagrams/chart_data.json"))

# Palette (editorial light + academic navy/burnt-tangerine)
BG = "#F8FAFC"
CARD = "#FFFFFF"
CARD_ALT = "#F1F5F9"
INK = "#1E293B"
MUTED = "#475569"
SOFT = "#64748B"
RULE = "#CBD5E1"
RULE_LIGHT = "#E2E8F0"
ACCENT = "#BF4520"      # CoMER / Focal (burnt-tangerine)
ACCENT_BG = "#FEF2EE"
BLUE = "#2E5AA8"        # PosFormer (deep link blue)
BLUE_BG = "#EFF6FF"
SAGE = "#7C8F6F"        # loss_rec
MUSTARD = "#B8915A"     # loss_pos
GREEN = "#15803D"
GREEN_BG = "#F0FDF4"
RED = "#B91C1C"
RED_BG = "#FEF2F2"

FONT = "Arial"
MONO = "Arial"


def esc(s):
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def block_formula(fid, x, y, w, h, latex, preview, font_size=24, color=INK, align="center"):
    meta = json.dumps(
        {
            "latex": latex,
            "display": "block",
            "font_size": font_size,
            "color": color,
            "align": align,
        },
        ensure_ascii=False,
    )
    if align == "center":
        tx = x + w / 2
        anchor = "middle"
    elif align == "right":
        tx = x + w - 8
        anchor = "end"
    else:
        tx = x + 8
        anchor = "start"
    ty = y + h / 2 + font_size * 0.35
    return f"""  <g id="{fid}" data-pptx-replace-with="formula" data-pptx-x="{x}" data-pptx-y="{y}" data-pptx-width="{w}" data-pptx-height="{h}" data-pptx-bounds="{x} {y} {w} {h}">
    <metadata type="application/json"><![CDATA[{meta}]]></metadata>
    <text x="{tx}" y="{ty:.1f}" text-anchor="{anchor}" font-family="{FONT}" font-size="{font_size}" fill="{color}">{esc(preview)}</text>
  </g>"""


def slide_shell(page_num, total_pages, eyebrow, title, subtitle, body, extra_defs=""):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720" lang="vi">
{extra_defs}
  <rect width="1280" height="720" fill="{BG}"/>
  <rect x="0" y="0" width="1280" height="5" fill="{ACCENT}"/>
  <text x="56" y="42" font-family="{MONO}" font-size="11" font-weight="700" fill="{ACCENT}" letter-spacing="1.5">{esc(eyebrow)}</text>
  <text x="56" y="76" font-family="{FONT}" font-size="28" font-weight="700" fill="{INK}">{esc(title)}</text>
  <text x="56" y="102" font-family="{FONT}" font-size="14" fill="{MUTED}">{esc(subtitle)}</text>
  <line x1="56" y1="118" x2="1224" y2="118" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
{body}
  <line x1="56" y1="680" x2="1224" y2="680" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <text x="56" y="702" font-family="{FONT}" font-size="11" fill="{SOFT}">HMER trên CROHME · So sánh thực nghiệm CoMER Fusion vs PosFormer</text>
  <text x="1224" y="702" font-family="{MONO}" font-size="11" font-weight="700" fill="{MUTED}" text-anchor="end">{page_num} / {total_pages}</text>
</svg>
"""


def write_slide(filename, content):
    with open(f"{out_dir}/{filename}", "w", encoding="utf-8") as f:
        f.write(content)


ARROW_DEFS = f"""  <defs>
    <marker id="arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{MUTED}"/>
    </marker>
    <marker id="arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{ACCENT}"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{BLUE}"/>
    </marker>
  </defs>"""

TOTAL = 22

def section_divider(page_num, part_label, part_title, subtitle, accent_col, bg_col, items):
    cards = []
    for idx, (s_num, s_title, s_desc) in enumerate(items):
        col = idx % 2
        row = idx // 2
        cx = 56 + col * 594
        cy = 276 + row * 118
        cards.append(f'''
  <rect x="{cx}" y="{cy}" width="574" height="100" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <rect x="{cx+18}" y="{cy+20}" width="72" height="24" rx="12" fill="{bg_col}"/>
  <text x="{cx+54}" y="{cy+36}" font-family="{MONO}" font-size="11" font-weight="700" fill="{accent_col}" text-anchor="middle">{esc(s_num)}</text>
  <text x="{cx+104}" y="{cy+37}" font-family="{FONT}" font-size="15" font-weight="700" fill="{INK}">{esc(s_title)}</text>
  <text x="{cx+18}" y="{cy+72}" font-family="{FONT}" font-size="12.5" fill="{MUTED}">{esc(s_desc)}</text>''')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720" lang="vi">
  <rect width="1280" height="720" fill="{BG}"/>
  <rect x="0" y="0" width="1280" height="8" fill="{accent_col}"/>
  <rect x="56" y="72" width="1168" height="176" rx="14" fill="{bg_col}" stroke="{accent_col}" stroke-width="1.5"/>
  <rect x="88" y="98" width="160" height="28" rx="14" fill="{accent_col}"/>
  <text x="168" y="116" font-family="{MONO}" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle" letter-spacing="1.2">{esc(part_label)}</text>
  <text x="88" y="172" font-family="{FONT}" font-size="34" font-weight="700" fill="{INK}">{esc(part_title)}</text>
  <text x="88" y="212" font-family="{FONT}" font-size="15" fill="{MUTED}">{esc(subtitle)}</text>
  {"".join(cards)}
  <line x1="56" y1="680" x2="1224" y2="680" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <text x="56" y="702" font-family="{FONT}" font-size="11" fill="{SOFT}">HMER trên CROHME · CoMER &amp; PosFormer (8k → 10k)</text>
  <text x="1224" y="702" font-family="{MONO}" font-size="11" font-weight="700" fill="{MUTED}" text-anchor="end">{page_num} / {TOTAL}</text>
</svg>
"""

# ==============================================================================
# SLIDE 01: TITLE & TEAM MEMBERS (4 MEMBERS)
# ==============================================================================
s01 = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720" width="1280" height="720" lang="vi">
  <rect width="1280" height="720" fill="{BG}"/>
  <rect x="0" y="0" width="1280" height="8" fill="{ACCENT}"/>
  <rect x="0" y="8" width="1280" height="4" fill="{BLUE}"/>

  <rect x="56" y="48" width="460" height="28" rx="14" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1"/>
  <text x="286" y="66" font-family="{MONO}" font-size="11" font-weight="700" fill="{ACCENT}" text-anchor="middle">ĐẠI HỌC BÁCH KHOA – ĐH ĐÀ NẴNG · MÔN HỌC: HỌC MÁY</text>

  <text x="56" y="122" font-family="{FONT}" font-size="36" font-weight="700" fill="{INK}">Nhận dạng Biểu thức Toán học Viết tay</text>
  <text x="56" y="168" font-family="{FONT}" font-size="34" font-weight="700" fill="{ACCENT}">CoMER <tspan fill="{INK}">và</tspan> <tspan fill="{BLUE}">PosFormer</tspan> <tspan font-size="24" fill="{MUTED}">(CROHME 8k → 10k)</tspan></text>
  <text x="56" y="206" font-family="{FONT}" font-size="14.5" fill="{MUTED}">Huấn luyện từ đầu (không pretrained), phân tích lỗi token, tăng cường dữ liệu mục tiêu</text>
  <text x="56" y="228" font-family="{FONT}" font-size="14.5" fill="{MUTED}">và đối chiếu hiệu năng trên CROHME 2014 / 2016 / 2019.</text>

  <!-- Team Members Box (4 Members - editable placeholders) -->
  <rect x="56" y="256" width="768" height="226" rx="12" fill="{CARD}" stroke="{BLUE}" stroke-width="1.5"/>
  <rect x="56" y="256" width="768" height="38" rx="12" fill="{BLUE}"/>
  <rect x="56" y="280" width="768" height="14" fill="{BLUE}"/>
  <text x="80" y="280" font-family="{MONO}" font-size="12" font-weight="700" fill="#FFFFFF" letter-spacing="1.0">NHÓM THỰC HIỆN ĐỀ TÀI (4 THÀNH VIÊN)</text>

  <rect x="76" y="308" width="356" height="72" rx="8" fill="{CARD_ALT}"/>
  <text x="92" y="334" font-family="{FONT}" font-size="13" font-weight="700" fill="{BLUE}">Thành viên 1</text>
  <text x="92" y="360" font-family="{FONT}" font-size="13" fill="{INK}">[Họ và tên 1 — MSSV — Lớp]</text>

  <rect x="448" y="308" width="356" height="72" rx="8" fill="{CARD_ALT}"/>
  <text x="464" y="334" font-family="{FONT}" font-size="13" font-weight="700" fill="{BLUE}">Thành viên 2</text>
  <text x="464" y="360" font-family="{FONT}" font-size="13" fill="{INK}">[Họ và tên 2 — MSSV — Lớp]</text>

  <rect x="76" y="392" width="356" height="72" rx="8" fill="{CARD_ALT}"/>
  <text x="92" y="418" font-family="{FONT}" font-size="13" font-weight="700" fill="{BLUE}">Thành viên 3</text>
  <text x="92" y="444" font-family="{FONT}" font-size="13" fill="{INK}">[Họ và tên 3 — MSSV — Lớp]</text>

  <rect x="448" y="392" width="356" height="72" rx="8" fill="{CARD_ALT}"/>
  <text x="464" y="418" font-family="{FONT}" font-size="13" font-weight="700" fill="{BLUE}">Thành viên 4</text>
  <text x="464" y="444" font-family="{FONT}" font-size="13" fill="{INK}">[Họ và tên 4 — MSSV — Lớp]</text>

  <!-- Right Overview Card -->
  <rect x="856" y="48" width="368" height="434" rx="14" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="884" y="84" font-family="{MONO}" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="1.2">TỔNG QUAN THỰC NGHIỆM</text>
  <line x1="884" y1="98" x2="1196" y2="98" stroke="{RULE_LIGHT}" stroke-width="1"/>

  <text x="884" y="130" font-family="{FONT}" font-size="13" font-weight="700" fill="{ACCENT}">1. CoMER Fusion (8k &amp; 10k)</text>
  <text x="884" y="150" font-family="{FONT}" font-size="11.5" fill="{MUTED}">• 8k: 161 ep (T4, fp32) → TB 60,74% (2014: 61,46%)</text>
  <text x="884" y="168" font-family="{FONT}" font-size="11.5" fill="{MUTED}">• 10k: +15 ep FT (A100) → 2019: 62,80% (−15% lỗi token)</text>

  <text x="884" y="206" font-family="{FONT}" font-size="13" font-weight="700" fill="{BLUE}">2. PosFormer v3 (8k &amp; 10k)</text>
  <text x="884" y="226" font-family="{FONT}" font-size="11.5" fill="{MUTED}">• 8k: 240 ep (A100, bf16, AJS 2 chiều) → TB 61,05%</text>
  <text x="884" y="244" font-family="{FONT}" font-size="11.5" fill="{MUTED}">• 10k: +25 ep FT (A100) → TB 61,55% (2019: 64,47%)</text>

  <text x="884" y="282" font-family="{FONT}" font-size="13" font-weight="700" fill="{INK}">3. Bộ dữ liệu CROHME (8k → 10k)</text>
  <text x="884" y="302" font-family="{FONT}" font-size="11.5" fill="{MUTED}">• Train 8k: 8.834 | Extra: +1.145 (~10k) | Vocab: 113</text>
  <text x="884" y="320" font-family="{FONT}" font-size="11.5" fill="{MUTED}">• Val 2014: 986 | Test 2016: 1.147 | Test 2019: 1.199</text>

  <rect x="884" y="352" width="312" height="104" rx="8" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1"/>
  <text x="900" y="376" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{GREEN}">Kết quả nổi bật (22 slides · 4 Phần)</text>
  <text x="900" y="398" font-family="{FONT}" font-size="11.5" fill="{INK}">• PosFormer 8k (61,05%) vượt CoMER 8k (60,74%).</text>
  <text x="900" y="418" font-family="{FONT}" font-size="11.5" fill="{INK}">• PosFormer 10k đạt đỉnh 61,55% (2019: 64,47%).</text>
  <text x="900" y="438" font-family="{FONT}" font-size="11.5" fill="{INK}">• Giảm lỗi token từ 4.050 (C8k) → 3.245 (PF10k).</text>

  <!-- Bottom 4 KPI Cards -->
  <rect x="56" y="510" width="272" height="126" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="80" y="544" font-family="{MONO}" font-size="11" font-weight="700" fill="{SOFT}">DỮ LIỆU (8K → 10K)</text>
  <text x="80" y="590" font-family="{FONT}" font-size="34" font-weight="700" fill="{INK}">9.979 / 3.332</text>
  <text x="80" y="618" font-family="{FONT}" font-size="12.5" fill="{MUTED}">Train (8.834 + 1.145) / Tổng mẫu Test</text>

  <rect x="356" y="510" width="272" height="126" rx="10" fill="{CARD}" stroke="{ACCENT}" stroke-width="1.5"/>
  <text x="380" y="544" font-family="{MONO}" font-size="11" font-weight="700" fill="{ACCENT}">COMER (8K / 10K)</text>
  <text x="380" y="590" font-family="{FONT}" font-size="34" font-weight="700" fill="{ACCENT}">60,74%</text>
  <text x="380" y="618" font-family="{FONT}" font-size="11.5" fill="{MUTED}">8k TB: 60,74% · 10k 2019: 62,80%</text>

  <rect x="656" y="510" width="272" height="126" rx="10" fill="{CARD}" stroke="{BLUE}" stroke-width="1.5"/>
  <text x="680" y="544" font-family="{MONO}" font-size="11" font-weight="700" fill="{BLUE}">POSFORMER (8K)</text>
  <text x="680" y="590" font-family="{FONT}" font-size="34" font-weight="700" fill="{BLUE}">61,05%</text>
  <text x="680" y="618" font-family="{FONT}" font-size="11.5" fill="{MUTED}">240 ep A100 · 2019: 63,39%</text>

  <rect x="956" y="510" width="268" height="126" rx="10" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1.5"/>
  <text x="980" y="544" font-family="{MONO}" font-size="11" font-weight="700" fill="{GREEN}">POSFORMER (10K BEST)</text>
  <text x="980" y="590" font-family="{FONT}" font-size="34" font-weight="700" fill="{GREEN}">61,55%</text>
  <text x="980" y="618" font-family="{FONT}" font-size="11.5" fill="{INK}">2016: 60,33% · 2019: 64,47%</text>

  <line x1="56" y1="680" x2="1224" y2="680" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <text x="56" y="702" font-family="{FONT}" font-size="11" fill="{SOFT}">Nguồn dữ liệu: log.csv, metrics.json (CoMER E4), history.json &amp; results.json (PosFormer), PosFormer.pdf</text>
  <text x="1224" y="702" font-family="{MONO}" font-size="11" font-weight="700" fill="{MUTED}" text-anchor="end">1 / {TOTAL}</text>
</svg>
"""
write_slide("01_title_intro.svg", s01)

# ==============================================================================
# SLIDE 02: TABLE OF CONTENTS
# ==============================================================================
s02_toc_body = f"""
  <!-- Part 1 -->
  <rect x="56" y="142" width="572" height="246" rx="12" fill="{CARD}" stroke="{ACCENT}" stroke-width="1.5"/>
  <rect x="56" y="142" width="572" height="44" rx="12" fill="{ACCENT}"/>
  <rect x="56" y="172" width="572" height="14" fill="{ACCENT}"/>
  <text x="80" y="170" font-family="{FONT}" font-size="16" font-weight="700" fill="#FFFFFF">PHẦN 1 · BÀI TOÁN &amp; KIẾN TRÚC MÔ HÌNH</text>
  <text x="604" y="170" font-family="{MONO}" font-size="12" font-weight="700" fill="#FED7AA" text-anchor="end">Slide 03 – 09</text>
  <text x="80" y="216" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 04:</tspan> Thách thức HMER &amp; tổng quan bộ dữ liệu CROHME</text>
  <text x="80" y="244" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 05:</tspan> 4 mẫu ảnh thực tế CROHME 2014 &amp; ca đúng/sai</text>
  <text x="80" y="272" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 06:</tspan> Sơ đồ kiến trúc CoMER &amp; luồng Fusion ARM</text>
  <text x="80" y="300" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 07:</tspan> Sơ đồ kiến trúc PosFormer (Position Forest + IAC)</text>
  <text x="80" y="328" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 08:</tspan> Cơ sở toán học cốt lõi (Coverage, IAC, Loss)</text>
  <text x="80" y="356" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 09:</tspan> Phân tích điểm mạnh &amp; điểm yếu hai mô hình</text>

  <!-- Part 2 -->
  <rect x="652" y="142" width="572" height="246" rx="12" fill="{CARD}" stroke="{BLUE}" stroke-width="1.5"/>
  <rect x="652" y="142" width="572" height="44" rx="12" fill="{BLUE}"/>
  <rect x="652" y="172" width="572" height="14" fill="{BLUE}"/>
  <text x="676" y="170" font-family="{FONT}" font-size="16" font-weight="700" fill="#FFFFFF">PHẦN 2 · DỮ LIỆU &amp; HUẤN LUYỆN (8K → 10K)</text>
  <text x="1200" y="170" font-family="{MONO}" font-size="12" font-weight="700" fill="#BFDBFE" text-anchor="end">Slide 10 – 15</text>
  <text x="676" y="216" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 11:</tspan> Phân chia tập Train / Val / Test &amp; lộ trình 2 pha</text>
  <text x="676" y="246" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 12:</tspan> Biểu đồ Validation ExpRate (%) liên tục 8k → 10k</text>
  <text x="676" y="276" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 13:</tspan> Biểu đồ Train Loss, loss_rec &amp; loss_pos (8k → 10k)</text>
  <text x="676" y="306" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 14:</tspan> Thống kê ký tự lỗi nhiều nhất của 4 mô hình</text>
  <text x="676" y="336" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 15:</tspan> Lý do tăng cường 10k &amp; cấu trúc 1.145 mẫu bổ sung</text>

  <!-- Part 3 -->
  <rect x="56" y="408" width="572" height="246" rx="12" fill="{CARD}" stroke="{GREEN}" stroke-width="1.5"/>
  <rect x="56" y="408" width="572" height="44" rx="12" fill="{GREEN}"/>
  <rect x="56" y="438" width="572" height="14" fill="{GREEN}"/>
  <text x="80" y="436" font-family="{FONT}" font-size="16" font-weight="700" fill="#FFFFFF">PHẦN 3 · KẾT QUẢ ĐÁNH GIÁ &amp; SO SÁNH</text>
  <text x="604" y="436" font-family="{MONO}" font-size="12" font-weight="700" fill="#BBF7D0" text-anchor="end">Slide 16 – 20</text>
  <text x="80" y="484" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 17:</tspan> Biểu đồ ExpRate 4 mô hình trên CROHME 14/16/19</text>
  <text x="80" y="516" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 18:</tspan> Phân tích sâu hiệu năng CoMER (độ dài, TER, ngoặc)</text>
  <text x="80" y="548" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 19:</tspan> Phân tích sâu PosFormer, Ablation &amp; tập lồng MNE</text>
  <text x="80" y="580" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 20:</tspan> Bảng so sánh toàn diện cấu hình, thời lượng &amp; credit</text>

  <!-- Part 4 -->
  <rect x="652" y="408" width="572" height="246" rx="12" fill="{CARD}" stroke="{INK}" stroke-width="1.5"/>
  <rect x="652" y="408" width="572" height="44" rx="12" fill="{INK}"/>
  <rect x="652" y="438" width="572" height="14" fill="{INK}"/>
  <text x="676" y="436" font-family="{FONT}" font-size="16" font-weight="700" fill="#FFFFFF">PHẦN 4 · KẾT LUẬN &amp; HƯỚNG PHÁT TRIỂN</text>
  <text x="1200" y="436" font-family="{MONO}" font-size="12" font-weight="700" fill="#CBD5E1" text-anchor="end">Slide 21 – 22</text>
  <text x="676" y="484" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 21:</tspan> Giới thiệu phần tổng kết đề tài</text>
  <text x="676" y="516" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Slide 22:</tspan> Kết luận chính &amp; 4 hướng phát triển tiếp theo:</text>
  <text x="692" y="546" font-family="{FONT}" font-size="12.5" fill="{MUTED}">– Đánh giá AJS trực tiếp lúc validation cho PosFormer</text>
  <text x="692" y="572" font-family="{FONT}" font-size="12.5" fill="{MUTED}">– Ràng buộc cú pháp cân bằng ngoặc &#123;&#125; khi beam search</text>
  <text x="692" y="598" font-family="{FONT}" font-size="12.5" fill="{MUTED}">– Mở rộng huấn luyện với dữ liệu MathWriting</text>
"""
write_slide("02_table_of_contents.svg", slide_shell(2, TOTAL, "MỤC LỤC BÀI TRÌNH BÀY", "Cấu trúc 4 Phần của Báo cáo Thực nghiệm HMER", "Từ bài toán, kiến trúc mô hình, quy trình huấn luyện 8k → 10k đến đánh giá toàn diện và đề xuất", s02_toc_body))

# ==============================================================================
# SLIDE 03: SECTION 1 INTRO
# ==============================================================================
write_slide("03_sec1_intro.svg", section_divider(
    3, "PHẦN 1", "Bài toán & Kiến trúc Mô hình",
    "Đặt vấn đề nhận dạng biểu thức toán học viết tay 2D và phân tích chi tiết hai kiến trúc CoMER & PosFormer",
    ACCENT, ACCENT_BG,
    [
        ("SLIDE 04", "Bài toán HMER & Dữ liệu CROHME", "Thách thức cấu trúc 2D, coverage và thống kê bộ CROHME."),
        ("SLIDE 05", "Ví dụ thực tế CROHME 2014", "4 mẫu viết tay minh họa ca đúng và ca nhầm lẫn điển hình."),
        ("SLIDE 06", "Kiến trúc CoMER & Fusion ARM", "DenseNet-B, Transformer Decoder và cơ chế coverage song song."),
        ("SLIDE 07", "Kiến trúc PosFormer & Cổng IAC", "Nhánh Position Forest đa nhiệm và lọc ký hiệu cấu trúc."),
        ("SLIDE 08", "Cơ sở Toán học cốt lõi", "Công thức Exclusive Cumsum, IAC, Loss 2 chiều & Multi-task."),
        ("SLIDE 09", "Điểm mạnh & Điểm yếu", "Đối chiếu lý thuyết và thực nghiệm giữa CoMER và PosFormer."),
    ]
))

# ==============================================================================
# SLIDE 02: PROBLEM & CROHME DATASET
# ==============================================================================
s02_body = rf"""
  <rect x="56" y="138" width="564" height="444" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="80" y="172" font-family="{MONO}" font-size="11" font-weight="700" fill="{ACCENT}" letter-spacing="1.2">THÁCH THỨC BÀI TOÁN HMER</text>

  <rect x="80" y="192" width="516" height="84" rx="8" fill="{CARD_ALT}"/>
  <text x="96" y="218" font-family="{FONT}" font-size="14" font-weight="700" fill="{INK}">1. Cấu trúc không gian 2D phức tạp</text>
  <text x="96" y="242" font-family="{FONT}" font-size="12.5" fill="{MUTED}">Biểu thức như <tspan data-pptx-inline-formula="\frac{{\sqrt{{x^2+1}}}}{{y}}">√(x²+1)/y</tspan> chứa phân số, căn, chỉ số lồng nhau;</text>
  <text x="96" y="264" font-family="{FONT}" font-size="12.5" fill="{MUTED}">cần ánh xạ từ ảnh 2D sang chuỗi LaTeX 1D đúng cú pháp cây.</text>

  <rect x="80" y="288" width="516" height="84" rx="8" fill="{CARD_ALT}"/>
  <text x="96" y="314" font-family="{FONT}" font-size="14" font-weight="700" fill="{INK}">2. Bài toán Coverage (Under/Over-parsing)</text>
  <text x="96" y="336" font-family="{FONT}" font-size="12.5" fill="{MUTED}">Mô hình Attention dễ đọc lặp ký hiệu hoặc bỏ sót vùng ảnh khi</text>
  <text x="96" y="356" font-family="{FONT}" font-size="12.5" fill="{MUTED}">chuỗi dài (&gt;20 token) nếu không theo dõi lịch sử vùng đã quét.</text>

  <rect x="80" y="384" width="516" height="84" rx="8" fill="{CARD_ALT}"/>
  <text x="96" y="410" font-family="{FONT}" font-size="14" font-weight="700" fill="{INK}">3. Nhiễu từ Structure Symbols</text>
  <text x="96" y="432" font-family="{FONT}" font-size="12.5" fill="{MUTED}">Các ký hiệu cấu trúc (^, _, &#123;, &#125;, \limits) không có nét mực trực tiếp</text>
  <text x="96" y="452" font-family="{FONT}" font-size="12.5" fill="{MUTED}">trên ảnh nhưng vẫn sinh attention, làm nhiễu bản đồ coverage.</text>

  <rect x="80" y="480" width="516" height="84" rx="8" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1"/>
  <text x="96" y="506" font-family="{FONT}" font-size="14" font-weight="700" fill="{ACCENT}">4. Biến thiên nét viết tay &amp; dữ liệu ít</text>
  <text x="96" y="528" font-family="{FONT}" font-size="12.5" fill="{INK}">Chỉ có 8.834 mẫu train (nét trắng nền đen, dày ~3,7 px); dễ sai khi</text>
  <text x="96" y="548" font-family="{FONT}" font-size="12.5" fill="{INK}">gặp nét mảnh/đậm hoặc biểu thức dài (&gt;50 token chỉ đạt ~9%).</text>

  <rect x="644" y="138" width="580" height="444" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="668" y="172" font-family="{MONO}" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="1.2">THỐNG KÊ BỘ DỮ LIỆU CROHME (data/crohme)</text>

  <rect x="668" y="192" width="532" height="36" rx="4" fill="{INK}"/>
  <text x="684" y="215" font-family="{FONT}" font-size="12" font-weight="700" fill="#FFFFFF">Split</text>
  <text x="835" y="215" font-family="{FONT}" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="end">Số mẫu</text>
  <text x="935" y="215" font-family="{FONT}" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="end">H tv (max)</text>
  <text x="1055" y="215" font-family="{FONT}" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="end">W tv (max)</text>
  <text x="1184" y="215" font-family="{FONT}" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="end">Len tv / max</text>

  <rect x="668" y="232" width="532" height="40" fill="{CARD_ALT}"/>
  <text x="684" y="257" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">Train</text>
  <text x="835" y="257" font-family="{MONO}" font-size="12" fill="{INK}" text-anchor="end">8.834</text>
  <text x="935" y="257" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">93 (481)</text>
  <text x="1055" y="257" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">268 (2116)</text>
  <text x="1184" y="257" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">13 / 97</text>

  <rect x="668" y="274" width="532" height="40" fill="{CARD}"/>
  <text x="684" y="299" font-family="{FONT}" font-size="12" font-weight="700" fill="{BLUE}">CROHME 2014</text>
  <text x="835" y="299" font-family="{MONO}" font-size="12" fill="{INK}" text-anchor="end">986</text>
  <text x="935" y="299" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">94 (311)</text>
  <text x="1055" y="299" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">256 (1734)</text>
  <text x="1184" y="299" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">13 / 204</text>

  <rect x="668" y="316" width="532" height="40" fill="{CARD_ALT}"/>
  <text x="684" y="341" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">CROHME 2016</text>
  <text x="835" y="341" font-family="{MONO}" font-size="12" fill="{INK}" text-anchor="end">1.147</text>
  <text x="935" y="341" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">96 (297)</text>
  <text x="1055" y="341" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">276 (1399)</text>
  <text x="1184" y="341" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">14 / 113</text>

  <rect x="668" y="358" width="532" height="40" fill="{CARD}"/>
  <text x="684" y="383" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">CROHME 2019</text>
  <text x="835" y="383" font-family="{MONO}" font-size="12" fill="{INK}" text-anchor="end">1.199</text>
  <text x="935" y="383" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">100 (443)</text>
  <text x="1055" y="383" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">301 (1480)</text>
  <text x="1184" y="383" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">14 / 90</text>

  <rect x="668" y="416" width="532" height="148" rx="8" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1"/>
  <text x="684" y="442" font-family="{FONT}" font-size="13" font-weight="700" fill="{BLUE}">Chi tiết tiền xử lý &amp; Từ điển</text>
  <text x="684" y="466" font-family="{FONT}" font-size="12.5" fill="{INK}">• Ảnh BMP 8-bit nhị phân &#123;0, 255&#125;, nét trắng trên nền đen, lề ~12 px.</text>
  <text x="684" y="488" font-family="{FONT}" font-size="12.5" fill="{INK}">• CoMER dùng dictionary.txt cố định (113 token, gồm \Pi không có ở train).</text>
  <text x="684" y="510" font-family="{FONT}" font-size="12.5" fill="{INK}">• PosFormer dựng vocab từ tập train (112 token: 109 ký hiệu + 3 special).</text>
  <text x="684" y="532" font-family="{FONT}" font-size="12.5" fill="{INK}">• Phân bố độ dài 2014: 400 (≤10), 287 (11–20), 274 (21–50), 25 (&gt;50).</text>

  <rect x="56" y="600" width="1168" height="62" rx="8" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="80" y="627" font-family="{FONT}" font-size="13" font-weight="700" fill="{INK}">Tiêu chí đánh giá chuẩn:</text>
  <text x="255" y="627" font-family="{FONT}" font-size="13" fill="{MUTED}">ExpRate (%) — tỉ lệ khớp chính xác hoàn toàn chuỗi LaTeX; kèm các mức ≤1, ≤2, ≤3 lỗi (edit distance) và Token Error Rate (TER).</text>
  <text x="80" y="648" font-family="{FONT}" font-size="12.5" fill="{SOFT}">Checkpoint tốt nhất của cả hai mô hình được chọn trên CROHME 2014 (986 ảnh), sau đó kiểm thử độc lập trên CROHME 2016 và 2019.</text>
"""
write_slide("04_problem_and_dataset.svg", slide_shell(4, TOTAL, "PHẦN 1 · BÀI TOÁN & DỮ LIỆU", "Bài toán HMER & Bộ dữ liệu CROHME", "Thách thức nhận dạng cấu trúc toán học 2D và phân bố tập dữ liệu thực nghiệm", s02_body))

# ==============================================================================
# SLIDE 03: REAL CROHME EXAMPLES
# ==============================================================================
s03_body = f"""
  <rect x="56" y="138" width="274" height="432" rx="10" fill="{CARD}" stroke="{GREEN}" stroke-width="1.5"/>
  <rect x="74" y="156" width="106" height="24" rx="12" fill="{GREEN_BG}"/>
  <text x="127" y="172" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{GREEN}" text-anchor="middle">ĐƠN GIẢN · ĐÚNG</text>
  <text x="312" y="172" font-family="{MONO}" font-size="10.5" fill="{SOFT}" text-anchor="end">27_em_120</text>
  <rect x="74" y="192" width="238" height="144" rx="8" fill="#FFFFFF" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <image href="../images/ex_simple_27_em_120.png" x="86" y="204" width="214" height="120" preserveAspectRatio="xMidYMid meet"/>
  <text x="74" y="362" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{MUTED}">GROUND TRUTH:</text>
{block_formula("ex1-gt", 74, 370, 238, 66, r"\sqrt{15}", "√15", font_size=24, color=INK, align="center")}
  <line x1="74" y1="448" x2="312" y2="448" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <text x="74" y="472" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{GREEN}">CoMER: Đúng (ED = 0)</text>
  <text x="74" y="494" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{BLUE}">PosFormer: Đúng (ED = 0)</text>
  <text x="74" y="518" font-family="{FONT}" font-size="12" fill="{MUTED}">• Độ dài: 5 token (69×65 px).</text>
  <text x="74" y="540" font-family="{FONT}" font-size="12" fill="{MUTED}">• Nhóm ≤10: CoMER 72,8% | PF 71,5%.</text>

  <rect x="354" y="138" width="274" height="432" rx="10" fill="{CARD}" stroke="{GREEN}" stroke-width="1.5"/>
  <rect x="372" y="156" width="112" height="24" rx="12" fill="{GREEN_BG}"/>
  <text x="428" y="172" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{GREEN}" text-anchor="middle">TÍCH PHÂN · ĐÚNG</text>
  <text x="610" y="172" font-family="{MONO}" font-size="10.5" fill="{SOFT}" text-anchor="end">RIT_2014_228</text>
  <rect x="372" y="192" width="238" height="144" rx="8" fill="#FFFFFF" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <image href="../images/ex_nested_RIT_2014_228.png" x="384" y="204" width="214" height="120" preserveAspectRatio="xMidYMid meet"/>
  <text x="372" y="362" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{MUTED}">GROUND TRUTH:</text>
{block_formula("ex2-gt", 372, 370, 238, 66, r"\int u^8 \frac{du}{12}", "∫ u⁸ (du / 12)", font_size=22, color=INK, align="center")}
  <line x1="372" y1="448" x2="610" y2="448" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <text x="372" y="472" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{GREEN}">CoMER: Đúng (ED = 0)</text>
  <text x="372" y="494" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{BLUE}">PosFormer: Đúng (ED = 0)</text>
  <text x="372" y="518" font-family="{FONT}" font-size="12" fill="{MUTED}">• Độ dài: 12 token (145×106 px).</text>
  <text x="372" y="540" font-family="{FONT}" font-size="12" fill="{MUTED}">• Cả 2 xử lý tốt tích phân + phân số.</text>

  <rect x="652" y="138" width="274" height="432" rx="10" fill="{CARD}" stroke="{BLUE}" stroke-width="1.5"/>
  <rect x="670" y="156" width="120" height="24" rx="12" fill="{BLUE_BG}"/>
  <text x="730" y="172" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{BLUE}" text-anchor="middle">MŨ LỒNG · ĐÚNG</text>
  <text x="908" y="172" font-family="{MONO}" font-size="10.5" fill="{SOFT}" text-anchor="end">513_em_311</text>
  <rect x="670" y="192" width="238" height="144" rx="8" fill="#FFFFFF" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <image href="../images/ex_nested_513_em_311.png" x="682" y="204" width="214" height="120" preserveAspectRatio="xMidYMid meet"/>
  <text x="670" y="362" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{MUTED}">GROUND TRUTH:</text>
{block_formula("ex3-gt", 670, 370, 238, 66, r"10^{\frac{1}{10}}", "10^(1/10)", font_size=24, color=INK, align="center")}
  <line x1="670" y1="448" x2="908" y2="448" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <text x="670" y="472" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{GREEN}">CoMER: Đúng (ED = 0)</text>
  <text x="670" y="494" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{RED}">PosFormer: Sai 1 token (ED = 1)</text>
  <text x="670" y="518" font-family="{FONT}" font-size="12" fill="{INK}">• Nhầm 0 → <tspan font-weight="700" fill="{RED}">n</tspan> ở mẫu số (1/(1n)).</text>
  <text x="670" y="540" font-family="{FONT}" font-size="12" fill="{MUTED}">• Đúng cấu trúc mũ lồng (121×139 px).</text>

  <rect x="950" y="138" width="274" height="432" rx="10" fill="{CARD}" stroke="{RED}" stroke-width="1.5"/>
  <rect x="968" y="156" width="124" height="24" rx="12" fill="{RED_BG}"/>
  <text x="1030" y="172" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{RED}" text-anchor="middle">CA LỖI · ED = 2</text>
  <text x="1206" y="172" font-family="{MONO}" font-size="10.5" fill="{SOFT}" text-anchor="end">RIT_2014_101</text>
  <rect x="968" y="192" width="238" height="144" rx="8" fill="#FFFFFF" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <image href="../images/ex_error_RIT_2014_101.png" x="980" y="204" width="214" height="120" preserveAspectRatio="xMidYMid meet"/>
  <text x="968" y="362" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{MUTED}">GROUND TRUTH:</text>
{block_formula("ex4-gt", 968, 370, 238, 66, r"\frac{1}{2}\left(1-\sqrt{\frac{\gamma}{1+\gamma_0}}\right)", "1/2 (1 - √(γ / (1 + γ₀)))", font_size=18, color=INK, align="center")}
  <line x1="968" y1="448" x2="1206" y2="448" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <text x="968" y="472" font-family="{FONT}" font-size="12" font-weight="700" fill="{RED}">CoMER (ED = 3): <tspan font-weight="400" fill="{INK}">γ → 8, thiếu &#125;</tspan></text>
  <text x="968" y="494" font-family="{FONT}" font-size="12" font-weight="700" fill="{BLUE}">PosFormer (ED = 2): <tspan font-weight="400" fill="{INK}">ít lỗi hơn!</tspan></text>
  <text x="968" y="518" font-family="{FONT}" font-size="12" fill="{INK}">• Đúng γ tử số; nhầm γ₀ → <tspan font-weight="700" fill="{RED}">f₀</tspan>, thiếu &#125;.</text>
  <text x="968" y="540" font-family="{FONT}" font-size="12" fill="{MUTED}">• ~3% dự đoán mất cân bằng &#123;&#125;.</text>

  <rect x="56" y="590" width="1168" height="72" rx="8" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1"/>
  <text x="80" y="618" font-family="{FONT}" font-size="13.5" font-weight="700" fill="{ACCENT}">Phân tích theo độ dài chuỗi trên CoMER (CROHME 2014 / 2016 / 2019):</text>
  <text x="80" y="644" font-family="{FONT}" font-size="13" fill="{INK}">• ≤10 token: <tspan font-weight="700">72,75% / 74,82% / 77,26%</tspan>   |   11–20 token: <tspan font-weight="700">62,02% / 57,01% / 64,85%</tspan>   |   21–50 token: <tspan font-weight="700">49,27% / 48,58% / 40,64%</tspan>   |   &gt;50 token: <tspan font-weight="700" fill="{RED}">8,00% / 10,26% / 9,09%</tspan></text>
"""
write_slide("05_crohme_examples.svg", slide_shell(5, TOTAL, "PHẦN 1 · VÍ DỤ THỰC TẾ CROHME", "Mẫu ảnh CROHME 2014 & Phân tích ca đúng / sai", "4 mẫu ảnh thực tế (nét đen trên nền trắng) minh họa từ biểu thức đơn giản đến cấu trúc lồng sâu", s03_body))

# ==============================================================================
# SLIDE 04: CoMER ARCHITECTURE DIAGRAM (diagram-design/type-architecture.md)
# ==============================================================================
s04_body = f"""
  <!-- Zone 1: Visual Encoder -->
  <rect x="56" y="136" width="536" height="220" rx="8" fill="{CARD}" stroke="{RULE}" stroke-width="1.2"/>
  <rect x="72" y="128" width="160" height="16" rx="3" fill="{BG}"/>
  <text x="152" y="140" font-family="{MONO}" font-size="10" font-weight="700" fill="{SOFT}" text-anchor="middle" letter-spacing="1.2">VISUAL ENCODER</text>

  <!-- Zone 2: Transformer Decoder (3 layers) -->
  <rect x="616" y="136" width="608" height="220" rx="8" fill="{CARD}" stroke="{ACCENT}" stroke-width="1.2"/>
  <rect x="632" y="128" width="230" height="16" rx="3" fill="{BG}"/>
  <text x="747" y="140" font-family="{MONO}" font-size="10" font-weight="700" fill="{ACCENT}" text-anchor="middle" letter-spacing="1.2">TRANSFORMER DECODER (3 LỚP)</text>

  <!-- Zone 3: Internal ARM Pipeline -->
  <rect x="56" y="384" width="1168" height="278" rx="8" fill="{CARD}" stroke="{BLUE}" stroke-width="1.2"/>
  <rect x="72" y="376" width="340" height="16" rx="3" fill="{BG}"/>
  <text x="242" y="388" font-family="{MONO}" font-size="10" font-weight="700" fill="{BLUE}" text-anchor="middle" letter-spacing="1.2">LUỒNG BÊN TRONG ARM (FUSION COVERAGE)</text>

  <!-- Connectors drawn BEFORE boxes (z-order) -->
  <!-- Top row arrows -->
  <line x1="168" y1="226" x2="196" y2="226" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="296" y1="226" x2="324" y2="226" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="444" y1="226" x2="472" y2="226" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="572" y1="226" x2="640" y2="226" stroke="{ACCENT}" stroke-width="1.8" marker-end="url(#arr-accent)"/>
  <line x1="772" y1="226" x2="804" y2="226" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="948" y1="226" x2="980" y2="226" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="1076" y1="226" x2="1104" y2="226" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <!-- Orthogonal connector from Cross-Attn+ARM down to ARM detail zone -->
  <path d="M 876,268 V 370 H 128 V 418" fill="none" stroke="{ACCENT}" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#arr-accent)"/>

  <!-- Top Row Nodes: Encoder -->
  <rect x="72" y="184" width="96" height="84" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="120" y="212" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}" text-anchor="middle">Ảnh xám</text>
  <text x="120" y="232" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">[B, 1, H, W]</text>
  <text x="120" y="252" font-family="{FONT}" font-size="10" fill="{SOFT}" text-anchor="middle">Nét trắng/đen</text>

  <rect x="196" y="184" width="100" height="84" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="246" y="210" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}" text-anchor="middle">Stem</text>
  <text x="246" y="230" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">Conv7×7/2</text>
  <text x="246" y="248" font-family="{MONO}" font-size="10" fill="{SOFT}" text-anchor="middle">BN+MaxPool</text>

  <rect x="324" y="184" width="120" height="84" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="384" y="208" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}" text-anchor="middle">3× DenseBlock</text>
  <text x="384" y="228" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">16 bottle, k=24</text>
  <text x="384" y="248" font-family="{MONO}" font-size="10" fill="{SOFT}" text-anchor="middle">+Trans (θ=0.5)</text>

  <rect x="472" y="184" width="100" height="84" rx="6" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.2"/>
  <text x="522" y="208" font-family="{FONT}" font-size="12" font-weight="700" fill="{BLUE}" text-anchor="middle">Conv1×1+PE</text>
  <text x="522" y="228" font-family="{MONO}" font-size="9.5" fill="{INK}" text-anchor="middle">[B,H/16,W/16,</text>
  <text x="522" y="244" font-family="{MONO}" font-size="9.5" fill="{INK}" text-anchor="middle">256] + 2D PE</text>

  <!-- Tensor label on bridge arrow -->
  <rect x="576" y="200" width="60" height="18" rx="3" fill="{BG}"/>
  <text x="606" y="213" font-family="{MONO}" font-size="9.5" font-weight="700" fill="{ACCENT}" text-anchor="middle">Memory</text>

  <!-- Top Row Nodes: Decoder -->
  <rect x="640" y="184" width="132" height="84" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="706" y="208" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}" text-anchor="middle">Masked Self-Attn</text>
  <text x="706" y="228" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">[2B, T, 256]</text>
  <text x="706" y="248" font-family="{FONT}" font-size="10" fill="{SOFT}" text-anchor="middle">nhead=8 (L2R+R2L)</text>

  <rect x="804" y="184" width="144" height="84" rx="6" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1.8"/>
  <text x="876" y="210" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{ACCENT}" text-anchor="middle">Cross-Attn + ARM</text>
  <text x="876" y="230" font-family="{MONO}" font-size="10" fill="{INK}" text-anchor="middle">Từ lớp 2 trở đi</text>
  <text x="876" y="248" font-family="{FONT}" font-size="10" fill="{MUTED}" text-anchor="middle">Chia sẻ trọng số ARM</text>

  <rect x="980" y="184" width="96" height="84" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="1028" y="212" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}" text-anchor="middle">FFN</text>
  <text x="1028" y="232" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">dim_ff=1024</text>
  <text x="1028" y="252" font-family="{FONT}" font-size="10" fill="{SOFT}" text-anchor="middle">drop=0.3</text>

  <rect x="1104" y="184" width="102" height="84" rx="6" fill="{INK}"/>
  <text x="1155" y="210" font-family="{FONT}" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">Linear +</text>
  <text x="1155" y="228" font-family="{FONT}" font-size="12" font-weight="700" fill="#FFFFFF" text-anchor="middle">Softmax</text>
  <text x="1155" y="250" font-family="{MONO}" font-size="10" fill="#FED7AA" text-anchor="middle">113 vocab</text>

  <!-- Bidirectional L2R/R2L note inside Encoder/Decoder -->
  <rect x="72" y="286" width="500" height="52" rx="6" fill="{CARD_ALT}"/>
  <text x="88" y="308" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}">Thông số Encoder:</text>
  <text x="212" y="308" font-family="{FONT}" font-size="11.5" fill="{MUTED}">48 → 432 → 216 → 600 → 300 → 684 → Conv1×1 (256 kênh), dropout=0.2</text>
  <text x="88" y="326" font-family="{FONT}" font-size="11.5" fill="{SOFT}">Giảm độ phân giải không gian 16× (H/16 × W/16), chuẩn hóa LayerNorm sau 2D PE.</text>

  <rect x="640" y="286" width="566" height="52" rx="6" fill="{ACCENT_BG}"/>
  <text x="656" y="308" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{ACCENT}">Huấn luyện 2 chiều L2R + R2L [2B, T, 256]:</text>
  <text x="936" y="308" font-family="{FONT}" font-size="11.5" fill="{INK}">Ghép chuỗi xuôi &amp; ngược vào cùng batch;</text>
  <text x="656" y="326" font-family="{FONT}" font-size="11.5" fill="{INK}">Khi test dùng Approximate Joint Search (beam=10, KV-cache) chấm lại hai chiều.</text>

  <!-- Bottom Row: Internal ARM Flow (10 steps) -->
  <!-- Arrows first -->
  <line x1="176" y1="454" x2="200" y2="454" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="300" y1="454" x2="324" y2="454" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="436" y1="454" x2="460" y2="454" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="564" y1="454" x2="588" y2="454" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="704" y1="454" x2="728" y2="454" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="836" y1="454" x2="860" y2="454" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="976" y1="454" x2="1000" y2="454" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="1104" y1="454" x2="1126" y2="454" stroke="{ACCENT}" stroke-width="1.8" marker-end="url(#arr-accent)"/>

  <!-- ARM Step Boxes -->
  <rect x="80" y="420" width="96" height="68" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="128" y="446" font-family="{MONO}" font-size="11" font-weight="700" fill="{INK}" text-anchor="middle">E (Raw)</text>
  <text x="128" y="466" font-family="{FONT}" font-size="10.5" fill="{MUTED}" text-anchor="middle">Q·Kᵀ / √d_k</text>

  <rect x="200" y="420" width="100" height="68" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="250" y="446" font-family="{MONO}" font-size="11" font-weight="700" fill="{INK}" text-anchor="middle">Softmax</text>
  <text x="250" y="466" font-family="{MONO}" font-size="10.5" fill="{MUTED}" text-anchor="middle">→ A (mask)</text>

  <rect x="324" y="420" width="112" height="68" rx="6" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.2"/>
  <text x="380" y="444" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{BLUE}" text-anchor="middle">Excl. Cumsum</text>
  <text x="380" y="464" font-family="{MONO}" font-size="10" fill="{INK}" text-anchor="middle">C = Σ(i&lt;t) A</text>

  <rect x="460" y="420" width="104" height="68" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="512" y="444" font-family="{FONT}" font-size="11" font-weight="700" fill="{INK}" text-anchor="middle">Reshape 2D</text>
  <text x="512" y="464" font-family="{MONO}" font-size="9.5" fill="{MUTED}" text-anchor="middle">[cross; self] 2h</text>

  <rect x="588" y="420" width="116" height="68" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="646" y="444" font-family="{MONO}" font-size="11" font-weight="700" fill="{INK}" text-anchor="middle">Conv5×5+ReLU</text>
  <text x="646" y="464" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">d_c=32 (pad=0)</text>

  <rect x="728" y="420" width="108" height="68" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="782" y="444" font-family="{MONO}" font-size="11" font-weight="700" fill="{INK}" text-anchor="middle">Conv1×1 (Lin)</text>
  <text x="782" y="464" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">d_c → h heads</text>

  <rect x="860" y="420" width="116" height="68" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="918" y="444" font-family="{MONO}" font-size="11" font-weight="700" fill="{INK}" text-anchor="middle">Masked BN</text>
  <text x="918" y="464" font-family="{FONT}" font-size="10" fill="{MUTED}" text-anchor="middle">chỉ ô không pad</text>

  <rect x="1000" y="420" width="104" height="68" rx="6" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1.2"/>
  <text x="1052" y="444" font-family="{MONO}" font-size="11" font-weight="700" fill="{ACCENT}" text-anchor="middle">R → Ê = E − R</text>
  <text x="1052" y="464" font-family="{FONT}" font-size="10" fill="{INK}" text-anchor="middle">Trừ năng lượng</text>

  <rect x="1126" y="420" width="80" height="68" rx="6" fill="{ACCENT}"/>
  <text x="1166" y="448" font-family="{MONO}" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="middle">Softmax</text>
  <text x="1166" y="466" font-family="{MONO}" font-size="10.5" fill="#FFE4D6" text-anchor="middle">→ Ã</text>

  <!-- ARM bottom summary strip -->
  <rect x="80" y="512" width="1126" height="128" rx="8" fill="{CARD_ALT}"/>
  <text x="100" y="538" font-family="{FONT}" font-size="13" font-weight="700" fill="{INK}">Ý nghĩa thiết kế bên trong CoMER Fusion:</text>
  <text x="100" y="562" font-family="{FONT}" font-size="12.5" fill="{MUTED}">• <tspan font-weight="700" fill="{INK}">Fusion [cross; self]:</tspan> kết hợp lịch sử attention của cả bản thân lớp hiện tại và lớp trước đó (2h = 16 kênh), giúp ngữ cảnh phủ không gian đầy đủ hơn.</text>
  <text x="100" y="586" font-family="{FONT}" font-size="12.5" fill="{MUTED}">• <tspan font-weight="700" fill="{INK}">Che vùng pad nghiêm ngặt:</tspan> đặt R = 0 tại vùng pad và tính thống kê BatchNorm chỉ trên ô ảnh thật, đảm bảo không rò rỉ thông tin padding.</text>
  <text x="100" y="610" font-family="{FONT}" font-size="12.5" fill="{MUTED}">• <tspan font-weight="700" fill="{INK}">Quy mô gọn:</tspan> Tổng <tspan font-weight="700" fill="{ACCENT}">6.375.937 tham số (6,38M)</tspan> · Giải mã với KV-cache giảm thời gian CPU từ 121s xuống 12,5s (~10×).</text>
"""
write_slide("06_arch_comer_diagram.svg", slide_shell(6, TOTAL, "PHẦN 1 · KIẾN TRÚC COMER", "Sơ đồ Kiến trúc Chi tiết CoMER & Luồng ARM", "Từ ảnh xám [B,1,H,W] qua DenseNet-B, Transformer Decoder 3 lớp và chi tiết luồng Fusion ARM", s04_body, ARROW_DEFS))

# ==============================================================================
# SLIDE 05: PosFormer ARCHITECTURE DIAGRAM (diagram-design/type-architecture.md)
# ==============================================================================
s05_body = f"""
  <!-- Zone 1: Shared Backbone -->
  <rect x="56" y="136" width="260" height="328" rx="8" fill="{CARD}" stroke="{RULE}" stroke-width="1.2"/>
  <rect x="72" y="128" width="170" height="16" rx="3" fill="{BG}"/>
  <text x="157" y="140" font-family="{MONO}" font-size="10" font-weight="700" fill="{SOFT}" text-anchor="middle" letter-spacing="1.2">SHARED BACKBONE</text>

  <!-- Zone 2: Recognition Branch (Top) -->
  <rect x="340" y="136" width="884" height="156" rx="8" fill="{CARD}" stroke="{ACCENT}" stroke-width="1.2"/>
  <rect x="356" y="128" width="250" height="16" rx="3" fill="{BG}"/>
  <text x="481" y="140" font-family="{MONO}" font-size="10" font-weight="700" fill="{ACCENT}" text-anchor="middle" letter-spacing="1.2">NHÁNH 1: RECOGNITION (TRAIN + INFER)</text>

  <!-- Zone 3: Position Forest Branch (Middle) -->
  <rect x="340" y="308" width="884" height="156" rx="8" fill="{CARD}" stroke="{BLUE}" stroke-width="1.2" stroke-dasharray="5,3"/>
  <rect x="356" y="300" width="330" height="16" rx="3" fill="{BG}"/>
  <text x="521" y="312" font-family="{MONO}" font-size="10" font-weight="700" fill="{BLUE}" text-anchor="middle" letter-spacing="1.2">NHÁNH 2: POSITION FOREST (CHỈ KHI TRAIN)</text>

  <!-- Zone 4: IAC Gate inside ARM -->
  <rect x="56" y="484" width="1168" height="178" rx="8" fill="{CARD}" stroke="{ACCENT}" stroke-width="1.2"/>
  <rect x="72" y="476" width="380" height="16" rx="3" fill="{BG}"/>
  <text x="262" y="488" font-family="{MONO}" font-size="10" font-weight="700" fill="{ACCENT}" text-anchor="middle" letter-spacing="1.2">CỔNG IAC (IMPLICIT ATTENTION CORRECTION) TRONG ARM</text>

  <!-- Orthogonal Connectors BEFORE boxes -->
  <!-- Backbone vertical -->
  <line x1="186" y1="224" x2="186" y2="256" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="186" y1="326" x2="186" y2="358" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <!-- Memory to Rec Decoder & PF Decoder (routed cleanly around embedding boxes) -->
  <path d="M 288,386 H 300 Q 308,386 308,378 V 160 Q 308,152 316,152 H 708 Q 716,152 716,160 V 168" fill="none" stroke="{ACCENT}" stroke-width="1.6" marker-end="url(#arr-accent)"/>
  <path d="M 288,406 H 300 Q 308,406 308,414 V 444 Q 308,452 316,452 H 708 Q 716,452 716,444 V 432" fill="none" stroke="{BLUE}" stroke-width="1.6" marker-end="url(#arr-blue)"/>
  <!-- Rec branch horizontal -->
  <line x1="564" y1="214" x2="612" y2="214" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="820" y1="214" x2="868" y2="214" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="1028" y1="214" x2="1076" y2="214" stroke="{ACCENT}" stroke-width="1.5" marker-end="url(#arr-accent)"/>
  <!-- PF branch horizontal -->
  <line x1="484" y1="386" x2="512" y2="386" stroke="{BLUE}" stroke-width="1.5" marker-end="url(#arr-blue)"/>
  <line x1="596" y1="386" x2="612" y2="386" stroke="{BLUE}" stroke-width="1.5" marker-end="url(#arr-blue)"/>
  <!-- Shared weights vertical dashed between decoders -->
  <line x1="716" y1="262" x2="716" y2="340" stroke="{MUTED}" stroke-width="1.3" stroke-dasharray="4,3"/>
  <!-- PF Decoder to 2 heads -->
  <path d="M 820,386 H 844 V 358 H 868" fill="none" stroke="{BLUE}" stroke-width="1.5" marker-end="url(#arr-blue)"/>
  <path d="M 844,386 V 418 H 868" fill="none" stroke="{BLUE}" stroke-width="1.5" marker-end="url(#arr-blue)"/>
  <!-- 2 heads to L_pos -->
  <path d="M 1036,358 H 1056 V 386 H 1076" fill="none" stroke="{BLUE}" stroke-width="1.5" marker-end="url(#arr-blue)"/>
  <path d="M 1036,418 H 1056 V 386" fill="none" stroke="{BLUE}" stroke-width="1.5"/>

  <!-- Backbone Nodes -->
  <rect x="84" y="160" width="204" height="64" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="186" y="186" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{INK}" text-anchor="middle">Ảnh xám [B, 1, H, W]</text>
  <text x="186" y="206" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">Scale aug [0.7, 1.4]</text>

  <rect x="84" y="256" width="204" height="70" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="186" y="284" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{INK}" text-anchor="middle">DenseNet-B Encoder</text>
  <text x="186" y="304" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">k=24, 3×16, θ=0.5</text>

  <rect x="84" y="358" width="204" height="76" rx="6" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.2"/>
  <text x="186" y="384" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{BLUE}" text-anchor="middle">Conv1×1 + 2D PE</text>
  <text x="186" y="404" font-family="{MONO}" font-size="10" fill="{INK}" text-anchor="middle">[B, H/16, W/16, 256]</text>
  <text x="186" y="422" font-family="{FONT}" font-size="10" fill="{MUTED}" text-anchor="middle">Memory dùng chung</text>

  <!-- Branch 1: Recognition Nodes -->
  <rect x="364" y="172" width="200" height="84" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="464" y="200" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}" text-anchor="middle">LaTeX Embedding</text>
  <text x="464" y="220" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">[2B, T, 256] + 1D PE</text>
  <text x="464" y="238" font-family="{FONT}" font-size="10" fill="{SOFT}" text-anchor="middle">112 vocab (L2R + R2L)</text>

  <rect x="612" y="168" width="208" height="92" rx="6" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1.5"/>
  <text x="716" y="196" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{ACCENT}" text-anchor="middle">Decoder 3 lớp + ARM + IAC</text>
  <text x="716" y="218" font-family="{MONO}" font-size="10" fill="{INK}" text-anchor="middle">d=256, nhead=8, ff=1024</text>
  <text x="716" y="238" font-family="{FONT}" font-size="10" fill="{MUTED}" text-anchor="middle">Dùng chung trọng số 2 nhánh</text>

  <rect x="868" y="172" width="160" height="84" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="948" y="202" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{INK}" text-anchor="middle">Symbol Head</text>
  <text x="948" y="222" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="middle">Linear 256 → 112</text>
  <text x="948" y="240" font-family="{FONT}" font-size="10" fill="{SOFT}" text-anchor="middle">Dự đoán ký hiệu</text>

  <rect x="1076" y="176" width="124" height="76" rx="6" fill="{ACCENT}"/>
  <text x="1138" y="208" font-family="{MONO}" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">L_rec</text>
  <text x="1138" y="230" font-family="{FONT}" font-size="11" fill="#FFE4D6" text-anchor="middle">CE 2 chiều</text>

  <!-- Branch 2: Position Forest Nodes -->
  <rect x="364" y="344" width="120" height="84" rx="6" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1"/>
  <text x="424" y="370" font-family="{FONT}" font-size="12" font-weight="700" fill="{BLUE}" text-anchor="middle">Algorithm 1</text>
  <text x="424" y="390" font-family="{MONO}" font-size="10" fill="{INK}" text-anchor="middle">Mã hóa M/L/R</text>
  <text x="424" y="408" font-family="{FONT}" font-size="10" fill="{MUTED}" text-anchor="middle">Position Forest</text>

  <rect x="512" y="344" width="84" height="84" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="554" y="372" font-family="{FONT}" font-size="11" font-weight="700" fill="{INK}" text-anchor="middle">ID Emb</text>
  <text x="554" y="392" font-family="{MONO}" font-size="9.5" fill="{MUTED}" text-anchor="middle">[2B,T,256]</text>

  <rect x="612" y="340" width="208" height="92" rx="6" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.5"/>
  <text x="716" y="370" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{BLUE}" text-anchor="middle">Decoder (Dùng chung)</text>
  <text x="716" y="392" font-family="{MONO}" font-size="10" fill="{INK}" text-anchor="middle">Shared weights với Nhánh 1</text>
  <text x="716" y="410" font-family="{FONT}" font-size="10" fill="{MUTED}" text-anchor="middle">Học cấu trúc cây 2D</text>

  <rect x="868" y="330" width="168" height="54" rx="6" fill="{CARD_ALT}" stroke="{BLUE}" stroke-width="1"/>
  <text x="952" y="352" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}" text-anchor="middle">Nested Level Head</text>
  <text x="952" y="370" font-family="{MONO}" font-size="10" fill="{BLUE}" text-anchor="middle">4 lớp (depth 0..3)</text>

  <rect x="868" y="392" width="168" height="54" rx="6" fill="{CARD_ALT}" stroke="{BLUE}" stroke-width="1"/>
  <text x="952" y="414" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}" text-anchor="middle">Rel Pos Head</text>
  <text x="952" y="432" font-family="{MONO}" font-size="10" fill="{BLUE}" text-anchor="middle">6 lớp (quan hệ vị trí)</text>

  <rect x="1076" y="348" width="124" height="76" rx="6" fill="{BLUE}"/>
  <text x="1138" y="376" font-family="{MONO}" font-size="13" font-weight="700" fill="#FFFFFF" text-anchor="middle">L_pos</text>
  <text x="1138" y="396" font-family="{FONT}" font-size="10.5" fill="#DBEAFE" text-anchor="middle">13K params</text>
  <text x="1138" y="412" font-family="{FONT}" font-size="10" fill="#FEF08A" text-anchor="middle">(Bỏ khi Infer!)</text>

  <!-- Zone 4: IAC Gate Internal Flow -->
  <line x1="212" y1="546" x2="256" y2="546" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="436" y1="546" x2="480" y2="546" stroke="{ACCENT}" stroke-width="1.8" marker-end="url(#arr-accent)"/>
  <line x1="680" y1="546" x2="724" y2="546" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>
  <line x1="904" y1="546" x2="948" y2="546" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#arr-muted)"/>

  <rect x="80" y="514" width="132" height="64" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="146" y="540" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{INK}" text-anchor="middle">Attention Ẽ^(i)</text>
  <text x="146" y="560" font-family="{FONT}" font-size="10.5" fill="{MUTED}" text-anchor="middle">Sau Cross-Attn</text>

  <rect x="256" y="514" width="180" height="64" rx="6" fill="{RED_BG}" stroke="{RED}" stroke-width="1.2"/>
  <text x="346" y="538" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{RED}" text-anchor="middle">Kiểm tra tập Ω</text>
  <text x="346" y="558" font-family="{MONO}" font-size="10.5" fill="{INK}" text-anchor="middle">&#123; ^, _, &#123;, &#125;, \limits &#125;</text>

  <rect x="480" y="514" width="200" height="64" rx="6" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1.5"/>
  <text x="580" y="538" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{ACCENT}" text-anchor="middle">Cổng IAC: Ẽ ⊙ I_Ω(y)</text>
  <text x="580" y="558" font-family="{FONT}" font-size="10.5" fill="{INK}" text-anchor="middle">I_Ω=0 nếu y∈Ω, ngược lại 1</text>

  <rect x="724" y="514" width="180" height="64" rx="6" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.2"/>
  <text x="814" y="538" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{BLUE}" text-anchor="middle">Excl. Cumsum</text>
  <text x="814" y="558" font-family="{FONT}" font-size="10.5" fill="{INK}" text-anchor="middle">Chỉ cộng nét chữ thật</text>

  <rect x="948" y="514" width="252" height="64" rx="6" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="1074" y="538" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}" text-anchor="middle">ARM Fusion → Ê = E − R</text>
  <text x="1074" y="558" font-family="{FONT}" font-size="10.5" fill="{MUTED}" text-anchor="middle">6,43M (train) → 6,42M (infer)</text>

  <text x="80" y="616" font-family="{FONT}" font-size="12.5" fill="{MUTED}">• <tspan font-weight="700" fill="{INK}">Tại sao cần IAC?</tspan> Các ký hiệu cấu trúc (^ _ &#123; &#125; \limits) không có nét mực trên ảnh. Nếu cộng dồn vào coverage như CoMER, bản đồ phủ bị nhiễu;</text>
  <text x="80" y="638" font-family="{FONT}" font-size="12.5" fill="{MUTED}">  IAC nhân với mặt nạ I_Ω(y)=0 trước khi cumsum, giữ coverage sạch sẽ mà <tspan font-weight="700" fill="{GREEN}">không phát sinh thêm tham số</tspan>.</text>
"""
write_slide("07_arch_posformer_diagram.svg", slide_shell(7, TOTAL, "PHẦN 1 · KIẾN TRÚC POSFORMER", "Sơ đồ Kiến trúc Chi tiết PosFormer & Cổng IAC", "Hai nhánh song song (Recognition + Position Forest) khi huấn luyện và cơ chế lọc structure symbols IAC", s05_body, ARROW_DEFS))

# ==============================================================================
# SLIDE 06: MATHEMATICAL FORMULATIONS (native-formula.md)
# ==============================================================================
s06_body = f"""
  <!-- Left Card: CoMER Formulas -->
  <rect x="56" y="138" width="572" height="524" rx="10" fill="{CARD}" stroke="{ACCENT}" stroke-width="1.5"/>
  <rect x="56" y="138" width="572" height="42" rx="10" fill="{ACCENT}"/>
  <rect x="56" y="166" width="572" height="14" fill="{ACCENT}"/>
  <text x="80" y="165" font-family="{FONT}" font-size="15.5" font-weight="700" fill="#FFFFFF">Công thức Toán học — CoMER (ARM &amp; BTTR)</text>

  <text x="80" y="212" font-family="{FONT}" font-size="13" font-weight="700" fill="{INK}">1. Tích lũy Coverage loại trừ bước hiện tại (Exclusive Cumsum):</text>
  <image href="../images/formula_comer_1.png" x="80" y="218" width="524" height="72" preserveAspectRatio="xMidYMid meet"/>
  <text x="80" y="304" font-family="{FONT}" font-size="12" fill="{MUTED}">Bước t chỉ sử dụng tổng attention từ các bước 0..t−1 (tránh rò thông tin tương lai).</text>

  <text x="80" y="344" font-family="{FONT}" font-size="13" font-weight="700" fill="{INK}">2. Tinh chỉnh năng lượng Attention trước Softmax:</text>
  <image href="../images/formula_comer_2.png" x="80" y="350" width="524" height="72" preserveAspectRatio="xMidYMid meet"/>
  <text x="80" y="434" font-family="{FONT}" font-size="12" fill="{MUTED}">R = MaskedBN(Conv1×1(ReLU(Conv5×5([C_cross; C_self])))) từ lớp Decoder thứ 2.</text>

  <text x="80" y="476" font-family="{FONT}" font-size="13" font-weight="700" fill="{INK}">3. Hàm mất mát 2 chiều (Bidirectional Cross-Entropy):</text>
  <image href="../images/formula_comer_3.png" x="80" y="486" width="524" height="88" preserveAspectRatio="xMidYMid meet"/>
  <text x="80" y="596" font-family="{FONT}" font-size="12" fill="{MUTED}">Trung bình trên mọi token không phải pad của cả hai chiều L2R và R2L.</text>
  <text x="80" y="618" font-family="{FONT}" font-size="12" fill="{MUTED}">• Suy luận AJS (beam=10): Điểm = Σ log p / (len)^α (α = 1,0).</text>

  <!-- Right Card: PosFormer Formulas -->
  <rect x="652" y="138" width="572" height="524" rx="10" fill="{CARD}" stroke="{BLUE}" stroke-width="1.5"/>
  <rect x="652" y="138" width="572" height="42" rx="10" fill="{BLUE}"/>
  <rect x="652" y="166" width="572" height="14" fill="{BLUE}"/>
  <text x="676" y="165" font-family="{FONT}" font-size="15.5" font-weight="700" fill="#FFFFFF">Công thức Toán học — PosFormer (PF &amp; IAC)</text>

  <text x="676" y="212" font-family="{FONT}" font-size="13" font-weight="700" fill="{INK}">1. Biểu thức minh họa cây Position Forest (Algorithm 1):</text>
  <image href="../images/formula_pf_1.png" x="676" y="218" width="524" height="80" preserveAspectRatio="xMidYMid meet"/>
  <text x="676" y="314" font-family="{FONT}" font-size="12" fill="{MUTED}">Mỗi ký hiệu được gán nhãn độ sâu lồng nhau (4 lớp) &amp; quan hệ vị trí (6 lớp).</text>

  <text x="676" y="352" font-family="{FONT}" font-size="13" font-weight="700" fill="{INK}">2. Implicit Attention Correction (IAC) lọc tập Ω = &#123;^, _, &#123;, &#125;, \limits&#125;:</text>
  <image href="../images/formula_pf_2.png" x="676" y="360" width="524" height="86" preserveAspectRatio="xMidYMid meet"/>
  <text x="676" y="464" font-family="{FONT}" font-size="12" fill="{MUTED}">Chỉ tích lũy coverage đối với ký hiệu có nét mực thật (I_Ω = 1).</text>

  <text x="676" y="502" font-family="{FONT}" font-size="13" font-weight="700" fill="{INK}">3. Hàm mục tiêu đa nhiệm (Multi-task Loss):</text>
  <image href="../images/formula_pf_3.png" x="676" y="510" width="524" height="78" preserveAspectRatio="xMidYMid meet"/>
  <text x="676" y="606" font-family="{FONT}" font-size="12" fill="{MUTED}">Thực nghiệm dùng λ₁ = 1,0 và λ₂ = 1,0; L_pos = CE(level) + CE(rel_pos).</text>
  <text x="676" y="628" font-family="{FONT}" font-size="12" fill="{MUTED}">• Khi xuất bản suy luận: gỡ bỏ 2 head phụ trợ (13K params), giữ nguyên tốc độ.</text>
"""
write_slide("08_arch_math.svg", slide_shell(8, TOTAL, "PHẦN 1 · CƠ SỞ TOÁN HỌC", "Công thức Toán học cốt lõi của CoMER & PosFormer", "Chuẩn hóa toàn bộ các biểu thức Coverage, tinh chỉnh năng lượng Attention, IAC và Multi-task Loss", s06_body))

# ==============================================================================
# SLIDE 07: STRENGTHS & WEAKNESSES
# ==============================================================================
s07_body = f"""
  <rect x="56" y="138" width="572" height="524" rx="10" fill="{CARD}" stroke="{ACCENT}" stroke-width="1.5"/>
  <rect x="56" y="138" width="572" height="44" rx="10" fill="{ACCENT}"/>
  <rect x="56" y="168" width="572" height="14" fill="{ACCENT}"/>
  <text x="80" y="166" font-family="{FONT}" font-size="16" font-weight="700" fill="#FFFFFF">CoMER (Fusion Coverage)</text>
  <text x="604" y="166" font-family="{MONO}" font-size="12" fill="#FFE4D6" text-anchor="end">6,38M params · 60,74% TB</text>

  <rect x="80" y="200" width="524" height="214" rx="8" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1"/>
  <text x="98" y="226" font-family="{MONO}" font-size="11" font-weight="700" fill="{GREEN}">ĐIỂM MẠNH</text>
  <text x="98" y="252" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Gọn nhẹ &amp; hội tụ ổn định:</tspan> Chỉ 6,38M tham số, không cần head phụ trợ.</text>
  <text x="98" y="278" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">KV-Cache tối ưu:</tspan> Giảm ~10× thời gian giải mã, cho phép validation bằng</text>
  <text x="108" y="298" font-family="{FONT}" font-size="13" fill="{INK}">chính Approximate Joint Search (beam=10), khớp hoàn toàn lúc test.</text>
  <text x="98" y="324" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Gom batch an toàn:</tspan> Giới hạn chặt (area × n ≤ 320k, W ≤ 1024), 0 lỗi OOM.</text>
  <text x="98" y="350" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Lịch LR mượt:</tspan> ReduceLROnPlateau (factor=0.25) giảm 2 lần đúng nhịp,</text>
  <text x="108" y="370" font-family="{FONT}" font-size="13" fill="{INK}">đạt 61,46% trên CROHME 2014 (vượt 59,33% của paper gốc).</text>

  <rect x="80" y="428" width="524" height="214" rx="8" fill="{RED_BG}" stroke="{RED}" stroke-width="1"/>
  <text x="98" y="454" font-family="{MONO}" font-size="11" font-weight="700" fill="{RED}">ĐIỂM YẾU</text>
  <text x="98" y="480" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Học cấu trúc ngầm định:</tspan> Không có giám sát vị trí cây 2D tường minh.</text>
  <text x="98" y="506" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Nhiễu coverage:</tspan> Cộng dồn attention của cả structure symbols (^ _ &#123; &#125;).</text>
  <text x="98" y="532" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Lỗi ngoặc &amp; chuỗi dài:</tspan> ~3% dự đoán mất cân bằng &#123;&#125;; chuỗi &gt;50 token</text>
  <text x="108" y="552" font-family="{FONT}" font-size="13" fill="{INK}">chỉ đạt 8–10% ExpRate do tích lũy sai số.</text>
  <text x="98" y="578" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Nhạy nhiễu pixel biên:</tspan> Lệch 1,4% pixel nhị phân hoặc resize nhẹ có thể</text>
  <text x="108" y="598" font-family="{FONT}" font-size="13" fill="{INK}">làm đổi ký hiệu tương tự (ví dụ 9 → 3, 8 → h) trên ảnh ngoài phân phối.</text>

  <rect x="652" y="138" width="572" height="524" rx="10" fill="{CARD}" stroke="{BLUE}" stroke-width="1.5"/>
  <rect x="652" y="138" width="572" height="44" rx="10" fill="{BLUE}"/>
  <rect x="652" y="168" width="572" height="14" fill="{BLUE}"/>
  <text x="676" y="166" font-family="{FONT}" font-size="16" font-weight="700" fill="#FFFFFF">PosFormer (Position Forest + IAC)</text>
  <text x="1200" y="166" font-family="{MONO}" font-size="12" fill="#DBEAFE" text-anchor="end">6,42M infer · 61,55% TB (10k)</text>

  <rect x="676" y="200" width="524" height="214" rx="8" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1"/>
  <text x="694" y="226" font-family="{MONO}" font-size="11" font-weight="700" fill="{GREEN}">ĐIỂM MẠNH</text>
  <text x="694" y="252" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Hiểu cấu trúc 2D tường minh:</tspan> Position Forest giám sát nested level &amp;</text>
  <text x="704" y="272" font-family="{FONT}" font-size="13" fill="{INK}">relative position, giảm tổng lỗi token thấp nhất toàn dự án (3.245 lỗi).</text>
  <text x="694" y="298" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">0 chi phí suy luận tăng thêm:</tspan> Loại bỏ 13K tham số PF khi export infer.</text>
  <text x="694" y="324" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Tối ưu trên A100:</tspan> KV-cache + bf16 + AreaBatch (640k px) ~2,5 phút/ep.</text>
  <text x="694" y="350" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Dẫn đầu thực nghiệm:</tspan> PF 8k (61,05%) vượt CoMER 8k (60,74%); PF 10k</text>
  <text x="704" y="370" font-family="{FONT}" font-size="13" fill="{INK}">đạt đỉnh <tspan font-weight="700" fill="{GREEN}">61,55% TB</tspan> (CROHME 2019: <tspan font-weight="700" fill="{GREEN}">64,47%</tspan>, ≤3 lỗi: <tspan font-weight="700" fill="{GREEN}">90,24%</tspan>).</text>

  <rect x="676" y="428" width="524" height="214" rx="8" fill="{RED_BG}" stroke="{RED}" stroke-width="1"/>
  <text x="694" y="454" font-family="{MONO}" font-size="11" font-weight="700" fill="{RED}">ĐIỂM YẾU (TRONG CẤU HÌNH THỰC NGHIỆM)</text>
  <text x="694" y="480" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Lệch tiêu chí chọn checkpoint:</tspan> Validation vẫn dùng <tspan font-weight="700">greedy</tspan> (59,43%)</text>
  <text x="704" y="500" font-family="{FONT}" font-size="13" fill="{INK}">để chọn best.pt thay vì AJS beam=10, nên điểm 2014 chưa chạm đỉnh paper.</text>
  <text x="694" y="526" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Khoảng cách nhẹ trên CROHME 2014:</tspan> Đạt 59,84–59,94% (thấp hơn</text>
  <text x="704" y="546" font-family="{FONT}" font-size="13" fill="{INK}">CoMER 8k 61,46% khoảng ~1,5%), dù vượt trội trên CROHME 2016 &amp; 2019.</text>
  <text x="694" y="572" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Nhạy với gradient clip &amp; chuỗi &gt;50 token:</tspan> Bắt buộc giữ clip=1,0 để</text>
  <text x="704" y="592" font-family="{FONT}" font-size="13" fill="{INK}">tránh phân kỳ đa nhiệm; lỗi mất cân bằng &#123;&#125; vẫn còn ~2,7–3,7%.</text>
"""
write_slide("09_strengths_weaknesses.svg", slide_shell(9, TOTAL, "PHẦN 1 · ĐIỂM MẠNH & ĐIỂM YẾU", "Phân tích Điểm mạnh & Điểm yếu hai mô hình", "Đối chiếu ưu thế thiết kế lý thuyết và các hạn chế phát sinh trong quá trình huấn luyện thực tế", s07_body))

# ==============================================================================
# SLIDE 10: SECTION 2 INTRO
# ==============================================================================
write_slide("10_sec2_intro.svg", section_divider(
    10, "PHẦN 2", "Dữ liệu & Quá trình Huấn luyện (8k → 10k)",
    "Phân chia tập Train/Val/Test, diễn biến hội tụ theo epoch, thống kê lỗi token và tăng cường dữ liệu 10k",
    BLUE, BLUE_BG,
    [
        ("SLIDE 11", "Phân chia Dataset & Lộ trình Train", "Train 8.834 / Val 986 / Test 2.346, Vocab 113 & quy trình 2 pha."),
        ("SLIDE 12", "Biểu đồ Val ExpRate (8k → 10k)", "Đường cong hội tụ liên tục và các mốc giảm Learning Rate."),
        ("SLIDE 13", "Biểu đồ Loss, Loss_rec & Loss_pos", "Tách riêng 3 thành phần loss liền mạch từ pha 8k sang 10k."),
        ("SLIDE 14", "Thống kê Ký tự Lỗi nhiều nhất", "Phân tích lỗi ở mức token trên 3.332 ảnh của 4 mô hình."),
        ("SLIDE 15", "Tăng cường Dữ liệu 10k", "Lý do từ thống kê lỗi & cấu trúc 1.145 mẫu bổ sung."),
    ]
))

# ==============================================================================
# SLIDE 08: PART 2 - DATASET SPLIT & TRAINING PIPELINE (8K -> 10K)
# ==============================================================================
s08_split_body = f"""
  <!-- Top Left: Dataset Split -->
  <rect x="56" y="136" width="584" height="316" rx="10" fill="{CARD}" stroke="{BLUE}" stroke-width="1.5"/>
  <text x="78" y="164" font-family="{MONO}" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="1.1">1. PHÂN CHIA TẬP DỮ LIỆU CHUẨN CROHME (TRƯỚC KHI TRAIN)</text>

  <rect x="78" y="180" width="540" height="30" rx="4" fill="{INK}"/>
  <text x="92" y="200" font-family="{FONT}" font-size="11" font-weight="700" fill="#FFFFFF">Tập dữ liệu</text>
  <text x="278" y="200" font-family="{FONT}" font-size="11" font-weight="700" fill="#FED7AA" text-anchor="end">Số mẫu</text>
  <text x="602" y="200" font-family="{FONT}" font-size="11" font-weight="700" fill="#BFDBFE" text-anchor="end">Vai trò trong quy trình</text>

  <rect x="78" y="214" width="540" height="36" fill="{ACCENT_BG}"/>
  <text x="92" y="237" font-family="{FONT}" font-size="12" font-weight="700" fill="{ACCENT}">CROHME Train (8k)</text>
  <text x="278" y="237" font-family="{MONO}" font-size="12" font-weight="700" fill="{INK}" text-anchor="end">8.834</text>
  <text x="602" y="237" font-family="{FONT}" font-size="11.5" fill="{INK}" text-anchor="end">Huấn luyện từ đầu (lọc H·W ≤ 320k)</text>

  <rect x="78" y="252" width="540" height="36" fill="{BLUE_BG}"/>
  <text x="92" y="275" font-family="{FONT}" font-size="12" font-weight="700" fill="{BLUE}">CROHME 2014 (Val)</text>
  <text x="278" y="275" font-family="{MONO}" font-size="12" font-weight="700" fill="{INK}" text-anchor="end">986</text>
  <text x="602" y="275" font-family="{FONT}" font-size="11.5" fill="{INK}" text-anchor="end">Chọn checkpoint tốt nhất &amp; ReduceLR</text>

  <rect x="78" y="290" width="540" height="34" fill="{CARD_ALT}"/>
  <text x="92" y="312" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">CROHME 2016 (Test)</text>
  <text x="278" y="312" font-family="{MONO}" font-size="12" fill="{INK}" text-anchor="end">1.147</text>
  <text x="602" y="312" font-family="{FONT}" font-size="11.5" fill="{MUTED}" text-anchor="end">Đánh giá độc lập (không chạm lúc train)</text>

  <rect x="78" y="326" width="540" height="34" fill="{CARD}"/>
  <text x="92" y="348" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">CROHME 2019 (Test)</text>
  <text x="278" y="348" font-family="{MONO}" font-size="12" fill="{INK}" text-anchor="end">1.199</text>
  <text x="602" y="348" font-family="{FONT}" font-size="11.5" fill="{MUTED}" text-anchor="end">Đánh giá độc lập (mẫu mới &amp; khó hơn)</text>

  <rect x="78" y="364" width="540" height="36" fill="{GREEN_BG}"/>
  <text x="92" y="387" font-family="{FONT}" font-size="12" font-weight="700" fill="{GREEN}">Extra Train (+2k ghép)</text>
  <text x="278" y="387" font-family="{MONO}" font-size="12" font-weight="700" fill="{GREEN}" text-anchor="end">+1.145</text>
  <text x="602" y="387" font-family="{FONT}" font-size="11.5" fill="{INK}" text-anchor="end">Bổ sung pha 10k (PF: 9.979 · C: 11.124)</text>

  <text x="78" y="422" font-family="{FONT}" font-size="11" fill="{MUTED}">• <tspan font-weight="700" fill="{INK}">Từ điển &amp; Reproducibility:</tspan> Cố định <tspan font-weight="700">113 token</tspan>, <tspan font-family="{MONO}">seed=42</tspan>, lưu <tspan font-family="{MONO}">last.pt</tspan> (RNG) để resume.</text>
  <text x="78" y="440" font-family="{FONT}" font-size="11" fill="{MUTED}">• <tspan font-weight="700" fill="{INK}">Batching (eff=32):</tspan> Scale [0.7, 1.4] · CoMER ≤320k px (bs≤8×4) · PF ≤640k px (bs≤16×2).</text>

  <!-- Top Right: 2-Phase Training Pipeline -->
  <rect x="656" y="136" width="568" height="316" rx="10" fill="{CARD}" stroke="{ACCENT}" stroke-width="1.5"/>
  <text x="678" y="164" font-family="{MONO}" font-size="11" font-weight="700" fill="{ACCENT}" letter-spacing="1.1">2. LỘ TRÌNH HUẤN LUYỆN HAI PHA (8K → THỐNG KÊ LỖI → 10K)</text>

  <rect x="678" y="182" width="524" height="74" rx="8" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1"/>
  <text x="694" y="204" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{ACCENT}">Pha 1 — Train từ đầu trên 8.834 mẫu (Random Init)</text>
  <text x="694" y="224" font-family="{FONT}" font-size="11.5" fill="{INK}">• <tspan font-weight="700">CoMER 8k:</tspan> 161 ep (T4 fp32, SGD lr=0,08→0,005, ~21,4h, best ep 121).</text>
  <text x="694" y="242" font-family="{FONT}" font-size="11.5" fill="{INK}">• <tspan font-weight="700">PosFormer 8k:</tspan> 240 ep (A100 bf16, clip=1,0, 2 chiều AJS, ~10h, ~$25).</text>

  <rect x="678" y="268" width="524" height="66" rx="8" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="694" y="290" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{INK}">Bước trung gian — Thống kê lỗi Token &amp; Tuyển 1.145 mẫu</text>
  <text x="694" y="310" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Đo lỗi trên 3.332 ảnh (4.050 lỗi CoMER · 3.426 lỗi PF) → chọn 24 <tspan font-family="{MONO}">TARGET_TOKENS</tspan></text>
  <text x="694" y="326" font-family="{FONT}" font-size="11.5" fill="{MUTED}">tỉ lệ sai cao (<tspan font-family="{MONO}">o, P, C, &#92;&#123;, &#92;&#125;, _, n...</tspan>) để lọc 1.145 mẫu từ MathWriting &amp; HME100k.</text>

  <rect x="678" y="346" width="524" height="86" rx="8" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1"/>
  <text x="694" y="368" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{GREEN}">Pha 2 — Fine-tune mở rộng trên ~10k mẫu (LR nhỏ)</text>
  <text x="694" y="388" font-family="{FONT}" font-size="11.5" fill="{INK}">• <tspan font-weight="700">CoMER 10k:</tspan> +15 ep từ best 8k (<tspan font-family="{MONO}">repeat=2</tspan>, 11.124 mẫu/ep, lr=0,003, ~1,42h).</text>
  <text x="694" y="406" font-family="{FONT}" font-size="11.5" fill="{INK}">• <tspan font-weight="700">PosFormer 10k:</tspan> +25 ep từ best 8k (<tspan font-family="{MONO}">repeat=1</tspan>, 9.979 mẫu/ep, lr=0,003, ~1,31h).</text>
  <text x="694" y="424" font-family="{FONT}" font-size="11.5" fill="{GREEN}">→ Kết quả: Tổng lỗi token giảm mạnh và CROHME 2019 đạt kỷ lục 64,47%.</text>

  <!-- Bottom Strip -->
  <rect x="56" y="468" width="1168" height="196" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="78" y="496" font-family="{MONO}" font-size="11" font-weight="700" fill="{INK}">CẤU TRÚC PHẦN TRÌNH BÀY TIẾP THEO TRONG PHẦN 2 (HUẤN LUYỆN &amp; PHÂN TÍCH DỮ LIỆU)</text>

  <rect x="78" y="512" width="266" height="132" rx="8" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1"/>
  <text x="94" y="538" font-family="{MONO}" font-size="11" font-weight="700" fill="{ACCENT}">SLIDE 12 (2/5)</text>
  <text x="94" y="562" font-family="{FONT}" font-size="14" font-weight="700" fill="{INK}">Val ExpRate theo Epoch</text>
  <text x="94" y="586" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Đường cong hội tụ liên tục</text>
  <text x="94" y="604" font-family="{FONT}" font-size="11.5" fill="{MUTED}">8k → 10k và các mốc giảm LR</text>
  <text x="94" y="622" font-family="{FONT}" font-size="11.5" fill="{MUTED}">trên tập Val CROHME 2014.</text>

  <rect x="364" y="512" width="266" height="132" rx="8" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1"/>
  <text x="380" y="538" font-family="{MONO}" font-size="11" font-weight="700" fill="{BLUE}">SLIDE 13 (3/5)</text>
  <text x="380" y="562" font-family="{FONT}" font-size="14" font-weight="700" fill="{INK}">Loss, Loss_rec &amp; Loss_pos</text>
  <text x="380" y="586" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Tách riêng 3 thành phần loss</text>
  <text x="380" y="604" font-family="{FONT}" font-size="11.5" fill="{MUTED}">liền mạch từ 8k sang 10k</text>
  <text x="380" y="622" font-family="{FONT}" font-size="11.5" fill="{MUTED}">cùng tác động của clip=1,0.</text>

  <rect x="650" y="512" width="266" height="132" rx="8" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="666" y="538" font-family="{MONO}" font-size="11" font-weight="700" fill="{INK}">SLIDE 14 (4/5)</text>
  <text x="666" y="562" font-family="{FONT}" font-size="14" font-weight="700" fill="{INK}">Thống kê Lỗi Token</text>
  <text x="666" y="586" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Top ký tự sai theo số lượng</text>
  <text x="666" y="604" font-family="{FONT}" font-size="11.5" fill="{MUTED}">&amp; tỉ lệ sai trên 3.332 ảnh</text>
  <text x="666" y="622" font-family="{FONT}" font-size="11.5" fill="{MUTED}">của 4 mô hình (8k vs 10k).</text>

  <rect x="936" y="512" width="266" height="132" rx="8" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1"/>
  <text x="952" y="538" font-family="{MONO}" font-size="11" font-weight="700" fill="{GREEN}">SLIDE 15 (5/5)</text>
  <text x="952" y="562" font-family="{FONT}" font-size="14" font-weight="700" fill="{INK}">Dữ liệu Thêm ~2k (10k)</text>
  <text x="952" y="586" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Lý do tăng cường, nguồn gốc,</text>
  <text x="952" y="604" font-family="{FONT}" font-size="11.5" fill="{MUTED}">định dạng 1.145 mẫu bổ sung</text>
  <text x="952" y="622" font-family="{FONT}" font-size="11.5" fill="{MUTED}">và phân bố 24 TARGET_TOKENS.</text>
"""
write_slide("11_train_split_and_pipeline.svg", slide_shell(11, TOTAL, "PHẦN 2 · HUẤN LUYỆN (1/5)", "Phân chia Dataset & Quy trình Huấn luyện (8k → 10k)", "Cách chia tập Train / Val / Test cố định trước khi huấn luyện và lộ trình chuyển tiếp từ 8k sang 10k mẫu", s08_split_body))

# ==============================================================================
# SLIDE 08: LINE CHART 1 - VAL EXPRATE BY EPOCH (EXTENDED 8K -> 10K)
# ==============================================================================
def sx_ep(ep, max_ep=270):
    return round(120 + (ep / max_ep) * 1020, 1)

def sy_pct(val, max_v=70.0):
    return round(535 - (val / max_v) * 360, 1)

c_val_pts = " ".join(f"{sx_ep(e)},{sy_pct(v)}" for e, v in data["comer_val"])
c10_val_pts = " ".join(
    f"{sx_ep(e)},{sy_pct(v)}"
    for e, v in ([data["comer_val"][-1]] + data["comer10_val"])
)
p_val_pts = " ".join(f"{sx_ep(e)},{sy_pct(v)}" for e, v in data["pf8_val"])
p10_val_pts = " ".join(
    f"{sx_ep(e)},{sy_pct(v)}"
    for e, v in ([data["pf8_val"][-1]] + data["pf10_val"])
)

y_grids_8 = "".join(
    f'<line x1="120" y1="{sy_pct(v)}" x2="1140" y2="{sy_pct(v)}" stroke="{RULE_LIGHT}" stroke-width="1"/>'
    f'<text x="108" y="{sy_pct(v)+4}" font-family="{MONO}" font-size="11" fill="{MUTED}" text-anchor="end">{v}%</text>'
    for v in [10, 20, 30, 40, 50, 60, 70]
)
x_ticks_8 = "".join(
    f'<line x1="{sx_ep(e)}" y1="535" x2="{sx_ep(e)}" y2="541" stroke="{MUTED}" stroke-width="1"/>'
    f'<text x="{sx_ep(e)}" y="558" font-family="{MONO}" font-size="11" fill="{MUTED}" text-anchor="middle">ep {e}</text>'
    for e in [0, 40, 80, 120, 160, 200, 240, 265]
)

s08_body = f"""
  <rect x="56" y="136" width="1168" height="464" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="120" y="162" font-family="{MONO}" font-size="11" font-weight="700" fill="{MUTED}">VAL EXPRATE (%) TRÊN CROHME 2014 THEO EPOCH — CHUỖI KÉO DÀI 8K → 10K FINE-TUNE</text>

  <rect x="{sx_ep(161.5)}" y="175" width="{round(sx_ep(176)-sx_ep(161.5), 1)}" height="360" fill="{ACCENT_BG}" opacity="0.7"/>
  <rect x="{sx_ep(240.5)}" y="175" width="{round(sx_ep(265)-sx_ep(240.5), 1)}" height="360" fill="{BLUE_BG}" opacity="0.85"/>

  {y_grids_8}
  <line x1="120" y1="535" x2="1140" y2="535" stroke="{MUTED}" stroke-width="1.5"/>
  <line x1="120" y1="175" x2="120" y2="535" stroke="{MUTED}" stroke-width="1.5"/>
  <text x="108" y="539" font-family="{MONO}" font-size="11" fill="{MUTED}" text-anchor="end">0%</text>
  {x_ticks_8}

  <line x1="{sx_ep(161.5)}" y1="175" x2="{sx_ep(161.5)}" y2="535" stroke="{ACCENT}" stroke-width="1.3" stroke-dasharray="4,3"/>
  <rect x="{sx_ep(161.5)+4}" y="382" width="112" height="20" rx="4" fill="{ACCENT_BG}"/>
  <text x="{sx_ep(161.5)+10}" y="396" font-family="{MONO}" font-size="10" font-weight="700" fill="{ACCENT}">CoMER 10k FT</text>

  <line x1="{sx_ep(240.5)}" y1="175" x2="{sx_ep(240.5)}" y2="535" stroke="{BLUE}" stroke-width="1.3" stroke-dasharray="4,3"/>
  <rect x="{sx_ep(240.5)+4}" y="382" width="90" height="20" rx="4" fill="{BLUE_BG}"/>
  <text x="{sx_ep(240.5)+10}" y="396" font-family="{MONO}" font-size="10" font-weight="700" fill="{BLUE}">PF 10k FT</text>

  <line x1="{sx_ep(179)}" y1="175" x2="{sx_ep(179)}" y2="535" stroke="{BLUE}" stroke-width="1.1" stroke-dasharray="5,4"/>
  <rect x="{sx_ep(179)-158}" y="182" width="152" height="20" rx="4" fill="{BLUE_BG}"/>
  <text x="{sx_ep(179)-8}" y="196" font-family="{MONO}" font-size="10" font-weight="700" fill="{BLUE}" text-anchor="end">PF LR → 0.02 (ep 179)</text>

  <line x1="{sx_ep(209)}" y1="175" x2="{sx_ep(209)}" y2="535" stroke="{BLUE}" stroke-width="1.1" stroke-dasharray="3,4" opacity="0.8"/>
  <rect x="{sx_ep(209)-158}" y="210" width="152" height="20" rx="4" fill="{BLUE_BG}"/>
  <text x="{sx_ep(209)-8}" y="224" font-family="{MONO}" font-size="10" font-weight="700" fill="{BLUE}" text-anchor="end">PF → 0.005 (ep 209)</text>

  <line x1="{sx_ep(110)}" y1="175" x2="{sx_ep(110)}" y2="535" stroke="{ACCENT}" stroke-width="1.1" stroke-dasharray="5,4"/>
  <rect x="{sx_ep(110)-186}" y="220" width="180" height="20" rx="4" fill="{ACCENT_BG}"/>
  <text x="{sx_ep(110)-8}" y="234" font-family="{MONO}" font-size="10" font-weight="700" fill="{ACCENT}" text-anchor="end">CoMER LR → 0.02 (ep 110)</text>

  <polyline points="{p_val_pts}" fill="none" stroke="{BLUE}" stroke-width="2.0" stroke-linejoin="round"/>
  <polyline points="{p10_val_pts}" fill="none" stroke="#1D4ED8" stroke-width="2.6" stroke-linejoin="round"/>
  <polyline points="{c_val_pts}" fill="none" stroke="{ACCENT}" stroke-width="2.4" stroke-linejoin="round"/>
  <polyline points="{c10_val_pts}" fill="none" stroke="#9A3412" stroke-width="2.6" stroke-linejoin="round"/>

  <circle cx="{sx_ep(121)}" cy="{sy_pct(61.46)}" r="5" fill="{ACCENT}" stroke="#FFFFFF" stroke-width="2"/>
  <rect x="{sx_ep(121)-68}" y="{sy_pct(61.46)-30}" width="136" height="20" rx="4" fill="{ACCENT}"/>
  <text x="{sx_ep(121)}" y="{sy_pct(61.46)-16}" font-family="{MONO}" font-size="10.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">61,46% (ep 121)</text>

  <circle cx="{sx_ep(228)}" cy="{sy_pct(59.43)}" r="5" fill="{BLUE}" stroke="#FFFFFF" stroke-width="2"/>
  <rect x="{sx_ep(228)-68}" y="{sy_pct(59.43)-30}" width="136" height="20" rx="4" fill="{BLUE}"/>
  <text x="{sx_ep(228)}" y="{sy_pct(59.43)-16}" font-family="{MONO}" font-size="10.5" font-weight="700" fill="#FFFFFF" text-anchor="middle">59,43% (ep 228)</text>

  <circle cx="{sx_ep(265)}" cy="{sy_pct(58.62)}" r="4.5" fill="#1D4ED8" stroke="#FFFFFF" stroke-width="1.5"/>
  <text x="{sx_ep(265)+6}" y="{sy_pct(58.62)+4}" font-family="{MONO}" font-size="10" font-weight="700" fill="#1D4ED8">58,62%</text>

  <line x1="120" y1="572" x2="1140" y2="572" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <rect x="120" y="580" width="16" height="8" rx="2" fill="{ACCENT}"/>
  <text x="142" y="588" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}">CoMER 8k (0–161)</text>
  <rect x="300" y="580" width="16" height="8" rx="2" fill="#9A3412"/>
  <text x="322" y="588" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}">CoMER 10k FT (162–176)</text>
  <rect x="515" y="580" width="16" height="8" rx="2" fill="{BLUE}"/>
  <text x="537" y="588" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}">PosFormer 8k (1–240)</text>
  <rect x="720" y="580" width="16" height="8" rx="2" fill="#1D4ED8"/>
  <text x="742" y="588" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}">PosFormer 10k FT (241–265 → Test 2019: 64,47%)</text>

  <rect x="56" y="612" width="572" height="54" rx="8" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1"/>
  <text x="76" y="635" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{ACCENT}">CoMER 8k → 10k (ep 0–161 → 162–176):</text>
  <text x="76" y="654" font-family="{FONT}" font-size="12" fill="{INK}">8k đạt đỉnh 61,46% ở ep 121; FT 10k thêm 15 ep giúp CROHME 2019 tăng +1,42% (62,80%).</text>

  <rect x="652" y="612" width="572" height="54" rx="8" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1"/>
  <text x="672" y="635" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{BLUE}">PosFormer 8k → 10k (ep 1–240 → 241–265):</text>
  <text x="672" y="654" font-family="{FONT}" font-size="12" fill="{INK}">Val greedy đạt 59,43% (8k) và 58,62% (10k FT); Test AJS đạt kỷ lục 64,47% (2019).</text>
"""
write_slide("12_chart_val_exprate.svg", slide_shell(12, TOTAL, "PHẦN 2 · HUẤN LUYỆN (2/5)", "Biểu đồ Validation ExpRate (%) theo Epoch (8k → 10k)", "Chuỗi kéo dài liên tục từ giai đoạn huấn luyện 8k sang fine-tune 10k mẫu trên CROHME 2014", s08_body))

# ==============================================================================
# SLIDE 09: LINE CHART 2 - TRAIN LOSS, LOSS_REC, LOSS_POS (EXTENDED 8K -> 10K)
# ==============================================================================
def mini_panel(px, py, pw, ph, title, max_v, y_ticks, series_list, ft_bands, footer_note):
    # Inner plot box
    ix, iy = px + 46, py + 40
    iw, ih = pw - 64, ph - 82
    def mx(ep):
        return round(ix + (ep / 270.0) * iw, 1)
    def my(val):
        v = max(0.0, min(val, max_v))
        return round(iy + ih - (v / max_v) * ih, 1)

    bands_svg = "".join(
        f'<rect x="{mx(a)}" y="{iy}" width="{round(mx(b)-mx(a), 1)}" height="{ih}" fill="{bg}" opacity="0.85"/>'
        f'<line x1="{mx(a)}" y1="{iy}" x2="{mx(a)}" y2="{iy+ih}" stroke="{col}" stroke-width="1" stroke-dasharray="3,3"/>'
        for a, b, bg, col in ft_bands
    )
    y_svg = "".join(
        f'<line x1="{ix}" y1="{my(v)}" x2="{ix+iw}" y2="{my(v)}" stroke="{RULE_LIGHT}" stroke-width="1"/>'
        f'<text x="{ix-6}" y="{my(v)+4}" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="end">{v:.1f}</text>'
        for v in y_ticks
    )
    x_svg = "".join(
        f'<line x1="{mx(e)}" y1="{iy+ih}" x2="{mx(e)}" y2="{iy+ih+4}" stroke="{MUTED}" stroke-width="1"/>'
        f'<text x="{mx(e)}" y="{iy+ih+16}" font-family="{MONO}" font-size="9.5" fill="{MUTED}" text-anchor="middle">{e}</text>'
        for e in [0, 80, 160, 240, 265]
    )
    lines_svg = ""
    for pts, col, w, dash, end_lbl in series_list:
        pt_str = " ".join(f"{mx(e)},{my(v)}" for e, v in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines_svg += f'<polyline points="{pt_str}" fill="none" stroke="{col}" stroke-width="{w}"{dash_attr} stroke-linejoin="round"/>'
        if end_lbl:
            le, lv = pts[-1]
            lines_svg += f'<circle cx="{mx(le)}" cy="{my(lv)}" r="3.5" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>'

    return f"""
  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="{px+16}" y="{py+24}" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{INK}">{esc(title)}</text>
  {bands_svg}
  {y_svg}
  <line x1="{ix}" y1="{iy+ih}" x2="{ix+iw}" y2="{iy+ih}" stroke="{MUTED}" stroke-width="1.2"/>
  <line x1="{ix}" y1="{iy}" x2="{ix}" y2="{iy+ih}" stroke="{MUTED}" stroke-width="1.2"/>
  <text x="{ix-6}" y="{iy+ih+4}" font-family="{MONO}" font-size="10" fill="{MUTED}" text-anchor="end">0.0</text>
  {x_svg}
  {lines_svg}
  <text x="{px+16}" y="{py+ph-12}" font-family="{FONT}" font-size="10.5" fill="{MUTED}">{esc(footer_note)}</text>
"""

p_total = mini_panel(
    56, 136, 376, 424,
    "1. TỔNG LOSS (loss)",
    5.2, [1.0, 2.0, 3.0, 4.0, 5.0],
    [
        (data["pf8_loss"], BLUE, 2.0, "", False),
        ([data["pf8_loss"][-1]] + data["pf10_loss"], "#1D4ED8", 2.2, "", True),
        (data["comer_loss"], ACCENT, 2.0, "", False),
        ([data["comer_loss"][-1]] + data["comer10_loss"], "#9A3412", 2.2, "", True),
    ],
    [(161.5, 176, ACCENT_BG, ACCENT), (240.5, 265, BLUE_BG, BLUE)],
    "CoMER: 0,015 → 0,103 (10k) | PF: 0,054 → 0,215 (10k)"
)

p_rec = mini_panel(
    452, 136, 376, 424,
    "2. NHÁNH NHẬN DẠNG (loss_rec)",
    3.8, [1.0, 2.0, 3.0],
    [
        (data["pf8_rec"], SAGE, 2.0, "", False),
        ([data["pf8_rec"][-1]] + data["pf10_rec"], "#3F6212", 2.2, "", True),
        (data["comer_loss"], ACCENT, 1.8, "", False),
        ([data["comer_loss"][-1]] + data["comer10_loss"], "#9A3412", 2.0, "", True),
    ],
    [(161.5, 176, ACCENT_BG, ACCENT), (240.5, 265, BLUE_BG, BLUE)],
    "PF loss_rec: 3,63 → 0,023 (ep 240) → 0,137 (ep 265)"
)

p_pos = mini_panel(
    848, 136, 376, 424,
    "3. NHÁNH VỊ TRÍ (loss_pos)",
    1.8, [0.5, 1.0, 1.5],
    [
        (data["pf8_pos"], MUSTARD, 2.2, "", False),
        ([data["pf8_pos"][-1]] + data["pf10_pos"], "#92400E", 2.4, "", True),
    ],
    [(240.5, 265, BLUE_BG, BLUE)],
    "PF loss_pos: 1,61 → 0,031 (ep 240) → 0,077 (ep 265)"
)

s09_body = f"""
  {p_total}
  {p_rec}
  {p_pos}

  <rect x="56" y="572" width="1168" height="28" rx="6" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <rect x="76" y="582" width="14" height="8" rx="2" fill="{ACCENT}"/>
  <text x="96" y="590" font-family="{FONT}" font-size="11" font-weight="700" fill="{INK}">CoMER 8k → 10k FT (liền mạch)</text>
  <rect x="290" y="582" width="14" height="8" rx="2" fill="{BLUE}"/>
  <text x="310" y="590" font-family="{FONT}" font-size="11" font-weight="700" fill="{INK}">PF loss tổng 8k → 10k</text>
  <rect x="490" y="582" width="14" height="8" rx="2" fill="{SAGE}"/>
  <text x="510" y="590" font-family="{FONT}" font-size="11" font-weight="700" fill="{INK}">PF loss_rec 8k → 10k</text>
  <rect x="690" y="582" width="14" height="8" rx="2" fill="{MUSTARD}"/>
  <text x="710" y="590" font-family="{FONT}" font-size="11" font-weight="700" fill="{INK}">PF loss_pos 8k → 10k</text>
  <rect x="895" y="582" width="14" height="8" rx="2" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1"/>
  <text x="915" y="590" font-family="{FONT}" font-size="11" fill="{MUTED}">Vùng tô màu: Giai đoạn Fine-tune 10k</text>

  <rect x="56" y="612" width="572" height="54" rx="8" fill="{CARD_ALT}" stroke="{RULE}" stroke-width="1"/>
  <text x="76" y="635" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{INK}">Diễn biến khi chuyển sang 10k mẫu (ep 162 &amp; ep 241):</text>
  <text x="76" y="654" font-family="{FONT}" font-size="12" fill="{MUTED}">Loss tăng nhẹ đầu pha FT do thêm 1.145 mẫu ký hiệu hiếm, sau đó hội tụ lại nhanh sau 15–25 ep.</text>

  <rect x="652" y="612" width="572" height="54" rx="8" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1"/>
  <text x="672" y="635" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{ACCENT}">Vai trò sống còn của clip_grad=1.0 trên loss_rec &amp; loss_pos:</text>
  <text x="672" y="654" font-family="{FONT}" font-size="12" fill="{INK}">Giữ clip=1.0 giúp cả hai nhánh giảm sâu (rec: 0,023; pos: 0,031) thay vì kẹt ở 5,89.</text>
"""
write_slide("13_chart_train_loss.svg", slide_shell(13, TOTAL, "PHẦN 2 · HUẤN LUYỆN (3/5)", "Biểu đồ Train Loss, Loss_rec & Loss_pos theo Epoch (8k → 10k)", "Chuỗi kéo dài 8k → 10k mẫu tách riêng 3 thành phần: tổng loss, nhánh nhận dạng (loss_rec) và nhánh vị trí (loss_pos)", s09_body))

# ==============================================================================
# SLIDE 16: SECTION 3 INTRO
# ==============================================================================
write_slide("16_sec3_intro.svg", section_divider(
    16, "PHẦN 3", "Kết quả Đánh giá & So sánh 4 Mô hình",
    "Đối chiếu định lượng CoMER (8k/10k) và PosFormer v3 (8k/10k) trên CROHME 2014 / 2016 / 2019",
    GREEN, GREEN_BG,
    [
        ("SLIDE 17", "Biểu đồ ExpRate CROHME 14/16/19", "So sánh trực quan 4 mô hình với kết quả Paper gốc."),
        ("SLIDE 18", "Phân tích sâu CoMER", "Hiệu năng theo độ dài chuỗi, TER, lỗi ngoặc và tốc độ."),
        ("SLIDE 19", "Phân tích sâu PosFormer", "Chỉ số chi tiết, Ablation (+PF/+IAC) & tập lồng sâu MNE."),
        ("SLIDE 20", "So sánh Toàn diện 4 Mô hình", "Tổng hợp cấu hình, thời lượng, credit Modal A100 & ExpRate."),
    ]
))

# ==============================================================================
# SLIDE 10: BAR CHART - CROHME RESULTS
# ==============================================================================
def sy_bar(val):
    return round(535 - (val / 70.0) * 360, 1)

y_grids_10 = "".join(
    f'<line x1="110" y1="{sy_bar(v)}" x2="820" y2="{sy_bar(v)}" stroke="{RULE_LIGHT}" stroke-width="1"/>'
    f'<text x="100" y="{sy_bar(v)+4}" font-family="{MONO}" font-size="11" fill="{MUTED}" text-anchor="end">{v}%</text>'
    for v in [10, 20, 30, 40, 50, 60, 70]
)

groups_10 = [
    ("CROHME 2014", [("CoMER 8k", 61.46, ACCENT), ("CoMER 10k", 60.34, "#EA580C"), ("PF 8k", 59.94, BLUE), ("PF 10k", 59.84, GREEN), ("PF Paper", 62.68, "#CBD5E1")]),
    ("CROHME 2016", [("CoMER 8k", 59.37, ACCENT), ("CoMER 10k", 58.67, "#EA580C"), ("PF 8k", 59.81, BLUE), ("PF 10k", 60.33, GREEN), ("PF Paper", 61.03, "#CBD5E1")]),
    ("CROHME 2019", [("CoMER 8k", 61.38, ACCENT), ("CoMER 10k", 62.80, "#EA580C"), ("PF 8k", 63.39, BLUE), ("PF 10k", 64.47, GREEN), ("PF Paper", 64.97, "#CBD5E1")]),
]
bars_10 = []
gx_list = [140, 370, 600]
for gi, (gname, items) in enumerate(groups_10):
    gx = gx_list[gi]
    for bi, (lbl, val, col) in enumerate(items):
        bx = gx + bi * 38
        by = sy_bar(val)
        bh = round(535 - by, 1)
        bars_10.append(f'<rect x="{bx}" y="{by}" width="32" height="{bh}" fill="{col}" rx="3"/>')
        bars_10.append(f'<text x="{bx+16}" y="{by-6}" font-family="{MONO}" font-size="8.5" font-weight="700" fill="{INK}" text-anchor="middle">{val:.2f}</text>')
    bars_10.append(f'<text x="{gx+92}" y="558" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{INK}" text-anchor="middle">{gname}</text>')

s10_body = f"""
  <rect x="56" y="136" width="790" height="526" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="110" y="162" font-family="{MONO}" font-size="11" font-weight="700" fill="{MUTED}">SO SÁNH EXPRATE (%) TRÊN 3 TẬP CROHME (4 MÔ HÌNH vs PAPER, BEAM = 10)</text>
  {y_grids_10}
  <line x1="110" y1="535" x2="820" y2="535" stroke="{MUTED}" stroke-width="1.5"/>
  <line x1="110" y1="175" x2="110" y2="535" stroke="{MUTED}" stroke-width="1.5"/>
  <text x="100" y="539" font-family="{MONO}" font-size="11" fill="{MUTED}" text-anchor="end">0%</text>
  {"".join(bars_10)}
  <line x1="110" y1="582" x2="820" y2="582" stroke="{RULE_LIGHT}" stroke-width="1"/>
  <rect x="110" y="596" width="14" height="9" rx="2" fill="{ACCENT}"/><text x="130" y="605" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}">CoMER 8k</text>
  <rect x="225" y="596" width="14" height="9" rx="2" fill="#EA580C"/><text x="245" y="605" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}">CoMER 10k</text>
  <rect x="350" y="596" width="14" height="9" rx="2" fill="{BLUE}"/><text x="370" y="605" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}">PosFormer 8k</text>
  <rect x="485" y="596" width="14" height="9" rx="2" fill="{GREEN}"/><text x="505" y="605" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}">PosFormer 10k</text>
  <rect x="630" y="596" width="14" height="9" rx="2" fill="#CBD5E1"/><text x="650" y="605" font-family="{FONT}" font-size="11.5" fill="{MUTED}">PF Paper</text>
  <text x="110" y="638" font-family="{FONT}" font-size="12" fill="{SOFT}">TB 3 tập: CoMER 8k (60,74%) | CoMER 10k (60,60%) | PosFormer 8k (61,05%) | PosFormer 10k (61,55%).</text>

  <rect x="866" y="136" width="358" height="526" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="890" y="168" font-family="{MONO}" font-size="11" font-weight="700" fill="{BLUE}">CHỈ SỐ MỞ RỘNG (≤1 / ≤2 / ≤3 LỖI)</text>

  <rect x="890" y="186" width="310" height="114" rx="8" fill="{CARD_ALT}"/>
  <text x="906" y="210" font-family="{FONT}" font-size="13" font-weight="700" fill="{INK}">CROHME 2014 (n=986)</text>
  <text x="906" y="232" font-family="{FONT}" font-size="11.5" fill="{ACCENT}">CoMER 8k/10k: 61,46% / 60,34%</text>
  <text x="906" y="252" font-family="{FONT}" font-size="11.5" fill="{BLUE}">PF 8k: 59,94% (≤1: 76,88 · ≤3: 88,74)</text>
  <text x="906" y="272" font-family="{FONT}" font-size="11.5" fill="{GREEN}">PF 10k: 59,84% (≤1: 75,86 · ≤3: 88,84)</text>

  <rect x="890" y="314" width="310" height="114" rx="8" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1"/>
  <text x="906" y="338" font-family="{FONT}" font-size="13" font-weight="700" fill="{BLUE}">CROHME 2016 (n=1.147) — PF vượt</text>
  <text x="906" y="360" font-family="{FONT}" font-size="11.5" fill="{ACCENT}">CoMER 8k/10k: 59,37% / 58,67%</text>
  <text x="906" y="380" font-family="{FONT}" font-size="11.5" fill="{BLUE}">PF 8k: 59,81% (≤1: 77,59 · ≤3: 89,45)</text>
  <text x="906" y="400" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{GREEN}">PF 10k: 60,33% (≤1: 77,07 · ≤3: 89,89)</text>

  <rect x="890" y="442" width="310" height="114" rx="8" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1"/>
  <text x="906" y="466" font-family="{FONT}" font-size="13" font-weight="700" fill="{GREEN}">CROHME 2019 (n=1.199) — Đỉnh 64,47%</text>
  <text x="906" y="488" font-family="{FONT}" font-size="11.5" fill="{ACCENT}">CoMER 8k/10k: 61,38% / 62,80%</text>
  <text x="906" y="508" font-family="{FONT}" font-size="11.5" fill="{BLUE}">PF 8k: 63,39% (≤1: 80,98 · ≤3: 90,58)</text>
  <text x="906" y="528" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{GREEN}">PF 10k: 64,47% (sát mức 64,97% paper)</text>

  <rect x="890" y="572" width="310" height="68" rx="8" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1"/>
  <text x="906" y="596" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{ACCENT}">Kết quả nổi bật:</text>
  <text x="906" y="616" font-family="{FONT}" font-size="11.5" fill="{INK}">PosFormer 8k &amp; 10k đều vượt CoMER trên</text>
  <text x="906" y="632" font-family="{FONT}" font-size="11.5" fill="{INK}">trung bình 3 tập (61,05% &amp; 61,55% vs 60,74%).</text>
"""
write_slide("17_chart_results_bar.svg", slide_shell(17, TOTAL, "PHẦN 3 · KẾT QUẢ (1/4)", "Kết quả Thực nghiệm trên CROHME 2014 / 2016 / 2019", "Đối chiếu ExpRate (%) của cả 4 mô hình (CoMER 8k/10k &amp; PosFormer 8k/10k, Beam=10) với Paper gốc", s10_body))

# ==============================================================================
# SLIDE 11: CoMER DEEP RESULTS (metrics.json)
# ==============================================================================
# Horizontal bar helper for length breakdown
len_rows = [
    ("≤ 10 token", 72.75, 74.82, 77.26, "400 / 421 / 431"),
    ("11–20 token", 62.02, 57.01, 64.85, "287 / 335 / 404"),
    ("21–50 token", 49.27, 48.58, 40.64, "274 / 352 / 342"),
    ("&gt; 50 token", 8.00, 10.26, 9.09, "25 / 39 / 22"),
]
len_bars = []
for idx, (lbl, v14, v16, v19, cnt) in enumerate(len_rows):
    y0 = 204 + idx * 72
    avg_v = (v14 + v16 + v19) / 3.0
    bw = round((avg_v / 85.0) * 360, 1)
    bar_col = ACCENT if idx < 3 else RED
    len_bars.append(f'<text x="80" y="{y0+16}" font-family="{FONT}" font-size="13" font-weight="700" fill="{INK}">{lbl}</text>')
    len_bars.append(f'<text x="80" y="{y0+36}" font-family="{MONO}" font-size="10.5" fill="{SOFT}">n = {cnt}</text>')
    len_bars.append(f'<rect x="210" y="{y0+4}" width="360" height="22" rx="4" fill="{CARD_ALT}"/>')
    len_bars.append(f'<rect x="210" y="{y0+4}" width="{bw}" height="22" rx="4" fill="{bar_col}"/>')
    len_bars.append(f'<text x="{218+bw}" y="{y0+19}" font-family="{MONO}" font-size="11" font-weight="700" fill="{bar_col}">TB {avg_v:.1f}%</text>')
    len_bars.append(f'<text x="210" y="{y0+42}" font-family="{MONO}" font-size="11" fill="{MUTED}">2014: {v14:.2f}%  |  2016: {v16:.2f}%  |  2019: {v19:.2f}%</text>')

s11_body = f"""
  <!-- Left Card: ExpRate by Length -->
  <rect x="56" y="138" width="600" height="390" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="80" y="170" font-family="{MONO}" font-size="11" font-weight="700" fill="{ACCENT}" letter-spacing="1.2">EXPRATE (%) THEO ĐỘ DÀI CHUỖI LATEX (metrics.json)</text>
  {"".join(len_bars)}
  <rect x="80" y="486" width="552" height="28" rx="6" fill="{RED_BG}"/>
  <text x="92" y="504" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{RED}">Sụt giảm mạnh khi &gt;50 token: từ ~75% (≤10) xuống chỉ ~9% (&gt;50) do tích lũy lỗi.</text>

  <!-- Right Card: TER, Unbalanced Braces, Eval Time -->
  <rect x="676" y="138" width="548" height="390" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="700" y="170" font-family="{MONO}" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="1.2">CHỈ SỐ CHẤT LƯỢNG &amp; TỐC ĐỘ ĐÁNH GIÁ (AJS BEAM=10)</text>

  <rect x="700" y="190" width="500" height="36" rx="4" fill="{INK}"/>
  <text x="716" y="213" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF">Tập dữ liệu</text>
  <text x="910" y="213" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">ExpRate</text>
  <text x="990" y="213" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">TER</text>
  <text x="1105" y="213" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">Ngoặc &#123;&#125; lỗi</text>
  <text x="1188" y="213" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">Time (s)</text>

  <rect x="700" y="230" width="500" height="44" fill="{CARD_ALT}"/>
  <text x="716" y="257" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">CROHME 2014 (986)</text>
  <text x="910" y="257" font-family="{MONO}" font-size="12" font-weight="700" fill="{ACCENT}" text-anchor="end">61,46%</text>
  <text x="990" y="257" font-family="{MONO}" font-size="12" fill="{INK}" text-anchor="end">9,76%</text>
  <text x="1105" y="257" font-family="{MONO}" font-size="12" fill="{RED}" text-anchor="end">3,14%</text>
  <text x="1188" y="257" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">99,2s</text>

  <rect x="700" y="276" width="500" height="44" fill="{CARD}"/>
  <text x="716" y="303" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">CROHME 2016 (1.147)</text>
  <text x="910" y="303" font-family="{MONO}" font-size="12" font-weight="700" fill="{ACCENT}" text-anchor="end">59,37%</text>
  <text x="990" y="303" font-family="{MONO}" font-size="12" fill="{INK}" text-anchor="end">9,03%</text>
  <text x="1105" y="303" font-family="{MONO}" font-size="12" fill="{RED}" text-anchor="end">3,49%</text>
  <text x="1188" y="303" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">110,3s</text>

  <rect x="700" y="322" width="500" height="44" fill="{CARD_ALT}"/>
  <text x="716" y="349" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">CROHME 2019 (1.199)</text>
  <text x="910" y="349" font-family="{MONO}" font-size="12" font-weight="700" fill="{ACCENT}" text-anchor="end">61,38%</text>
  <text x="990" y="349" font-family="{MONO}" font-size="12" fill="{INK}" text-anchor="end">8,68%</text>
  <text x="1105" y="349" font-family="{MONO}" font-size="12" fill="{RED}" text-anchor="end">2,75%</text>
  <text x="1188" y="349" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">112,1s</text>

  <rect x="700" y="384" width="500" height="126" rx="8" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1"/>
  <text x="716" y="410" font-family="{FONT}" font-size="13" font-weight="700" fill="{BLUE}">Phát hiện quan trọng từ metrics.json</text>
  <text x="716" y="434" font-family="{FONT}" font-size="12" fill="{INK}">• <tspan font-weight="700">TER ổn định ~8,7–9,8%:</tspan> Phần lớn token đúng dù chuỗi sai 1–2 chỗ.</text>
  <text x="716" y="456" font-family="{FONT}" font-size="12" fill="{INK}">• <tspan font-weight="700">Ngoặc &#123;&#125; không cân (~3,1%):</tspan> Chắc chắn sai cú pháp LaTeX — có thể sửa</text>
  <text x="726" y="474" font-family="{FONT}" font-size="12" fill="{INK}">trực tiếp bằng ràng buộc đếm ngoặc khi beam search.</text>
  <text x="716" y="496" font-family="{FONT}" font-size="12" fill="{INK}">• <tspan font-weight="700">Tập con 985 mẫu (2014):</tspan> Bỏ mẫu 505_em_51 (204 token) đạt <tspan font-weight="700">61,52%</tspan>.</text>

  <!-- Bottom Strip -->
  <rect x="56" y="546" width="1168" height="116" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="80" y="576" font-family="{MONO}" font-size="11" font-weight="700" fill="{INK}">Ý NGHĨA ĐỐI VỚI THỰC NGHIỆM &amp; ỨNG DỤNG THỰC TẾ</text>
  <text x="80" y="602" font-family="{FONT}" font-size="13" fill="{MUTED}">• Với biểu thức ngắn và vừa (≤20 token, chiếm ~70% tập test), CoMER đạt độ tin cậy cao (~62–77% khớp tuyệt đối, ~83–88% ≤2 lỗi).</text>
  <text x="80" y="626" font-family="{FONT}" font-size="13" fill="{MUTED}">• Tốc độ suy luận toàn tập ~100–112 giây/tập trên 1 GPU T4 (~0,1s/ảnh) nhờ KV-cache; trên CPU demo đạt 0,3–0,8s/ảnh.</text>
  <text x="80" y="648" font-family="{FONT}" font-size="13" fill="{ACCENT}">• Điểm nghẽn lớn nhất nằm ở biểu thức dài &gt;50 token (8–10%) và 3% lỗi mất cân bằng ngoặc &#123;&#125;.</text>
"""
write_slide("18_results_comer_deep.svg", slide_shell(18, TOTAL, "PHẦN 3 · KẾT QUẢ (2/4)", "Phân tích Chi tiết Hiệu năng CoMER (metrics.json)", "Đánh giá theo độ dài biểu thức, Token Error Rate (TER), lỗi cú pháp ngoặc và thời gian suy luận", s11_body))

# ==============================================================================
# SLIDE 12: PosFormer DEEP RESULTS + ABLATION + MNE (detailed_results.json)
# ==============================================================================
s12_body = f"""
  <!-- Top Left: Detailed Metrics (PosFormer 10k detailed_eval) -->
  <rect x="56" y="138" width="600" height="256" rx="10" fill="{CARD}" stroke="{BLUE}" stroke-width="1.5"/>
  <text x="80" y="168" font-family="{MONO}" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="1.2">CHỈ SỐ POSFORMER 10K · AJS BEAM=10 (TB 61,55%)</text>

  <rect x="80" y="184" width="552" height="32" rx="4" fill="{BLUE}"/>
  <text x="92" y="205" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF">Tập (n)</text>
  <text x="242" y="205" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">Đúng</text>
  <text x="330" y="205" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">ExpRate</text>
  <text x="425" y="205" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">≤1 (%)</text>
  <text x="520" y="205" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">≤2 (%)</text>
  <text x="615" y="205" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">≤3 (%)</text>

  <rect x="80" y="220" width="552" height="36" fill="{CARD_ALT}"/>
  <text x="92" y="243" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">2014 (986)</text>
  <text x="242" y="243" font-family="{MONO}" font-size="11.5" fill="{INK}" text-anchor="end">590</text>
  <text x="330" y="243" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{BLUE}" text-anchor="end">59,84%</text>
  <text x="425" y="243" font-family="{MONO}" font-size="11.5" fill="{MUTED}" text-anchor="end">75,86%</text>
  <text x="520" y="243" font-family="{MONO}" font-size="11.5" fill="{MUTED}" text-anchor="end">83,16%</text>
  <text x="615" y="243" font-family="{MONO}" font-size="11.5" fill="{MUTED}" text-anchor="end">88,84%</text>

  <rect x="80" y="258" width="552" height="36" fill="{CARD}"/>
  <text x="92" y="281" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">2016 (1.147)</text>
  <text x="242" y="281" font-family="{MONO}" font-size="11.5" fill="{INK}" text-anchor="end">692</text>
  <text x="330" y="281" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{GREEN}" text-anchor="end">60,33%</text>
  <text x="425" y="281" font-family="{MONO}" font-size="11.5" fill="{MUTED}" text-anchor="end">77,07%</text>
  <text x="520" y="281" font-family="{MONO}" font-size="11.5" fill="{MUTED}" text-anchor="end">84,66%</text>
  <text x="615" y="281" font-family="{MONO}" font-size="11.5" fill="{MUTED}" text-anchor="end">89,89%</text>

  <rect x="80" y="296" width="552" height="36" fill="{GREEN_BG}"/>
  <text x="92" y="319" font-family="{FONT}" font-size="12" font-weight="700" fill="{GREEN}">2019 (1.199)</text>
  <text x="242" y="319" font-family="{MONO}" font-size="11.5" fill="{INK}" text-anchor="end">773</text>
  <text x="330" y="319" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{GREEN}" text-anchor="end">64,47%</text>
  <text x="425" y="319" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{GREEN}" text-anchor="end">80,48%</text>
  <text x="520" y="319" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{GREEN}" text-anchor="end">86,99%</text>
  <text x="615" y="319" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{GREEN}" text-anchor="end">90,24%</text>

  <text x="80" y="356" font-family="{FONT}" font-size="11.5" fill="{INK}">• <tspan font-weight="700" fill="{GREEN}">TER giảm sâu:</tspan> 8,24% (2014) · 6,92% (2016) · 6,41% (2019); lỗi ngoặc: 2,67–3,75%.</text>
  <text x="80" y="376" font-family="{FONT}" font-size="11.5" fill="{MUTED}">• Train 240 ep 8k + 25 ep 10k trên Modal A100 (bf16, clip=1,0, 2 chiều AJS).</text>

  <!-- Top Right: ExpRate by Length (PosFormer 10k) -->
  <rect x="672" y="138" width="552" height="256" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="696" y="168" font-family="{MONO}" font-size="11" font-weight="700" fill="{ACCENT}" letter-spacing="1.2">EXPRATE (%) POSFORMER 10K THEO ĐỘ DÀI CHUỖI</text>

  <rect x="696" y="184" width="504" height="32" rx="4" fill="{INK}"/>
  <text x="710" y="205" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF">Nhóm độ dài</text>
  <text x="898" y="205" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">CROHME 2014</text>
  <text x="1042" y="205" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">CROHME 2016</text>
  <text x="1186" y="205" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">CROHME 2019</text>

  <rect x="696" y="220" width="504" height="34" fill="{CARD_ALT}"/>
  <text x="710" y="242" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">≤ 10 token</text>
  <text x="898" y="242" font-family="{MONO}" font-size="11.5" fill="{INK}" text-anchor="end">74,25% (297/400)</text>
  <text x="1042" y="242" font-family="{MONO}" font-size="11.5" fill="{INK}" text-anchor="end">75,53% (318/421)</text>
  <text x="1186" y="242" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{GREEN}" text-anchor="end">78,89% (340/431)</text>

  <rect x="696" y="256" width="504" height="34" fill="{CARD}"/>
  <text x="710" y="278" font-family="{FONT}" font-size="12" font-weight="700" fill="{BLUE}">11–20 token</text>
  <text x="898" y="278" font-family="{MONO}" font-size="11.5" fill="{INK}" text-anchor="end">60,28% (173/287)</text>
  <text x="1042" y="278" font-family="{MONO}" font-size="11.5" fill="{INK}" text-anchor="end">60,30% (202/335)</text>
  <text x="1186" y="278" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{GREEN}" text-anchor="end">67,82% (274/404)</text>

  <rect x="696" y="292" width="504" height="34" fill="{CARD_ALT}"/>
  <text x="710" y="314" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">21–50 token</text>
  <text x="898" y="314" font-family="{MONO}" font-size="11.5" fill="{MUTED}" text-anchor="end">43,80% (120/274)</text>
  <text x="1042" y="314" font-family="{MONO}" font-size="11.5" fill="{MUTED}" text-anchor="end">47,16% (166/352)</text>
  <text x="1186" y="314" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{BLUE}" text-anchor="end">46,20% (158/342)</text>

  <rect x="696" y="328" width="504" height="34" fill="{RED_BG}"/>
  <text x="710" y="350" font-family="{FONT}" font-size="12" font-weight="700" fill="{RED}">&gt; 50 token</text>
  <text x="898" y="350" font-family="{MONO}" font-size="11.5" fill="{RED}" text-anchor="end">0,00% (0/25)</text>
  <text x="1042" y="350" font-family="{MONO}" font-size="11.5" fill="{RED}" text-anchor="end">15,38% (6/39)</text>
  <text x="1186" y="350" font-family="{MONO}" font-size="11.5" fill="{RED}" text-anchor="end">4,55% (1/22)</text>

  <text x="696" y="382" font-family="{FONT}" font-size="11.5" fill="{INK}">• Trên CROHME 2019, PF 10k vượt CoMER ở cả 3 nhóm ≤10 (78,9%), 11–20 (67,8%) &amp; 21–50 (46,2%).</text>

  <!-- Bottom Card: Ablation + MNE (PosFormer.pdf) -->
  <rect x="56" y="410" width="1168" height="252" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="80" y="440" font-family="{MONO}" font-size="11" font-weight="700" fill="{INK}" letter-spacing="1.2">ĐỐI CHIẾU LÝ THUYẾT: ABLATION (+PF / +IAC) &amp; TẬP LỒNG SÂU MNE (PAPER POSFORMER)</text>

  <!-- Left Half: Ablation -->
  <rect x="80" y="458" width="540" height="30" rx="4" fill="{ACCENT}"/>
  <text x="94" y="478" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF">Ablation (CROHME 2014)</text>
  <text x="410" y="478" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">ExpRate</text>
  <text x="515" y="478" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">Mức tăng</text>
  <text x="606" y="478" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#FFFFFF" text-anchor="end">Params</text>

  <rect x="80" y="490" width="540" height="32" fill="{CARD_ALT}"/>
  <text x="94" y="511" font-family="{FONT}" font-size="12" font-weight="700" fill="{INK}">Baseline (CoMER)</text>
  <text x="410" y="511" font-family="{MONO}" font-size="12" fill="{INK}" text-anchor="end">59,33%</text>
  <text x="515" y="511" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">—</text>
  <text x="606" y="511" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">6,38M</text>

  <rect x="80" y="524" width="540" height="32" fill="{CARD}"/>
  <text x="94" y="545" font-family="{FONT}" font-size="12" font-weight="700" fill="{BLUE}">+ Position Forest (PF)</text>
  <text x="410" y="545" font-family="{MONO}" font-size="12" font-weight="700" fill="{BLUE}" text-anchor="end">62,13%</text>
  <text x="515" y="545" font-family="{MONO}" font-size="12" font-weight="700" fill="{GREEN}" text-anchor="end">+2,80%</text>
  <text x="606" y="545" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">6,42M</text>

  <rect x="80" y="558" width="540" height="32" fill="{ACCENT_BG}"/>
  <text x="94" y="579" font-family="{FONT}" font-size="12" font-weight="700" fill="{ACCENT}">+ PF + IAC (PosFormer)</text>
  <text x="410" y="579" font-family="{MONO}" font-size="12" font-weight="700" fill="{ACCENT}" text-anchor="end">62,64%</text>
  <text x="515" y="579" font-family="{MONO}" font-size="12" font-weight="700" fill="{GREEN}" text-anchor="end">+3,31%</text>
  <text x="606" y="579" font-family="{MONO}" font-size="12" fill="{MUTED}" text-anchor="end">6,42M</text>

  <!-- Right Half: MNE Cards -->
  <rect x="644" y="458" width="174" height="132" rx="8" fill="{CARD_ALT}"/>
  <text x="660" y="484" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{SOFT}">MNE N1 (Cấp 1)</text>
  <text x="660" y="530" font-family="{FONT}" font-size="30" font-weight="700" fill="{BLUE}">60,59%</text>
  <text x="660" y="566" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Mũ / phân số đơn tầng.</text>

  <rect x="834" y="458" width="174" height="132" rx="8" fill="{CARD_ALT}"/>
  <text x="850" y="484" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{SOFT}">MNE N2 (Cấp 2)</text>
  <text x="850" y="530" font-family="{FONT}" font-size="30" font-weight="700" fill="{BLUE}">38,82%</text>
  <text x="850" y="566" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Cấu trúc lồng 2 tầng.</text>

  <rect x="1024" y="458" width="176" height="132" rx="8" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1.5"/>
  <text x="1040" y="484" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{GREEN}">MNE N3 (≥3 tầng)</text>
  <text x="1040" y="524" font-family="{FONT}" font-size="28" font-weight="700" fill="{GREEN}">34,08%</text>
  <text x="1040" y="550" font-family="{MONO}" font-size="14" font-weight="700" fill="{GREEN}">(+10,04%)</text>
  <text x="1040" y="576" font-family="{FONT}" font-size="11.5" fill="{INK}">Vượt trội baseline!</text>

  <text x="80" y="622" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{INK}">Tổng kết đối chiếu:</text>
  <text x="218" y="622" font-family="{FONT}" font-size="12.5" fill="{MUTED}">PosFormer 10k đạt đỉnh 61,55% TB (CROHME 2019: 64,47%, TER chỉ 6,41%, sát mức 64,97% của paper gốc).</text>
  <text x="80" y="644" font-family="{FONT}" font-size="12" fill="{SOFT}">Khác biệt rõ nhất ở nhóm 21–50 token trên 2019 (46,20% vs 40,64% của CoMER 8k), khẳng định lợi thế của Position Forest + IAC.</text>
"""
write_slide("19_results_posformer_deep.svg", slide_shell(19, TOTAL, "PHẦN 3 · KẾT QUẢ (3/4)", "Số liệu Chi tiết PosFormer, Ablation & Tập MNE", "Phân tích theo độ dài, TER, lỗi ngoặc, thời gian eval (detailed_results.json) và đối chiếu lý thuyết", s12_body))

# ==============================================================================
# SLIDE 13: TOKEN ERROR STATISTICS (4 MODELS: 8K vs 10K)
# ==============================================================================
err_count_rows = [
    ("}", "447 (5,4%)", "363 (4,4%)", "399 (4,8%)", "380 (4,6%)"),
    ("{", "328 (4,0%)", "251 (3,0%)", "286 (3,4%)", "262 (3,2%)"),
    ("_", "220 (9,5%)", "147 (6,3%)", "187 (8,1%)", "164 (7,1%)"),
    ("1", "159 (6,3%)", "200 (7,9%)", "157 (6,2%)", "185 (7,3%)"),
    ("x", "119 (5,9%)", "104 (5,1%)", "128 (6,3%)", "135 (6,7%)"),
    ("n", "115 (12,8%)", "94 (10,4%)", "87 (9,7%)", "86 (9,5%)"),
    ("2", "108 (4,2%)", "84 (3,3%)", "83 (3,3%)", "96 (3,8%)"),
    ("^", "98 (4,1%)", "83 (3,5%)", "79 (3,3%)", "71 (3,0%)"),
]
ec_svg = []
for idx, (tok, c8, c10, p8, p10) in enumerate(err_count_rows):
    ry = 286 + idx * 32
    bg = CARD_ALT if idx % 2 == 0 else CARD
    ec_svg.append(f'<rect x="74" y="{ry}" width="544" height="32" fill="{bg}"/>')
    ec_svg.append(f'<text x="90" y="{ry+21}" font-family="{MONO}" font-size="12" font-weight="700" fill="{INK}">{esc(tok)}</text>')
    ec_svg.append(f'<text x="240" y="{ry+21}" font-family="{MONO}" font-size="11" fill="{ACCENT}" text-anchor="end">{c8}</text>')
    ec_svg.append(f'<text x="360" y="{ry+21}" font-family="{MONO}" font-size="11" fill="#9A3412" text-anchor="end">{c10}</text>')
    ec_svg.append(f'<text x="485" y="{ry+21}" font-family="{MONO}" font-size="11" fill="{BLUE}" text-anchor="end">{p8}</text>')
    ec_svg.append(f'<text x="606" y="{ry+21}" font-family="{MONO}" font-size="11" font-weight="700" fill="{GREEN}" text-anchor="end">{p10}</text>')

err_rate_rows = [
    ("\\\\ldots (n=102)", "23,5%", "77,5%", "66,7%", "70,6%"),
    ("o (n=40)", "82,5%", "50,0%", "72,5%", "57,5%"),
    ("\\\\} (n=29)", "79,3%", "58,6%", "65,5%", "51,7%"),
    ("\\\\{ (n=29)", "75,9%", "44,8%", "58,6%", "44,8%"),
    ("P (n=48)", "62,5%", "45,8%", "75,0%", "54,2%"),
    ("l (n=56)", "57,1%", "48,2%", "57,1%", "57,1%"),
    ("C (n=105)", "50,5%", "44,8%", "61,9%", "51,4%"),
    ("X (n=105)", "53,3%", "49,5%", "48,6%", "42,9%"),
]
er_svg = []
for idx, (tok, c8, c10, p8, p10) in enumerate(err_rate_rows):
    ry = 286 + idx * 32
    bg = CARD_ALT if idx % 2 == 0 else CARD
    er_svg.append(f'<rect x="670" y="{ry}" width="536" height="32" fill="{bg}"/>')
    er_svg.append(f'<text x="684" y="{ry+21}" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{INK}">{esc(tok)}</text>')
    er_svg.append(f'<text x="860" y="{ry+21}" font-family="{MONO}" font-size="11" fill="{ACCENT}" text-anchor="end">{c8}</text>')
    er_svg.append(f'<text x="965" y="{ry+21}" font-family="{MONO}" font-size="11" fill="#9A3412" text-anchor="end">{c10}</text>')
    er_svg.append(f'<text x="1075" y="{ry+21}" font-family="{MONO}" font-size="11" fill="{BLUE}" text-anchor="end">{p8}</text>')
    er_svg.append(f'<text x="1192" y="{ry+21}" font-family="{MONO}" font-size="11" font-weight="700" fill="{GREEN}" text-anchor="end">{p10}</text>')

s13_err_body = f"""
  <!-- Top KPI Strip -->
  <rect x="56" y="134" width="276" height="64" rx="8" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1"/>
  <text x="74" y="156" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{ACCENT}">COMER 8K (TỔNG LỖI TOKEN)</text>
  <text x="74" y="184" font-family="{FONT}" font-size="22" font-weight="700" fill="{INK}">4.050 <tspan font-size="12" fill="{MUTED}">lỗi / 3.332 ảnh</tspan></text>

  <rect x="352" y="134" width="276" height="64" rx="8" fill="{ACCENT_BG}" stroke="#9A3412" stroke-width="1"/>
  <text x="370" y="156" font-family="{MONO}" font-size="10.5" font-weight="700" fill="#9A3412">COMER 10K (GIẢM −15,0%)</text>
  <text x="370" y="184" font-family="{FONT}" font-size="22" font-weight="700" fill="{INK}">3.444 <tspan font-size="12" fill="{GREEN}">(−606 lỗi vs 8k)</tspan></text>

  <rect x="648" y="134" width="276" height="64" rx="8" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1"/>
  <text x="666" y="156" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{BLUE}">POSFORMER 8K (TỔNG LỖI)</text>
  <text x="666" y="184" font-family="{FONT}" font-size="22" font-weight="700" fill="{INK}">3.426 <tspan font-size="12" fill="{MUTED}">lỗi / 3.332 ảnh</tspan></text>

  <rect x="944" y="134" width="280" height="64" rx="8" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1.5"/>
  <text x="962" y="156" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{GREEN}">POSFORMER 10K (THẤP NHẤT)</text>
  <text x="962" y="184" font-family="{FONT}" font-size="22" font-weight="700" fill="{GREEN}">3.245 <tspan font-size="12" fill="{INK}">(−19,9% vs C8k)</tspan></text>

  <!-- Left Card: Top by Count -->
  <rect x="56" y="212" width="580" height="350" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="74" y="238" font-family="{MONO}" font-size="11" font-weight="700" fill="{INK}">TOP KÝ TỰ LỖI NHIỀU NHẤT THEO SỐ LƯỢNG (2014+2016+2019)</text>
  <rect x="74" y="252" width="544" height="32" rx="4" fill="{INK}"/>
  <text x="90" y="273" font-family="{FONT}" font-size="11" font-weight="700" fill="#FFFFFF">Token</text>
  <text x="240" y="273" font-family="{FONT}" font-size="11" font-weight="700" fill="#FED7AA" text-anchor="end">CoMER 8k</text>
  <text x="360" y="273" font-family="{FONT}" font-size="11" font-weight="700" fill="#FDBA74" text-anchor="end">CoMER 10k</text>
  <text x="485" y="273" font-family="{FONT}" font-size="11" font-weight="700" fill="#BFDBFE" text-anchor="end">PF 8k</text>
  <text x="606" y="273" font-family="{FONT}" font-size="11" font-weight="700" fill="#BBF7D0" text-anchor="end">PF 10k</text>
  {"".join(ec_svg)}

  <!-- Right Card: Top by Error Rate -->
  <rect x="652" y="212" width="572" height="350" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="670" y="238" font-family="{MONO}" font-size="11" font-weight="700" fill="{ACCENT}">TOP KÝ TỰ TỈ LỆ SAI CAO NHẤT (n ≥ 25 LẦN XUẤT HIỆN)</text>
  <rect x="670" y="252" width="536" height="32" rx="4" fill="{INK}"/>
  <text x="684" y="273" font-family="{FONT}" font-size="11" font-weight="700" fill="#FFFFFF">Token (n)</text>
  <text x="860" y="273" font-family="{FONT}" font-size="11" font-weight="700" fill="#FED7AA" text-anchor="end">CoMER 8k</text>
  <text x="965" y="273" font-family="{FONT}" font-size="11" font-weight="700" fill="#FDBA74" text-anchor="end">CoMER 10k</text>
  <text x="1075" y="273" font-family="{FONT}" font-size="11" font-weight="700" fill="#BFDBFE" text-anchor="end">PF 8k</text>
  <text x="1192" y="273" font-family="{FONT}" font-size="11" font-weight="700" fill="#BBF7D0" text-anchor="end">PF 10k</text>
  {"".join(er_svg)}

  <!-- Bottom Insights -->
  <rect x="56" y="574" width="580" height="90" rx="8" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1"/>
  <text x="74" y="598" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{GREEN}">Hiệu quả rõ rệt khi bổ sung 10k mẫu:</text>
  <text x="74" y="620" font-family="{FONT}" font-size="12" fill="{INK}">• Lỗi ký hiệu hiếm giảm mạnh: <tspan font-weight="700">o</tspan> (82,5%→50,0% ở CoMER; 72,5%→57,5% ở PF),</text>
  <text x="84" y="638" font-family="{FONT}" font-size="12" fill="{INK}"><tspan font-weight="700">P</tspan> (75,0%→54,2% ở PF), <tspan font-weight="700">&#92;&#123;</tspan> (75,9%→44,8%) và <tspan font-weight="700">_</tspan> (220→147 lỗi ở CoMER).</text>

  <rect x="652" y="574" width="572" height="90" rx="8" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1"/>
  <text x="670" y="598" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{ACCENT}">Các cặp nhầm lẫn cố hữu trên cả 4 mô hình:</text>
  <text x="670" y="620" font-family="{FONT}" font-size="12" fill="{INK}">• <tspan font-family="{MONO}" font-weight="700">&#92;ldots → &#92;cdots</tspan> (50–55 lần), <tspan font-family="{MONO}" font-weight="700">X ↔ x</tspan> (46–51 lần), <tspan font-family="{MONO}" font-weight="700">C ↔ c</tspan> (32–46 lần),</text>
  <text x="680" y="638" font-family="{FONT}" font-size="12" fill="{INK}"><tspan font-family="{MONO}" font-weight="700">n → m</tspan> (26–29 lần) và <tspan font-family="{MONO}" font-weight="700">&#123; &#125;</tspan> mất cân bằng khi biểu thức dài.</text>
"""
write_slide("14_error_token_stats.svg", slide_shell(14, TOTAL, "PHẦN 2 · HUẤN LUYỆN (4/5)", "Thống kê Ký tự Gặp Lỗi Nhiều Nhất (4 Mô hình)", "Phân tích lỗi ở mức token (Levenshtein alignment) trên toàn bộ 3.332 mẫu CROHME 2014 + 2016 + 2019", s13_err_body))

# ==============================================================================
# SLIDE 14: WHY AUGMENT 8K -> 10K & EXTRA DATASET STRUCTURE
# ==============================================================================
s14_extra_body = f"""
  <!-- Top Banner: Why 8k -> 10k -->
  <rect x="56" y="134" width="1168" height="104" rx="10" fill="{INK}"/>
  <text x="80" y="162" font-family="{MONO}" font-size="11" font-weight="700" fill="#FDBA74" letter-spacing="1.2">LÝ DO TĂNG CƯỜNG DỮ LIỆU TỪ 8K LÊN ~10K MẪU (TỪ THỐNG KÊ LỖI TOKEN PHA 8K)</text>
  <text x="80" y="190" font-family="{FONT}" font-size="14" font-weight="700" fill="#FFFFFF">• Trên bản 8k, CoMER mắc 4.050 lỗi token và PosFormer mắc 3.426 lỗi token (chủ yếu ở các ký hiệu hiếm &amp; dễ nhầm lẫn).</text>
  <text x="80" y="216" font-family="{FONT}" font-size="13" fill="#E2E8F0">• Tỉ lệ sai tập trung rất cao ở nhóm 24 token mục tiêu: <tspan font-weight="700" fill="#FED7AA">o (72,5–82,5%)</tspan>, <tspan font-weight="700" fill="#FED7AA">P (62,5–75,0%)</tspan>, <tspan font-weight="700" fill="#FED7AA">&#92;&#123; &#92;&#125; (58,6–79,3%)</tspan>, <tspan font-weight="700" fill="#FED7AA">C (50,5–61,9%)</tspan>, <tspan font-weight="700" fill="#FED7AA">_ (187–220 lỗi)</tspan>.</text>

  <!-- Left Card: Pipeline & Structure of extra_train -->
  <rect x="56" y="252" width="584" height="314" rx="10" fill="{CARD}" stroke="{BLUE}" stroke-width="1.5"/>
  <text x="78" y="280" font-family="{MONO}" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="1.1">CẤU TRÚC TẬP BỔ SUNG (data/extra_train · 1.145 MẪU ĐỘC LẬP)</text>

  <rect x="78" y="294" width="540" height="58" rx="6" fill="{CARD_ALT}"/>
  <text x="94" y="316" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{INK}">1. Nguồn dữ liệu gốc (HuggingFace Datasets)</text>
  <text x="94" y="336" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Lọc từ <tspan font-family="{MONO}" font-weight="700">MathWriting-human</tspan>, <tspan font-family="{MONO}" font-weight="700">mathwriting-google</tspan> &amp; <tspan font-family="{MONO}" font-weight="700">HME100k-400</tspan>.</text>

  <rect x="78" y="360" width="540" height="68" rx="6" fill="{CARD_ALT}"/>
  <text x="94" y="382" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{INK}">2. Định dạng &amp; Tiền xử lý chuẩn CROHME</text>
  <text x="94" y="402" font-family="{FONT}" font-size="11.5" fill="{MUTED}">1.145 ảnh xám <tspan font-family="{MONO}">.png</tspan> (nét trắng nền đen qua <tspan font-family="{MONO}">src.inference.preprocess</tspan>) + <tspan font-family="{MONO}">caption.txt</tspan>.</text>
  <text x="94" y="420" font-family="{FONT}" font-size="11.5" fill="{INK}">Kích thước: H trung vị <tspan font-weight="700">142 px</tspan> (41–589) · W trung vị <tspan font-weight="700">360 px</tspan> (65–2.072) · Len tv <tspan font-weight="700">17</tspan> (3–97).</text>

  <rect x="78" y="436" width="540" height="58" rx="6" fill="{CARD_ALT}"/>
  <text x="94" y="458" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{INK}">3. Chuẩn hóa Từ điển &amp; Lọc 24 TARGET_TOKENS</text>
  <text x="94" y="478" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Khớp hoàn toàn 113 token <tspan font-family="{MONO}">dictionary.txt</tspan> (phủ 106/113 token), 0 OOV.</text>

  <rect x="78" y="502" width="540" height="50" rx="6" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1"/>
  <text x="94" y="523" font-family="{FONT}" font-size="12" font-weight="700" fill="{BLUE}">4. Cách ghép "10k" khi Fine-tune:</text>
  <text x="94" y="542" font-family="{FONT}" font-size="11.5" fill="{INK}">• PosFormer (<tspan font-family="{MONO}">repeat=1</tspan>): <tspan font-weight="700">9.979</tspan> mẫu/ep · CoMER (<tspan font-family="{MONO}">repeat=2</tspan>): <tspan font-weight="700">11.124</tspan> mẫu/ep.</text>

  <!-- Right Card: Token distribution in extra_train -->
  <rect x="656" y="252" width="568" height="314" rx="10" fill="{CARD}" stroke="{RULE_LIGHT}" stroke-width="1.5"/>
  <text x="678" y="280" font-family="{MONO}" font-size="11" font-weight="700" fill="{ACCENT}" letter-spacing="1.1">PHÂN BỐ 24 TARGET_TOKENS TRONG 1.145 MẪU BỔ SUNG</text>

  <rect x="678" y="294" width="524" height="30" rx="4" fill="{INK}"/>
  <text x="692" y="314" font-family="{FONT}" font-size="11" font-weight="700" fill="#FFFFFF">Nhóm token mục tiêu</text>
  <text x="970" y="314" font-family="{FONT}" font-size="11" font-weight="700" fill="#FED7AA" text-anchor="end">Số lần xuất hiện</text>
  <text x="1186" y="314" font-family="{FONT}" font-size="11" font-weight="700" fill="#BBF7D0" text-anchor="end">Mức giảm lỗi (8k → 10k)</text>

  <rect x="678" y="328" width="524" height="36" fill="{CARD_ALT}"/>
  <text x="692" y="351" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{INK}">n, c, r, p, z</text>
  <text x="970" y="351" font-family="{MONO}" font-size="11.5" fill="{ACCENT}" text-anchor="end">358 / 222 / 199 / 163 / 116</text>
  <text x="1186" y="351" font-family="{FONT}" font-size="11" fill="{GREEN}" text-anchor="end">CoMER: c 25,6→19,4%; n 12,8→10,4%</text>

  <rect x="678" y="366" width="524" height="36" fill="{CARD}"/>
  <text x="692" y="389" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{INK}">o, l, P, &#92;prime, X, C</text>
  <text x="970" y="389" font-family="{MONO}" font-size="11.5" fill="{ACCENT}" text-anchor="end">108 / 108 / 104 / 99 / 72 / 75</text>
  <text x="1186" y="389" font-family="{FONT}" font-size="11" fill="{GREEN}" text-anchor="end">o: −32,5đ (C) · P: −20,8đ (PF)</text>

  <rect x="678" y="404" width="524" height="36" fill="{CARD_ALT}"/>
  <text x="692" y="427" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{INK}">&#92;&#123;, &#92;&#125;, &#92;sigma, &#92;gamma, S, V</text>
  <text x="970" y="427" font-family="{MONO}" font-size="11.5" fill="{ACCENT}" text-anchor="end">23 / 23 / 54 / 21 / 81 / 68</text>
  <text x="1186" y="427" font-family="{FONT}" font-size="11" fill="{GREEN}" text-anchor="end">&#92;&#123;: 75,9→44,8% (C) · 58,6→44,8% (PF)</text>

  <rect x="678" y="442" width="524" height="36" fill="{CARD}"/>
  <text x="692" y="465" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{INK}">., |, ,, ], Y</text>
  <text x="970" y="465" font-family="{MONO}" font-size="11.5" fill="{ACCENT}" text-anchor="end">196 / 183 / 231 / 95 / 23</text>
  <text x="1186" y="465" font-family="{FONT}" font-size="11" fill="{GREEN}" text-anchor="end">Tổng lỗi: −15,0% (C) / −5,3% (PF)</text>

  <rect x="678" y="482" width="524" height="68" rx="6" fill="{RED_BG}" stroke="{RED}" stroke-width="1"/>
  <text x="692" y="504" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{RED}">Điểm khuyết tự nhiên của tập bổ sung:</text>
  <text x="692" y="523" font-family="{FONT}" font-size="11.5" fill="{INK}">• <tspan font-family="{MONO}" font-weight="700">&#92;ldots</tspan> xuất hiện <tspan font-weight="700">0 lần</tspan> (trong khi <tspan font-family="{MONO}">&#92;cdots</tspan> có 19 lần) vì MathWriting quy ước dùng</text>
  <text x="702" y="540" font-family="{FONT}" font-size="11.5" fill="{INK}"><tspan font-family="{MONO}">&#92;cdots</tspan> → giải thích vì sao lỗi <tspan font-family="{MONO}">&#92;ldots → &#92;cdots</tspan> vẫn giữ mức 70,6–77,5% sau 10k.</text>

  <!-- Bottom Strip -->
  <rect x="56" y="578" width="1168" height="86" rx="8" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1"/>
  <text x="78" y="602" font-family="{FONT}" font-size="13" font-weight="700" fill="{GREEN}">Kết luận về chiến lược tăng cường dữ liệu có mục tiêu (Targeted Augmentation 8k → 10k):</text>
  <text x="78" y="625" font-family="{FONT}" font-size="12" fill="{INK}">• Chỉ cần bổ sung <tspan font-weight="700">1.145 mẫu (+13%)</tspan> đúng vào các token có tỉ lệ lỗi cao, tổng số lỗi token đã giảm mạnh (<tspan font-weight="700">CoMER −606 lỗi</tspan>, <tspan font-weight="700">PosFormer −181 lỗi</tspan>).</text>
  <text x="78" y="646" font-family="{FONT}" font-size="12" fill="{INK}">• Kết hợp <tspan font-family="{MONO}" font-weight="700">extra_repeat=1</tspan> giúp PosFormer 10k đạt đỉnh <tspan font-weight="700">61,55% TB</tspan> (CROHME 2019: <tspan font-weight="700">64,47%</tspan>) mà chỉ tốn thêm ~1,17 giờ (~$2,92) trên A100.</text>
"""
write_slide("15_extra_data_10k.svg", slide_shell(15, TOTAL, "PHẦN 2 · HUẤN LUYỆN (5/5)", "Lý do Tăng cường 10k Mẫu & Cấu trúc Dữ liệu Bổ sung", "Quy trình tuyển chọn 1.145 mẫu theo 24 TARGET_TOKENS từ thống kê lỗi pha 8k", s14_extra_body))

# ==============================================================================
# SLIDE 15: COMPREHENSIVE COMPARISON (4 MODELS)
# ==============================================================================
rows_13 = [
    ("Dữ liệu train / ep", "8.834 (CROHME)", "11.124 (8k + 1.145×2)", "8.834 (CROHME)", "9.979 (8k + 1.145×1)"),
    ("Tham số (Train/Infer)", "6,38M / 6,38M", "6,38M / 6,38M", "6,43M / 6,42M", "6,43M / 6,42M"),
    ("Từ điển &amp; Batching", "113 · 320k px (bs≤8)", "113 · 320k px (bs≤8)", "113 · 640k px (bs≤16)", "113 · 640k px (bs≤16)"),
    ("Epochs &amp; Khởi tạo", "161 ep (từ đầu)", "+15 ep FT (từ CoMER 8k)", "240 ep (từ đầu)", "+25 ep FT (từ PF 8k)"),
    ("LR &amp; Grad Clip", "0.08→0.005 · None", "0.003 · None", "0.08→0.005 · clip=1.0", "0.003→0.00038 · clip=1.0"),
    ("Precision &amp; GPU", "fp32 (Kaggle T4)", "fp32 (Modal A100)", "bf16 (Modal A100)", "bf16 (Modal A100)"),
    ("Thời lượng (Train+Eval)", "~21,4 giờ", "~1,42 giờ", "~10,0 giờ", "~1,31 giờ"),
    ("Credit tiêu tốn", "0 USD (Kaggle Free)", "~$3,0 – $3,6", "~$21 – $25", "~$2,8 – $3,3"),
    ("CROHME 2014 (n=986)", "61,46%", "60,34%", "59,94%", "59,84%"),
    ("CROHME 2016 (n=1147)", "59,37%", "58,67%", "59,81%", "60,33%"),
    ("CROHME 2019 (n=1199)", "61,38%", "62,80%", "63,39%", "64,47%"),
    ("Trung bình 3 tập", "60,74%", "60,60%", "61,05%", "61,55% (Tốt nhất)"),
]
tbl_rows = []
for idx, (k, v1, v2, v3, v4) in enumerate(rows_13):
    ry = 180 + idx * 30
    bg_r = CARD_ALT if idx % 2 == 0 else CARD
    tbl_rows.append(f'<rect x="56" y="{ry}" width="1168" height="30" fill="{bg_r}"/>')
    tbl_rows.append(f'<text x="72" y="{ry+20}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{INK}">{k}</text>')
    tbl_rows.append(f'<text x="290" y="{ry+20}" font-family="{FONT}" font-size="11.5" fill="{INK}">{v1}</text>')
    tbl_rows.append(f'<text x="515" y="{ry+20}" font-family="{FONT}" font-size="11.5" fill="{INK}">{v2}</text>')
    tbl_rows.append(f'<text x="750" y="{ry+20}" font-family="{FONT}" font-size="11.5" fill="{BLUE}">{v3}</text>')
    tbl_rows.append(f'<text x="985" y="{ry+20}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{GREEN}">{v4}</text>')

s13_body = f"""
  <rect x="56" y="138" width="1168" height="40" rx="6" fill="{INK}"/>
  <text x="72" y="163" font-family="{FONT}" font-size="12" font-weight="700" fill="#FFFFFF">Hạng mục</text>
  <text x="290" y="163" font-family="{FONT}" font-size="12" font-weight="700" fill="#FED7AA">CoMER 8k</text>
  <text x="515" y="163" font-family="{FONT}" font-size="12" font-weight="700" fill="#FDBA74">CoMER 10k</text>
  <text x="750" y="163" font-family="{FONT}" font-size="12" font-weight="700" fill="#BFDBFE">PosFormer 8k</text>
  <text x="985" y="163" font-family="{FONT}" font-size="12" font-weight="700" fill="#BBF7D0">PosFormer 10k</text>
  {"".join(tbl_rows)}
  <rect x="56" y="138" width="1168" height="402" rx="6" fill="none" stroke="{RULE}" stroke-width="1"/>

  <rect x="56" y="556" width="376" height="108" rx="8" fill="{ACCENT_BG}" stroke="{ACCENT}" stroke-width="1"/>
  <text x="74" y="580" font-family="{FONT}" font-size="13" font-weight="700" fill="{ACCENT}">Tác động 10k trên CoMER</text>
  <text x="74" y="602" font-family="{FONT}" font-size="12" fill="{INK}">CROHME 2019 tăng +1,42% (62,80%), lỗi trên</text>
  <text x="74" y="620" font-family="{FONT}" font-size="12" fill="{INK}">23 token mục tiêu giảm 24,5% (995 → 751),</text>
  <text x="74" y="638" font-family="{FONT}" font-size="12" fill="{INK}">nhưng repeat=2 gây lệch nhẹ 2014/2016.</text>

  <rect x="452" y="556" width="376" height="108" rx="8" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1"/>
  <text x="470" y="580" font-family="{FONT}" font-size="13" font-weight="700" fill="{BLUE}">Bứt phá ở PosFormer 8k</text>
  <text x="470" y="602" font-family="{FONT}" font-size="12" fill="{INK}">Sửa AJS 2 chiều + 113 vocab + AreaBatch</text>
  <text x="470" y="620" font-family="{FONT}" font-size="12" fill="{INK}">+ 240 ep giúp TB tăng +3,12% (57,93 → 61,05%),</text>
  <text x="470" y="638" font-family="{FONT}" font-size="12" fill="{INK}">chính thức vượt CoMER 8k (60,74%).</text>

  <rect x="848" y="556" width="376" height="108" rx="8" fill="{GREEN_BG}" stroke="{GREEN}" stroke-width="1"/>
  <text x="866" y="580" font-family="{FONT}" font-size="13" font-weight="700" fill="{GREEN}">PosFormer 10k dẫn đầu (61,55%)</text>
  <text x="866" y="602" font-family="{FONT}" font-size="12" fill="{INK}">Tỉ lệ extra_repeat=1 cân bằng giúp 2014 giữ</text>
  <text x="866" y="620" font-family="{FONT}" font-size="12" fill="{INK}">59,84%, 2016 đạt 60,33% và 2019 vọt lên</text>
  <text x="866" y="638" font-family="{FONT}" font-size="12" fill="{INK}">64,47% (tiệm cận 64,97% paper gốc).</text>
"""
write_slide("20_comprehensive_comparison.svg", slide_shell(20, TOTAL, "PHẦN 3 · KẾT QUẢ (4/4)", "Đối chiếu Cấu hình, Thời lượng, Credit & Kết quả", "Tổng hợp 4 phiên bản: CoMER (8k/10k) và PosFormer v3 (8k/10k) trên CROHME 2014 / 2016 / 2019", s13_body))

# ==============================================================================
# SLIDE 21: SECTION 4 INTRO
# ==============================================================================
write_slide("21_sec4_intro.svg", section_divider(
    21, "PHẦN 4", "Kết luận & Hướng Phát triển",
    "Tổng kết những đóng góp chính của đề tài và lộ trình cải tiến cho nghiên cứu tiếp theo",
    INK, CARD_ALT,
    [
        ("TRỌNG TÂM 1", "Đồng bộ PosFormer v3", "AJS 2 chiều + 113 vocab + 240 ep giúp đạt 61,05% TB."),
        ("TRỌNG TÂM 2", "Hiệu quả tăng cường 10k", "1.145 mẫu mục tiêu giúp PosFormer 10k đạt đỉnh 61,55% TB."),
        ("HƯỚNG MỞ 1", "AJS Validation & Ràng buộc", "Chọn best.pt bằng AJS và cân bằng ngoặc {} khi decode."),
        ("HƯỚNG MỞ 2", "Mở rộng MathWriting", "Train từ đầu 10k+ và chuẩn hóa thêm ký hiệu hiếm."),
    ]
))

# ==============================================================================
# SLIDE 16: CONCLUSION & RECOMMENDATIONS
# ==============================================================================
s14_body = f"""
  <rect x="56" y="138" width="1168" height="122" rx="10" fill="{INK}"/>
  <text x="84" y="170" font-family="{MONO}" font-size="11" font-weight="700" fill="#FDBA74" letter-spacing="1.2">KẾT LUẬN CHÍNH</text>
  <text x="84" y="200" font-family="{FONT}" font-size="15.5" font-weight="700" fill="#FFFFFF">1. PosFormer 8k (61,05%) vượt CoMER 8k (60,74%) sau khi đồng bộ AJS 2 chiều, 113 vocab, AreaBatch &amp; 240 ep.</text>
  <text x="84" y="226" font-family="{FONT}" font-size="15.5" font-weight="700" fill="#FFFFFF">2. Bổ sung 10k giúp PosFormer 10k đạt đỉnh 61,55% TB (CROHME 2016: 60,33% · 2019: 64,47%, sát 64,97% paper).</text>
  <text x="84" y="248" font-family="{FONT}" font-size="13" fill="#CBD5E1">Tổng chi phí Modal A100 cho 3 lần chạy (CoMER 10k + PosFormer 8k + PosFormer 10k) ~ $27–$32 (Free Tier).</text>

  <text x="56" y="294" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{ACCENT}" letter-spacing="1.2">ĐIỂM ĐẠT ĐƯỢC &amp; HƯỚNG PHÁT TRIỂN TIẾP THEO</text>

  <rect x="56" y="312" width="572" height="164" rx="10" fill="{CARD}" stroke="{BLUE}" stroke-width="1.5"/>
  <rect x="80" y="334" width="32" height="32" rx="16" fill="{BLUE}"/>
  <text x="96" y="355" font-family="{MONO}" font-size="14" font-weight="700" fill="#FFFFFF" text-anchor="middle">1</text>
  <text x="126" y="355" font-family="{FONT}" font-size="16" font-weight="700" fill="{BLUE}">Giải mã &amp; Tối ưu hóa đã hoàn thiện</text>
  <text x="80" y="388" font-family="{FONT}" font-size="13" fill="{INK}">• Sửa <tspan font-family="{MONO}" font-weight="700">beam_search</tspan> PosFormer thành AJS 2 chiều (L2R + R2L).</text>
  <text x="80" y="412" font-family="{FONT}" font-size="13" fill="{INK}">• Chế độ <tspan font-family="{MONO}" font-weight="700">spawn_train</tspan> + <tspan font-family="{MONO}" font-weight="700">bf16</tspan> trên A100 đạt ~2,45 phút/ep,</text>
  <text x="90" y="432" font-family="{FONT}" font-size="13" fill="{INK}">hỗ trợ dừng &amp; resume mượt qua nhiều tài khoản Modal.</text>

  <rect x="652" y="312" width="572" height="164" rx="10" fill="{CARD}" stroke="{ACCENT}" stroke-width="1.5"/>
  <rect x="676" y="334" width="32" height="32" rx="16" fill="{ACCENT}"/>
  <text x="692" y="355" font-family="{MONO}" font-size="14" font-weight="700" fill="#FFFFFF" text-anchor="middle">2</text>
  <text x="722" y="355" font-family="{FONT}" font-size="16" font-weight="700" fill="{ACCENT}">Hiệu quả dữ liệu bổ sung 10k</text>
  <text x="676" y="388" font-family="{FONT}" font-size="13" fill="{INK}">• Giảm <tspan font-weight="700">24,5%</tspan> lỗi trên 23 token hiếm/dễ nhầm (CoMER 10k).</text>
  <text x="676" y="412" font-family="{FONT}" font-size="13" fill="{INK}">• Với <tspan font-family="{MONO}" font-weight="700">extra_repeat=1</tspan>, PosFormer 10k giữ vững 2014 và tăng</text>
  <text x="686" y="432" font-family="{FONT}" font-size="13" fill="{INK}">mạnh trên 2016 (+0,52%) &amp; 2019 (+1,08% → 64,47%).</text>

  <rect x="56" y="494" width="572" height="164" rx="10" fill="{CARD}" stroke="{RULE}" stroke-width="1.5"/>
  <rect x="80" y="516" width="32" height="32" rx="16" fill="{INK}"/>
  <text x="96" y="537" font-family="{MONO}" font-size="14" font-weight="700" fill="#FFFFFF" text-anchor="middle">3</text>
  <text x="126" y="537" font-family="{FONT}" font-size="16" font-weight="700" fill="{INK}">Chọn Checkpoint bằng Beam Search (AJS)</text>
  <text x="80" y="570" font-family="{FONT}" font-size="13" fill="{INK}">• Hiện PosFormer vẫn chọn <tspan font-family="{MONO}">best.pt</tspan> bằng <tspan font-family="{MONO}">greedy</tspan> lúc val.</text>
  <text x="80" y="594" font-family="{FONT}" font-size="13" fill="{INK}">• Batch hóa AJS cho validation sẽ giúp thu hẹp nốt khoảng cách</text>
  <text x="90" y="614" font-family="{FONT}" font-size="13" fill="{INK}">còn lại (~1,3%) so với paper gốc trên CROHME 2014.</text>

  <rect x="652" y="494" width="572" height="164" rx="10" fill="{CARD}" stroke="{GREEN}" stroke-width="1.5"/>
  <rect x="676" y="516" width="32" height="32" rx="16" fill="{GREEN}"/>
  <text x="692" y="537" font-family="{MONO}" font-size="14" font-weight="700" fill="#FFFFFF" text-anchor="middle">4</text>
  <text x="722" y="537" font-family="{FONT}" font-size="16" font-weight="700" fill="{GREEN}">Cải tiến Decode Cú pháp &amp; Train từ đầu 10k</text>
  <text x="676" y="570" font-family="{FONT}" font-size="13" fill="{INK}">• <tspan font-weight="700">Ràng buộc ngoặc &#123;&#125; khi beam search:</tspan> giảm ~3% lỗi cú pháp.</text>
  <text x="676" y="594" font-family="{FONT}" font-size="13" fill="{INK}">• Thử nghiệm train PosFormer từ đầu trên 10k (240 ep) và mở rộng</text>
  <text x="686" y="614" font-family="{FONT}" font-size="13" fill="{INK}">thêm dữ liệu MathWriting chuẩn hóa ký hiệu độ / chỉ số.</text>
"""
write_slide("22_conclusion_recommendations.svg", slide_shell(22, TOTAL, "PHẦN 4 · KẾT LUẬN & ĐỀ XUẤT", "Tổng kết Thực nghiệm 4 Mô hình & Hướng Cải tiến", "PosFormer 10k dẫn đầu (61,55% TB) — lộ trình tối ưu hóa tiếp theo cho HMER", s14_body))

print("Generated 22 SVG slides successfully!")

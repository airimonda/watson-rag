#!/usr/bin/env python
"""Generate the fake "demo-day" corpus (eval/corpus/) and zip it to eval/demo_fake.zip.

Deterministic: all random data is seeded in facts.py, timestamps are fixed.
Run:  python eval/make_corpus.py
"""
import csv
import io
import json
import os
import random
import shutil
import sys
import zipfile
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from docx import Document
from docx.shared import Inches
from matplotlib.patches import FancyBboxPatch
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches as PInches
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import facts as F  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "corpus")
TMP = os.path.join(HERE, ".tmp_img")          # scratch dir for chart images, removed at the end
FIXED_DT = datetime(2026, 1, 5, 9, 0, 0)       # fixed metadata timestamp
FONT = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
FONT_B = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")
FONT_M = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSansMono.ttf")
styles = getSampleStyleSheet()


def out(name):
    return os.path.join(OUT, name)


def tmp(name):
    return os.path.join(TMP, name)


# ---------------------------------------------------------------- images ---

def chart_ontime(path):
    """Bar chart of on-time delivery by quarter (numbers only appear in this image)."""
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=110)
    q, v = zip(*F.ONTIME)
    bars = ax.bar(q, v, color="#2a7f9e")
    ax.set_ylim(80, 100)
    ax.set_ylabel("On-time delivery (%)")
    ax.set_title("On-time delivery rate by quarter, 2025")
    for b, val in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.3, f"{val}%", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_utilization(path):
    """Line chart of warehouse utilisation, every point labelled."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=110)
    colors_ = {"Iloilo": "#1b6ca8", "Cebu": "#d9822b", "Subic": "#4c9a2a"}
    offset = {"Iloilo": 1.6, "Cebu": -2.6, "Subic": -2.6}
    for name, vals in F.UTIL.items():
        ax.plot(F.UTIL_MONTHS, vals, marker="o", label=name, color=colors_[name])
        for x, y in zip(F.UTIL_MONTHS, vals):
            ax.text(x, y + offset[name], str(y), ha="center", fontsize=9, color=colors_[name])
    ax.set_ylim(50, 95)
    ax.set_ylabel("Warehouse utilisation (%)")
    ax.set_title("Warehouse utilisation by month, January to June 2025")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _box(ax, cx, cy, text, w=2.6, h=0.9, fc="#e6f0f7"):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.05",
                                fc=fc, ec="#27536b", lw=1.5))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=9)


def _arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#27536b", lw=1.5))


def diagram_org(path):
    """Org chart (JPEG). Reporting lines exist only in the picture."""
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=100)
    ax.set_xlim(0, 11)
    ax.set_ylim(1, 6.5)
    ax.axis("off")
    _box(ax, 5.5, 5.8, f"Chief Executive Officer\n{F.CEO}", w=3.2, fc="#cfe3f1")
    for x, t in [(1.5, f"CFO\n{F.CFO}"), (4.2, f"COO\n{F.COO}"),
                 (6.9, f"CTO\n{F.CTO}"), (9.5, f"CHRO\n{F.CHRO}")]:
        _box(ax, x, 4.2, t, w=2.3)
        _arrow(ax, 5.5, 5.35, x, 4.7)
    # (x position, label, x of the parent box)
    kids = [(1.3, f"Controller\n{F.CONTROLLER}", 1.5),
            (3.7, f"Head of Warehousing\n{F.HEAD_WH}", 4.2),
            (6.0, f"Head of Fleet\n{F.HEAD_FLEET}", 4.2),
            (8.3, f"Head of Customs\nBrokerage\n{F.HEAD_CUSTOMS}", 4.2)]
    for x, t, parent_x in kids:
        _box(ax, x, 2.0, t, w=2.1, h=1.1, fc="#f3f7e9")
        _arrow(ax, parent_x, 3.75, x, 2.6)
    ax.set_title(f"{F.ORG} - organisation chart", fontsize=12)
    fig.savefig(path, pil_kwargs={"quality": 88})
    plt.close(fig)


def _flow(path, steps, title, per_row=3):
    fig, ax = plt.subplots(figsize=(9, 4.2 if len(steps) > per_row else 2.6), dpi=100)
    rows = (len(steps) + per_row - 1) // per_row
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 2 * rows)
    ax.axis("off")
    pos = []
    for i, s in enumerate(steps):
        r, c = divmod(i, per_row)
        x = 1.5 + c * 3 if r % 2 == 0 else 7.5 - c * 3     # snake layout
        y = 2 * rows - 1 - 2 * r
        pos.append((x, y))
        _box(ax, x, y, f"{i + 1}. {s}", w=2.5)
    for (x1, y1), (x2, y2) in zip(pos, pos[1:]):
        if y1 == y2:
            d = 1.3 if x2 > x1 else -1.3
            _arrow(ax, x1 + d, y1, x2 - d, y2)
        else:
            _arrow(ax, x1, y1 - 0.5, x2, y2 + 0.5)
    ax.set_title(title, fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def diagram_customs(path):
    _flow(path, F.CUSTOMS_FLOW, "Customs clearance process")


def diagram_approval(path):
    _flow(path, F.APPROVAL_FLOW, "Purchase approval flow", per_row=4)


def _font(size, bold=False, mono=False):
    return ImageFont.truetype(FONT_M if mono else (FONT_B if bold else FONT), size)


def image_label(path):
    """Shipping label PNG drawn with PIL (fake barcode included)."""
    im = Image.new("RGB", (800, 520), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([10, 10, 789, 509], outline="black", width=4)
    d.text((30, 25), F.ORG.upper(), font=_font(26, True), fill="black")
    d.line([10, 75, 789, 75], fill="black", width=3)
    d.text((30, 95), "SHIP TO:", font=_font(20), fill="black")
    d.text((30, 125), F.LABEL["to"], font=_font(32, True), fill="black")
    d.text((30, 170), "14 Mabini Street", font=_font(26), fill="black")
    d.text((30, 205), F.LABEL["city"], font=_font(26), fill="black")
    d.text((30, 260), f"WEIGHT: {F.LABEL['weight']} kg", font=_font(30, True), fill="black")
    d.rectangle([520, 250, 770, 310], outline="black", width=4)
    d.text((545, 262), F.LABEL["service"], font=_font(34, True), fill="black")
    rng = random.Random(3)
    x = 40
    while x < 760:                                   # fake barcode bars
        w = rng.choice([2, 3, 4, 6])
        d.rectangle([x, 340, x + w, 440], fill="black")
        x += w + rng.choice([3, 4, 6])
    d.text((250, 455), f"TRACKING {F.LABEL['tracking']}", font=_font(24, mono=True), fill="black")
    im.save(path, optimize=True)


def image_receipt(path):
    """Delivery receipt JPEG with slight noise, like a phone photo."""
    im = Image.new("RGB", (700, 560), (248, 246, 238))
    d = ImageDraw.Draw(im)
    d.text((30, 20), "DELIVERY RECEIPT", font=_font(34, True), fill=(20, 20, 20))
    d.text((30, 70), F.ORG, font=_font(20), fill=(60, 60, 60))
    lines = [("Receipt no.", F.RECEIPT["no"]), ("Tracking", F.LABEL["tracking"]),
             ("Date", F.RECEIPT["date"]), ("Amount received", f"PHP {F.RECEIPT['amount']}"),
             ("Received by", F.RECEIPT["by"])]
    for i, (k, v) in enumerate(lines):
        y = 150 + i * 62
        d.text((30, y), k + ":", font=_font(24), fill=(60, 60, 60))
        d.text((300, y), v, font=_font(28, True), fill=(10, 10, 10))
    d.line([30, 500, 330, 500], fill="black", width=2)
    d.text((30, 508), "Signature", font=_font(16), fill=(80, 80, 80))
    rng = np.random.default_rng(4)
    arr = np.asarray(im).astype(np.int16) + rng.normal(0, 6, (560, 700, 3)).astype(np.int16)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).rotate(
        1.0, fillcolor=(235, 235, 235)).save(path, quality=85)


def scan_page(lines, angle, seed):
    """Render text lines onto a page-sized image, then rotate and add noise (a fake scan)."""
    w, h = 1240, 1754
    im = Image.new("L", (w, h), 245)
    d = ImageDraw.Draw(im)
    y = 120
    for text, size, bold in lines:
        if text:
            d.text((110, y), text, font=_font(size, bold), fill=25)
        y += int(size * 1.7)
    im = im.rotate(angle, fillcolor=225, resample=Image.BICUBIC)
    rng = np.random.default_rng(seed)
    arr = np.asarray(im).astype(np.float32) + rng.normal(0, 7, (h, w))
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
    return im


def make_scanned_pdf(path):
    c = F.CONTRACT
    p1 = [("SUPPLY AGREEMENT", 44, True), ("", 20, False),
          (f"Contract No. {c['no']}", 28, False), ("", 20, False),
          (f"Between {F.ORG}", 28, False), ("(the Buyer) and", 28, False),
          (f"{c['supplier']} (the Supplier).", 28, False), ("", 20, False),
          ("1. Scope. The Supplier shall deliver wooden pallets and", 28, False),
          ("   shipping crates to the Buyer's hubs on request.", 28, False), ("", 20, False),
          (f"2. Term. This agreement runs for {c['months']} months", 28, False),
          (f"   starting {c['start']}.", 28, False), ("", 20, False),
          (f"3. Contract value. The total value is PHP {c['value']}.", 28, False)]
    p2 = [("4. Late delivery. A penalty of " + c["penalty"] + " percent of the", 28, False),
          ("   order value applies for each week of delay.", 28, False), ("", 20, False),
          ("5. Governing law. The laws of the Philippines apply.", 28, False), ("", 60, False),
          ("Signed for the Buyer:", 28, False), (f"{c['signer']}, Chief Executive Officer", 30, True),
          ("", 40, False), ("Signed for the Supplier:", 28, False),
          ("Authorised representative, Banahaw Crate & Pallet", 28, False)]
    doc = pymupdf.open()
    for lines, ang, seed in [(p1, 1.1, 1), (p2, -0.8, 2)]:
        buf = io.BytesIO()
        scan_page(lines, ang, seed).save(buf, "JPEG", quality=70)
        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=buf.getvalue())   # image only, no text layer
    doc.set_metadata({"title": "scan"})
    doc.save(path, deflate=True, garbage=3)
    doc.close()


# ------------------------------------------------------------------ pdfs ---

def _pdf(path, story):
    SimpleDocTemplate(path, pagesize=A4, invariant=1, title=os.path.basename(path),
                      leftMargin=2.2 * cm, rightMargin=2.2 * cm).build(story)


def _table(data, widths=None):
    t = Table(data, colWidths=widths)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                           ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))
    return t


def make_annual_report(path):
    S, N = styles, styles["BodyText"]
    seg = [["Segment", "Revenue 2025 (PHP million)"]] + [[n, f"{v:.1f}"] for n, v in F.SEGMENTS]
    seg.append(["Total", f"{F.REV_2025:.1f}"])
    story = [Paragraph(f"{F.ORG} - Annual Report 2025", S["Title"]),
             Paragraph("Letter to shareholders", S["Heading2"]),
             Paragraph(f"{F.ORG} was founded in {F.FOUNDED} by {F.FOUNDER} and is headquartered in "
                       f"{F.HQ}, Philippines. In fiscal year 2025 we delivered a net income of PHP "
                       f"{F.NET_2025} million on revenue of PHP {F.REV_2025} million. All amounts in "
                       "this report are in Philippine pesos.", N),
             Paragraph("Operations", S["Heading2"]),
             Paragraph(f"We operate a fleet of 87 trucks and four hubs: Iloilo City, Cebu City, "
                       f"Davao City and Subic. Our workforce consists of {F.N_EMP} regular employees. "
                       "The Davao City hub opened in September 2025.", N),
             Spacer(1, 8), Paragraph("Revenue by segment", S["Heading2"]),
             _table(seg, [7 * cm, 6 * cm]), Spacer(1, 12),
             Paragraph("Outlook", S["Heading2"]),
             Paragraph("We expect continued growth in warehousing and customs brokerage, and we will "
                       "invest in additional handling equipment during 2026.", N)]
    _pdf(path, story)


def make_fleet_report(path):
    """PDF whose key numbers live only in the embedded chart image, never in the text layer."""
    png = tmp("ontime.png")
    chart_ontime(png)
    N = styles["BodyText"]
    story = [Paragraph("Fleet Performance Review 2025", styles["Title"]),
             Paragraph("Summary", styles["Heading2"]),
             Paragraph("The operations team reviewed delivery punctuality across all hubs for the "
                       "full year. Figure 1 shows the on-time delivery rate for each quarter. "
                       "Management considers the overall trend encouraging, with the strongest "
                       "result in the third quarter and a slight dip afterwards.", N),
             Spacer(1, 10), RLImage(png, width=14 * cm, height=8.4 * cm),
             Paragraph("Figure 1. On-time delivery rate by quarter.", N),
             Paragraph("Next steps", styles["Heading2"]),
             Paragraph("Fleet maintenance scheduling will be reviewed to protect the fourth-quarter "
                       "gains.", N)]
    _pdf(path, story)


def make_incident_report(path):
    N = styles["BodyText"]
    rows = [["Incident", "Hub", "Description", "Lost-time days"]] + [list(map(str, i)) for i in F.INCIDENTS]
    _pdf(path, [Paragraph("Safety Incident Report 2025", styles["Title"]),
                Paragraph("Three reportable incidents occurred during 2025. The Subic hub recorded "
                          "the only serious event, a forklift collision on the loading apron. "
                          "Corrective training has been scheduled.", N),
                Spacer(1, 10), _table(rows, [3.3 * cm, 3 * cm, 5.5 * cm, 3.2 * cm])])


def make_budget_final(path):
    rows = [["Line", "2026 budget (PHP million)"]] + [[k, f"{v:.1f}"] for k, v in F.BUDGET_FINAL.items()]
    rows.append(["Total", f"{sum(F.BUDGET_FINAL.values()):.1f}"])
    _pdf(path, [Paragraph("2026 Budget - FINAL (approved 20 December 2025)", styles["Title"]),
                Paragraph("This version supersedes the earlier draft.", styles["BodyText"]),
                Spacer(1, 10), _table(rows, [6 * cm, 6 * cm])])


# ----------------------------------------------------------- office docs ---

def _docx_props(doc):
    doc.core_properties.created = doc.core_properties.modified = FIXED_DT
    doc.core_properties.author = "STL Corporate Office"


def make_board_minutes(path):
    png = tmp("approval.png")
    diagram_approval(png)
    d = Document()
    _docx_props(d)
    d.add_heading("Board of Directors - Meeting Minutes", 0)
    d.add_paragraph(f"{F.ORG}, held at the {F.HQ} headquarters on 12 December 2025.")
    d.add_heading("Attendance", 1)
    t = d.add_table(rows=1, cols=2)
    t.style = "Light Grid Accent 1"
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Name", "Role"
    for n, r in [(F.FOUNDER, "Board Chair"), (F.CEO, "CEO"), (F.CFO, "CFO"), (F.COO, "COO")]:
        c = t.add_row().cells
        c[0].text, c[1].text = n, r
    d.add_heading("Resolutions", 1)
    d.add_paragraph(f"Resolution 1: The board approved the 2025 audited results showing revenue of "
                    f"PHP {F.REV_2025} million.")
    d.add_paragraph(f"Resolution 2: The board approved capital expenditure of PHP "
                    f"{F.CAPEX_REACH_STACKERS} million for four reach stackers for the Iloilo City "
                    "warehouse.")
    d.add_heading("Purchase approval process", 1)
    d.add_paragraph("The board reaffirmed the approval path shown below for purchases above the "
                    "department limit.")
    d.add_picture(png, width=Inches(6))
    d.save(path)


def make_budget_draft(path):
    d = Document()
    _docx_props(d)
    d.add_heading("2026 Budget - DRAFT (superseded)", 0)
    d.add_paragraph("Working draft circulated in November 2025. Figures changed before approval.")
    t = d.add_table(rows=1, cols=2)
    t.style = "Light Grid Accent 1"
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Line", "2026 draft (PHP million)"
    for k, v in F.BUDGET_DRAFT.items():
        c = t.add_row().cells
        c[0].text, c[1].text = k, f"{v:.1f}"
    c = t.add_row().cells
    c[0].text, c[1].text = "Total", f"{sum(F.BUDGET_DRAFT.values()):.1f}"
    d.save(path)


def make_ceo_letter(path):
    d = Document()
    _docx_props(d)
    d.add_heading("A letter to all staff", 1)
    for para in [
        f"Dear colleagues, I became CEO of {F.ORG} in {F.CEO_SINCE}, and I have never been prouder "
        "of this team than I am today.",
        "Our new Davao City hub proves that we can open and run a hub in under a year.",
        "For 2026 our target is 12 percent revenue growth. Please keep safety first.",
        f"Sincerely, {F.CEO}, Chief Executive Officer"]:
        d.add_paragraph(para)
    d.save(path)


def make_townhall(path):
    pr = Presentation()
    pr.core_properties.created = pr.core_properties.modified = FIXED_DT
    s = pr.slides.add_slide(pr.slide_layouts[0])
    s.shapes.title.text = "Q3 2025 Town Hall"
    s.placeholders[1].text = F.ORG
    s = pr.slides.add_slide(pr.slide_layouts[1])
    s.shapes.title.text = "Q3 highlights"
    s.placeholders[1].text = "Davao City hub opened\nNew customs brokerage clients signed\nSafety training completed"
    # Slide 3: headcount table
    s = pr.slides.add_slide(pr.slide_layouts[5])
    s.shapes.title.text = "Headcount by hub"
    tbl = s.shapes.add_table(len(F.HUBS) + 1, 2, PInches(1), PInches(2), PInches(6), PInches(2.5)).table
    tbl.cell(0, 0).text, tbl.cell(0, 1).text = "Hub", "Employees"
    for i, h in enumerate(F.HUBS, 1):
        tbl.cell(i, 0).text, tbl.cell(i, 1).text = h, str(F.HUB_HEADCOUNT[h])
    # Slide 4: native chart (data lives in the chart XML)
    s = pr.slides.add_slide(pr.slide_layouts[5])
    s.shapes.title.text = "Monthly shipments (thousands)"
    cd = CategoryChartData()
    cd.categories = [m for m, _ in F.SHIP]
    cd.add_series("Shipments (thousands)", [v for _, v in F.SHIP])
    s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, PInches(1), PInches(1.8), PInches(7), PInches(4.5), cd)
    # Slide 5: picture + target
    s = pr.slides.add_slide(pr.slide_layouts[5])
    s.shapes.title.text = "Where we are headed"
    s.shapes.add_picture(tmp("util.png"), PInches(0.5), PInches(1.6), width=PInches(5.5))
    tb = s.shapes.add_textbox(PInches(6.2), PInches(2), PInches(3.5), PInches(2))
    tb.text_frame.text = "Target: 75 employees by the end of 2026"
    tb.text_frame.word_wrap = True
    pr.save(path)


def make_xlsx(path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Sales"
    months, s = F.sales()
    ws.append(["Month"] + F.HUBS + ["Total (PHP million)"])
    for i, m in enumerate(months):
        vals = [s[h][i] for h in F.HUBS]
        ws.append([m] + vals + [round(sum(vals), 1)])
    ws2 = wb.create_sheet("Roster")
    ws2.append(["EmployeeID", "Name", "Department", "Hub", "Title", "HireYear", "MonthlySalaryPHP"])
    for r in F.roster():
        ws2.append(r)
    wb.properties.created = wb.properties.modified = FIXED_DT
    wb.save(path)


def make_training(path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Schedule"
    ws.append(["Course", "Date", "Venue", "Seats"])
    for r in F.TRAINING:
        ws.append(list(r))
    wb.properties.created = wb.properties.modified = FIXED_DT
    wb.save(path)


# ------------------------------------------------------------- plain text ---

def write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def make_text_files():
    write(out("handbook.md"), f"""# {F.ORG} - Employee Handbook

{F.SHORT} was founded in {F.FOUNDED} and has its head office in {F.HQ}.

## Probation and leave

- New hires serve a probation period of six (6) months.
- Regular employees receive 15 vacation leave days per year.
- Standard working hours are 8:00 to 17:00, Monday to Friday.

## Core values

1. Safety first
2. On-time, every time
3. Honest dealings with partners

## Hubs

| Hub | Notes |
|---|---|
| Iloilo City | Headquarters |
| Cebu City | Visayas distribution |
| Subic | Port-side warehouse |
| Davao City | Opened 2025 |
""")
    write(out("travel_policy.txt"), """TRAVEL POLICY (effective 2025)

1. Domestic business travel: a per diem of PHP 1,500 per day covers meals and local transport.
2. Hotel stays are capped at PHP 3,800 per night.
3. International travel needs written approval from the Chief Executive Officer.
4. Submit expense reports within ten working days.
""")
    write(out("logistics_standup_notes.txt"), """Logistics stand-up notes - 3 November 2025

- Follow-up on INC-2025-007 (forklift collision, Subic hub): corrective training under way.
- Transport management system (TMS) cutover is planned for 30 November, with a rollback plan ready.
- Negotiating a lease for a port yard in Batangas City to relieve peak-season pressure.
- Reminder: reefer trucks need their monthly temperature calibration.
""")
    write(out("holiday_calendar_2026.md"), """# Company holiday calendar 2026

| Date | Holiday |
|---|---|
| 1 January | New Year's Day |
| 9 April | Araw ng Kagitingan |
| 1 May | Labor Day |
| 12 June | Independence Day |
| 25 December | Christmas Day |
""")
    write(out("press_release_davao_hub.html"), f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Press release - Davao hub</title></head>
<body>
<h1>{F.ORG} opens new hub in Davao City</h1>
<p><em>15 September 2025</em></p>
<p>{F.ORG} today opened its fourth hub, in Davao City, with a capacity of 6,000 pallet positions.</p>
<p>"Mindanao customers asked for faster service, and now they have it," said {F.CEO}, Chief Executive Officer.</p>
<ul><li>Cold-chain room for reefer cargo</li><li>Customs brokerage desk</li></ul>
<p>Media contact: media@sampaguita-tidewater.example</p>
</body></html>
""")
    fleet = F.trucks()
    kinds = {}
    for t in fleet:
        kinds[t["type"]] = kinds.get(t["type"], 0) + 1
    write(out("fleet_inventory.json"), json.dumps({
        "company": F.ORG, "as_of": "2025-12-31",
        "summary": {"total_trucks": len(fleet), "dry_van_trucks": kinds["Dry van"],
                    "reefer_trucks": kinds["Reefer"], "flatbed_trucks": kinds["Flatbed"],
                    "tanker_trucks": kinds["Tanker"]},
        "trucks": fleet}, indent=1))
    write_csv(out("suppliers.csv"),
              ["SupplierID", "Name", "Category", "City", "Rating", "AnnualSpendPHP", "Status"], F.suppliers())
    write_csv(out("customer_survey_2025.csv"),
              ["ResponseID", "City", "Score", "Segment", "Comment"], F.survey())


def make_nested_zip(path):
    log = [["INC-2024-002", "Cebu City", "Minor", 0], ["INC-2024-005", "Subic", "Dock slip", 3]]
    buf_csv = io.StringIO()
    w = csv.writer(buf_csv, lineterminator="\n")
    w.writerow(["Incident", "Hub", "Severity", "LostDays"])
    w.writerows(log)
    summary = (f"{F.ORG} - 2024 summary\n\nRevenue 2024: PHP {F.REV_2024} million.\n"
               f"Net income 2024: PHP {F.NET_2024} million.\nEmployees at year end: {F.EMP_2024}.\n"
               f"Trucks at the end of 2024: {F.TRUCKS_2024}.\n")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in [("2024_incident_log.csv", buf_csv.getvalue()), ("2024_summary.txt", summary)]:
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 5, 9, 0, 0)), data)


def make_top_zip(zpath):
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(os.listdir(OUT)):
            info = zipfile.ZipInfo(name, (2026, 1, 5, 9, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            with open(out(name), "rb") as f:
                z.writestr(info, f.read())


def main():
    for d in (OUT, TMP):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
    plt.rcParams["svg.hashsalt"] = "stl"
    chart_utilization(tmp("util.png"))
    shutil.copy(tmp("util.png"), out("warehouse_utilization.png"))
    diagram_org(out("org_chart.jpg"))
    diagram_customs(out("customs_flow.png"))
    image_label(out("shipping_label.png"))
    image_receipt(out("delivery_receipt.jpg"))
    make_annual_report(out("annual_report_2025.pdf"))
    make_fleet_report(out("fleet_performance_report.pdf"))
    make_incident_report(out("safety_incident_report.pdf"))
    make_budget_final(out("budget_2026_final.pdf"))
    make_scanned_pdf(out("supplier_contract_scan.pdf"))
    make_board_minutes(out("board_minutes_2025Q4.docx"))
    make_budget_draft(out("budget_2026_draft.docx"))
    make_ceo_letter(out("ceo_letter.docx"))
    make_townhall(out("townhall_q3_2025.pptx"))
    make_xlsx(out("operations_2025.xlsx"))
    make_training(out("training_schedule.xlsx"))
    make_text_files()
    make_nested_zip(out("archive_2024.zip"))
    shutil.rmtree(TMP)
    zpath = os.path.join(HERE, "demo_fake.zip")
    if os.path.exists(zpath):
        os.remove(zpath)
    make_top_zip(zpath)
    names = sorted(os.listdir(OUT))
    size = sum(os.path.getsize(out(n)) for n in names)
    print(f"wrote {len(names)} files ({size / 1e6:.2f} MB) to {OUT}")
    print(f"wrote {zpath} ({os.path.getsize(zpath) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

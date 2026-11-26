"""One builder per file type.  Each takes a plan entry `p` (see entities.plan) and writes `path`.

Rule used by every builder: the six fields of the site are stated somewhere in the file, but the
GOLD field (p["field"]) is stated only in the place that tests the type (a table cell, a native
chart, a figure, an image, a scanned page, a nested json field, a mid-document section).  The
filler prose is built with the gold strings forbidden, so they cannot show up by accident.
"""
import base64
import csv
import datetime
import io
import json
import random
import re
import tempfile
import textwrap
import zlib

import pymupdf
from docx import Document
from docx.shared import Inches
from openpyxl import Workbook
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.util import Inches as PI, Pt

import images
from entities import (gold_tokens, FIELDS, LABEL, QLABEL, METRIC, ORDINAL, SECTION, UNIT, date_text, fact_sentence, fmt,
                      fmt_number, quarterly)
from textgen import Prose

FIXED_DT = datetime.datetime(2026, 1, 5, 9, 0, 0)     # fixed metadata timestamp
YEAR = 2025


def seed_of(p):
    return zlib.crc32(("%s-%d" % (p["type"], p["index"])).encode())


def others(p):
    """The five fields that are NOT the gold field."""
    return [f for f in FIELDS if f != p["field"]]


def forbidden(p):
    """Gold strings that the filler of this file must never contain."""
    return gold_tokens(p["entity"], p["field"], gold_value(p))


def make_prose(p, rng):
    return Prose(rng, forbid=forbidden(p))


def n_photos(p, lo=1, hi=3):
    """1-3 filler photos per file, rotating with the file number."""
    return lo + p["index"] % (hi - lo + 1)


def profile_text(p, fields):
    return " ".join(fact_sentence(p["entity"], f) for f in fields)


def gold_value(p):
    """The yearly value, or the quarter's value for chart types (None for a quarter-less file)."""
    if p["quarter"] is None:
        return None
    return quarterly(p["entity"], p["field"])[p["quarter"]]


# ---------------------------------------------------------------- pdf (born digital)

PDF_CSS = """
body { font-family: sans-serif; font-size: 10.5pt; }
h1 { font-size: 22pt; color: #1b4f72; } h2 { font-size: 14pt; color: #1b4f72; }
td, th { border: 1px solid #888888; padding: 4px; } th { background-color: #d6eaf8; }
.cap { font-size: 9pt; color: #555555; }
"""


def story_to_pdf(html, files, path):
    """Lay out HTML (with local image files) into a multi-page A4 pdf that has a text layer."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in files.items():
            with open("%s/%s" % (tmp, name), "wb") as f:
                f.write(data)
        story = pymupdf.Story(html=html, user_css=PDF_CSS, archive=pymupdf.Archive(tmp))
        writer = pymupdf.DocumentWriter(path)
        mediabox = pymupdf.paper_rect("a4")
        where = mediabox + (50, 50, -50, -50)
        more = 1
        while more:
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev)
            writer.end_page()
        writer.close()


def build_pdf(p, path):
    e, field, seed = p["entity"], p["field"], seed_of(p)
    rng = random.Random(seed)
    pr = make_prose(p, rng)
    oth = others(p)
    files = {"fig1.png": images.quarter_chart(e, field, dpi=150, size=(7, 4.2))}
    parts = ["<h1>%s: site report</h1>" % e["name"],
             "<p>%s &middot; Sampaguita Tidewater Logistics Inc. &middot; fiscal year %d</p>" % (e["city"], YEAR),
             "<h2>1. Overview</h2><p>%s</p><p>%s</p>" % (profile_text(p, oth[:3]), pr.paragraph())]
    for k in range(n_photos(p)):
        files["photo%d.jpg" % k] = images.photo(seed * 7 + k)
        parts.append('<p><img src="photo%d.jpg" width="430"></p><p class="cap">Photo %d. Yard view.</p>' % (k, k + 1))
        if k == 0:
            parts.append("<h2>2. Site profile</h2><p>%s</p>" % pr.paragraph())
            rows = "".join("<tr><td>%s</td><td>%s</td></tr>" % (LABEL[f], fmt(e, f)) for f in oth)
            parts.append("<table><tr><th>Item</th><th>Value</th></tr>%s</table>" % rows)
    parts.append("<h2>3. Quarterly performance</h2><p>%s</p>" % pr.paragraph())
    parts.append('<p><img src="fig1.png" width="430"></p><p class="cap">Figure 1. %s by quarter, %d.</p>'
                 % (QLABEL[field], YEAR))
    parts.append("<h2>4. Operations</h2>" + "".join("<p>%s</p>" % t for t in pr.paragraphs(4)))
    parts.append("<h2>5. Outlook</h2>" + "".join("<p>%s</p>" % t for t in pr.paragraphs(2)))
    story_to_pdf("".join(parts), files, path)


# ---------------------------------------------------------------- pdf_scanned

def wrap_lines(text, size=32, bold=False, width=64):
    return [(ln, size, bold) for ln in textwrap.wrap(text, width)]


def build_pdf_scanned(p, path):
    e, field, seed = p["entity"], p["field"], seed_of(p)
    rng = random.Random(seed)
    pr = make_prose(p, rng)
    oth = others(p)
    gap = ("", 24, False)

    def page(title, sections):
        lines = [(title, 44, True), gap, (e["name"].upper(), 38, True), (e["city"], 30, False), gap]
        for text in sections:
            lines += wrap_lines(text) + [gap]
        return lines

    pages = [
        page("SITE REGISTRATION RECORD", ["1. General. " + profile_text(p, oth[:2]), pr.paragraph(4),
                                          "Prepared by the network office for the files of the site."]),
        page("SITE REGISTRATION RECORD (2)", [pr.paragraph(3), "2. Key figure. " + fact_sentence(e, field),
                                              pr.paragraph(4)]),
        page("SITE REGISTRATION RECORD (3)", ["3. Further details. " + profile_text(p, oth[2:]),
                                              pr.paragraph(4), "Signed for the network office: ____________"]),
    ]
    doc = pymupdf.open()
    for n, (lines, ang) in enumerate(zip(pages, (1.2, -0.9, 0.6))):
        data = images.jpeg_bytes(images.scan_page(lines, ang, seed + n), 82)
        pg = doc.new_page(width=595, height=842)
        pg.insert_image(pg.rect, stream=data)            # picture only: no text layer
    doc.set_metadata({"title": "scan"})
    doc.save(path, deflate=True, garbage=3)
    doc.close()


# ---------------------------------------------------------------- docx

def build_docx(p, path):
    e, field, seed = p["entity"], p["field"], seed_of(p)
    rng = random.Random(seed)
    pr = make_prose(p, rng)
    oth = others(p)
    doc = Document()
    doc.core_properties.created = doc.core_properties.modified = FIXED_DT
    doc.core_properties.author = "Network Office"
    doc.add_heading("%s: site operating report" % e["name"], 0)
    doc.add_paragraph("%s. Sampaguita Tidewater Logistics Inc., fiscal year %d." % (e["city"], YEAR))
    doc.add_heading("1. Overview", 1)
    doc.add_paragraph(profile_text(p, oth[:3]))
    doc.add_paragraph(pr.paragraph())
    doc.add_heading("2. Operating summary", 1)
    doc.add_paragraph("The table below gives the main figures for the site.")
    table = doc.add_table(rows=1, cols=3)
    table.style = "Light Grid Accent 1"
    for c, t in zip(table.rows[0].cells, ("Item", "Value", "Unit")):
        c.text = t
    for f in FIELDS:
        row = table.add_row().cells
        v = e[f]
        row[0].text = LABEL[f]
        row[1].text = date_text(v) if f == "opened" else (v if f == "manager" else fmt_number(f, v))
        row[2].text = UNIT[f]
    doc.add_paragraph(pr.paragraph())
    for k in range(n_photos(p, 1, 3)):
        doc.add_heading("%d. %s" % (3 + k, ["Site yard", "Dock area", "Storage zone"][k]), 1)
        doc.add_paragraph(pr.paragraph())
        doc.add_picture(io.BytesIO(images.photo(seed * 7 + k)), width=Inches(5.8))
        doc.add_paragraph(pr.paragraph())
    doc.add_heading("Operations", 1)
    for t in pr.paragraphs(4):
        doc.add_paragraph(t)
    doc.save(path)


# ---------------------------------------------------------------- pptx

CHART_FORMAT = {"budget": "0.0", "headcount": "#,##0", "capacity": "#,##0", "ontime": "0.0"}


def build_pptx(p, path):
    e, field, seed = p["entity"], p["field"], seed_of(p)
    rng = random.Random(seed)
    pr = make_prose(p, rng)
    oth = others(p)
    prs = Presentation()
    prs.core_properties.created = prs.core_properties.modified = FIXED_DT
    # 1 title
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = e["name"]
    s.placeholders[1].text = "Site review %d  |  %s" % (YEAR, e["city"])
    # 2 profile bullets (the five non-gold fields)
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Site profile"
    tf = s.placeholders[1].text_frame
    tf.text = fact_sentence(e, oth[0])
    for f in oth[1:]:
        tf.add_paragraph().text = fact_sentence(e, f)
    # 3 a plain table (dock schedule filler)
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = "Dock schedule"
    tbl = s.shapes.add_table(6, 4, PI(0.6), PI(1.8), PI(8.8), PI(3.6)).table
    for c, t in enumerate(["Day", "Inbound", "Outbound", "Zone"]):
        tbl.cell(0, c).text = t
    for r, day in enumerate(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"], 1):
        tbl.cell(r, 0).text = day
        tbl.cell(r, 1).text = "%02d:%02d" % (rng.randint(5, 9), rng.choice([0, 15, 30, 45]))
        tbl.cell(r, 2).text = "%02d:%02d" % (rng.randint(13, 18), rng.choice([0, 15, 30, 45]))
        tbl.cell(r, 3).text = rng.choice("ABCDEFGH")
    # 4 native chart: the gold value is only in the chart data
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = "%s: %s by quarter" % (e["name"], QLABEL[field].lower())
    cd = CategoryChartData()
    cd.categories = ["Q1", "Q2", "Q3", "Q4"]
    cd.add_series(QLABEL[field], quarterly(e, field))
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, PI(0.6), PI(1.6), PI(8.8), PI(5.3), cd)
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = False
    pl = ch.plots[0]
    pl.has_data_labels = True
    pl.data_labels.number_format = CHART_FORMAT[field]
    pl.data_labels.number_format_is_linked = False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.font.size = Pt(16)
    # 5.. photo slides and filler text slides
    for k in range(n_photos(p, 1, 3)):
        s = prs.slides.add_slide(prs.slide_layouts[5])
        s.shapes.title.text = ["Yard view", "Dock view", "Storage zone"][k]
        s.shapes.add_picture(io.BytesIO(images.photo(seed * 7 + k)), PI(1.4), PI(1.6), width=PI(7.2))
    for title in ("Operations", "Safety", "Next steps"):
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = title
        tf = s.placeholders[1].text_frame
        tf.text = pr.sentence()
        for _ in range(3):
            tf.add_paragraph().text = pr.sentence()
    prs.save(path)


# ---------------------------------------------------------------- xlsx and csv ledgers

LEDGER_METRICS = [("parcels_handled", "count", 400, 4200), ("pallets_moved", "count", 60, 900),
                  ("dock_utilisation", "percent", 35, 98), ("trucks_in", "count", 3, 48),
                  ("trucks_out", "count", 3, 52), ("damaged_units", "count", 0, 14),
                  ("avg_dwell_minutes", "minutes", 18, 190)]
LEDGER_COLUMNS = ["site", "date", "category", "metric", "value", "unit", "note"]


def ledger_rows(p, n_rows):
    """Filler daily-operations rows, with the six profile facts hidden among them.

    The gold fact sits in the middle third of the table.  Text facts (manager, opening date) put
    their text in the `note` column and leave `value` empty, so `value` stays a clean number column.
    """
    e, field = p["entity"], p["field"]
    rng = random.Random(seed_of(p))
    token = forbidden(p)[0].lower()
    rows = []
    start = datetime.date(YEAR, 1, 1)
    for r in range(n_rows):
        name, unit, lo, hi = LEDGER_METRICS[r % len(LEDGER_METRICS)]
        v = rng.randint(lo, hi)
        while token in str(v):            # keep the gold number out of the filler
            v = rng.randint(lo, hi)
        day = start + datetime.timedelta(days=(r // len(LEDGER_METRICS)) % 365)
        rows.append([e["name"], day.isoformat(), "daily_ops", name, v, unit, ""])

    def fact(f):
        v = e[f]
        if f == "manager":
            return [e["name"], "%d-12-31" % YEAR, "profile", METRIC[f], None, UNIT[f], v]
        if f == "opened":
            return [e["name"], "%d-12-31" % YEAR, "profile", METRIC[f], None, UNIT[f], date_text(v)]
        return [e["name"], "%d-12-31" % YEAR, "profile", METRIC[f], v, UNIT[f], ""]

    third = n_rows // 3
    slots = {p["field"]: rng.randint(third, 2 * third)}
    for f in others(p):
        slots[f] = rng.randint(0, n_rows)
    for f, pos in sorted(slots.items(), key=lambda kv: -kv[1]):     # insert from the back
        rows.insert(pos, fact(f))
    return rows


def build_xlsx(p, path):
    e = p["entity"]
    rng = random.Random(seed_of(p))
    n = rng.randint(14000, 24000)
    wb = Workbook(write_only=True)
    wb.properties.created = wb.properties.modified = FIXED_DT
    prof = wb.create_sheet("Profile")
    prof.append(["item", "value", "unit"])
    prof.append(["site", e["name"], ""])
    prof.append(["region", e["city"], ""])
    for f in others(p):
        v = e[f]
        prof.append([LABEL[f], date_text(v) if f == "opened" else v, UNIT[f]])
    ledger = wb.create_sheet("Ledger")
    ledger.append(LEDGER_COLUMNS)
    for row in ledger_rows(p, n):
        ledger.append(row)
    wb.save(path)


def build_csv(p, path):
    rng = random.Random(seed_of(p))
    n = rng.randint(26000, 42000)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(LEDGER_COLUMNS)
        for row in ledger_rows(p, n):
            w.writerow(["" if v is None else v for v in row])


# ---------------------------------------------------------------- md and txt

# Section topics around the gold section (which goes in the middle, so the gold is "mid-document").
TOPICS_BEFORE = ["Site layout", "Inbound operations", "Storage and inventory", "Order picking"]
TOPICS_AFTER = ["Outbound and dispatch", "Safety and incident handling", "Maintenance",
                "Community and suppliers"]


def text_sections(p, rng):
    """[(heading, [paragraphs])]: overview, filler, GOLD section in the middle, filler, quick facts."""
    e, field = p["entity"], p["field"]
    pr = make_prose(p, rng)
    oth = others(p)
    secs = [("Overview", [profile_text(p, oth[:2]) + " " + pr.paragraph(3)] + pr.paragraphs(2))]
    for t in TOPICS_BEFORE:
        secs.append((t, pr.paragraphs(rng.randint(3, 4))))
    gold = fact_sentence(e, field)
    before, after = pr.paragraph(3), pr.paragraph(3)
    secs.append((SECTION[field], [before + " " + gold + " " + after, pr.paragraph()]))
    for t in TOPICS_AFTER:
        secs.append((t, pr.paragraphs(rng.randint(3, 4))))
    secs.append(("Quick facts", [profile_text(p, oth[2:])]))
    return secs


def build_md(p, path):
    e = p["entity"]
    secs = text_sections(p, random.Random(seed_of(p)))
    out = ["# %s: site operations handbook" % e["name"], "",
           "*%s. Sampaguita Tidewater Logistics Inc. Fiscal year %d.*" % (e["city"], YEAR), ""]
    for head, paras in secs:
        out += ["## " + head, ""]
        for t in paras:
            out += [t, ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def build_txt(p, path):
    e = p["entity"]
    secs = text_sections(p, random.Random(seed_of(p) + 1))
    out = ["SITE OPERATIONS MEMORANDUM", "Site: %s" % e["name"], "Location: %s" % e["city"],
           "Company: Sampaguita Tidewater Logistics Inc.", "Period: fiscal year %d" % YEAR,
           "=" * 60, ""]
    for n, (head, paras) in enumerate(secs, 1):
        out += ["%d. %s" % (n, head.upper()), "-" * 40]
        for t in paras:
            out += textwrap.wrap(t, 78) + [""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


# ---------------------------------------------------------------- html

HTML_CSS = """body{font-family:Georgia,serif;max-width:880px;margin:24px auto;color:#222;line-height:1.5}
h1{color:#1b4f72}table{border-collapse:collapse;width:100%}td,th{border:1px solid #999;padding:6px 10px}
th{background:#d6eaf8}img{max-width:100%}footer{color:#777;font-size:12px;margin-top:30px}"""


def build_html(p, path):
    e, field, seed = p["entity"], p["field"], seed_of(p)
    rng = random.Random(seed)
    pr = make_prose(p, rng)
    oth = others(p)
    rows = []
    for f in FIELDS:
        v = e[f]
        rows.append("<tr><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            LABEL[f], date_text(v) if f == "opened" else (v if f == "manager" else fmt_number(f, v)), UNIT[f]))
    body = ["<h1>%s</h1>" % e["name"], "<p><em>%s &middot; Sampaguita Tidewater Logistics Inc.</em></p>" % e["city"],
            "<h2>About the site</h2><p>%s</p><p>%s</p>" % (profile_text(p, oth[:3]), pr.paragraph())]
    for k in range(n_photos(p, 1, 3)):
        b64 = base64.b64encode(images.photo(seed * 7 + k)).decode()
        body.append('<h2>%s</h2><p>%s</p><img alt="%s photo" src="data:image/jpeg;base64,%s">' % (
            ["Yard", "Dock", "Storage"][k], pr.paragraph(), ["Yard", "Dock", "Storage"][k], b64))
        if k == 0:
            body.append('<h2>Site data</h2><table><tr><th>Item</th><th>Value</th><th>Unit</th></tr>%s</table>'
                        % "".join(rows))
    body.append("<h2>Operations</h2>" + "".join("<p>%s</p>" % t for t in pr.paragraphs(4)))
    body.append("<footer>Page maintained by the network office. Figures are for fiscal year %d.</footer>" % YEAR)
    html = ("<!doctype html><html><head><meta charset='utf-8'><title>%s site page</title><style>%s</style>"
            "</head><body>%s</body></html>" % (e["name"], HTML_CSS, "".join(body)))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


# ---------------------------------------------------------------- json

def build_json(p, path):
    e, field = p["entity"], p["field"]
    rng = random.Random(seed_of(p))
    token = forbidden(p)[0].lower()

    def safe(make):
        """Draw filler until it does not contain the gold string."""
        while True:
            v = make()
            if token not in str(v).lower():
                return v

    first = [n for n in ("Maria", "Jose", "Ramon", "Lorna", "Noel", "Dolores", "Mario", "Aurora")]
    last = ["Abad", "Bautista", "Galang", "Hizon", "Jimenez", "Lacson", "Manalo", "Padilla", "Roxas"]
    leads = [{"role": r, "name": safe(lambda: "%s %s" % (rng.choice(first), rng.choice(last)))}
             for r in ("warehouse", "fleet", "customer_desk")]
    ship = []
    for i in range(rng.randint(1400, 2000)):
        ship.append({"id": "SHP-%06d" % (100000 + i), "date": "%d-%02d-%02d" % (YEAR, rng.randint(1, 12), rng.randint(1, 28)),
                     "lane": safe(lambda: rng.choice("ABCDEFGH") + str(rng.randint(1, 9))),
                     "parcels": safe(lambda: rng.randint(2, 480)), "weight_kg": safe(lambda: round(rng.uniform(5, 900), 1)),
                     "status": rng.choice(["delivered", "delivered", "delivered", "delayed", "returned"])})
    incidents = [{"id": "INC-%04d" % i, "type": rng.choice(["near miss", "damage", "slip", "late truck"]),
                  "zone": rng.choice("ABCDEFGH"), "days_lost": rng.choice([0, 0, 0, 1, 2])} for i in range(120)]
    doc = {
        "schema_version": "1.4",
        "site": {"name": e["name"], "region": e["city"], "company": "Sampaguita Tidewater Logistics Inc."},
        "leadership": {"site_manager": {"name": e["manager"], "role": "Site Manager"}, "leads": leads},
        "history": {"opening_date": date_text(e["opened"]),
                    "milestones": [{"year": e["opened"].year - 2, "event": "land secured"},
                                   {"year": e["opened"].year - 1, "event": "construction begins"},
                                   {"year": e["opened"].year + 1, "event": "second racking phase"}]},
        "finance": {"currency": "PHP", "budget": {"fiscal_year": YEAR, "annual_php_million": e["budget"],
                                                  "lines": [{"item": i, "share_pct": s} for i, s in
                                                            [("labour", 46), ("equipment", 27), ("energy", 12), ("other", 15)]]}},
        "workforce": {"headcount": {"total": e["headcount"], "shifts": ["day", "evening", "night"]}},
        "facilities": {"storage": {"capacity_pallets": e["capacity"],
                                   "zones": [{"zone": z, "racks": safe(lambda: rng.randint(10, 90))} for z in "ABCDEFGH"]}},
        "performance": {"delivery": {"on_time_pct": e["ontime"], "year": YEAR,
                                     "monthly_avg_dwell_hours": [safe(lambda: round(rng.uniform(2, 9), 1)) for _ in range(12)]}},
        "shipments": ship,
        "incidents": incidents,
    }
    # safeguard: the gold string must appear exactly once in the whole document (ids like
    # SHP-100214 do not count: a digit in front means it is not the same number)
    text = json.dumps(doc, ensure_ascii=False).lower()
    pattern = r"(?<![\w.])%s(?![\w]|\.\d)" % re.escape(token)
    assert len(re.findall(pattern, text)) == 1, (p["file"], token)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- png and jpg

def build_png(p, path):
    from entities import png_kind
    kind = png_kind(p["field"])
    e = p["entity"]
    if kind == "chart":
        # the png type uses the same quarter the question asks about (value is read off the chart)
        data = images.quarter_chart(e, p["field"], dpi=200, size=(8, 5))
    elif kind == "org":
        data = images.org_diagram(e)
    else:
        data = images.timeline_diagram(e)
    with open(path, "wb") as f:
        f.write(data)


def build_jpg(p, path):
    style = ["sign", "receipt", "label"][p["index"] % 3]
    with open(path, "wb") as f:
        f.write(images.info_photo(p["entity"], style, seed_of(p)))


BUILDERS = {"pdf": build_pdf, "pdf_scanned": build_pdf_scanned, "docx": build_docx, "pptx": build_pptx,
            "xlsx": build_xlsx, "csv": build_csv, "md": build_md, "txt": build_txt, "html": build_html,
            "json": build_json, "png": build_png, "jpg": build_jpg}

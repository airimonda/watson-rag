#!/usr/bin/env python
"""Validate the scale corpus against eval/scale/questions.jsonl.  Exit code 0 = everything OK.

    python eval/scale/check_scale.py --corpus /path/to/scale_corpus [--questions eval/scale/questions.jsonl]

Checks:
  * 480 files, 40 per type, all 480 entity names distinct, total size 0.9-1.1 GB;
  * questions.jsonl has one question per file, equal to the generator's plan (so the facts that
    live only inside images are verified against the generator data), every source file exists;
  * for text-extractable types, the gold string is present in the extracted text AT the place that
    tests the type (table cell, chart data, nested json field, section) and nowhere else in the
    file (the filler is built to avoid it);
  * for image-bearing types (pdf figure, pdf_scanned, png, jpg, pptx chart) the gold string is NOT in
    the text layer, so the answer really lives only in the picture or the chart.
Run it with the generator env (python-docx, python-pptx, openpyxl, pymupdf, pillow).
"""
import argparse
import collections
import csv
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import entities as E  # noqa: E402

errors = []


def err(who, msg):
    errors.append("%s: %s" % (who, msg))


def norm(s):
    """Lower-case, drop thousands commas (5,400 -> 5400), squeeze spaces."""
    s = re.sub(r"(?<=\d),(?=\d)", "", str(s).lower())
    return re.sub(r"\s+", " ", s)


def count_token(text, token):
    """How often `token` occurs as its own number/word (not inside a longer number or id)."""
    pat = r"(?<![\w.])%s(?![\w]|\.\d)" % re.escape(norm(token))
    return len(re.findall(pat, norm(text)))


# ---------------------------------------------------------------- text extraction

def text_pdf(path):
    import pymupdf
    with pymupdf.open(path) as d:
        return "\n".join(pg.get_text() for pg in d)


def docx_parts(path):
    from docx import Document
    d = Document(path)
    paras = "\n".join(p.text for p in d.paragraphs)
    table = "\n".join(" | ".join(c.text for c in row.cells) for t in d.tables for row in t.rows)
    return paras, table


def pptx_parts(path):
    """(slide text, chart text) where chart text is categories and values of native charts."""
    from pptx import Presentation
    prs = Presentation(path)
    slide_text, chart_text, n_charts, n_tables, n_pics = [], [], 0, 0, 0
    for s in prs.slides:
        for sh in s.shapes:
            if sh.has_text_frame:
                slide_text.append(sh.text_frame.text)
            if getattr(sh, "has_table", False) and sh.has_table:
                n_tables += 1
                slide_text.extend(c.text for r in sh.table.rows for c in r.cells)
            if getattr(sh, "has_chart", False) and sh.has_chart:
                n_charts += 1
                for plot in sh.chart.plots:
                    cats = list(plot.categories)
                    for ser in plot.series:
                        for c, v in zip(cats, ser.values):
                            chart_text.append("%s %s" % (c, v))
            if sh.shape_type == 13:
                n_pics += 1
    return "\n".join(slide_text), "\n".join(chart_text), n_charts, n_tables, n_pics


def xlsx_parts(path):
    """{sheet name: text of all its cells}, plus the Ledger row count."""
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    out, rows = {}, {}
    for ws in wb.worksheets:
        lines = []
        for row in ws.iter_rows(values_only=True):
            lines.append(" | ".join("" if v is None else str(v) for v in row))
        out[ws.title] = "\n".join(lines)
        rows[ws.title] = len(lines)
    return out, rows


def html_table(raw):
    m = re.search(r"<table.*?</table>", raw, re.S)
    return re.sub(r"<[^>]+>", " ", m.group(0)) if m else ""


def json_get(doc, path):
    for key in path.split("."):
        doc = doc[key]
    return doc


# ---------------------------------------------------------------- per-type checks

def check_file(p, path, q):
    """Check one file against its plan entry p.  Errors go to the global list."""
    who, typ, token = p["file"], p["type"], E.gold_tokens(p["entity"], p["field"],
                                                           E.quarterly(p["entity"], p["field"])[p["quarter"]]
                                                           if p["quarter"] is not None else None)[0]
    name = p["entity"]["name"]
    accept = p["accept"]

    def need_all(text, where):
        for a in accept:
            if norm(a) not in norm(text):
                err(who, "accept %r not found in %s" % (a, where))

    def exactly(text, n, where):
        c = count_token(text, token)
        if c != n:
            err(who, "gold string %r occurs %d times in %s (expected %d)" % (token, c, where, n))

    if typ == "pdf":
        text = text_pdf(path)
        if norm(name) not in norm(text):
            err(who, "entity name missing from the text layer")
        exactly(text, 0, "the text layer (the value must exist only in the figure)")
    elif typ == "pdf_scanned":
        text = text_pdf(path)
        if len(text.strip()) > 5:
            err(who, "scanned pdf has a text layer")
    elif typ == "docx":
        paras, table = docx_parts(path)
        need_all(table, "the table")
        exactly(paras + "\n" + table, 1, "the document")
        if name not in paras:
            err(who, "entity name missing")
    elif typ == "pptx":
        slide_text, chart_text, n_charts, n_tables, n_pics = pptx_parts(path)
        if not (n_charts >= 1 and n_tables >= 1 and n_pics >= 1):
            err(who, "pptx needs a chart, a table and a picture (got %d/%d/%d)" % (n_charts, n_tables, n_pics))
        need_all(chart_text, "the native chart data")
        exactly(slide_text, 0, "the slide text (the value must exist only in the chart)")
    elif typ == "xlsx":
        sheets, rows = xlsx_parts(path)
        if len(sheets) < 2:
            err(who, "xlsx needs 2+ sheets")
        if rows.get("Ledger", 0) < 5000:
            err(who, "ledger too short: %d rows" % rows.get("Ledger", 0))
        gold_rows = [ln for ln in sheets.get("Ledger", "").splitlines() if "| %s |" % E.METRIC[p["field"]] in ln]
        if len(gold_rows) != 1:
            err(who, "expected one ledger row for %s, found %d" % (E.METRIC[p["field"]], len(gold_rows)))
        else:
            need_all(gold_rows[0], "the gold ledger row")
        exactly("\n".join(sheets.values()), 1, "the workbook")
    elif typ == "csv":
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if len(rows) < 5000:
            err(who, "csv too short: %d rows" % len(rows))
        gold_rows = [r for r in rows if len(r) > 3 and r[3] == E.METRIC[p["field"]]]
        if len(gold_rows) != 1:
            err(who, "expected one row for %s, found %d" % (E.METRIC[p["field"]], len(gold_rows)))
        else:
            need_all(" | ".join(gold_rows[0]), "the gold csv row")
        exactly("\n".join(" | ".join(r) for r in rows), 1, "the csv")
    elif typ in ("md", "txt"):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        need_all(text, "the text")
        exactly(text, 1, "the text")
        # mid-document: the gold sentence sits in the middle third of the characters
        pos = norm(text).find(norm(token))
        if not (0.3 * len(norm(text)) <= pos <= 0.7 * len(norm(text))):
            err(who, "gold is not mid-document (at %.0f%%)" % (100.0 * pos / max(len(norm(text)), 1)))
        head = E.SECTION[p["field"]]
        if head.lower() not in text.lower():
            err(who, "section heading %r missing" % head)
    elif typ == "html":
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        if "<table" not in raw:
            err(who, "html has no table")
        need_all(html_table(raw), "the html table")
        exactly(re.sub(r"<[^>]+>", " ", re.sub(r"base64,[A-Za-z0-9+/=]+", "", raw)), 1, "the page")
        if "data:image/jpeg;base64," not in raw:
            err(who, "html has no embedded photo")
    elif typ == "json":
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        got = json_get(doc, E.JSON_PATH[p["field"]])
        if p["field"] == "opened":
            got_text = got
        else:
            got_text = str(got)
        need_all(got_text, "json path %s" % E.JSON_PATH[p["field"]])
        exactly(json.dumps(doc, ensure_ascii=False), 1, "the json")
    elif typ in ("png", "jpg"):
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
        if min(w, h) < 600:
            err(who, "image too small: %dx%d" % (w, h))
        # facts exist only in the pixels: verified against the generator data (the plan above)
    else:
        err(who, "unknown type")

    # the question itself must match the plan and be well formed
    if q["type"] != typ or q["entity"] != name:
        err(who, "question type/entity does not match the plan")
    if name not in q["question"]:
        err(who, "question does not name the entity")
    if q["accept"] != accept or q["answer"] != p["answer"] or q["question"] != p["question"]:
        err(who, "questions.jsonl differs from the generator plan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--questions", default=os.path.join(HERE, "questions.jsonl"))
    ap.add_argument("--no-size-check", action="store_true", help="skip the 0.9-1.1 GB total size check")
    a = ap.parse_args()

    files = sorted(os.listdir(a.corpus))
    plan = E.plan()
    expected_n = len(E.TYPES) * E.PER_TYPE
    if len(files) != expected_n:
        err("corpus", "%d files, expected %d" % (len(files), expected_n))
    per_type = collections.Counter()
    for f in files:
        typ = f.rsplit("_", 1)[0]
        per_type[typ] += 1
    for t in E.TYPES:
        if per_type[t] != E.PER_TYPE:
            err("corpus", "%d files of type %s, expected %d" % (per_type[t], t, E.PER_TYPE))
    if len({p["entity"]["name"] for p in plan}) != expected_n:
        err("plan", "entity names are not all distinct")

    with open(a.questions, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    if len(questions) != expected_n:
        err("questions", "%d questions, expected %d" % (len(questions), expected_n))
    by_file = {}
    for q in questions:
        src = q["sources"][0]["file"]
        if src in by_file:
            err(q["id"], "two questions for %s" % src)
        by_file[src] = q
        if not os.path.exists(os.path.join(a.corpus, src)):
            err(q["id"], "source file %s does not exist" % src)
        for key in ("id", "question", "answer", "accept", "sources", "type", "entity"):
            if key not in q:
                err(q["id"], "missing key %s" % key)

    sizes = collections.Counter()
    for p in plan:
        path = os.path.join(a.corpus, p["file"])
        if not os.path.exists(path):
            err(p["file"], "missing from the corpus")
            continue
        sizes[p["type"]] += os.path.getsize(path)
        if p["file"] not in by_file:
            err(p["file"], "no question")
            continue
        try:
            check_file(p, path, by_file[p["file"]])
        except Exception as e:      # a broken file must be reported, not hide the others
            err(p["file"], "could not be checked: %s: %s" % (type(e).__name__, e))

    total = sum(sizes.values())
    print("%-12s %10s" % ("type", "MB"))
    for t in E.TYPES:
        print("%-12s %10.1f" % (t, sizes[t] / 1e6))
    print("%-12s %10.1f  (%d bytes)" % ("TOTAL", total / 1e6, total))
    if not a.no_size_check and not (0.9e9 <= total <= 1.1e9):
        err("corpus", "total size %.2f GB is outside 0.9-1.1 GB" % (total / 1e9))

    if errors:
        print("\nFAILED: %d problems" % len(errors))
        for line in errors[:60]:
            print("  " + line)
        sys.exit(1)
    print("\nOK: %d files, %d per type, %d questions checked" % (len(files), E.PER_TYPE, len(questions)))


if __name__ == "__main__":
    main()

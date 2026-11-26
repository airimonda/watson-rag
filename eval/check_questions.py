#!/usr/bin/env python
"""Validate eval/questions.jsonl against the generated corpus.

Checks: 60 entries, type counts, source files exist (also inside the nested zip),
accept strings are findable in the cited text (single_doc / cross_doc without a
computed gold) or match the generator's computed gold (table, chart, diagram,
scanned, image and derived cross_doc answers). Exits non-zero on any failure.
"""
import csv
import io
import json
import os
import re
import sys
import zipfile
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import facts as F  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
EXPECTED = {"single_doc": 12, "cross_doc": 10, "table": 8, "chart": 8, "diagram": 4,
            "scanned": 4, "image": 4, "web": 5, "not_in_docs": 5}
GOLD_REQUIRED = {"table", "chart", "diagram", "scanned", "image"}
IMAGE_LIKE = (".png", ".jpg", ".jpeg", ".pdf")   # sources whose text layer must NOT hold the answer

errors = []


def err(qid, msg):
    errors.append(f"{qid}: {msg}")


def norm(s):
    """Lower-case and drop thousands separators so '4,850,000' matches '4850000'."""
    return str(s).lower().replace(",", "")


# ------------------------------------------------------------ extraction ---

def extract_bytes(name, data):
    """Return the text of one file given its name and bytes (images give an empty string)."""
    ext = os.path.splitext(name)[1].lower()
    if ext == ".pdf":
        import pymupdf
        doc = pymupdf.open(stream=data, filetype="pdf")
        return "\n".join(p.get_text() for p in doc)
    if ext == ".docx":
        from docx import Document
        d = Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            parts += [c.text for r in t.rows for c in r.cells]
        return "\n".join(parts)
    if ext == ".pptx":
        from pptx import Presentation
        parts = []
        for s in Presentation(io.BytesIO(data)).slides:
            for sh in s.shapes:
                if sh.has_text_frame:
                    parts.append(sh.text_frame.text)
                if getattr(sh, "has_table", False) and sh.has_table:
                    parts += [c.text for r in sh.table.rows for c in r.cells]
        return "\n".join(parts)
    if ext == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(io.BytesIO(data), data_only=True)
        return "\n".join(" ".join("" if c is None else str(c) for c in row)
                         for ws in wb for row in ws.iter_rows(values_only=True))
    if ext in (".png", ".jpg", ".jpeg"):
        return ""
    text = data.decode("utf-8", "replace")
    if ext in (".html", ".htm"):
        text = re.sub(r"<[^>]+>", " ", text)
    return text


def read_source(path):
    """Read corpus/<file> or corpus/<x>.zip/<member>; return bytes or None if missing."""
    if ".zip/" in path:
        outer, inner = path.split(".zip/", 1)
        zp = os.path.join(CORPUS, outer + ".zip")
        if not os.path.exists(zp):
            return None
        with zipfile.ZipFile(zp) as z:
            return z.read(inner) if inner in z.namelist() else None
    fp = os.path.join(CORPUS, path)
    return open(fp, "rb").read() if os.path.isfile(fp) else None


def all_corpus_text():
    parts = []
    for name in sorted(os.listdir(CORPUS)):
        data = open(os.path.join(CORPUS, name), "rb").read()
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                parts += [extract_bytes(n, z.read(n)) for n in z.namelist()]
        else:
            parts.append(extract_bytes(name, data))
    return "\n".join(parts)


# ------------------------------------------------------------------ main ---

def main():
    if not os.path.isdir(CORPUS):
        print("corpus/ missing: run make_corpus.py first")
        return 1
    with open(os.path.join(HERE, "questions.jsonl"), encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    gold = F.gold()
    if len(qs) != 60:
        err("all", f"expected 60 questions, found {len(qs)}")
    ids = [q.get("id") for q in qs]
    if len(set(ids)) != len(ids):
        err("all", "duplicate ids")
    counts = Counter(q.get("type") for q in qs)
    for t, n in EXPECTED.items():
        if counts.get(t, 0) != n:
            err("all", f"type {t}: expected {n}, found {counts.get(t, 0)}")
    for t in counts:
        if t not in EXPECTED:
            err("all", f"unknown type {t}")

    # Every corpus file must be inside the zip.
    zp = os.path.join(HERE, "demo_fake.zip")
    if not os.path.exists(zp):
        err("all", "demo_fake.zip missing")
    else:
        with zipfile.ZipFile(zp) as z:
            missing = set(os.listdir(CORPUS)) - set(z.namelist())
            if missing:
                err("all", f"files not in zip: {sorted(missing)}")

    for q in qs:
        qid = q.get("id", "?")
        for key in ("id", "question", "answer", "accept", "sources", "type"):
            if key not in q:
                err(qid, f"missing field {key}")
        if not q.get("accept"):
            continue
        typ = q.get("type")
        texts, blobs = [], {}
        for s in q.get("sources", []):
            data = read_source(s.get("file", ""))
            if data is None:
                err(qid, f"source file not found: {s.get('file')}")
                continue
            if not s.get("where"):
                err(qid, f"source {s['file']} has no 'where'")
            blobs[s["file"]] = extract_bytes(s["file"], data)
            texts.append(blobs[s["file"]])
        joined = norm("\n".join(texts))

        if typ == "not_in_docs":
            if q.get("sources"):
                err(qid, "not_in_docs must have no sources")
            corpus = norm(all_corpus_text())
            for term in q.get("absent_terms", []):
                if norm(term) in corpus:
                    err(qid, f"term '{term}' appears in the corpus")
            if not q.get("absent_terms"):
                err(qid, "not_in_docs needs absent_terms")
            continue

        if typ == "web":
            if norm(q.get("doc_fact", "")) not in joined or not q.get("doc_fact"):
                err(qid, "doc_fact not found in cited source text")
            if "http" not in q.get("notes", ""):
                err(qid, "web question needs a URL in notes")
            continue

        gk = q.get("gold_key")
        if typ in GOLD_REQUIRED and not gk:
            err(qid, f"{typ} question needs gold_key")
        if gk:
            if gk not in gold:
                err(qid, f"unknown gold_key {gk}")
                continue
            for a in q["accept"]:
                if norm(a) not in norm(gold[gk]):
                    err(qid, f"accept '{a}' not in generator gold '{gold[gk]}'")
        else:
            for a in q["accept"]:
                if norm(a) not in joined:
                    err(qid, f"accept '{a}' not found in source text")
        # For image-only knowledge, the answer must not leak into a PDF/image text layer.
        if typ in ("chart", "scanned", "image", "diagram"):
            for fname, text in blobs.items():
                if fname.lower().endswith(IMAGE_LIKE):
                    for a in q["accept"]:
                        if norm(a) in norm(text):
                            err(qid, f"answer '{a}' leaks into text layer of {fname}")

    print(f"questions: {len(qs)}  types: {dict(counts)}")
    if errors:
        print(f"FAILED ({len(errors)} problems)")
        for e in errors:
            print("  " + e)
        return 1
    print("OK: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

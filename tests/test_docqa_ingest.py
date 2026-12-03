"""docqa.ingest + docqa.vision: chunking, the demo corpus without vision, a small synthetic
corpus with a fake captioner, and the caption retry rules (mock HTTP).
Run: ./venv/bin/python tests/test_docqa_ingest.py"""
import asyncio
import io
import json
import os
import sqlite3
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import httpx

from docqa import embed, ingest, store, vision

embed.set_embedder(None)  # keyword-only here; test_docqa_vectors.py covers embeddings

DEMO = os.path.join(ROOT, "eval", "demo_fake.zip")


def quiet_run(*a, **kw):
    out = io.StringIO()
    result = ingest.run(*a, out=out, **kw)
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    return result, lines


# ---------------------------------------------------------------- chunking

def test_chunking():
    text = "# Title\nintro line\n\n## Part A\n" + "word " * 500 + "\n\n## Part B\nshort\n"
    chunks = ingest.chunk_markdown(text, target=1600)
    assert chunks[0][1] == ["Title"] and chunks[0][3] == "intro line"
    assert all(len(c[3]) <= 1600 for c in chunks)
    assert {tuple(c[1]) for c in chunks} == {("Title",), ("Title", "Part A"), ("Title", "Part B")}
    assert chunks[-1][0] == "Part B"

    def table(n):
        return "\n".join(["| a | b |", "|---|---|"] + ["| row%d | value %d |" % (i, i) for i in range(n)])

    small = table(40)                     # about 600 chars: whole, never split
    assert len(small) < 1600 and len(ingest.chunk_markdown(small, 1600)) == 1
    medium = table(120)                   # between 1x and 2x target: still one chunk
    assert 1600 < len(medium) < 3200
    got = ingest.chunk_markdown(medium, 1600)
    assert len(got) == 1 and got[0][2] == "table"
    big = table(600)                      # over 2x target: split by rows, header repeated
    got = ingest.chunk_markdown(big, 1600)
    assert len(got) > 2
    for _, _, kind, body in got:
        assert kind == "table" and body.startswith("| a | b |\n|---|---|\n"), body[:40]
        assert len(body) <= 1700
    rows = [ln for _, _, _, b in got for ln in b.split("\n")[2:]]
    assert rows == ["| row%d | value %d |" % (i, i) for i in range(600)]  # nothing lost, nothing doubled

    slides = "<!-- Slide number: 1 -->\n# One\ntext\n\n<!-- Slide number: 2 -->\n# Two\nmore"
    assert [(c[0], c[1]) for c in ingest.chunk_markdown(slides)] == [("slide 1", ["One"]), ("slide 2", ["Two"])]
    long_line = ("Sentence number one is here. " * 200)
    assert all(len(c[3]) <= 1600 for c in ingest.chunk_markdown(long_line))
    print("ok chunking")


# ---------------------------------------------------------------- demo corpus, no vision

def zip_expected_names():
    names = set()
    with zipfile.ZipFile(DEMO) as z:
        for n in z.namelist():
            if n.endswith("/"):
                continue
            if n.endswith(".zip"):
                names.add(n)
                with zipfile.ZipFile(io.BytesIO(z.read(n))) as inner:
                    names.update(n + "/" + m for m in inner.namelist() if not m.endswith("/"))
            else:
                names.add(n)
    return names


def test_demo_no_vision():
    if not os.path.exists(DEMO):
        print("SKIP demo corpus missing:", DEMO)
        return
    d = tempfile.mkdtemp()
    db = os.path.join(d, "docs.sqlite")
    result, events = quiet_run(DEMO, db, vision=False)

    conn = sqlite3.connect(db)
    files = {r[0]: r[1:] for r in conn.execute("SELECT name, status, reason, n_chunks, n_images FROM files")}
    assert set(files) == zip_expected_names(), set(files) ^ zip_expected_names()
    for name, (status, reason, n_chunks, n_images) in files.items():
        assert status in ("ingested", "skipped", "unpacked"), (name, status, reason)
        if status == "skipped":
            assert reason, name
        if status == "ingested":
            assert n_chunks > 0 or n_images > 0, name  # something came out of every ingested file
    assert files["archive_2024.zip"][0] == "unpacked"

    # real tables
    reg = {r[0]: r for r in conn.execute("SELECT name, file, sheet, columns_json, n_rows FROM tables")}
    by_file = {(r[1], r[2]): r[0] for r in reg.values()}
    sales = by_file[("operations_2025.xlsx", "Sales")]
    supp = by_file[("suppliers.csv", "")]
    assert reg[supp][4] == 48
    cols = {c["name"]: c["type"] for c in json.loads(reg[sales][3])}
    assert cols["month"] == "TEXT" and cols["total_php_million"] == "REAL", cols
    total = store.sql(db, "SELECT round(sum(total_php_million), 1) FROM %s" % sales)
    assert total["rows"] == [[842.6]], total
    n = store.sql(db, "SELECT count(*) FROM %s" % supp)
    assert n["rows"] == [[48]], n
    top = store.sql(db, "SELECT name FROM %s ORDER BY annualspendphp DESC LIMIT 1" % supp)
    assert top["rows"] and "error" not in top, top
    # a schema card makes the table findable by search
    hit = store.search(db, ["suppliers table columns"])
    assert any(r["kind"] == "schema" and supp in r["text"] for r in hit), hit

    # text questions work after phase A alone
    assert store.search(db, ["How long is the probation period for new hires?"])[0]["file"] == "handbook.md"
    assert store.search(db, ["pallet positions Davao hub"])[0]["file"] == "press_release_davao_hub.html"
    r = store.search(db, ["net income fiscal year 2025"])
    assert r[0]["text"].startswith(r[0]["file"] + "\n") or r[0]["text"].startswith(r[0]["file"] + " ›"), r[0]["text"][:80]

    # images queued for vision: standalone images, scanned pdf pages, embedded docx/pptx pictures
    pending = conn.execute(
        "SELECT f.name, i.loc, i.path FROM images i JOIN files f ON f.id=i.file_id WHERE i.status='pending'"
    ).fetchall()
    queued_files = {p[0] for p in pending}
    for must in ("supplier_contract_scan.pdf", "shipping_label.png", "delivery_receipt.jpg", "org_chart.jpg",
                 "customs_flow.png", "board_minutes_2025Q4.docx", "townhall_q3_2025.pptx"):
        assert must in queued_files, (must, queued_files)
    assert {p[1] for p in pending if p[0] == "supplier_contract_scan.pdf"} == {"p.1", "p.2"}
    assert [p[1] for p in pending if p[0] == "townhall_q3_2025.pptx"] == ["slide 5"]
    for _, _, path in pending:
        assert os.path.exists(os.path.join(d, path)), path
    assert not os.path.exists(os.path.join(d, ".ingest_x"))
    assert [x for x in os.listdir(d) if x.startswith(".ingest_")] == []  # temp folder cleaned up

    # progress events: JSON lines, same info in the progress table
    assert events[0]["phase"] == "unpack" and events[-1]["phase"] == "done"
    keys = {"phase", "files_done", "files_total", "chunks", "images_pending", "images_done",
            "images_skipped", "cost_usd", "elapsed_s"}
    assert all(keys <= set(e) for e in events)
    assert store.get_progress(db)["phase"] == "done"
    assert result["files_done"] == result["files_total"] == len(files)
    assert result["images_pending"] == len(pending) and result["images_done"] == 0
    print("ok demo corpus without vision: %d files, %d chunks, %d images queued"
          % (len(files), result["chunks"], len(pending)))


# ---------------------------------------------------------------- synthetic corpus + fake captioner

def png_bytes(w, h, seed):
    from PIL import Image
    import random
    rnd = random.Random(seed)
    im = Image.new("RGB", (w, h))
    im.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)) for _ in range(w * h)])
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def make_synthetic(root):
    import pymupdf

    os.makedirs(os.path.join(root, "sub"))
    big = png_bytes(200, 160, 1)
    open(os.path.join(root, "photo.png"), "wb").write(big)
    open(os.path.join(root, "sub", "same_photo.png"), "wb").write(big)           # exact duplicate
    open(os.path.join(root, "tiny.png"), "wb").write(png_bytes(40, 40, 2))        # too small
    open(os.path.join(root, "notes.txt"), "w").write("Meeting notes about the zebra crossing project.")
    open(os.path.join(root, "data.bin"), "wb").write(b"\x00\x01")                 # unknown type
    open(os.path.join(root, "old.doc"), "wb").write(b"not really a doc")          # old format
    open(os.path.join(root, "broken.pdf"), "wb").write(b"this is not a pdf")      # parser failure
    open(os.path.join(root, "people.csv"), "w").write(
        "Name,Age,Score,Code\nAnn,30,1.5,007\nBob,41,2,008\nCy,,3.25,009\n")
    open(os.path.join(root, ".hidden"), "w").write("ignored")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "A long enough line of text on the first page so it counts as text. " * 2)
    page = doc.new_page()
    page.insert_image(page.rect, stream=png_bytes(300, 400, 3))                   # scanned page
    doc.save(os.path.join(root, "sub", "mixed.pdf"))
    with zipfile.ZipFile(os.path.join(root, "inner.zip"), "w") as z:
        z.writestr("deep.txt", "inside the nested archive: quokka facts")


def test_synthetic_with_fake_captioner():
    d = tempfile.mkdtemp()
    src = os.path.join(d, "corpus")
    os.makedirs(src)
    make_synthetic(src)
    db = os.path.join(d, "out", "docs.sqlite")

    calls = []

    async def fake_caption_many(items, on_done, model=None, concurrency=16, client=None, sleep=None):
        for image_id, path in items:
            assert os.path.exists(path)
            calls.append(image_id)
            if image_id == items[-1][0]:  # the last one fails
                on_done(image_id, None, 0.0, "HTTP 500 after retries")
            else:
                on_done(image_id, "A blue giraffe photo. Text: GIRAFFE-77", 0.002, None)

    real = vision.caption_many
    vision.caption_many = fake_caption_many
    try:
        result, events = quiet_run(src, db, vision=True, max_images=5000)
    finally:
        vision.caption_many = real

    conn = sqlite3.connect(db)
    st = {r[0]: r[1:] for r in conn.execute("SELECT name, status, reason FROM files")}
    assert st["notes.txt"][0] == "ingested" and st["people.csv"][0] == "ingested"
    assert st["data.bin"][0] == "skipped" and "unsupported" in st["data.bin"][1]
    assert st["old.doc"][0] == "skipped" and st["old.doc"][1]
    assert st["broken.pdf"][0] == "error" and st["broken.pdf"][1]   # recorded, run continued
    assert st["inner.zip"][0] == "unpacked" and st["inner.zip/deep.txt"][0] == "ingested"
    assert ".hidden" not in st
    assert store.search(db, ["quokka"])[0]["file"] == "inner.zip/deep.txt"

    imgs = conn.execute("SELECT f.name, i.loc, i.status, i.reason FROM images i JOIN files f ON f.id=i.file_id").fetchall()
    reasons = {(r[0], r[2]): r[3] for r in imgs}
    assert ("tiny.png", "skipped") in reasons and "smaller" in reasons[("tiny.png", "skipped")]
    assert any(r[0] == "sub/same_photo.png" and r[2] == "skipped" and "duplicate" in r[3] for r in imgs), imgs
    pdf_images = [r for r in imgs if r[0] == "sub/mixed.pdf"]
    assert [r[1] for r in pdf_images] == ["p.2"], pdf_images   # only the scanned page is rendered

    # one caption failed and is recorded as error, the others became caption chunks
    assert result["images_failed"] == 1 and result["images_done"] == len(calls) - 1
    assert abs(result["cost_usd"] - 0.002 * (len(calls) - 1)) < 1e-9
    assert result["images_pending"] == 0
    hits = store.search(db, ["giraffe"], k=8)
    assert hits and all(h["kind"] == "caption" and os.path.exists(h["image_path"]) for h in hits), hits
    assert hits[0]["image_path"].startswith(os.path.realpath(os.path.join(d, "out", "media"))), hits[0]
    # the duplicate file shares the caption (no second API call), so its name is searchable too
    assert {h["file"] for h in hits} == {"photo.png", "sub/same_photo.png"}, hits
    assert conn.execute("SELECT status FROM images WHERE loc='p.2'").fetchone()[0] == "error"

    # csv became a real table with sensible types, leading zeros kept
    cols = {c["name"]: c["type"] for c in json.loads(conn.execute("SELECT columns_json FROM tables").fetchone()[0])}
    assert cols == {"name": "TEXT", "age": "INTEGER", "score": "REAL", "code": "TEXT"}, cols
    r = store.sql(db, "SELECT code, age FROM t_people WHERE name = 'Cy'")
    assert r["rows"] == [["009", None]], r
    print("ok synthetic corpus with fake captioner")


def test_max_images_limit():
    d = tempfile.mkdtemp()
    src = os.path.join(d, "c")
    os.makedirs(src)
    for i in range(4):
        open(os.path.join(src, "p%d.png" % i), "wb").write(png_bytes(150, 150, 10 + i))
    result, _ = quiet_run(src, os.path.join(d, "x", "docs.sqlite"), vision=False, max_images=2)
    assert result["images_pending"] == 2 and result["images_skipped"] == 2, result
    print("ok --max-images")


# ---------------------------------------------------------------- equations

def math_pdf(path, math_pages=1, figure_math=False):
    """Page 1 plain text, then `math_pages` pages with displayed equations set in the Symbol font
    (the second one also a big picture when figure_math), then another plain page."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "A long enough line of plain prose on the first page, no equations. " * 2)
    for k in range(math_pages):
        page = doc.new_page()
        page.insert_text((72, 72), "The model is defined by the following equations, with n = %d." % k)
        for j in range(3 + k):          # later pages carry more math, so they rank first when capped
            page.insert_text((100, 110 + 30 * j), "abcdefgh = ijklmn", fontname="symb", fontsize=14)
        if figure_math and k == 1:
            page.insert_image(pymupdf.Rect(50, 300, 500, 700), stream=png_bytes(300, 300, 40 + k))
    page = doc.new_page()
    page.insert_text((72, 72), "Closing remarks of the paper, plain prose again and again. " * 2)
    doc.save(path)


def test_pdf_math_pages_are_transcribed():
    d = tempfile.mkdtemp()
    src = os.path.join(d, "c")
    os.makedirs(src)
    math_pdf(os.path.join(src, "paper.pdf"), math_pages=2, figure_math=True)
    db = os.path.join(d, "out", "docs.sqlite")
    seen = []

    async def fake_caption_many(items, on_done, model=None, concurrency=16, client=None, sleep=None):
        for item in items:
            seen.append(item)
            kind = item[2] if len(item) > 2 else "caption"
            on_done(item[0], ("$$a^2 + b^2 = c^2 \\quad (3)$$\n- $c$: the hypotenuse" if kind == "math"
                              else "a caption"), 0.01, None)

    real = vision.caption_many
    vision.caption_many = fake_caption_many
    try:
        result, _ = quiet_run(src, db, vision=True)
    finally:
        vision.caption_many = real
    conn = sqlite3.connect(db)
    imgs = conn.execute("SELECT loc, kind, status FROM images ORDER BY id").fetchall()
    assert imgs == [("p.2", "math", "done"), ("p.3", "math", "done")], imgs   # plain pages not rendered; the figure page is read once, as math
    assert all(len(i) == 3 and i[2] == "math" for i in seen)
    assert result["math_pages"] == 2 and abs(result["math_cost_usd"] - 0.02) < 1e-9, result
    hit = store.search(db, ["hypotenuse c squared"], k=3)
    assert hit and hit[0]["kind"] == "math" and "(math)" in hit[0]["text"] and "\\quad (3)" in hit[0]["text"], hit
    # the page's ordinary text is still there as well
    assert any(h["kind"] == "text" and h["loc"] == "p.2" for h in store.search(db, ["model defined equations"], k=8))
    print("ok pdf math pages become math chunks")


def test_pdf_math_detection_and_cap():
    import pymupdf

    d = tempfile.mkdtemp()
    path = os.path.join(d, "paper.pdf")
    math_pdf(path, math_pages=4)
    doc = pymupdf.open(path)
    shares = [ingest.pdf_math_share(p) for p in doc]
    assert shares[0] == 0 and shares[-1] == 0 and all(s > ingest.MATH_MIN_SHARE for s in shares[1:5]), shares
    assert shares[4] > shares[1]                                  # more math, higher share
    doc.close()
    src = os.path.join(d, "c")
    os.makedirs(src)
    os.replace(path, os.path.join(src, "paper.pdf"))
    old = ingest.MAX_MATH_PAGES
    ingest.MAX_MATH_PAGES = 2
    try:
        result, _ = quiet_run(src, os.path.join(d, "out", "docs.sqlite"), vision=False)
    finally:
        ingest.MAX_MATH_PAGES = old
    conn = sqlite3.connect(os.path.join(d, "out", "docs.sqlite"))
    assert [r[0] for r in conn.execute("SELECT loc FROM images WHERE kind='math' ORDER BY id")] == ["p.4", "p.5"]
    assert result["math_pages"] == 2
    # a page that merely mentions a symbol or two is not queued
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "The value of x is one and the sum is fine. " * 3)
    page.insert_text((72, 200), "ab", fontname="symb")
    assert ingest.pdf_math_share(page) == 0
    print("ok pdf math detection and per-file cap")


def test_vision_math_prompt():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=ok_body("$$x$$"))

    async def go():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        got = []
        d = tempfile.mkdtemp()
        path = os.path.join(d, "x.png")
        open(path, "wb").write(png_bytes(130, 130, 5))
        await vision.caption_many([(7, path, "math")], lambda *a: got.append(a), model="m/x", client=client)
        await client.aclose()
        return got

    got = asyncio.run(go())
    assert got == [(7, "$$x$$", 0.0005, None)], got
    prompt = seen[0]["messages"][0]["content"][0]["text"]
    assert "LaTeX" in prompt and "equation number" in prompt and "symbol" in prompt and seen[0]["max_tokens"] > 600
    print("ok vision math prompt")


def test_chart_detection():
    assert ingest.number_lines("FY 15 FY 16 FY 17\n0 5 10 15 20\n25 19 13 8.3") == 2
    assert ingest.chart_like("Filing\nFY 15 FY 16\n62% 18% 12% 5% 3%")
    assert not ingest.chart_like("In 2019 the agency approved 45 new drugs and 23 orphans.")
    assert not ingest.chart_like("| year | value |\n|---|---|\n| 2019 | 45 |")   # a real table keeps its order
    assert not ingest.chart_like("12 34")                                          # two numbers are not a chart
    print("ok chart detection")


def fake_chart_reader(seen):
    async def fake(items, on_done, model=None, concurrency=16, client=None, sleep=None):
        for item in items:
            seen.append(item)
            kind = item[2] if len(item) > 2 else "caption"
            on_done(item[0], "| Year | Share |\n|---|---|\n| FY 15 | 19 |\n| FY 16 | 25 |" if kind == "chart"
                    else "a caption", 0.01, None)
    return fake


def test_page_transcripts_with_images_get_chart_chunks():
    """page.md + page.png: chart-like or near-empty transcripts have their image read; others do not."""
    d = tempfile.mkdtemp()
    pack, src = os.path.join(d, "pack"), os.path.join(d, "src")
    os.makedirs(pack)
    os.makedirs(src)
    pages = {
        "deck__p1": "Refuse to Receive\nFY 15 FY 16 FY 17 FY 18\n0 5 10 15 20 25 30\n25 19 13 8.3",
        "deck__p2": "Agenda\n" + "The review process has several stages that we explain in turn. " * 6,
        "deck__p3": "Infographic",
        "deck__p4": "Bare numbers but no picture\n1 2 3 4",
    }
    for i, (stem, text) in enumerate(pages.items()):
        open(os.path.join(pack, stem + ".md"), "w").write(text)
        if stem != "deck__p4":
            open(os.path.join(pack, stem + ".png"), "wb").write(png_bytes(200, 150, 60 + i))
        os.symlink(os.path.join(pack, stem + ".md"), os.path.join(src, stem + ".md"))  # as the crb adapter does
    db = os.path.join(d, "out", "docs.sqlite")
    seen = []
    real = vision.caption_many
    vision.caption_many = fake_chart_reader(seen)
    try:
        result, _ = quiet_run(src, db, vision=True)
    finally:
        vision.caption_many = real
    conn = sqlite3.connect(db)
    got = conn.execute("SELECT f.name, i.kind, i.status FROM images i JOIN files f ON f.id=i.file_id "
                       "ORDER BY f.name").fetchall()
    assert got == [("deck__p1.md", "chart", "done"), ("deck__p3.md", "chart", "done")], got
    assert all(i[2] == "chart" for i in seen) and result["chart_pages"] == 2, (seen, result)
    hit = store.search(db, ["refuse to receive FY 16 share"], k=8)
    chart = [h for h in hit if h["kind"] == "chart"]
    assert chart and chart[0]["file"] == "deck__p1.md" and "(chart)" in chart[0]["text"], hit
    print("ok page transcripts with images get chart chunks")


def test_pdf_vector_chart_pages_are_read():
    """A chart drawn as vectors has no picture on the page, only loose numbers: it is still read."""
    import pymupdf

    d = tempfile.mkdtemp()
    src = os.path.join(d, "c")
    os.makedirs(src)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "A plain page of prose about the review programme and its goals. " * 2)
    page = doc.new_page()
    page.insert_text((72, 72), "ANDA Receipts (Originals)")
    page.insert_text((72, 110), "FY10 FY11 FY12 FY13")
    page.insert_text((72, 140), "0 200 400 600 800")
    page.insert_text((72, 170), "813 893 1103 968")
    page.draw_rect(pymupdf.Rect(80, 200, 120, 400), fill=(0.3, 0.5, 0.8))
    doc.save(os.path.join(src, "deck.pdf"))
    db = os.path.join(d, "out", "docs.sqlite")
    seen = []
    real = vision.caption_many
    vision.caption_many = fake_chart_reader(seen)
    try:
        result, _ = quiet_run(src, db, vision=True)
    finally:
        vision.caption_many = real
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT loc, kind, status FROM images").fetchall() == [("p.2", "chart", "done")]
    assert result["chart_pages"] == 1
    print("ok pdf vector chart pages are read")


def test_vision_chart_prompt():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=ok_body("| a | b |"))

    async def go():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        got = []
        d = tempfile.mkdtemp()
        path = os.path.join(d, "x.png")
        open(path, "wb").write(png_bytes(130, 130, 6))
        await vision.caption_many([(3, path, "chart")], lambda *a: got.append(a), model="m/x", client=client)
        await client.aclose()
        return got

    assert asyncio.run(go())[0][1] == "| a | b |"
    prompt = seen[0]["messages"][0]["content"][0]["text"]
    assert "markdown table" in prompt and "position" in prompt and seen[0]["max_tokens"] > 600
    print("ok vision chart prompt")


OMML = ('<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">%s</m:oMath>')


def omml(inner):
    from xml.etree import ElementTree as ET
    from docqa import mathconv
    return mathconv.omml_to_latex(ET.fromstring(OMML % inner))


def mr(t):
    return "<m:r><m:t>%s</m:t></m:r>" % t


def test_omml_to_latex():
    assert omml("<m:f><m:num>%s</m:num><m:den>%s</m:den></m:f>" % (mr("a+1"), mr("b"))) == r"\frac{a+1}{b}"
    assert omml("<m:sSup><m:e>%s</m:e><m:sup>%s</m:sup></m:sSup>" % (mr("x"), mr("2"))) == "x^2"
    assert omml("<m:sSub><m:e>%s</m:e><m:sub>%s</m:sub></m:sSub>" % (mr("x"), mr("ij"))) == "x_{ij}"
    assert omml('<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>%s</m:e></m:rad>' % mr("x+1")) == r"\sqrt{x+1}"
    assert omml("<m:rad><m:deg>%s</m:deg><m:e>%s</m:e></m:rad>" % (mr("3"), mr("x"))) == r"\sqrt[3]{x}"
    assert omml('<m:nary><m:naryPr><m:chr m:val="\u2211"/></m:naryPr><m:sub>%s</m:sub><m:sup>%s</m:sup><m:e>%s</m:e></m:nary>'
                % (mr("i=1"), mr("n"), mr("x"))) == r"\sum_{i=1}^n x"
    assert omml('<m:nary><m:naryPr><m:supHide m:val="1"/></m:naryPr><m:sub>%s</m:sub><m:sup/><m:e>%s</m:e></m:nary>'
                % (mr("0"), mr("f"))) == r"\int_0 f"
    assert omml('<m:d><m:dPr><m:begChr m:val="["/><m:endChr m:val="]"/></m:dPr><m:e>%s</m:e></m:d>' % mr("a+b")) == r"\left[ a+b \right]"
    assert omml("<m:func><m:fName>%s</m:fName><m:e>%s</m:e></m:func>" % (mr("sin"), mr("x"))) == r"\sin x"
    assert omml(mr("α≤β·2")) == r"\alpha \leq \beta \cdot 2"
    assert omml('<m:acc><m:accPr><m:chr m:val="\u0302"/></m:accPr><m:e>%s</m:e></m:acc>' % mr("y")) == r"\hat{y}"
    assert omml("<m:m><m:mr><m:e>%s</m:e><m:e>%s</m:e></m:mr><m:mr><m:e>%s</m:e><m:e>%s</m:e></m:mr></m:m>"
                % (mr("1"), mr("2"), mr("3"), mr("4"))) == r"\begin{matrix} 1 & 2 \\ 3 & 4 \end{matrix}"
    assert omml("<m:weirdNewElement><m:e>%s</m:e></m:weirdNewElement>" % mr("kept")) == "kept"   # unknown: its text survives
    print("ok omml to latex")


def make_docx(path, body_xml):
    ct = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" '
          'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="word/document.xml"/></Relationships>')
    doc = ('<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
           'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"><w:body>%s</w:body></w:document>' % body_xml)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", doc)


def test_docx_equations():
    d = tempfile.mkdtemp()
    # no m:fPr / m:sSupPr, as pandoc and python-docx write them: MarkItDown 0.1.9 drops EVERY equation of such a file
    frac = "<m:f><m:num>%s</m:num><m:den>%s</m:den></m:f>" % (mr("a"), mr("b"))
    sup = "<m:sSup><m:e>%s</m:e><m:sup>%s</m:sup></m:sSup>" % (mr("c"), mr("2"))
    sub = "<m:sSub><m:e>%s</m:e><m:sub>%s</m:sub></m:sSub>" % (mr("x"), mr("i"))
    body = ('<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Energy</w:t></w:r></w:p>'
            '<w:p><m:oMathPara><m:oMath>%s%s%s</m:oMath></m:oMathPara></w:p>'
            '<w:p><w:r><w:t>The ratio </w:t></w:r><m:oMath>%s</m:oMath><w:r><w:t> matters, as does </w:t></w:r><m:oMath>%s</m:oMath>'
            '<w:r><w:t>. Plain $y_1$ text stays.</w:t></w:r></w:p>' % (mr("E=m"), sup, "", frac, sub))
    path = os.path.join(d, "eq.docx")
    make_docx(path, body)
    md = ingest.to_markdown(path, d)
    assert "$$E=mc^2$$" in md, md                          # display equation, own paragraph
    assert r"The ratio $\frac{a}{b}$ matters" in md, md   # inline equation keeps its place in the sentence
    assert "$x_i$" in md and "\\_" not in md, md            # subscript not backslash-escaped
    assert "$y_1$" in md, md                               # typed latex survives markdownify's escaping
    # chunking and search keep the formulas whole
    conn = store.open_db(os.path.join(d, "t.sqlite"))
    conn.execute("INSERT INTO files(id, name, status) VALUES (1, 'eq.docx', 'ingested')")
    ctx = ingest.Ctx(conn, os.path.join(d, "t.sqlite"), d, 10)
    ingest.add_text(ctx, 1, "eq.docx", md)
    conn.commit()
    hit = store.search(os.path.join(d, "t.sqlite"), ["ratio matters"], k=3)
    assert hit and r"$\frac{a}{b}$" in hit[0]["text"] and "$$E=mc^2$$" in hit[0]["text"], hit
    # a docx without equations is passed through untouched
    plain = os.path.join(d, "plain.docx")
    make_docx(plain, '<w:p><w:r><w:t>Just text.</w:t></w:r></w:p>')
    assert ingest.to_markdown(plain, d).strip() == "Just text."
    print("ok docx equations")


def test_html_mathml_and_underscores():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "m.html")
    open(path, "w").write(
        "<html><body><h1>Physics</h1><p>Energy is <math><mi>E</mi><mo>=</mo><mi>m</mi><msup><mi>c</mi><mn>2</mn></msup></math> always.</p>"
        "<p>Ratio: <math display='block'><mfrac><mi>a</mi><mi>b</mi></mfrac></math></p>"
        "<p>Sum: <math><munderover><mo>\u2211</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>"
        "<msub><mi>x</mi><mi>i</mi></msub></math></p>"
        "<p>Annotated: <span class='katex'><span class='katex-mathml'><math><semantics><mrow><mi>y</mi></mrow>"
        "<annotation encoding='application/x-tex'>y_i^2</annotation></semantics></math></span>"
        "<span class='katex-html' aria-hidden='true'>yi2</span></span></p>"
        "<p>Typed $x_1$ and \\(y_2\\) stay.</p></body></html>")
    md = ingest.to_markdown(path, d)
    assert "Energy is $E=mc^2$ always" in md, md
    assert r"$$\frac{a}{b}$$" in md, md
    assert r"$\sum_{i=1}^{n}x_i$" in md, md
    assert "Annotated: $y_i^2$" in md and "yi2" not in md, md
    assert "$x_1$" in md and "\\(y_2\\)" in md, md
    print("ok html mathml")


# ---------------------------------------------------------------- vision retries (mock HTTP)

def run_caption(handler, tries_ok=True):
    async def go():
        sleeps = []

        async def no_sleep(s):
            sleeps.append(s)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        got = []
        d = tempfile.mkdtemp()
        path = os.path.join(d, "x.png")
        open(path, "wb").write(png_bytes(130, 130, 5))
        await vision.caption_many([(7, path)], lambda *a: got.append(a), model="m/x", concurrency=2,
                                  client=client, sleep=no_sleep)
        await client.aclose()
        return got, sleeps

    return asyncio.run(go())


def ok_body(text="a caption", cost=0.0005):
    return {"choices": [{"message": {"content": text}}], "usage": {"cost": cost}}


def test_vision_retries():
    seen = []

    def flaky(request):
        body = json.loads(request.content)
        seen.append(body)
        n = len(seen)
        if n == 1:
            return httpx.Response(429, text="slow down")
        if n == 2:
            return httpx.Response(400, text='{"error": "request cannot be relayed"}')
        if n == 3:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json=ok_body())

    got, sleeps = run_caption(flaky)
    assert got == [(7, "a caption", 0.0005, None)], got
    assert len(seen) == 4 and len(sleeps) == 3
    b = seen[0]
    assert b["model"] == "m/x" and b["temperature"] == 0 and b["max_tokens"] == 600
    assert b["usage"] == {"include": True}
    parts = b["messages"][0]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "verbatim" in parts[0]["text"] and "markdown table" in parts[0]["text"]

    # plain 400 is not retried; 401 neither
    for code, text in ((400, "bad image"), (401, "no key")):
        seen.clear()
        got, _ = run_caption(lambda r, c=code, t=text: (seen.append(1), httpx.Response(c, text=t))[1])
        assert len(seen) == 1 and got[0][1] is None and str(code) in got[0][3], got

    # gives up after 6 tries
    seen.clear()
    got, _ = run_caption(lambda r: (seen.append(1), httpx.Response(500, text="boom"))[1])
    assert len(seen) == vision.MAX_TRIES == 6 and got[0][1] is None, got

    # network errors are retried too
    state = {"n": 0}

    def drops(request):
        state["n"] += 1
        if state["n"] < 3:
            raise httpx.ConnectError("reset")
        return httpx.Response(200, json=ok_body("later"))

    got, _ = run_caption(drops)
    assert got[0][1] == "later"
    print("ok vision retries")


def test_api_key_never_leaks():
    old = os.environ.get("OPENROUTER_API_KEY")
    os.environ["OPENROUTER_API_KEY"] = "sk-or-secret-123"
    try:
        assert vision.api_key() == "sk-or-secret-123"

        async def go():
            client = httpx.AsyncClient(transport=httpx.MockTransport(
                lambda r: httpx.Response(401, text="bad key sk-or-secret-123")))
            got = []
            d = tempfile.mkdtemp()
            path = os.path.join(d, "x.png")
            open(path, "wb").write(png_bytes(130, 130, 5))
            await vision.caption_many([(1, path)], lambda *a: got.append(a), client=client)
            return got

        got = asyncio.run(go())
        assert "sk-or-secret-123" not in str(got) and "***" in got[0][3], got
    finally:
        if old is None:
            del os.environ["OPENROUTER_API_KEY"]
        else:
            os.environ["OPENROUTER_API_KEY"] = old
    print("ok key not leaked")


if __name__ == "__main__":
    test_chunking()
    test_demo_no_vision()
    test_synthetic_with_fake_captioner()
    test_max_images_limit()
    test_pdf_math_pages_are_transcribed()
    test_pdf_math_detection_and_cap()
    test_vision_math_prompt()
    test_chart_detection()
    test_page_transcripts_with_images_get_chart_chunks()
    test_pdf_vector_chart_pages_are_read()
    test_vision_chart_prompt()
    test_omml_to_latex()
    test_docx_equations()
    test_html_mathml_and_underscores()
    test_vision_retries()
    test_api_key_never_leaks()
    print("ALL OK")

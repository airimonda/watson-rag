"""Turn a zip (or folder) of mixed documents into one SQLite file Watson can search.

    python -m docqa.ingest corpus.zip --db data/docs.sqlite [--no-vision]

Phase A parses every file and commits all text/table chunks, so questions already work.
Phase B captions queued images with a cloud model and adds a caption chunk as each finishes.
One JSON progress line per event goes to stdout and into the db's `progress` table.
"""
import argparse
import collections
import asyncio
import csv
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from docqa import embed, mathconv, store

TARGET = 1600            # characters per chunk (about 400 tokens)
MIN_IMAGE_SIDE = 120     # skip images smaller than this on either side
MAX_IMAGE_SIDE = 2048    # larger images are shrunk before captioning
PDF_DPI = 110
MATH_MIN_SHARE = 0.03      # a page is math-heavy when this share of its characters is math ...
MATH_MIN_LINES = 2         # ... and at least this many lines are mostly math (displayed equations)
MAX_MATH_PAGES = 30        # per file: the pages with the most math are read by the vision model
MAX_DIAGRAM_PAGES = 30     # per file: diagram pages (org charts, flowcharts) read by the vision model
DIAGRAM_MIN_SEGMENTS = 120  # drawn lines and curves on a page before it counts as a diagram (tables: < 60)
MAX_TABLE_ROWS = 200_000   # rows loaded into a real SQL table per sheet
MAX_TEXT_ROWS = 1000       # rows of a table that are also written out as searchable text
MAX_ZIP_DEPTH = 5

IMAGE_EXT = {"png", "jpg", "jpeg", "gif", "bmp", "tif", "tiff", "webp"}
# converted with LibreOffice first: old binary Office and OpenDocument / RTF files
OLD_OFFICE = {"doc": "docx", "ppt": "pptx", "xls": "xlsx", "odt": "docx", "rtf": "docx", "odp": "pptx", "ods": "xlsx"}
SHEET_EXT = {"xlsx", "xlsm"}
MARKITDOWN_EXT = {"docx", "pptx", "html", "htm"}
PLAIN_EXT = {"md", "markdown", "txt", "xml", "yaml", "yml", "log", "ini", "cfg"}

# fonts that TeX, Word and LibreOffice use for mathematics (Computer Modern math italic/symbols/extension,
# Latin Modern Math, txfonts/newtx, AMS symbols, STIX, Cambria Math, Symbol, MathType, ...)
MATH_FONT = re.compile(
    r"cmmi|cmsy|cmex|cmmib|cmbsy|msam|msbm|math|symbol|stix|txmi|txsy|txex|mtmi|mtsy|mtex|newtxmi|eufm|rsfs|euler",
    re.I)
MATH_CHAR = re.compile("[∑∏∫∬∮√∂∇∞∈∉⊂⊆∪∩≤≥≠≈≡∼≪≫±×÷∝⇒⇔∀∃∧∨αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩϵϕϑ]")

SQL_WORDS = set(
    "select from where group order by index table key limit values default check primary references "
    "transaction to in is as and or not null like join on union all case when then else end desc asc "
    "having into set update delete insert create drop alter add column distinct exists between cross "
    "natural left right inner outer using offset pragma view trigger rank rowid".split()
)


# ---------------------------------------------------------------- chunking

HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
SLIDE = re.compile(r"^<!--\s*Slide number:\s*(\d+)\s*-->")


def split_sections(text, first_loc=""):
    """Split markdown into sections at headings (and pptx slide markers).

    Returns a list of (loc, heading_path_list, body).  loc is the slide, else the deepest
    heading, else first_loc.
    """
    out, stack, cur = [], [], []
    slide = ""

    def flush():
        body = "\n".join(cur).strip()
        cur.clear()
        if body:
            loc = slide or (stack[-1][1] if stack else first_loc)
            out.append((loc, [t for _, t in stack], body))

    for line in text.splitlines():
        m = SLIDE.match(line)
        if m:
            flush()
            slide = "slide " + m.group(1)
            stack.clear()
            continue
        h = HEADING.match(line)
        if h:
            flush()
            level = len(h.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, h.group(2).strip()))
            continue
        cur.append(line)
    flush()
    return out


def blocks_of(body):
    """Break a section body into blocks: (is_table, text).  Paragraphs split on blank lines."""
    out, cur, cur_table = [], [], False

    def flush():
        if cur:
            out.append((cur_table, "\n".join(cur)))
            cur.clear()

    for line in body.splitlines():
        if not line.strip():
            flush()
            continue
        is_table = line.lstrip().startswith("|")
        if cur and is_table != cur_table:
            flush()
        cur_table = is_table
        cur.append(line)
    flush()
    return out


def hard_split(text, target):
    """Split a long paragraph or line at sentence ends, then at the target length."""
    pieces = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        while len(sent) > target:
            cut = sent.rfind(" ", 0, target)
            cut = cut if cut > target // 2 else target
            pieces.append(sent[:cut])
            sent = sent[cut:].lstrip()
        if sent:
            pieces.append(sent)
    return pieces


def split_text(text, target):
    """Pack the lines (or sentences, for very long lines) of an oversized paragraph."""
    pieces = []
    for line in text.split("\n"):
        pieces.extend([line] if len(line) <= target else hard_split(line, target))
    out, cur, n = [], [], 0
    for p in pieces:
        if cur and n + len(p) + 1 > target:
            out.append("\n".join(cur))
            cur, n = [], 0
        cur.append(p)
        n += len(p) + 1
    if cur:
        out.append("\n".join(cur))
    return out


def split_table(text, target):
    """Split a markdown table by rows, repeating the header (first two lines) on each part."""
    lines = text.split("\n")
    has_header = len(lines) > 2 and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[1])
    header = lines[:2] if has_header else []
    rows = lines[2:] if has_header else lines
    out, cur = [], []
    size = sum(len(h) + 1 for h in header)
    for row in rows:
        if cur and size + len(row) + 1 > target:
            out.append("\n".join(header + cur))
            cur, size = [], sum(len(h) + 1 for h in header)
        cur.append(row)
        size += len(row) + 1
    if cur:
        out.append("\n".join(header + cur))
    return out


def pack(blocks, target=TARGET):
    """Group blocks into chunks of about `target` characters.

    A table is never cut if it fits in 2x target (it then gets a chunk of its own when it is
    longer than the room left); longer tables are split by rows.
    """
    chunks, cur, n = [], [], 0

    def flush():
        nonlocal n
        if cur:
            chunks.append("\n\n".join(cur))
            cur.clear()
            n = 0

    for is_table, text in blocks:
        if is_table and len(text) > 2 * target:
            flush()
            chunks.extend(split_table(text, target))
        elif not is_table and len(text) > target:
            flush()
            chunks.extend(split_text(text, target))
        else:
            if cur and n + len(text) > target:
                flush()
            cur.append(text)
            n += len(text) + 2
    flush()
    return chunks


def chunk_markdown(text, target=TARGET, loc=""):
    """Markdown -> list of (loc, heading_path_list, kind, body)."""
    out = []
    for sec_loc, path, body in split_sections(text, loc):
        for piece in pack(blocks_of(body), target):
            lines = [ln for ln in piece.split("\n") if ln.strip()]
            kind = "table" if lines and all(ln.lstrip().startswith("|") for ln in lines) else "text"
            out.append((sec_loc, path, kind, piece))
    return out


# ---------------------------------------------------------------- context and progress

class Ctx:
    """Everything one ingest run shares."""

    def __init__(self, conn, db_path, work, max_images):
        self.conn = conn
        self.media = os.path.join(os.path.dirname(os.path.abspath(db_path)), "media")
        self.work = work
        self.max_images = max_images
        self.seen_sha = {}   # sha1 -> id of the images row that first held it (None if that was skipped)
        self.queued = 0
        self.p = dict(files_done=0, files_total=0, chunks=0, images_pending=0, images_done=0,
                      images_skipped=0, images_failed=0, math_pages=0, math_cost_usd=0.0, cost_usd=0.0)
        self.t0 = time.time()
        self.last_emit = 0.0
        self.table_names = set()
        self.titles = {}  # file_id -> document title, added to every chunk prefix
        self.embedded = 0  # value of p["chunks"] when vectors were last brought up to date
        self.embed_s = 0.0  # wall time spent embedding (includes the vector inserts)

    def embed(self, at_least=embed.BATCH):
        """Give every chunk added so far a vector, once `at_least` new ones are waiting."""
        if self.p["chunks"] - self.embedded < at_least:
            return
        t = time.perf_counter()
        store.embed_pending(self.conn)
        self.conn.commit()
        self.embed_s += time.perf_counter() - t
        self.embedded = self.p["chunks"]

    def emit(self, phase, out=None, force=True, **extra):
        now = time.time()
        if not force and now - self.last_emit < 1.0:
            return
        self.last_emit = now
        event = dict(phase=phase, **self.p, **extra)
        event["cost_usd"] = round(event["cost_usd"], 6)
        event["math_cost_usd"] = round(event["math_cost_usd"], 6)
        event["elapsed_s"] = round(now - self.t0, 1)
        store.set_progress(self.conn, event)
        print(json.dumps(event), file=out or sys.stdout, flush=True)


def guess_title(md):
    """The document's subject: its first heading, else its first short plain line.

    Every chunk of the file carries it, so a chunk deep inside a document (a table
    under "2. Operating summary") still names what the document is about. Measured
    on the Pi scale set: without it, 0/5 docx answer chunks were found by search.
    """
    # The first line that is a heading or a short plain line wins. A docx Title style
    # comes through MarkItDown as plain text above the first "#" heading, so preferring
    # "#" headings picked "1. Overview" instead of "Rupoen Hub: site operating report".
    for l in (l.strip() for l in md[:4000].splitlines()):
        if l.startswith("#"):
            return l.lstrip("#").strip()[:120]
        if l and not l.startswith(("|", "-", "*", "!", "<")) and 3 <= len(l) <= 120:
            return l
    return ""


def add_text(ctx, file_id, name, md, loc=""):
    """Chunk markdown and store the pieces, each prefixed with '<file> > <title> > <heading path>'."""
    if file_id not in ctx.titles:
        ctx.titles[file_id] = guess_title(md)
    title = ctx.titles[file_id]
    n = 0
    for sec_loc, path, kind, body in chunk_markdown(md, TARGET, loc):
        parts = ([sec_loc] if sec_loc and sec_loc not in path else []) + path
        if title and not (path and path[0] == title):
            parts = [title] + parts
        label = " › ".join(parts)
        heading = " › ".join(path) or sec_loc
        text = "%s › %s\n%s" % (name, label, body) if label else "%s\n%s" % (name, body)
        store.add_chunk(ctx.conn, file_id, sec_loc, heading, kind, text)
        n += 1
    ctx.p["chunks"] += n
    return n


# ---------------------------------------------------------------- images

def queue_image(ctx, file_id, loc, data, kind="caption"):
    """Check an image and, if it is worth captioning, save it under media/ and queue it.

    kind is "caption" (describe the picture) or "math" (transcribe the page's equations).
    Returns "pending" or "skipped".
    """
    from PIL import Image

    sha = hashlib.sha1(data).hexdigest()
    status, reason, rel, dup_of = "skipped", None, None, None
    if sha in ctx.seen_sha:
        reason, dup_of = "duplicate image", ctx.seen_sha[sha]
    else:
        ctx.seen_sha[sha] = None
        try:
            im = Image.open(io.BytesIO(data))
            w, h = im.size
            fmt = im.format
        except Exception:
            reason = "unreadable or unsupported image format"
        else:
            if min(w, h) < MIN_IMAGE_SIDE:
                reason = "smaller than %d px" % MIN_IMAGE_SIDE
            elif ctx.queued >= ctx.max_images:
                reason = "over the --max-images limit"
            else:
                data, ext = prepare_image(im, data, fmt)
                os.makedirs(ctx.media, exist_ok=True)
                rel = "media/%s.%s" % (sha[:16], ext)
                with open(os.path.join(ctx.media, "%s.%s" % (sha[:16], ext)), "wb") as f:
                    f.write(data)
                status = "pending"
                ctx.queued += 1
    cur = ctx.conn.execute(
        "INSERT INTO images(file_id, loc, path, sha1, status, reason, dup_of, kind) VALUES (?,?,?,?,?,?,?,?)",
        (file_id, loc, rel, sha, status, reason, dup_of, kind),
    )
    if status == "pending":
        ctx.seen_sha[sha] = cur.lastrowid
    ctx.conn.execute("UPDATE files SET n_images = n_images + 1 WHERE id=?", (file_id,))
    ctx.p["images_pending" if status == "pending" else "images_skipped"] += 1
    if status == "pending" and kind == "math":
        ctx.p["math_pages"] += 1
    return status


def prepare_image(im, data, fmt):
    """Return (bytes, extension) in a format the model accepts, shrinking huge images."""
    ext = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp", "GIF": "gif"}.get(fmt)
    big = max(im.size) > MAX_IMAGE_SIDE
    if ext and not big:
        return data, ext
    if big:
        im = im.copy()
        im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    has_alpha = im.mode in ("RGBA", "LA", "P")
    buf = io.BytesIO()
    if big and not has_alpha:
        im.convert("RGB").save(buf, "JPEG", quality=85)
        return buf.getvalue(), "jpg"
    im.convert("RGBA" if has_alpha else "RGB").save(buf, "PNG")
    return buf.getvalue(), "png"


def embedded_images(path, ext):
    """Yield (loc, bytes) for pictures inside a docx/pptx/xlsx container."""
    prefix = {"docx": "word/media/", "pptx": "ppt/media/", "xlsx": "xl/media/", "xlsm": "xl/media/"}[ext]
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        slide_of = {}
        if ext == "pptx":  # which slide uses which picture, from the slide relationship files
            for n in names:
                m = re.match(r"ppt/slides/_rels/slide(\d+)\.xml\.rels$", n)
                if m:
                    rels = z.read(n).decode("utf-8", "replace")
                    for target in re.findall(r'Target="\.\./media/([^"]+)"', rels):
                        slide_of.setdefault(target, int(m.group(1)))
        for n in names:
            if not n.startswith(prefix) or n.endswith("/"):
                continue
            base = n[len(prefix):]
            if ext == "pptx":
                if base not in slide_of:  # layout/master pictures (logos etc.), not slide content
                    continue
                loc = "slide %d" % slide_of[base]
            else:
                loc = "image " + base
            yield loc, z.read(n)


# ---------------------------------------------------------------- real tables from csv / xlsx

def sanitize(name, fallback):
    s = re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")
    if not s:
        return fallback
    if s[0].isdigit():
        s = "c_" + s
    return s + "_" if s in SQL_WORDS else s


def cell_kind(v):
    if isinstance(v, bool):
        return "TEXT"
    if isinstance(v, int):
        return "INTEGER"
    if isinstance(v, float):
        return "REAL"
    if isinstance(v, str):
        if re.fullmatch(r"-?(0|[1-9]\d*)", v):
            return "INTEGER"
        if re.fullmatch(r"-?\d*\.\d+", v):
            return "REAL"
    return "TEXT"


def column_type(values):
    kind = "INTEGER"
    for v in values:
        if v is None:
            continue
        k = cell_kind(v)
        if k == "TEXT":
            return "TEXT"
        if k == "REAL":
            kind = "REAL"
    return kind


def convert(v, typ):
    if v is None:
        return None
    if typ == "INTEGER":
        return int(v)
    if typ == "REAL":
        return float(v)
    if isinstance(v, (datetime.datetime, datetime.date, datetime.time)):
        return v.isoformat()
    return str(v)


def md_cell(v):
    return "" if v is None else str(v).replace("|", "\\|").replace("\n", " ")


def md_table(header, rows):
    lines = ["| " + " | ".join(md_cell(h) for h in header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(md_cell(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def column_values(cols, types, rows, max_list=40, top=12):
    """One line per text column listing its values (all if few, else the commonest).

    Big tables (tens of thousands of rows) are only partly written out as text, so
    the fact row is reached through SQL. Listing the values lets search find the table
    by an entity name and lets the model write WHERE site = '...' AND metric = '...'
    with the real spellings instead of guessing them.
    """
    lines = []
    for j, (c, t) in enumerate(zip(cols, types)):
        if t != "TEXT":
            continue
        counts = collections.Counter(str(r[j]).strip()[:60] for r in rows if r[j] is not None and str(r[j]).strip())
        if not counts or len(counts) > 50_000:
            continue
        if len(counts) <= max_list:
            vals = sorted(counts)
            lines.append("Column %s values (%d): %s" % (c, len(counts), "; ".join(vals)))
        else:
            vals = [v for v, _ in counts.most_common(top)]
            lines.append("Column %s has %d distinct values; most common: %s" % (c, len(counts), "; ".join(vals)))
    return "\n".join(lines)


def _last_filled(r):
    for i in range(len(r) - 1, -1, -1):
        if r[i] is not None and str(r[i]).strip() != "":
            return i + 1
    return 0


def load_table(ctx, file_id, name, stem, sheet, header, rows, formulas=None, text=True, loc=None, note=None):
    """Create a real SQL table from header + rows and register it.  Returns number of chunks.

    Every column that holds data is kept, also when its header cell is blank (it becomes colN).
    formulas: {column index: (formula, sheet row)} for columns that are empty in the file because
    their formulas were never calculated (see apply_formulas).  text=False: the rows are already in
    the searchable text (a table inside a document), so only the SQL table and its card are added."""
    width = max([_last_filled(header)] + [_last_filled(r) for r in rows]) if rows else 0
    if not width or not rows:
        return 0
    header = (list(header) + [None] * width)[:width]
    rows = [(list(r) + [None] * width)[:width] for r in rows]
    for r in rows:
        for i, v in enumerate(r):
            if isinstance(v, str):
                v = v.strip()
            r[i] = None if v == "" else v

    base = "t_" + sanitize(stem, "file") + ("_" + sanitize(sheet, "sheet") if sheet else "")
    table, i = base, 2
    while table in ctx.table_names:
        table, i = "%s_%d" % (base, i), i + 1
    ctx.table_names.add(table)

    cols, used = [], set()
    for j, h in enumerate(header):
        c = sanitize(h, "col%d" % (j + 1))
        while c in used:
            c += "_2"
        used.add(c)
        cols.append(c)
    types = [column_type(r[j] for r in rows) for j in range(width)]
    ctx.conn.execute('CREATE TABLE "%s" (%s)' % (
        table, ", ".join('"%s" %s' % (c, t) for c, t in zip(cols, types))))
    ctx.conn.executemany(
        'INSERT INTO "%s" VALUES (%s)' % (table, ",".join("?" * width)),
        ([convert(v, t) for v, t in zip(r, types)] for r in rows),
    )
    notes = [note] if note else []
    if formulas:
        notes, changed = apply_formulas(ctx.conn, table, cols, formulas)
        if changed:     # the computed values belong in the card and the text too
            rows = [list(r) for r in ctx.conn.execute('SELECT * FROM "%s" ORDER BY rowid' % table)]
            types = [column_type(r[j] for r in rows) if j in changed else t for j, t in enumerate(types)]
    columns = [{"name": c, "type": t, "header": None if h is None else str(h)}
               for c, t, h in zip(cols, types, header)]
    ctx.conn.execute(
        "INSERT INTO tables(name, file, sheet, columns_json, n_rows) VALUES (?,?,?,?,?)",
        (table, name, sheet or "", json.dumps(columns), len(rows)),
    )

    if loc is None:
        loc = "sheet " + sheet if sheet else ""
    card = "Table %s (from %s%s) has %d rows. Columns: %s.\n%s%s\nSample rows:\n%s" % (
        table, name, ", " + loc if loc else "", len(rows),
        ", ".join("%s %s" % (c, t) for c, t in zip(cols, types)),
        "".join(note + "\n" for note in notes),
        column_values(cols, types, rows),
        md_table(cols, rows[:3]))
    store.add_chunk(ctx.conn, file_id, loc, table, "schema", "%s › %s\n%s" % (name, loc or "table", card))
    ctx.p["chunks"] += 1
    n = 1
    if text:
        n += add_text(ctx, file_id, name, md_table(header, rows[:MAX_TEXT_ROWS]), loc)
    return n


# ---------------------------------------------------------------- spreadsheet formulas

_REF = re.compile(r"(?<![A-Za-z0-9_!$])\$?([A-Z]{1,3})\$?([0-9]+)(?![0-9(])")
_SAFE_FUNCS = {"ROUND", "ABS"}


def formula_sql(formula, row, cols):
    """(description, SQL expression or None) for one cell formula, e.g. '=K2+L2' on row 2 ->
    ('shelf_qty+stockroom_qty', '"shelf_qty"+"stockroom_qty"').

    Only arithmetic on cells of the same row (plus ROUND / ABS) becomes SQL.  Anything else (other
    rows, other sheets, ranges, IF, VLOOKUP, text) is only described, with the same-row cell
    references renamed to column names so the model can work it out itself."""
    from openpyxl.utils import column_index_from_string
    f = formula.lstrip("=")
    ok = "!" not in f and ":" not in f and '"' not in f
    funcs = set(re.findall(r"([A-Za-z_][A-Za-z0-9_.]*)\s*\(", f))
    if funcs - _SAFE_FUNCS:
        ok = False

    def col(m):
        j = column_index_from_string(m.group(1)) - 1
        return cols[j] if int(m.group(2)) == row and j < len(cols) else None

    refs = list(_REF.finditer(f))
    if any(col(m) is None for m in refs):
        ok = False
    described = _REF.sub(lambda m: col(m) or m.group(0), f)
    if not ok:
        return described, None
    expr = _REF.sub(lambda m: ('(1.0*"%s")' if "/" in f else '"%s"') % col(m), f)
    rest = re.sub(r'"[^"]*"|ROUND|ABS', "", expr)
    if re.search(r"[A-Za-z_;'\[\]]", rest):
        return described, None
    return described, expr


def apply_formulas(conn, table, cols, formulas):
    """Fill empty formula columns that are plain same-row arithmetic; describe the others.
    Returns (card notes, set of filled column indexes)."""
    notes, todo = [], []
    for j, (formula, row) in sorted(formulas.items()):
        described, expr = formula_sql(formula, row, cols)
        if expr:
            todo.append((j, expr))
            notes.append("Column %s was empty in the file (formula never calculated); computed at load as "
                         "%s = %s." % (cols[j], cols[j], described))
        else:
            notes.append("Column %s is empty in the file; its sheet formula is %s = %s (not computed: work it "
                         "out from the other columns)." % (cols[j], cols[j], described))
    changed = set()
    for _ in range(3):              # formulas may use other formula columns: a few passes settle them
        for j, expr in todo:
            try:
                conn.execute('UPDATE "%s" SET "%s" = %s' % (table, cols[j], expr))
                changed.add(j)
            except Exception:
                pass
    return notes, changed


def sheet_formulas(path, sheet, header_row, blank_cols):
    """{column index: (formula, sheet row)} for columns that are empty in calamine's cached values.
    header_row is 1-based.  openpyxl (slow) is only opened for sheets that have such columns."""
    try:
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=False)
        ws = wb[sheet]
    except Exception:
        return {}
    out = {}
    try:
        for i, r in enumerate(ws.iter_rows(min_row=header_row + 1, max_row=header_row + 50, values_only=True)):
            for j in blank_cols:
                if j not in out and j < len(r) and isinstance(r[j], str) and r[j].startswith("="):
                    out[j] = (r[j], header_row + 1 + i)
            if len(out) == len(blank_cols):
                break
    finally:
        wb.close()
    return out


def pick_header(rows, look=10):
    """Index of the header row: the first of the top rows whose text labels fill most of the table's
    width.  Title and note rows above it ("Inventory Workbook", "Report date: ...") are not headers."""
    width = max(_last_filled(r) for r in rows[:200])
    for i, r in enumerate(rows[:look]):
        filled = [v for v in r[:width] if v is not None and str(v).strip() != ""]
        texts = [v for v in filled if isinstance(v, str)]
        if len(filled) >= 2 and len(filled) >= 0.6 * width and len(texts) >= 0.8 * len(filled):
            return i
    return 0


# ---------------------------------------------------------------- tables inside documents

_MD_RULE = re.compile(r"^\s*\|?\s*:?-{3,}")
_MD_SPLIT = re.compile(r"(?<!\\)\|")


def markdown_tables(md):
    """(label, header, rows) for each markdown table with 2+ data rows; label = nearest text line above."""
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|") and i + 1 < len(lines) and _MD_RULE.match(lines[i + 1]):
            j = i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1

            def split(line):
                return [c.strip().replace("\\|", "|") or None for c in _MD_SPLIT.split(line.strip().strip("|"))]

            header, rows = split(lines[i]), [split(l) for l in lines[i + 2:j]]
            while rows and not any(header):     # docx tables often come out with a blank header row
                header = rows.pop(0)
            label = ""
            for k in range(i - 1, max(-1, i - 6), -1):
                t = lines[k].strip().lstrip("#").strip()
                if t and not t.startswith("|"):
                    label = t[:60]
                    break
            if len(rows) >= 2:
                out.append((label, header, rows))
            i = j
        else:
            i += 1
    return out


def _number(v):
    if not isinstance(v, str):
        return v
    t = v.replace(",", "")
    if re.fullmatch(r"-?\d+", t):
        return int(t)
    if re.fullmatch(r"-?\d*\.\d+", t):
        return float(t)
    return v


_KEY_LINE = re.compile(r"^\s*[*_]{0,2}([A-Z][A-Za-z0-9 /&()'.-]{0,40}?)\s*:\s*[*_]{0,2}\s*(\S.*?)\s*$")
_SUB_PART = re.compile(r"^([A-Z][A-Za-z-]*(?: [a-z][A-Za-z-]*){0,2}) (\S.*)$")
RECORD_MIN_KEYS = 3     # "Key: value" lines that make a block a record
RECORD_MIN_COUNT = 5    # records with the same keys before they become a table


def record_tables(md):
    """Repeated 'Key: value' blocks in a document (staff profiles, branch sheets, product specs) as
    (label, header, rows).  Each record is a run of 3+ 'Key: value' lines under a title line; records
    that share most keys become one table: title, one column per key, plus a column for each
    'Label value' part after a ' · ' that most records have (e.g. 'Staff 9' -> store_profile staff)."""
    runs, title, cur = [], "", None
    for line in md.splitlines():
        s = line.strip()
        if not s:
            continue
        m = _KEY_LINE.match(s) if not s.startswith(("|", "#")) else None
        if m and not m.group(1).lower().startswith(("http", "note")):
            if cur is None:
                cur = {"_title": title}
                runs.append(cur)
            cur.setdefault(m.group(1).strip(), m.group(2).strip().strip("*_ ").strip())
        else:
            cur = None
            title = s.lstrip("#").strip().strip("*_ ")[:120]
    runs = [r for r in runs if len(r) - 1 >= RECORD_MIN_KEYS]
    groups = collections.defaultdict(list)
    for r in runs:
        groups[tuple(sorted(k for k in r if k != "_title"))].append(r)
    out = []
    for keys, recs in groups.items():
        if len(recs) < RECORD_MIN_COUNT:
            continue
        keys = [k for k in recs[0] if k != "_title"]          # document order
        subs = collections.OrderedDict()
        for k in keys:
            counts = collections.Counter()
            for r in recs:
                for part in r[k].split(" · ")[1:]:
                    sm = _SUB_PART.match(part.strip())
                    if sm:
                        counts[sm.group(1)] += 1
            subs[k] = [lab for lab, c in counts.items() if c >= 0.6 * len(recs)]
        header = ["record"]
        for k in keys:
            header.append(k)
            header += ["%s %s" % (k, lab) for lab in subs[k]]
        rows = []
        for r in recs:
            row = [r["_title"]]
            for k in keys:
                parts = [p.strip() for p in r[k].split(" · ")]
                row.append(r[k] if not subs[k] else parts[0])
                found = {}
                for part in parts[1:]:
                    sm = _SUB_PART.match(part)
                    if sm and sm.group(1) in subs[k]:
                        found.setdefault(sm.group(1), sm.group(2))
                row += [_number(found.get(lab)) for lab in subs[k]]
            rows.append(row)
        out.append(("records: " + ", ".join(keys[:3]), header, rows))
    return out


def load_markdown_tables(ctx, file_id, name, path, md):
    """Tables inside documents (docx, html, md) also become SQL tables, so counts and sums over them work.
    So do repeated 'Key: value' records (see record_tables)."""
    stem = os.path.splitext(os.path.basename(path))[0]
    for k, (label, header, rows) in enumerate(markdown_tables(md), 1):
        loc = "table %d%s" % (k, " (%s)" % label if label else "")
        load_table(ctx, file_id, name, stem, "table_%d" % k, header,
                   [[_number(v) for v in r] for r in rows], text=False, loc=loc)
    for k, (label, header, rows) in enumerate(record_tables(md), 1):
        load_table(ctx, file_id, name, stem, "records_%d" % k, header, rows, text=False,
                   loc="%d %s" % (len(rows), label))


def read_csv_rows(path):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            with open(path, newline="", encoding=enc) as f:
                sample = f.read(4096)
                f.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                except csv.Error:
                    dialect = csv.excel
                rows = []
                for r in csv.reader(f, dialect):
                    if any(c.strip() for c in r):
                        rows.append(r)
                    if len(rows) > MAX_TABLE_ROWS:
                        break
                return rows
        except UnicodeDecodeError:
            continue
    return []


def ingest_csv(ctx, file_id, name, path):
    csv.field_size_limit(10_000_000)
    rows = read_csv_rows(path)
    if not rows:
        return 0
    header = [c.strip() or None for c in rows[0]]
    return load_table(ctx, file_id, name, os.path.splitext(os.path.basename(path))[0], "", header, rows[1:])


def ingest_xlsx(ctx, file_id, name, path):
    # python-calamine (Rust) instead of openpyxl: on the Pi 4 it read a 19,050-row
    # workbook in 0.5 s versus 10.4 s, and xlsx was 55% of all ingest time.
    from python_calamine import CalamineWorkbook

    n = 0
    note = None
    stale = uncalculated_formulas(path)
    if stale:
        # Formula cells saved without results (written by a script, never opened in Excel): every
        # summary, lookup and status column would read as empty.  LibreOffice recalculates the whole
        # workbook; TODAY() becomes the load date, so the tables say which day the values are for.
        fresh = soffice_convert(ctx, path, "xlsx")
        if fresh:
            note = ("Note: %d formula cells in this workbook were never calculated in the file; their values "
                    "were computed at load time on %s (TODAY() = that date)." % (stale, datetime.date.today().isoformat()))
            ctx.p["recalculated"] = ctx.p.get("recalculated", 0) + 1
    wb = CalamineWorkbook.from_path(fresh if stale and fresh else path)
    stem = os.path.splitext(os.path.basename(path))[0]
    for sheet in wb.sheet_names:
        rows, numbers = [], []
        for i, r in enumerate(wb.get_sheet_by_name(sheet).to_python(skip_empty_area=False)):
            # calamine returns "" for empty cells and floats for whole numbers
            r = [None if v == "" else (int(v) if isinstance(v, float) and v.is_integer() else v) for v in r]
            if any(v is not None and str(v).strip() != "" for v in r):
                rows.append(r)
                numbers.append(i + 1)           # 1-based sheet row, for formula lookups
            if len(rows) > MAX_TABLE_ROWS:
                break
        if not rows:
            continue
        h = pick_header(rows)
        if h:   # title and note lines above the header: searchable text, not table rows
            above = "\n".join(" ".join(str(v) for v in r if v is not None and str(v).strip()) for r in rows[:h])
            n += add_text(ctx, file_id, name, above, "sheet " + sheet)
        header = [None if v is None else str(v).strip() or None for v in rows[h]]
        data = rows[h + 1:]
        blank = [j for j, v in enumerate(header) if v and data and all(j >= len(r) or r[j] is None for r in data)]
        formulas = sheet_formulas(path, sheet, numbers[h], blank) if blank else {}
        n += load_table(ctx, file_id, name, stem, sheet, header, data, formulas=formulas, note=note)
    return n


_CELL = re.compile(rb"<c\b[^>]*?(?:/>|>(.*?)</c>)", re.S)


def uncalculated_formulas(path):
    """Number of formula cells stored without a computed value (0 when the file cannot be read)."""
    n = 0
    try:
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.filename.startswith("xl/worksheets/") and info.filename.endswith(".xml"):
                    for m in _CELL.finditer(z.read(info)):
                        inner = m.group(1) or b""
                        if b"<f" in inner and not re.search(rb"<v>[^<]", inner):
                            n += 1
    except (zipfile.BadZipFile, OSError, KeyError):
        return 0
    return n


# ---------------------------------------------------------------- documents

_markitdown = None


def to_markdown(path, work=None):
    """docx/pptx/html -> markdown.  Equations are lifted out first (docqa.mathconv) and put back as LaTeX."""
    global _markitdown
    if _markitdown is None:
        from markitdown import MarkItDown
        _markitdown = MarkItDown()
    ext = os.path.splitext(path)[1].lower()
    if ext in (".docx", ".html", ".htm"):
        protect = mathconv.protect_docx if ext == ".docx" else mathconv.protect_html
        scratch = tempfile.mkdtemp(dir=work)
        try:
            path, eqs = protect(path, scratch)
            text = _markitdown.convert(path).text_content
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        text = mathconv.restore(text, eqs)
    else:
        text = mathconv.unescape_math(_markitdown.convert(path).text_content)
    return re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # picture links: the pictures are handled separately


def read_text(path):
    raw = open(path, "rb").read()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def json_to_text(raw):
    """Readable text for a json file: one line per list item, so chunks cut at item boundaries."""
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    dump = lambda v: json.dumps(v, ensure_ascii=False)
    lines = []
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list):
                lines.append("%s (%d items):" % (k, len(v)))
                lines.extend(dump(x) for x in v)
            else:
                lines.append("%s: %s" % (k, dump(v)))
    elif isinstance(data, list):
        lines.extend(dump(x) for x in data)
    else:
        lines.append(dump(data))
    return "\n".join(lines)


def ingest_pdf(ctx, file_id, name, path):
    import pymupdf

    n = 0
    doc = pymupdf.open(path)
    try:
        if doc.needs_pass:
            raise ValueError("PDF is password protected")
        figure_pages, math_pages, diagram_pages = [], [], []
        for page in doc:
            loc = "p.%d" % (page.number + 1)
            text = pdf_page_text(page)
            n += add_text(ctx, file_id, name, text, loc)
            plain_text = page.get_text()
            plain = len(plain_text.strip())
            area = abs(page.rect.width * page.rect.height) or 1.0
            covered = 0.0
            for info in page.get_image_info():
                covered += pymupdf.Rect(info["bbox"]).intersect(page.rect).get_area()
            if plain < 50 or covered / area > 0.15:  # scanned page, or a page with figures
                figure_pages.append(page.number)
            share = pdf_math_share(page, plain_text)
            if share:
                math_pages.append((share, page.number))
            elif len(diagram_pages) < MAX_DIAGRAM_PAGES and pdf_is_diagram(page):
                diagram_pages.append(page.number)
        # the pages with the most math come first when there are more than the cap
        math_keep = {num for _, num in sorted(math_pages, reverse=True)[:MAX_MATH_PAGES]}
        diagram_keep = set(diagram_pages) - math_keep
        for num in sorted(math_keep | diagram_keep | set(figure_pages)):
            png = doc[num].get_pixmap(dpi=PDF_DPI).tobytes("png")
            kind = "math" if num in math_keep else "diagram" if num in diagram_keep else "caption"
            queue_image(ctx, file_id, "p.%d" % (num + 1), png, kind)
    finally:
        doc.close()
    return n


def pdf_is_diagram(page):
    """True for a page drawn mostly as boxes, lines and arrows (org chart, flowchart, network).

    Its text comes out of the PDF as a list of scattered labels with no links between them, so the
    page is rendered and described by the vision model.  Tables draw lines too: a page whose
    detected tables cover half of it or more is not a diagram (its text reads fine)."""
    import pymupdf

    segments = sum(1 for d in page.get_drawings() for item in d["items"] if item[0] in ("l", "c"))
    if segments < DIAGRAM_MIN_SEGMENTS:
        return False
    try:
        tables = page.find_tables().tables
    except Exception:
        tables = []
    area = page.rect.get_area() or 1.0
    return sum(pymupdf.Rect(t.bbox).get_area() for t in tables) / area < 0.5


def pdf_math_share(page, plain_text=None):
    """0 for an ordinary page; else the share of the page's characters that are mathematics.

    Math = characters set in a math font, or math symbols / Greek letters in any font.  A page counts
    when that share reaches MATH_MIN_SHARE and at least MATH_MIN_LINES lines are mostly math, so a
    page that only mentions a variable or two is not sent to the vision model.
    A page with no math font and almost no math symbols is rejected before the slower span scan.
    """
    import pymupdf

    if not any(MATH_FONT.search(f[3]) for f in page.get_fonts()):
        if len(MATH_CHAR.findall(page.get_text() if plain_text is None else plain_text)) < 4:
            return 0
    total = math = lines = 0
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:   # no image bytes: 30% faster
        for line in block.get("lines", ()):
            line_total = line_math = 0
            for span in line["spans"]:
                text = span["text"].strip()
                if not text:
                    continue
                line_total += len(text)
                line_math += len(text) if MATH_FONT.search(span["font"]) else len(MATH_CHAR.findall(text))
            total += line_total
            math += line_math
            if line_total >= 3 and line_math * 2 >= line_total:
                lines += 1
    if total and lines >= MATH_MIN_LINES and math / total >= MATH_MIN_SHARE:
        return math / total
    return 0


def pdf_page_text(page):
    """Page text in reading order, one paragraph per text block."""
    # PDF table detection (find_tables) was removed: it took ~1.9 s per page on the Pi 4.
    items = []
    for b in page.get_text("blocks"):
        if b[6] != 0:  # picture block
            continue
        words = " ".join(b[4].split())
        if words:
            items.append(words)
    return "\n\n".join(items)


def find_soffice():
    for cand in (shutil.which("soffice"), shutil.which("libreoffice"),
                 "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        if cand and os.path.exists(cand):
            return cand
    return None


def soffice_convert(ctx, path, target):
    """Convert (or, xlsx to xlsx, recalculate) one file with headless LibreOffice.  Returns the new
    path or None.  A profile folder of our own means a LibreOffice already open, or a stale lock
    from a crashed one, cannot block it."""
    soffice = find_soffice()
    if not soffice:
        return None
    outdir = tempfile.mkdtemp(dir=ctx.work)
    profile = "file://" + os.path.join(os.path.abspath(ctx.work), "lo_profile")
    try:
        subprocess.run([soffice, "-env:UserInstallation=" + profile, "--headless", "--convert-to", target,
                        "--outdir", outdir, path], capture_output=True, timeout=180, check=True)
    except (subprocess.SubprocessError, OSError):
        return None
    new = os.path.join(outdir, os.path.splitext(os.path.basename(path))[0] + "." + target)
    return new if os.path.exists(new) else None


def convert_old(ctx, path, ext):
    """Convert .doc/.ppt/.xls/.odt/.rtf/... to the modern format.  Returns the new path or None."""
    return soffice_convert(ctx, path, OLD_OFFICE[ext])


def parse_file(ctx, file_id, name, path):
    """Parse one file.  Returns (status, reason)."""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext in OLD_OFFICE:
        new = convert_old(ctx, path, ext)
        if not new:
            return "skipped", "old .%s format and LibreOffice (soffice) is not available or failed" % ext
        path, ext = new, OLD_OFFICE[ext]
    if ext in IMAGE_EXT:
        with open(path, "rb") as f:
            queue_image(ctx, file_id, "", f.read())
    elif ext == "pdf":
        ingest_pdf(ctx, file_id, name, path)
    elif ext == "csv":
        ingest_csv(ctx, file_id, name, path)
    elif ext in SHEET_EXT:
        ingest_xlsx(ctx, file_id, name, path)
        from docqa import fill
        fill.keep_original(os.path.dirname(ctx.media), file_id, path, ext)   # for the fill_sheet tool
        for loc, data in embedded_images(path, ext):
            queue_image(ctx, file_id, loc, data)
    elif ext in MARKITDOWN_EXT:
        md = to_markdown(path, ctx.work)
        add_text(ctx, file_id, name, md)
        load_markdown_tables(ctx, file_id, name, path, md)
        if ext in ("docx", "pptx"):
            for loc, data in embedded_images(path, ext):
                queue_image(ctx, file_id, loc, data)
    elif ext in PLAIN_EXT:
        text = read_text(path)
        add_text(ctx, file_id, name, text)
        if ext == "md":
            load_markdown_tables(ctx, file_id, name, path, text)
    elif ext == "json":
        add_text(ctx, file_id, name, json_to_text(read_text(path)))
    else:
        return "skipped", "unsupported file type .%s" % ext
    return "ingested", None


# ---------------------------------------------------------------- unpacking

def is_noise(fn):
    return fn.startswith(".") or fn.startswith("~$") or fn.lower() == "thumbs.db"


def unpack(src, work):
    """List every file as (path, name, status, reason).  Zips (also nested) are extracted into work."""
    entries = []

    def extract(zip_path, prefix, depth):
        dest = tempfile.mkdtemp(dir=work)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(dest)  # writes to disk member by member; also refuses paths outside dest
        walk(dest, prefix, depth)

    def walk(root, prefix, depth):
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not is_noise(d) and d != "__MACOSX")
            for fn in sorted(files):
                if is_noise(fn):
                    continue
                path = os.path.join(dirpath, fn)
                name = prefix + os.path.relpath(path, root).replace(os.sep, "/")
                if fn.lower().endswith(".zip"):
                    if depth >= MAX_ZIP_DEPTH:
                        entries.append((path, name, "skipped", "zip nested deeper than %d levels" % MAX_ZIP_DEPTH))
                        continue
                    try:
                        extract(path, name + "/", depth + 1)
                        entries.append((path, name, "unpacked", "contents listed as %s/..." % name))
                    except zipfile.BadZipFile:
                        entries.append((path, name, "error", "corrupt zip"))
                else:
                    entries.append((path, name, None, None))

    if os.path.isdir(src):
        walk(src, "", 0)
    else:
        extract(src, "", 0)
    return entries


# ---------------------------------------------------------------- the two phases

def phase_a(ctx, entries, out):
    ctx.p["files_total"] = len(entries)
    ctx.emit("A", out)
    for path, name, status, reason in entries:
        ext = os.path.splitext(name)[1].lower().lstrip(".")
        size = os.path.getsize(path)
        cur = ctx.conn.execute(
            "INSERT INTO files(name, ext, bytes, status, reason) VALUES (?,?,?,?,?)",
            (name, ext, size, status or "ingested", reason))
        file_id = cur.lastrowid
        if status is None:
            ctx.conn.execute("SAVEPOINT f")
            try:
                status, reason = parse_file(ctx, file_id, name, path)
            except Exception as e:  # one broken file must not stop the run
                ctx.conn.execute("ROLLBACK TO f")
                status, reason = "error", "%s: %s" % (type(e).__name__, str(e)[:200])
            ctx.conn.execute("RELEASE f")
            ctx.conn.execute("UPDATE files SET status=?, reason=? WHERE id=?", (status, reason, file_id))
        ctx.conn.execute(
            "UPDATE files SET n_chunks=(SELECT count(*) FROM chunks WHERE file_id=?) WHERE id=?",
            (file_id, file_id))
        ctx.conn.commit()
        ctx.p["files_done"] += 1
        ctx.embed()
        ctx.emit("A", out, force=False, file=name)
    ctx.embed(1)
    ctx.emit("A", out, file=None)


def chunk_body(name, loc, kind, text):
    """Searchable text of a caption or math chunk: '<file> › <loc> (image)' or '(math)', then the model's text."""
    tag = kind if kind in ("math", "diagram") else "image"
    return "%s › %s (%s)\n%s" % (name, loc, tag, text) if loc else "%s (%s)\n%s" % (name, tag, text)


def copy_to_duplicates(ctx, image_id, file_id, text, rel, kind="caption"):
    """The same picture in another file gets the same caption (no second API call)."""
    dups = ctx.conn.execute(
        "SELECT i.id, i.file_id, i.loc, f.name FROM images i JOIN files f ON f.id=i.file_id "
        "WHERE i.dup_of=? AND i.file_id != ?", (image_id, file_id)).fetchall()
    for dup_id, dup_file, loc, name in dups:
        cid = store.add_chunk(ctx.conn, dup_file, loc, loc, kind, chunk_body(name, loc, kind, text), rel)
        ctx.conn.execute("UPDATE images SET chunk_id=?, reason='duplicate image, caption shared' WHERE id=?",
                         (cid, dup_id))
        ctx.conn.execute("UPDATE files SET n_chunks = n_chunks + 1 WHERE id=?", (dup_file,))
        ctx.p["chunks"] += 1


def phase_b(ctx, model, concurrency, out):
    from docqa import vision

    rows = ctx.conn.execute(
        "SELECT i.id, i.file_id, i.loc, i.path, f.name, i.kind FROM images i JOIN files f ON f.id=i.file_id "
        "WHERE i.status='pending' ORDER BY i.id").fetchall()
    info = {r[0]: r for r in rows}
    base = os.path.dirname(ctx.media)
    ctx.emit("B", out)

    def on_done(image_id, text, cost, error):
        _, file_id, loc, rel, name, kind = info[image_id]
        ctx.p["images_pending"] -= 1
        ctx.p["cost_usd"] += cost
        if kind == "math":
            ctx.p["math_cost_usd"] += cost
        if error:
            ctx.p["images_failed"] += 1
            ctx.conn.execute("UPDATE images SET status='error', reason=? WHERE id=?", (error, image_id))
        else:
            ctx.p["images_done"] += 1
            body = chunk_body(name, loc, kind, text)
            cid = store.add_chunk(ctx.conn, file_id, loc, loc, kind, body, rel)
            ctx.p["chunks"] += 1
            ctx.conn.execute("UPDATE images SET status='done', cost_usd=?, chunk_id=? WHERE id=?",
                             (cost, cid, image_id))
            ctx.conn.execute("UPDATE files SET n_chunks = n_chunks + 1 WHERE id=?", (file_id,))
            copy_to_duplicates(ctx, image_id, file_id, text, rel, kind)
        ctx.conn.commit()
        ctx.embed(1)  # captions are few and searchable as soon as they land
        ctx.emit("B", out, force=False)

    items = [(r[0], os.path.join(base, r[3])) + ((r[5],) if r[5] in ("math", "diagram") else ()) for r in rows]
    asyncio.run(vision.caption_many(items, on_done, model=model, concurrency=concurrency))


def run(src, db_path, vision=True, model=None, concurrency=16, max_images=5000, out=None):
    """Ingest src (zip or folder) into a fresh db at db_path.  Returns the final progress dict."""
    for suffix in ("", "-wal", "-shm"):  # always start from an empty db
        if os.path.exists(db_path + suffix):
            os.remove(db_path + suffix)
    conn = store.open_db(db_path)
    work = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(db_path)), prefix=".ingest_")
    ctx = Ctx(conn, db_path, work, max_images)
    try:
        ctx.emit("unpack", out)
        entries = unpack(src, work)
        phase_a(ctx, entries, out)
        if vision and ctx.p["images_pending"]:
            phase_b(ctx, model, concurrency, out)
        ctx.emit("done", out)
        return dict(ctx.p, elapsed_s=round(time.time() - ctx.t0, 1), embed_s=round(ctx.embed_s, 1))
    finally:
        shutil.rmtree(work, ignore_errors=True)
        conn.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ingest a zip or folder of documents into one SQLite file.")
    ap.add_argument("source", help="zip file or folder")
    ap.add_argument("--db", default="data/docs.sqlite")
    ap.add_argument("--no-vision", action="store_true", help="skip phase B (image captions)")
    ap.add_argument("--vision-model", default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-images", type=int, default=5000)
    a = ap.parse_args(argv)
    run(a.source, a.db, vision=not a.no_vision, model=a.vision_model,
        concurrency=a.concurrency, max_images=a.max_images)


if __name__ == "__main__":
    main()

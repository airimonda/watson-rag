"""Write a filled-in copy of a loaded workbook: the fill_sheet tool.

A demo zip can hold a sheet that is meant to be filled in (a count sheet with an empty "Counted Qty"
column, a form with "Counted by: ______").  Answering on screen is not always enough; this module
writes the values into a copy of the original .xlsx and returns where to download it.

The copy is made by editing the sheet XML inside the zip, not by loading and saving the workbook
with openpyxl: openpyxl drops charts and some formatting, this keeps every byte it does not touch.
Formula cells are never overwritten.  The copy is flagged to recalculate when opened, so the
sheet's own formulas (variance, totals) fill themselves in from the new values.
"""
import html
import os
import re
import shutil
import zipfile

from docqa import ingest, store

ORIGINALS = "originals"            # <collection>/originals/<file id>.<ext>: workbooks kept at ingest
EXPORTS = os.path.join("media", "exports")   # served by /api/media/<collection>/exports/<name>
MAX_CELLS = 2000

_NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def keep_original(collection_dir, file_id, path, ext):
    """Called by ingest for every workbook: keep a copy so it can be filled in later."""
    folder = os.path.join(collection_dir, ORIGINALS)
    os.makedirs(folder, exist_ok=True)
    shutil.copyfile(path, os.path.join(folder, "%d.%s" % (file_id, ext)))


# ---------------------------------------------------------------- cell addresses

def col_letter(n):
    """1 -> A, 27 -> AA."""
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def col_number(letters):
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


_REF = re.compile(r"^([A-Z]{1,3})([0-9]{1,7})$")


def split_ref(ref):
    m = _REF.match(ref.strip().upper())
    if not m:
        raise ValueError("bad cell reference %r (use e.g. F4)" % ref)
    return m.group(1), int(m.group(2))


# ---------------------------------------------------------------- finding the target cells

def _norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def _same_header(cell, wanted):
    """A header cell matches the header text ("Counted Qty") or its SQL column name (counted_qty)."""
    return cell is not None and (_norm(cell) == _norm(wanted) or ingest.sanitize(cell, "") == str(wanted).strip().lower())


def _key(v):
    """Row keys match ignoring case, spacing and punctuation: "Camel Pack 20s" = "camel pack 20s"."""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return _norm(v) if v is not None else ""


def plan(rows, formulas, key_column=None, column=None, values=None, blanks=None, cells=None):
    """Work out which cells to write.  rows: the sheet's values (list of lists, row 1 first);
    formulas: set of "F4"-style refs that hold formulas.
    Returns (writes {ref: value}, notes [str]).  Raises ValueError for a request that cannot work."""
    writes, notes = {}, []
    if values:
        if not (key_column and column):
            raise ValueError("values needs key_column and column (header texts)")
        h = ingest.pick_header(rows) if rows else 0
        header = rows[h] if rows else []
        kj = next((j for j, v in enumerate(header) if _same_header(v, key_column)), None)
        cj = next((j for j, v in enumerate(header) if _same_header(v, column)), None)
        if kj is None or cj is None:
            raise ValueError("header %r or %r not found in row %d; headers are: %s" % (
                key_column, column, h + 1, ", ".join(str(v) for v in header if v is not None)))
        wanted = {_key(k): v for k, v in values.items()}
        found = set()
        for i in range(h + 1, len(rows)):
            r = rows[i]
            k = _key(r[kj]) if kj < len(r) else ""
            if k in wanted:
                ref = "%s%d" % (col_letter(cj + 1), i + 1)
                if ref in formulas:
                    notes.append("%s holds a formula; not overwritten" % ref)
                else:
                    writes[ref] = wanted[k]
                found.add(k)
        missing = [str(k) for k in values if _key(k) not in found]
        if missing:
            notes.append("NOT WRITTEN, no row with %s = %s (use the exact %s from the sheet)" % (
                key_column, ", ".join(missing[:10]), key_column))
    for label, value in (blanks or {}).items():
        done = False
        pat = re.compile(r"(%s\s*:?\s*)_{3,}" % re.escape(str(label).strip()), re.I)
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                ref = "%s%d" % (col_letter(j + 1), i + 1)
                if isinstance(v, str) and pat.search(v):          # "Counted by: ________" inside a cell
                    writes[ref] = pat.sub(lambda m: m.group(1) + str(value), writes.get(ref, v), count=1)
                    done = True
                elif isinstance(v, str) and _norm(v) == _norm(label) and (j + 1 >= len(r) or r[j + 1] in (None, "")):
                    writes["%s%d" % (col_letter(j + 2), i + 1)] = value     # label cell, empty cell to its right
                    done = True
                if done:
                    break
            if done:
                break
        if not done:
            notes.append("no blank labelled %r found" % label)
    for ref, value in (cells or {}).items():
        letters, num = split_ref(ref)
        ref = "%s%d" % (letters, num)
        if ref in formulas:
            notes.append("%s holds a formula; not overwritten" % ref)
        else:
            writes[ref] = value
    if len(writes) > MAX_CELLS:
        raise ValueError("too many cells (%d > %d)" % (len(writes), MAX_CELLS))
    return writes, notes


# ---------------------------------------------------------------- editing the sheet XML

def sheet_xml_path(z, sheet):
    """Path inside the zip of the worksheet named `sheet` (case-insensitive)."""
    wb = z.read("xl/workbook.xml").decode("utf-8")
    rels = z.read("xl/_rels/workbook.xml.rels").decode("utf-8")
    targets = {}
    for m in re.finditer(r"<Relationship\b[^>]*>", rels):
        tag = m.group(0)
        rid, target = re.search(r'\bId="([^"]+)"', tag), re.search(r'\bTarget="([^"]+)"', tag)
        if rid and target:
            targets[rid.group(1)] = target.group(1)
    names = []
    for m in re.finditer(r"<sheet\b[^>]*/?>", wb):
        tag = m.group(0)
        name = html.unescape(re.search(r'\bname="([^"]*)"', tag).group(1))
        rid = re.search(r'\br:id="([^"]+)"|\bid="([^"]+)"', tag)
        rid = rid.group(1) or rid.group(2)
        names.append(name)
        if name.strip().lower() == str(sheet).strip().lower():
            t = targets[rid].lstrip("/")
            return t if t.startswith("xl/") else "xl/" + t
    raise ValueError("no sheet %r; sheets are: %s" % (sheet, ", ".join(names)))


def _cell_xml(ref, value, style):
    s = ' s="%s"' % style if style else ""
    if isinstance(value, bool):
        return '<c r="%s"%s t="b"><v>%d</v></c>' % (ref, s, value)
    if isinstance(value, (int, float)):
        return '<c r="%s"%s><v>%s</v></c>' % (ref, s, repr(value) if isinstance(value, float) else value)
    text = html.escape(str(value), quote=False)
    return '<c r="%s"%s t="inlineStr"><is><t xml:space="preserve">%s</t></is></c>' % (ref, s, text)


_ROW = re.compile(r'<row\b[^>]*\br="(\d+)"[^>]*?(?:/>|>.*?</row>)', re.S)
_CELL = re.compile(r'<c\b[^>]*\br="([A-Z]+)(\d+)"[^>]*?(?:/>|>.*?</c>)', re.S)


def patch_sheet(xml, writes):
    """Return the sheet XML with every {ref: value} written (cells and rows created in order)."""
    by_row = {}
    for ref, value in writes.items():
        letters, num = split_ref(ref)
        by_row.setdefault(num, {})[letters] = value

    def fix_row(row_xml, num, cols):
        if row_xml.endswith("/>"):
            row_xml = row_xml[:-2] + "></row>"
        for letters, value in sorted(cols.items(), key=lambda kv: col_number(kv[0])):
            ref = "%s%d" % (letters, num)
            target = col_number(letters)
            done = False
            for m in _CELL.finditer(row_xml):
                c = col_number(m.group(1))
                if c == target:
                    style = re.search(r'\bs="(\d+)"', m.group(0)[:m.group(0).find(">")])
                    row_xml = row_xml[:m.start()] + _cell_xml(ref, value, style and style.group(1)) + row_xml[m.end():]
                    done = True
                    break
                if c > target:
                    row_xml = row_xml[:m.start()] + _cell_xml(ref, value, None) + row_xml[m.start():]
                    done = True
                    break
            if not done:
                end = row_xml.rfind("</row>")
                row_xml = row_xml[:end] + _cell_xml(ref, value, None) + row_xml[end:]
        return re.sub(r'\sspans="[^"]*"', "", row_xml, count=1)   # spans are optional; a stale one is not

    out, pos = [], 0
    rows_left = dict(by_row)
    for m in _ROW.finditer(xml):
        num = int(m.group(1))
        for n in sorted(k for k in rows_left if k < num):          # new rows before this one
            out.append(xml[pos:m.start()])
            pos = m.start()
            out.append(fix_row('<row r="%d"></row>' % n, n, rows_left.pop(n)))
        if num in rows_left:
            out.append(xml[pos:m.start()])
            out.append(fix_row(m.group(0), num, rows_left.pop(num)))
            pos = m.end()
    tail = xml[pos:]
    if rows_left:
        rest = "".join(fix_row('<row r="%d"></row>' % n, n, rows_left[n]) for n in sorted(rows_left))
        if "</sheetData>" in tail:
            i = tail.find("</sheetData>")
            tail = tail[:i] + rest + tail[i:]
        else:                                                      # <sheetData/>
            tail = tail.replace("<sheetData/>", "<sheetData>%s</sheetData>" % rest, 1)
    return "".join(out) + tail


def recalc_on_open(wb_xml):
    """Ask Excel / LibreOffice to recalculate every formula when the copy is opened."""
    if re.search(r"<calcPr\b", wb_xml):
        tag = re.search(r"<calcPr\b[^>]*?/?>", wb_xml).group(0)
        new = re.sub(r'\sfullCalcOnLoad="[^"]*"', "", tag)
        new = new[:-2].rstrip() + ' fullCalcOnLoad="1"/>' if new.endswith("/>") else new[:-1] + ' fullCalcOnLoad="1">'
        return wb_xml.replace(tag, new, 1)
    return wb_xml.replace("</workbook>", '<calcPr fullCalcOnLoad="1"/></workbook>', 1)


def write_copy(src, dst, sheet, writes):
    with zipfile.ZipFile(src) as zin:
        target = sheet_xml_path(zin, sheet)
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
            for info in zin.infolist():
                data = zin.read(info)
                if info.filename == target:
                    data = patch_sheet(data.decode("utf-8"), writes).encode("utf-8")
                elif info.filename == "xl/workbook.xml":
                    data = recalc_on_open(data.decode("utf-8")).encode("utf-8")
                elif info.filename == "xl/calcChain.xml":
                    continue        # Excel rebuilds it; a stale chain can trigger a repair prompt
                zout.writestr(info, data)
    if "xl/calcChain.xml" in zipfile.ZipFile(src).namelist():
        _drop_calc_chain_refs(dst)


def _drop_calc_chain_refs(path):
    """calcChain.xml was left out: remove its content-type override and relationship too."""
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info)
            if info.filename == "[Content_Types].xml":
                data = re.sub(rb'<Override\b[^>]*calcChain[^>]*/>', b"", data)
            elif info.filename == "xl/_rels/workbook.xml.rels":
                data = re.sub(rb'<Relationship\b[^>]*calcChain[^>]*/>', b"", data)
            zout.writestr(info, data)
    os.replace(tmp, path)


# ---------------------------------------------------------------- the tool

def read_sheet(path, sheet):
    """(rows of values, set of formula refs) for one sheet, through openpyxl (read only)."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=False)
    try:
        name = next((n for n in wb.sheetnames if n.strip().lower() == str(sheet).strip().lower()), None)
        if name is None:
            raise ValueError("no sheet %r; sheets are: %s" % (sheet, ", ".join(wb.sheetnames)))
        rows, formulas = [], set()
        for i, r in enumerate(wb[name].iter_rows(values_only=True), start=1):
            r = list(r)
            for j, v in enumerate(r):
                if isinstance(v, str) and v.startswith("="):
                    formulas.add("%s%d" % (col_letter(j + 1), i))
            rows.append(r)
        return rows, formulas
    finally:
        wb.close()


def _db_file(db):
    return db if isinstance(db, str) else store.db_path_of(db)


def find_workbook(db, name):
    """(file id, file name, original path) of the loaded workbook whose name best matches."""
    conn = store.connect_ro(db)
    try:
        rows = conn.execute("SELECT id, name, ext FROM files WHERE ext IN ('xlsx', 'xlsm', 'xls', 'ods')").fetchall()
    finally:
        conn.close()
    want = _norm(os.path.basename(str(name)))
    hits = [r for r in rows if _norm(os.path.basename(r[1])) == want] or \
           [r for r in rows if want and want in _norm(r[1])]
    if not hits:
        raise ValueError("no workbook matching %r; workbooks are: %s" % (name, ", ".join(r[1] for r in rows)))
    fid, fname, _ = hits[0]
    folder = os.path.join(os.path.dirname(os.path.abspath(_db_file(db))), ORIGINALS)
    for ext in ("xlsx", "xlsm"):
        p = os.path.join(folder, "%d.%s" % (fid, ext))
        if os.path.exists(p):
            return fid, fname, p
    raise ValueError("the original of %s was not kept (collection loaded before fill-in support); reload the zip" % fname)


def sql_values(db, query):
    """{key: value} from a SELECT whose first two columns are the row key and the value."""
    res = store.sql(db, str(query), max_rows=MAX_CELLS)
    if "error" in res:
        raise ValueError("values_sql: %s" % res["error"])
    if len(res["columns"]) < 2:
        raise ValueError("values_sql must return two columns: the row key and the value")
    return {r[0]: r[1] for r in res["rows"] if r[0] is not None}


def fill_sheet(db, args, fills=None):
    """The fill_sheet tool.  Returns the text given back to the model.

    fills: {workbook name: path of the copy written earlier in the same answer}.  A second call in one
    answer builds on the first copy instead of starting again from the original."""
    file, sheet = args.get("file"), args.get("sheet")
    if not file or not sheet:
        return "error: give file and sheet"
    try:
        fid, fname, src = find_workbook(db, file)
        chained = bool(fills is not None and fills.get(fname) and os.path.exists(fills[fname]))
        if chained:
            src = fills[fname]
        values = dict(sql_values(db, args["values_sql"])) if args.get("values_sql") else {}
        values.update(args.get("values") or {})          # values the user gave win over the query's
        rows, formulas = read_sheet(src, sheet)
        writes, notes = plan(rows, formulas, args.get("key_column"), args.get("column"),
                             values, args.get("blanks"), args.get("cells"))
        if not writes:
            return "nothing written. " + "; ".join(notes)
        collection_dir = os.path.dirname(os.path.abspath(_db_file(db)))
        out_dir = os.path.join(collection_dir, EXPORTS)
        os.makedirs(out_dir, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(os.path.basename(fname))[0])
        n = 1
        while os.path.exists(os.path.join(out_dir, "%s_filled_%d.xlsx" % (stem, n))):
            n += 1
        out_name = "%s_filled_%d.xlsx" % (stem, n)
        write_copy(src, os.path.join(out_dir, out_name), sheet, writes)
        if fills is not None:
            fills[fname] = os.path.join(out_dir, out_name)
    except (ValueError, KeyError, zipfile.BadZipFile, OSError) as e:
        return "error: %s" % e
    url = "/api/media/%s/exports/%s" % (os.path.basename(collection_dir), out_name)
    shown = ", ".join("%s=%s" % (k, v) for k, v in list(writes.items())[:12])
    return ("wrote %d cells into sheet %s of a copy of %s (%s%s). The copy recalculates its formulas when opened.%s "
            "Download link for SHOW: [%s](%s)%s" % (
                len(writes), sheet, fname, shown, ", ..." if len(writes) > 12 else "",
                " This copy also holds the earlier fills of this answer: show only this latest link." if chained else "",
                out_name, url,
                ("\nNotes: " + "; ".join(notes)) if notes else ""))

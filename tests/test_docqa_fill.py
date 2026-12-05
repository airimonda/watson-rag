"""fill_sheet: a filled-in copy of a loaded workbook keeps its formulas, charts and other cells.

Run: python tests/test_docqa_fill.py
"""
import contextlib
import io
import os
import sqlite3
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docqa import fill, ingest  # noqa: E402


def make_book(path):
    import openpyxl
    from openpyxl.chart import BarChart, Reference
    wb = openpyxl.Workbook()
    inv = wb.active
    inv.title = "Inventory"
    inv.append(["SKU", "Name", "Qty", "Cost"])
    for row in [("A-1", "Apple", 10, 2.5), ("B-2", "Bread", 4, 1.25), ("C-3", "Cola", 0, 3.0)]:
        inv.append(row)
    chart = BarChart()
    chart.add_data(Reference(inv, min_col=3, min_row=1, max_row=4), titles_from_data=True)
    inv.add_chart(chart, "F2")
    cc = wb.create_sheet("Cycle Count")
    cc.append(["Daily Cycle Count Sheet"])
    cc.append(["Count date: 2026-12-04 · Counted by: ____________ · Verified by: ____________"])
    cc.append(["SKU", "System Qty", "Counted Qty", "Variance", "Notes"])
    for i, sku in enumerate(["A-1", "B-2", "C-3"], start=4):
        cc.append([sku, "=VLOOKUP(A%d,Inventory!$A:$C,3,FALSE)" % i, None, '=IF(C%d="","",C%d-B%d)' % (i, i, i)])
    cc.append([])
    cc.append(["Supervisor", None])
    wb.save(path)


def test_plan_and_copy():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "shop.xlsx")
        make_book(src)
        rows, formulas = fill.read_sheet(src, "cycle count")
        assert "B4" in formulas and "D6" in formulas
        writes, notes = fill.plan(rows, formulas, key_column="sku", column="Counted Qty",
                                  values={"A-1": 9, "c-3": 1, "Z-9": 5},
                                  blanks={"Counted by": "Ana Cruz", "Supervisor": "Ben Lim"},
                                  cells={"B5": 99, "E4": "short one"})
        assert writes["C4"] == 9 and writes["C6"] == 1 and "C5" not in writes, writes
        assert writes["A2"].startswith("Count date: 2026-12-04 · Counted by: Ana Cruz · Verified by: ____"), writes["A2"]
        assert writes["B8"] == "Ben Lim" and writes["E4"] == "short one"
        assert "B5" not in writes and any("B5 holds a formula" in n for n in notes) and any("NOT WRITTEN" in n and "Z-9" in n for n in notes)

        dst = os.path.join(d, "out.xlsx")
        fill.write_copy(src, dst, "Cycle Count", writes)
        names = zipfile.ZipFile(dst).namelist()
        assert any(n.startswith("xl/charts/") for n in names), names        # the chart survives
        import openpyxl
        wb = openpyxl.load_workbook(dst)
        cc = wb["Cycle Count"]
        assert cc["C4"].value == 9 and cc["C6"].value == 1 and cc["C5"].value is None
        assert cc["B4"].value.startswith("=VLOOKUP") and cc["D4"].value.startswith("=IF(")      # formulas kept
        assert "Ana Cruz" in cc["A2"].value and cc["B8"].value == "Ben Lim" and cc["E4"].value == "short one"
        assert wb["Inventory"]["B3"].value == "Bread"                                         # other sheets untouched
        assert b'fullCalcOnLoad="1"' in zipfile.ZipFile(dst).read("xl/workbook.xml")
        if ingest.find_soffice():                       # the copy's own formulas fill in from the new counts
            ctx = type("C", (), {"work": d})()
            fresh = ingest.soffice_convert(ctx, dst, "xlsx")
            vals = openpyxl.load_workbook(fresh, data_only=True)["Cycle Count"]
            assert (vals["B4"].value, vals["D4"].value, vals["D6"].value) == (10, -1, 1), (
                vals["B4"].value, vals["D4"].value, vals["D6"].value)
            print("ok copy recalculates in LibreOffice")
    print("ok plan and copy")


def test_patch_creates_cells_and_rows_in_order():
    xml = ('<worksheet><sheetData><row r="1" spans="1:2"><c r="A1" t="s"><v>0</v></c><c r="C1" s="3"><v>5</v></c></row>'
           '<row r="4"><c r="B4"><v>1</v></c></row></sheetData></worksheet>')
    out = fill.patch_sheet(xml, {"B1": 7, "C1": "x&y", "A2": "new", "D4": 2.5})
    assert '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1"><v>7</v></c><c r="C1" s="3" t="inlineStr">' in out, out
    assert "x&amp;y" in out and '<row r="2"><c r="A2" t="inlineStr">' in out
    assert out.index('r="2"') < out.index('<row r="4"') and '<c r="D4"><v>2.5</v></c></row>' in out
    assert fill.col_letter(28) == "AB" and fill.col_number("AB") == 28
    assert fill._key("Dunkin' Ube 3s Pack") == fill._key("dunkin ube 3s pack") and fill._key(7.0) == "7"
    print("ok patch")


def test_tool_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        make_book(os.path.join(d, "shop.xlsx"))
        z = os.path.join(d, "docs.zip")
        with zipfile.ZipFile(z, "w") as zf:
            zf.write(os.path.join(d, "shop.xlsx"), "store/shop.xlsx")
        db = os.path.join(d, "coll", "docs.sqlite")
        with contextlib.redirect_stdout(io.StringIO()):
            ingest.run(z, db, vision=False)
        assert os.path.exists(os.path.join(d, "coll", "originals", "1.xlsx"))
        res = fill.fill_sheet(db, {"file": "shop.xlsx", "sheet": "Cycle Count", "key_column": "SKU",
                                   "column": "Counted Qty", "values": {"B-2": 3}})
        assert "wrote 1 cells" in res and "(/api/media/coll/exports/shop_filled_1.xlsx)" in res, res
        assert os.path.exists(os.path.join(d, "coll", "media", "exports", "shop_filled_1.xlsx"))
        res2 = fill.fill_sheet(db, {"file": "shop", "sheet": "Cycle Count", "blanks": {"Verified by": "Ben"}})
        assert "shop_filled_2.xlsx" in res2, res2
        assert fill.fill_sheet(db, {"file": "nope.xlsx", "sheet": "x"}).startswith("error: no workbook matching")
        assert "sheets are" in fill.fill_sheet(db, {"file": "shop.xlsx", "sheet": "Nope", "cells": {"A1": 1}})
        conn = sqlite3.connect(db)
        assert conn.execute("SELECT count(*) FROM files WHERE ext = 'xlsx'").fetchone()[0] == 1

        import openpyxl
        fills = {}                                        # two calls in one answer: the second builds on the first
        fill.fill_sheet(db, {"file": "shop.xlsx", "sheet": "Cycle Count", "key_column": "SKU",
                             "column": "Counted Qty", "values": {"A-1": 9}}, fills)
        r = fill.fill_sheet(db, {"file": "shop.xlsx", "sheet": "Cycle Count", "key_column": "SKU",
                                 "column": "Counted Qty", "values": {"b-2": 3}}, fills)
        cc = openpyxl.load_workbook(fills["store/shop.xlsx"])["Cycle Count"]
        assert (cc["C4"].value, cc["C5"].value) == (9, 3), (r, cc["C4"].value, cc["C5"].value)
        assert "earlier fills" in r, r
        r = fill.fill_sheet(db, {"file": "shop.xlsx", "sheet": "Cycle Count", "key_column": "SKU",   # a whole column
                                 "column": "Counted Qty", "values_sql": "SELECT sku, 7 FROM t_shop_cycle_count WHERE sku LIKE '%-%'",
                                 "values": {"C-3": 1}})
        assert "wrote 3 cells" in r, r
        path = os.path.join(d, "coll", "media", "exports", r.split("](")[0].rsplit("[", 1)[1])
        cc = openpyxl.load_workbook(path)["Cycle Count"]
        assert (cc["C4"].value, cc["C5"].value, cc["C6"].value) == (7, 7, 1)
        assert "values_sql" in fill.fill_sheet(db, {"file": "shop.xlsx", "sheet": "Cycle Count", "key_column": "SKU",
                                                    "column": "Counted Qty", "values_sql": "DELETE FROM files"})
    print("ok tool end to end")


if __name__ == "__main__":
    test_patch_creates_cells_and_rows_in_order()
    test_plan_and_copy()
    test_tool_end_to_end()
    print("ALL OK")

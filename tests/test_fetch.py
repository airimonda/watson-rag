"""docqa.fetch: link parsing and zip handling (no network)."""
import os
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from docqa import fetch  # noqa: E402


def test_describe():
    d = fetch.describe("https://github.com/airimonda/vcm-benchmark")
    assert d["kind"] == "github_repo" and d["repo"] == "vcm-benchmark" and d["ref"] is None and d["path"] == ""
    d = fetch.describe("https://github.com/o/r.git")
    assert d["kind"] == "github_repo" and d["repo"] == "r"
    d = fetch.describe("https://github.com/o/r/tree/main/docs/specs")
    assert d["ref"] == "main" and d["path"] == "docs/specs" and d["name"] == "r-specs"
    d = fetch.describe("https://github.com/o/r/blob/v1.2/report.pdf")
    assert d["kind"] == "github_file" and d["path"] == "report.pdf" and d["name"] == "report.pdf"
    assert fetch.describe("https://drive.google.com/file/d/1AbCdEfGhIjKlMn/view?usp=sharing")["id"] == "1AbCdEfGhIjKlMn"
    assert fetch.describe("https://drive.google.com/open?id=1AbCdEfGhIjKlMn")["kind"] == "drive_file"
    assert fetch.describe("https://drive.google.com/uc?export=download&id=1AbCdEfGhIjKlMn")["kind"] == "drive_file"
    d = fetch.describe("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOp?usp=sharing")
    assert d["kind"] == "drive_folder" and d["id"] == "1AbCdEfGhIjKlMnOp"
    d = fetch.describe("https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMn/edit#gid=0")
    assert d["kind"] == "google_doc" and d["doc"] == "spreadsheets"
    d = fetch.describe("https://example.com/files/corpus.zip?x=1")
    assert d["kind"] == "url" and d["name"] == "corpus.zip"
    for bad in ("", "github.com/o/r", "ftp://x/y", "https://github.com/o/r/blob/main"):
        try:
            fetch.describe(bad)
            raise AssertionError("expected FetchError for %r" % bad)
        except fetch.FetchError:
            pass


def test_subfolder_and_wrap():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "repo.zip")
        with zipfile.ZipFile(src, "w") as z:
            z.writestr("r-main/README.md", "hi")
            z.writestr("r-main/docs/a.md", "a")
            z.writestr("r-main/docs/sub/b.pdf", "b")
            z.writestr("r-main/docsx/c.md", "c")
        out = os.path.join(d, "out.zip")
        assert fetch._subfolder_zip(src, out, "docs") == 2
        assert sorted(zipfile.ZipFile(out).namelist()) == ["docs/a.md", "docs/sub/b.pdf"]
        whole = os.path.join(d, "whole.zip")
        assert fetch._subfolder_zip(src, whole, "") == 4 and "README.md" in zipfile.ZipFile(whole).namelist()
        try:
            fetch._subfolder_zip(src, os.path.join(d, "x.zip"), "nope")
            raise AssertionError("expected FetchError")
        except fetch.FetchError:
            pass
        f = os.path.join(d, "report.pdf")
        open(f, "w").write("pdf")
        w = os.path.join(d, "w.zip")
        assert fetch._wrap_or_keep(f, w) == 1 and zipfile.ZipFile(w).namelist() == ["report.pdf"]
        k = os.path.join(d, "k.zip")
        assert fetch._wrap_or_keep(src, k) == 4


if __name__ == "__main__":
    test_describe()
    test_subfolder_and_wrap()
    print("ALL OK")

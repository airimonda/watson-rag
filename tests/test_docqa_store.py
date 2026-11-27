"""docqa.store: schema, safe FTS queries, RRF fusion + per-file cap, read-only SQL.
Run: ./venv/bin/python tests/test_docqa_store.py"""
import os
import sqlite3
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from docqa import embed, store

embed.set_embedder(None)  # these tests are about BM25; test_docqa_vectors.py covers hybrid search


def make_db(chunks):
    """chunks: list of (file name, text, kind).  Returns the db path."""
    d = tempfile.mkdtemp()
    path = os.path.join(d, "docs.sqlite")
    conn = store.open_db(path)
    ids = {}
    for name, text, kind in chunks:
        if name not in ids:
            ids[name] = conn.execute("INSERT INTO files(name, status) VALUES (?, 'ingested')", (name,)).lastrowid
        store.add_chunk(conn, ids[name], "", "", kind, text)
    conn.commit()
    conn.close()
    return path


def test_schema():
    path = make_db([("a.txt", "hello world", "text")])
    conn = sqlite3.connect(path)
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    for t in ("files", "chunks", "chunks_fts", "images", "tables", "progress"):
        assert t in names, t
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    cols = [r[1] for r in conn.execute("PRAGMA table_info(chunks)")]
    assert cols[:6] == ["id", "file_id", "loc", "heading", "kind", "text"], cols
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE name='chunks_fts'").fetchone()[0]
    assert "porter unicode61" in sql
    print("ok schema")


def test_progress_roundtrip():
    path = make_db([("a.txt", "x", "text")])
    conn = store.open_db(path)
    store.set_progress(conn, {"phase": "A", "files_done": 3})
    store.set_progress(conn, {"phase": "B", "files_done": 4})
    conn.close()
    assert store.get_progress(path) == {"phase": "B", "files_done": 4}
    print("ok progress")


def test_fts_escaping():
    path = make_db([
        ("a.txt", 'The "net income" was 61.4 million: see NOT notes*', "text"),
        ("b.txt", "Probation lasts six months", "text"),
    ])
    odd = ['"', "'", "AND OR NOT NEAR", 'net:income', "*", "(((", "a*b", 'say "hi', "col:val -x +y ^z", "", "   ",
           "  ; DROP TABLE chunks; --", "NEAR(a b, 5)", "\\", "{} [] <>", "ünïcode ☃", "the of and"]
    for q in odd:
        r = store.search(path, [q])  # must not raise
        assert isinstance(r, list), q
    assert store.search(path, ['"net income" *'])[0]["file"] == "a.txt"
    assert store.search(path, ["probation: six months?"])[0]["file"] == "b.txt"
    assert store.search(path, ["61.4"])[0]["file"] == "a.txt"
    assert store.fts_query('alpha "beta" gamma:delta* alpha') == '"alpha" OR "beta" OR "gamma" OR "delta"'
    assert store.search(path, ["zzzzzz"]) == []
    assert store.search(path, ["month"])[0]["file"] == "b.txt"  # porter stemming: month = months
    print("ok fts escaping")


def test_rrf_and_per_file_cap():
    path = make_db([
        ("b.txt", "alpha alpha alpha alpha", "text"),      # best for query 1 only
        ("a.txt", "alpha beta beta beta beta", "text"),     # second for q1, best for q2
        ("c.txt", "gamma", "text"),
    ])
    r = store.search(path, ["alpha", "beta"])
    assert [x["file"] for x in r][:2] == ["a.txt", "b.txt"], r  # in both rankings beats best in one
    assert r[0]["score"] > r[1]["score"]
    assert set(r[0]) == {"chunk_id", "file", "loc", "kind", "text", "score", "image_path"}
    assert r[0]["image_path"] is None

    many = [("big.txt", "needle %d" % i, "text") for i in range(6)] + [("other.txt", "needle once", "text")]
    path = make_db(many)
    r = store.search(path, ["needle"], k=8, per_file=3)
    assert sum(x["file"] == "big.txt" for x in r) == 3 and any(x["file"] == "other.txt" for x in r), r
    r = store.search(path, ["needle"], k=2, per_file=3)
    assert len(r) == 2
    r = store.search(path, ["needle"], k=8, per_file=1)
    assert sorted(x["file"] for x in r) == ["big.txt", "other.txt"]
    print("ok rrf + per-file cap")


def test_image_path_and_speed():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "docs.sqlite")
    conn = store.open_db(path)
    fid = conn.execute("INSERT INTO files(name, status) VALUES ('pic.png','ingested')").lastrowid
    store.add_chunk(conn, fid, "", "", "caption", "pic.png (image) a red bicycle", "media/abc.png")
    fid2 = conn.execute("INSERT INTO files(name, status) VALUES ('big.txt','ingested')").lastrowid
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma".split()
    for i in range(4000):
        text = " ".join(words[(i + j) % len(words)] + str(i % 97) for j in range(120))
        store.add_chunk(conn, fid2, "", "", "text", text)
    conn.commit()
    conn.close()
    r = store.search(path, ["bicycle"])
    assert r[0]["image_path"] == os.path.join(os.path.realpath(d), "media/abc.png"), r[0]
    t = time.time()
    for _ in range(5):
        store.search(path, ["what is alpha5 and gamma7 sigma9?", "kappa12 theta3"])
    per = (time.time() - t) / 5
    assert per < 0.5, per  # generous on a laptop; the Pi target (100 ms) is checked on the Pi
    print("ok image path, search %.0f ms on 4000 chunks" % (per * 1000))


def test_sql_read_only():
    path = make_db([("a.txt", "hello", "text")])
    conn = store.open_db(path)
    conn.execute("CREATE TABLE t_x(a INTEGER, b TEXT)")
    conn.executemany("INSERT INTO t_x VALUES (?,?)", [(i, "r%d" % i) for i in range(100)])
    conn.commit()
    conn.close()

    r = store.sql(path, "SELECT count(*), sum(a) FROM t_x;")
    assert r == {"columns": ["count(*)", "sum(a)"], "rows": [[100, 4950]], "truncated": False}, r
    r = store.sql(path, "WITH c AS (SELECT a FROM t_x) SELECT * FROM c", max_rows=10)
    assert len(r["rows"]) == 10 and r["truncated"] is True and r["columns"] == ["a"], r
    r = store.sql(path, "  select name from files")
    assert r["rows"] == [["a.txt"]], r

    bad = [
        "INSERT INTO t_x VALUES (1, 'x')",
        "DROP TABLE t_x",
        "DELETE FROM t_x",
        "UPDATE t_x SET a = 1",
        "ATTACH DATABASE '/tmp/evil.sqlite' AS e",
        "PRAGMA journal_mode=DELETE",
        "SELECT 1; SELECT 2",
        "SELECT 1; DROP TABLE t_x",
        "WITH c AS (SELECT 1) DELETE FROM t_x",
        "CREATE TABLE z(a)",
        "VACUUM",
        "",
        "   ",
        "SELECT * FROM no_such_table",
        "SELEC 1",
    ]
    for q in bad:
        r = store.sql(path, q)
        assert "error" in r and "rows" not in r, (q, r)
    conn = sqlite3.connect(path)
    assert conn.execute("SELECT count(*) FROM t_x").fetchone()[0] == 100  # nothing was changed
    conn.close()
    assert not os.path.exists("/tmp/evil.sqlite")

    t = time.time()
    r = store.sql(path, "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r) SELECT count(*) FROM r",
                  timeout_s=0.3)
    assert "error" in r and time.time() - t < 3, r
    print("ok sql read-only")


def test_search_while_writing():
    """Another connection keeps writing (WAL); a reader still sees committed rows."""
    d = tempfile.mkdtemp()
    path = os.path.join(d, "docs.sqlite")
    w = store.open_db(path)
    fid = w.execute("INSERT INTO files(name, status) VALUES ('a.txt','ingested')").lastrowid
    store.add_chunk(w, fid, "", "", "text", "first committed chunk")
    w.commit()
    store.add_chunk(w, fid, "", "", "text", "second uncommitted chunk")  # not committed yet
    assert len(store.search(path, ["chunk"])) == 1
    w.commit()
    assert len(store.search(path, ["chunk"])) == 2
    w.close()
    print("ok search during writes")


if __name__ == "__main__":
    test_schema()
    test_progress_roundtrip()
    test_fts_escaping()
    test_rrf_and_per_file_cap()
    test_image_path_and_speed()
    test_sql_read_only()
    test_search_while_writing()
    print("ALL OK")

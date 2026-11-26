"""The one SQLite file behind Watson's document question answering.

Holds: files, text/table/caption/schema chunks (with an FTS5 BM25 index), the images
waiting for (or done with) captioning, real tables loaded from csv/xlsx, and a one-row
progress record a UI can poll.  Everything else (search, read-only SQL) is plain
functions over a path, so any process can call them.
"""
import json
import os
import re
import sqlite3
import time
from urllib.parse import quote

SCHEMA = """
CREATE TABLE IF NOT EXISTS files(
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE,          -- path inside the corpus, nested zips as "a.zip/b.txt"
    ext TEXT,
    bytes INTEGER,
    status TEXT,               -- ingested | skipped | error | unpacked
    reason TEXT,               -- why skipped / what went wrong
    n_chunks INTEGER DEFAULT 0,
    n_images INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY,
    file_id INTEGER,
    loc TEXT,                  -- "p.3", "slide 7", "sheet Sales", or a section heading
    heading TEXT,
    kind TEXT,                 -- text | table | caption | schema
    text TEXT,                 -- starts with "<file> > <heading path>" for retrieval
    image_path TEXT            -- captions only: path relative to the db folder
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS images(
    id INTEGER PRIMARY KEY,
    file_id INTEGER,
    loc TEXT,
    path TEXT,                 -- relative to the db folder, e.g. media/ab12.png
    sha1 TEXT,
    status TEXT,               -- pending | done | skipped | error
    reason TEXT,
    cost_usd REAL DEFAULT 0,
    chunk_id INTEGER,
    dup_of INTEGER             -- same bytes as this earlier images row
);
CREATE TABLE IF NOT EXISTS tables(
    name TEXT PRIMARY KEY,
    file TEXT,
    sheet TEXT,
    columns_json TEXT,
    n_rows INTEGER
);
CREATE TABLE IF NOT EXISTS progress(
    id INTEGER PRIMARY KEY CHECK (id = 1),
    json TEXT,
    updated REAL
);
"""


def open_db(path):
    """Open (creating if needed) the db for writing, in WAL mode so readers can search meanwhile."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    return conn


def connect_ro(path):
    """Read-only connection (SQLite enforces it, not just us)."""
    uri = "file:" + quote(os.path.abspath(path)) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def db_path_of(conn):
    return conn.execute("PRAGMA database_list").fetchone()[2]


def add_chunk(conn, file_id, loc, heading, kind, text, image_path=None):
    """Insert one chunk and index it.  Caller commits."""
    cur = conn.execute(
        "INSERT INTO chunks(file_id, loc, heading, kind, text, image_path) VALUES (?,?,?,?,?,?)",
        (file_id, loc, heading, kind, text, image_path),
    )
    conn.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?,?)", (cur.lastrowid, text))
    return cur.lastrowid


# ---------------------------------------------------------------- progress

def set_progress(conn, data):
    conn.execute(
        "INSERT INTO progress(id, json, updated) VALUES (1,?,?) "
        "ON CONFLICT(id) DO UPDATE SET json=excluded.json, updated=excluded.updated",
        (json.dumps(data), time.time()),
    )
    conn.commit()


def get_progress(db):
    conn = connect_ro(db)
    try:
        row = conn.execute("SELECT json FROM progress WHERE id=1").fetchone()
    finally:
        conn.close()
    return json.loads(row["json"]) if row else {}


# ---------------------------------------------------------------- search

# Words that carry no meaning for a document search.  Kept short on purpose.
STOPWORDS = set(
    "a an and are as at be been by did do does for from had has have how i in is it its of on or "
    "that the their there this to was were what when where which who whom whose why will with you "
    "your many much".split()
)


def fts_query(text, max_terms=40):
    """Turn free text into a safe FTS5 query: every term quoted, OR-ed together.

    Only letters and digits survive, so quotes, colons, asterisks, NEAR, parentheses and
    the like can never reach the FTS5 parser as syntax.  Returns "" if nothing is left.
    """
    words = re.findall(r"[^\W_]+", text.lower())
    terms = [w for w in words if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]
    if not terms:  # all stop words: better to search them than to return nothing
        terms = [w for w in words if len(w) > 1]
    seen, out = set(), []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append('"%s"' % t)
    return " OR ".join(out[:max_terms])


def search(db, queries, k=8, per_file=3, pool=50, rrf_k=60):
    """BM25 search with one or several query phrasings fused by reciprocal rank fusion.

    db: path or an open sqlite3 connection.  Returns a list of dicts
    {chunk_id, file, loc, kind, text, score, image_path}, best first, with at most
    `per_file` results from any one file.
    """
    if isinstance(queries, str):
        queries = [queries]
    own = not isinstance(db, sqlite3.Connection)
    conn = connect_ro(db) if own else db
    try:
        scores = {}
        for q in queries:
            match = fts_query(q)
            if not match:
                continue
            rows = conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY bm25(chunks_fts) LIMIT ?",
                (match, pool),
            ).fetchall()
            for rank, row in enumerate(rows):
                scores[row[0]] = scores.get(row[0], 0.0) + 1.0 / (rrf_k + rank + 1)
        if not scores:
            return []
        ids = sorted(scores, key=lambda i: -scores[i])  # stable: ties keep first-seen order
        marks = ",".join("?" * len(ids))
        meta = {
            r[0]: r
            for r in conn.execute(
                "SELECT c.id, f.name, c.loc, c.kind, c.text, c.image_path FROM chunks c "
                "JOIN files f ON f.id = c.file_id WHERE c.id IN (%s)" % marks,
                ids,
            )
        }
        base = os.path.dirname(db_path_of(conn))
        results, per = [], {}
        for cid in ids:
            _, file, loc, kind, text, image = meta[cid][:6]
            if per.get(file, 0) >= per_file:
                continue
            per[file] = per.get(file, 0) + 1
            results.append({
                "chunk_id": cid,
                "file": file,
                "loc": loc,
                "kind": kind,
                "text": text,
                "score": round(scores[cid], 6),
                "image_path": os.path.join(base, image) if image else None,
            })
            if len(results) >= k:
                break
        return results
    finally:
        if own:
            conn.close()


# ---------------------------------------------------------------- read-only SQL

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def _authorizer(action, *_):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _plain(value):
    if isinstance(value, bytes):
        return "<%d bytes>" % len(value)
    return value


def sql(db, query, max_rows=50, timeout_s=5.0):
    """Run one SELECT/WITH statement read-only.  Returns {columns, rows, truncated} or {error}.

    Three layers: the file is opened mode=ro, an authorizer refuses anything that is not a
    read, and the text must start with SELECT or WITH and hold a single statement.
    """
    q = (query or "").strip().rstrip(";").strip()
    if not re.match(r"(?is)^(select|with)\b", q):
        return {"error": "only a single SELECT or WITH statement is allowed"}
    try:
        conn = connect_ro(db)
    except sqlite3.Error as e:
        return {"error": "cannot open database: %s" % e}
    try:
        conn.set_authorizer(_authorizer)
        deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 10000)
        cur = conn.execute(q)  # raises if there is more than one statement
        columns = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        rows = [[_plain(v) for v in r] for r in rows[:max_rows]]
        return {"columns": columns, "rows": rows, "truncated": truncated}
    except sqlite3.OperationalError as e:
        msg = "query ran longer than %.0f s and was stopped" % timeout_s if "interrupted" in str(e) else str(e)
        return {"error": msg}
    except (sqlite3.Error, sqlite3.Warning) as e:
        return {"error": str(e)}
    finally:
        conn.close()

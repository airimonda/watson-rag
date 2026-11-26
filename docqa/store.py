"""The one SQLite file behind Watson's document question answering.

Holds: files, text/table/caption/schema chunks (with an FTS5 BM25 index), the images
waiting for (or done with) captioning, real tables loaded from csv/xlsx, and a one-row
progress record a UI can poll.  Everything else (search, read-only SQL) is plain
functions over a path, so any process can call them.
"""
import json
import logging
import os
import re
import sqlite3
import threading
import time
from urllib.parse import quote

import numpy as np

from docqa import embed

log = logging.getLogger("docqa.store")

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
CREATE TABLE IF NOT EXISTS vectors(
    chunk_id INTEGER PRIMARY KEY,
    v BLOB                     -- unit-length float16 embedding of the chunk text
);
CREATE TABLE IF NOT EXISTS meta(
    key TEXT PRIMARY KEY,      -- embed_model, embed_dim
    value TEXT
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


# ---------------------------------------------------------------- vectors

def _meta(conn, key):
    try:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    except sqlite3.Error:  # an old db without the table
        return None
    return row[0] if row else None


def meta_mismatch(conn, embedder):
    """None if the db's vectors were made by this embedder; else a short reason."""
    name, dim = _meta(conn, "embed_model"), _meta(conn, "embed_dim")
    if name is None:
        return "no vectors recorded in this database"
    if name != embedder.name or str(dim) != str(embedder.dim):
        return "database vectors are from %s/%s, loaded model is %s/%s" % (
            name, dim, embedder.name, embedder.dim)
    return None


def embed_pending(conn, batch=embed.BATCH):
    """Embed every chunk that has no vector yet, `batch` texts at a time.  Caller commits.

    Returns how many were embedded.  Does nothing (and logs once) when no embedder is
    available, or when the db already holds vectors from a different model.
    """
    emb = embed.get()
    if emb is None:
        return 0
    if _meta(conn, "embed_model") is None:
        conn.execute("INSERT INTO meta(key, value) VALUES ('embed_model', ?), ('embed_dim', ?)",
                     (emb.name, str(emb.dim)))
    else:
        bad = meta_mismatch(conn, emb)
        if bad:
            log.warning("not embedding new chunks: %s", bad)
            return 0
    rows = conn.execute(
        "SELECT c.id, c.text FROM chunks c LEFT JOIN vectors v ON v.chunk_id = c.id "
        "WHERE v.chunk_id IS NULL ORDER BY c.id").fetchall()
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        vecs = emb.encode([r[1] for r in part]).astype(np.float16)
        conn.executemany("INSERT OR REPLACE INTO vectors(chunk_id, v) VALUES (?,?)",
                         [(r[0], vecs[j].tobytes()) for j, r in enumerate(part)])
    return len(rows)


_index_lock = threading.Lock()
_index = {}          # db path -> {"ino", "dim", "max_id", "ids", "mat"}
_warned = set()      # (path, reason) already logged


def _warn_once(key, msg, *args):
    if key not in _warned:
        _warned.add(key)
        log.warning(msg, *args)


def vector_index(conn, dim):
    """(chunk ids, float32 matrix) of every stored vector, cached per db file.

    Loaded once, then only rows newer than the cached ones are read (phase B adds chunks
    while searches run).  A rebuilt db file (new inode or fewer rows) is reloaded in full.
    Returns None when the db holds no vectors.
    """
    path = db_path_of(conn)
    try:
        top = conn.execute("SELECT max(chunk_id) FROM vectors").fetchone()[0]
    except sqlite3.Error:
        return None
    if top is None:
        return None
    ino = os.stat(path).st_ino if path and os.path.exists(path) else None
    with _index_lock:
        ix = _index.get(path)
        if ix and (ix["ino"] != ino or ix["dim"] != dim or top < ix["max_id"]):
            ix = None
        if ix is None or top > ix["max_id"]:
            after = ix["max_id"] if ix else -1
            rows = conn.execute("SELECT chunk_id, v FROM vectors WHERE chunk_id > ? ORDER BY chunk_id",
                                (after,)).fetchall()
            ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
            mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16)
            mat = mat.reshape(len(rows), dim).astype(np.float32)
            if ix:
                ids, mat = np.concatenate([ix["ids"], ids]), np.concatenate([ix["mat"], mat])
            ix = {"ino": ino, "dim": dim, "max_id": top, "ids": ids, "mat": mat}
            _index[path] = ix
        return ix["ids"], ix["mat"]


def vector_hits(conn, queries, pool=20):
    """For each query (same order) the ids of its `pool` nearest chunks, best first.

    Returns None when semantic search is unavailable (switched off, no embedder, no vectors
    or vectors from another model) so the caller falls back to keyword search alone.
    """
    if os.environ.get("WATSON_SEARCH", "").lower() == "bm25":
        return None
    emb = embed.get()
    if emb is None:
        return None
    bad = meta_mismatch(conn, emb)
    if bad:
        _warn_once((db_path_of(conn), bad), "semantic search off for this database: %s", bad)
        return None
    ix = vector_index(conn, emb.dim)
    if ix is None:
        return []
    ids, mat = ix
    out = []
    for q in queries:
        if not q.strip():
            out.append([])
            continue
        s = mat @ emb.encode([q])[0]
        n = min(pool, len(s))
        top = np.argpartition(-s, n - 1)[:n] if n < len(s) else np.arange(len(s))
        top = top[np.argsort(-s[top], kind="stable")]
        out.append([int(ids[i]) for i in top])
    return out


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


FUSIONS = ("bm25", "rrf", "quota", "gated")
DEFAULT_FUSION = "rrf"   # chosen on the held-out set, see eval/heldout/README.md
VEC_QUOTA = 3 / 8   # quota fusion: share of the k results reserved for vector-only hits


def fusion_mode():
    """Fusion in force: env WATSON_FUSION (bm25 | rrf | quota | gated), else DEFAULT_FUSION."""
    mode = os.environ.get("WATSON_FUSION", "").strip().lower() or DEFAULT_FUSION
    if mode not in FUSIONS:
        _warn_once(("fusion", mode), "unknown WATSON_FUSION %r, using %s", mode, DEFAULT_FUSION)
        mode = DEFAULT_FUSION
    return mode


def search(db, queries, k=8, per_file=3, pool=50, rrf_k=60, vec_pool=20, vec_weight=1.0):
    """Hybrid search: BM25 plus (when available) embedding similarity.

    Every query phrasing contributes up to two ranked lists, the BM25 top `pool` and the
    vector top `vec_pool`.  How they are combined is env WATSON_FUSION:
      bm25   keyword lists only
      rrf    all lists fused by reciprocal rank fusion (vector lists weighted `vec_weight`)
      quota  keyword ranking keeps its top k-q results, then q = 3/8 of k (3 for k=8) vector
             hits not already listed fill the rest, in vector order; shortfalls are filled
             from the other list
      gated  rrf, but vector hits only count from files that BM25 also found (when BM25 found any)
    Without an embedder or vectors this is BM25 alone (env WATSON_SEARCH=bm25 forces that).

    db: path or an open sqlite3 connection.  Returns a list of dicts
    {chunk_id, file, loc, kind, text, score, image_path}, best first, with at most
    `per_file` results from any one file.
    """
    if isinstance(queries, str):
        queries = [queries]
    mode = fusion_mode()
    own = not isinstance(db, sqlite3.Connection)
    conn = connect_ro(db) if own else db
    try:
        vec = None
        if mode != "bm25":
            try:
                vec = vector_hits(conn, queries, vec_pool)
            except Exception as e:  # never let semantic search break keyword search
                _warn_once(("vec", type(e).__name__), "semantic search failed (%s: %s), keyword only",
                           type(e).__name__, str(e)[:200])
        kw_scores, vec_scores = {}, {}
        for qi, q in enumerate(queries):
            match = fts_query(q)
            rows = conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY bm25(chunks_fts) LIMIT ?",
                (match, pool),
            ).fetchall() if match else []
            for rank, row in enumerate(rows):
                kw_scores[row[0]] = kw_scores.get(row[0], 0.0) + 1.0 / (rrf_k + rank + 1)
            for rank, cid in enumerate(vec[qi] if vec else ()):
                vec_scores[cid] = vec_scores.get(cid, 0.0) + vec_weight / (rrf_k + rank + 1)
        if mode == "gated" and kw_scores and vec_scores:
            kw_files = set(_files_of(conn, kw_scores).values())
            ok = {c for c, f in _files_of(conn, vec_scores).items() if f in kw_files}
            vec_scores = {c: v for c, v in vec_scores.items() if c in ok}
        scores = dict(kw_scores)
        for cid, v in vec_scores.items():
            scores[cid] = scores.get(cid, 0.0) + v
        if not scores:
            return []
        kw_order = sorted(kw_scores, key=lambda i: -kw_scores[i])
        vec_order = sorted(vec_scores, key=lambda i: -vec_scores[i])
        # stable sorts: ties keep first-seen order
        if mode == "quota":
            ids = kw_order + vec_order   # candidates in the order they are tried below
        else:
            ids = sorted(scores, key=lambda i: -scores[i])
        marks = ",".join("?" * len(ids))
        meta = {
            r[0]: r
            for r in conn.execute(
                "SELECT c.id, f.name, c.loc, c.kind, c.text, c.image_path FROM chunks c "
                "JOIN files f ON f.id = c.file_id WHERE c.id IN (%s)" % marks,
                ids,
            )
        }
        if mode == "quota":
            ids = _quota_order(kw_order, vec_order, {c: meta[c][1] for c in meta}, k, per_file)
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


def _files_of(conn, chunk_ids):
    """{chunk_id: file_id} for the given chunk ids."""
    ids = list(chunk_ids)
    out = {}
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        for cid, fid in conn.execute(
                "SELECT id, file_id FROM chunks WHERE id IN (%s)" % ",".join("?" * len(part)), part):
            out[cid] = fid
    return out


def _quota_order(kw_order, vec_order, file_of, k, per_file):
    """Quota fusion: keyword top k-q, then up to q vector hits not yet listed, then any
    leftovers (keyword first, then vector), all under the per-file cap.  Returns chunk ids
    in result order, at most k of them (the caller's cap pass then changes nothing)."""
    q = int(k * VEC_QUOTA) if k > 1 else 0
    out, seen, per = [], set(), {}

    def take(cid, limit):
        if cid in seen or len(out) >= limit or per.get(file_of[cid], 0) >= per_file:
            return
        seen.add(cid)
        per[file_of[cid]] = per.get(file_of[cid], 0) + 1
        out.append(cid)

    for cid in kw_order:
        take(cid, k - q)
    for cid in vec_order:
        take(cid, k)
    for cid in kw_order:
        take(cid, k)
    return out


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

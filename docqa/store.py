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


class IndexMismatch(RuntimeError):
    """The database holds vectors that the loaded embedder cannot search (other model or none).

    Raised only in strict mode (STRICT, env WATSON_STRICT_INDEX=1; the benchmark adapter turns
    it on), so a tuning or benchmark run can never score BM25-only while believing it uses
    hybrid search. Outside strict mode Watson warns once and uses keyword search, so a live
    demo keeps answering if the embedder fails to load.
    """


STRICT = os.environ.get("WATSON_STRICT_INDEX", "") == "1"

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
    kind TEXT,                 -- text | table | caption | math | chart | schema
    text TEXT,                 -- starts with "<file> > <heading path>" for retrieval
    image_path TEXT            -- captions and math pages only: path relative to the db folder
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
    dup_of INTEGER,            -- same bytes as this earlier images row
    kind TEXT DEFAULT 'caption' -- caption | math (a page whose equations are transcribed) | chart (a page whose charts are read into tables)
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
    """For each query (same order) the ids of its `pool` nearest chunks, best first (pool None = every chunk).

    Returns None when semantic search is unavailable (switched off, no vectors in the database,
    no embedder, or vectors from another model) so the caller uses keyword search alone. In
    strict mode the last two cases raise IndexMismatch instead: the database has vectors
    that cannot be searched. A database without vectors (empty, or keyword-only) never raises.
    """
    if os.environ.get("WATSON_SEARCH", "").lower() == "bm25":
        return None
    recorded = _meta(conn, "embed_model")
    emb = embed.get()
    if emb is None:
        if STRICT and recorded is not None:
            raise IndexMismatch("database %s has %s vectors but no embedder could be loaded"
                                % (db_path_of(conn), recorded))
        return None
    if recorded is None:            # no vectors in this database: keyword search is all there is
        return None
    bad = meta_mismatch(conn, emb)
    if bad:
        if STRICT:
            raise IndexMismatch("database %s: %s" % (db_path_of(conn), bad))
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
        s = mat @ emb.encode_query([q])[0]
        n = len(s) if pool is None else min(pool, len(s))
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


ENV_POOL = "env"   # search(vec_pool=ENV_POOL): take the vector pool from WATSON_VEC_POOL


def default_vec_pool():
    """Vector-list length when the caller does not choose: env WATSON_VEC_POOL, a number or "all"
    (every chunk, as the offline tuning scripts rank them); unset = 20."""
    raw = os.environ.get("WATSON_VEC_POOL", "").strip().lower()
    if raw in ("all", "none"):
        return None
    return int(raw) if raw else 20


def _file_order(conn, ids, scores, kw_lists, vec_lists, rrf_k, vec_weight, file_pool):
    """Chunk ids regrouped by file, best file first: the order for search(fuse="file").

    Per query the BM25 list and the vector list are turned into file lists (a file ranks where its first
    chunk does, so by its best chunk; the vector file list is cut to `file_pool` files) and fused by RRF,
    vector weight `vec_weight`. Inside a file the chunks keep their chunk-level order. This is how
    bench/embed_swap_offline.py fuses pages, with one file = one page.
    """
    file_of = dict(conn.execute("SELECT id, file_id FROM chunks"))
    fscore, first = {}, {}
    for kw, vec in zip(kw_lists, vec_lists):
        for weight, lst, cut in ((1.0, kw, None), (vec_weight, vec, file_pool)):
            files = list(dict.fromkeys(file_of[c] for c in lst if c in file_of))[:cut]
            for rank, f in enumerate(files):
                fscore[f] = fscore.get(f, 0.0) + weight / (rrf_k + rank + 1)
                first.setdefault(f, len(first))
    by_file = {}
    for cid in ids:   # chunk-level order, best first
        by_file.setdefault(file_of.get(cid), []).append(cid)
    ranked = sorted(fscore, key=lambda f: (-fscore[f], first[f]))
    return [cid for f in ranked for cid in by_file.get(f, [])]


def search(db, queries, k=8, per_file=3, pool=50, rrf_k=60, vec_pool=ENV_POOL, vec_weight=1.0, fuse="chunk",
           file_pool=100):
    """Hybrid search: BM25 plus (when available) embedding similarity.

    Every query phrasing contributes up to two ranked lists, the BM25 top `pool` and the
    vector top `vec_pool` (default 20, or env WATSON_VEC_POOL: a number or "all"; None = every chunk);
    all lists are fused by reciprocal rank fusion, the vector lists
    scaled by `vec_weight` (BM25 weight 1). vec_weight 0, a database without vectors, or env
    WATSON_SEARCH=bm25 give BM25 alone. In strict mode, vectors that cannot be searched raise
    IndexMismatch instead of falling back to BM25.

    fuse: "chunk" (default) ranks chunks by their fused score. "file" fuses the BM25 and vector rankings
    of whole files instead (a file's rank is its best chunk's rank; the vector side keeps `file_pool`
    files), then lists each file's chunks: one file = one page in the benchmark packs, and this is how the
    offline tuning scripts fuse pages.

    db: path or an open sqlite3 connection.  Returns a list of dicts
    {chunk_id, file, loc, kind, text, score, image_path}, best first, with at most
    `per_file` results from any one file.
    """
    if isinstance(queries, str):
        queries = [queries]
    own = not isinstance(db, sqlite3.Connection)
    conn = connect_ro(db) if own else db
    try:
        vec = None
        try:
            if vec_weight > 0:
                vec = vector_hits(conn, queries, default_vec_pool() if vec_pool == ENV_POOL else vec_pool)
        except IndexMismatch:
            raise
        except Exception as e:  # never let semantic search break keyword search
            _warn_once(("vec", type(e).__name__), "semantic search failed (%s: %s), keyword only",
                       type(e).__name__, str(e)[:200])
        kw_scores, vec_scores = {}, {}
        kw_lists, vec_lists = [], []
        for qi, q in enumerate(queries):
            match = fts_query(q)
            rows = conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY bm25(chunks_fts) LIMIT ?",
                (match, pool),
            ).fetchall() if match else []
            kw_lists.append([r[0] for r in rows])
            vec_lists.append(vec[qi] if vec else [])
            for rank, row in enumerate(rows):
                kw_scores[row[0]] = kw_scores.get(row[0], 0.0) + 1.0 / (rrf_k + rank + 1)
            for rank, cid in enumerate(vec_lists[-1]):
                vec_scores[cid] = vec_scores.get(cid, 0.0) + vec_weight / (rrf_k + rank + 1)
        scores = dict(kw_scores)
        for cid, v in vec_scores.items():
            scores[cid] = scores.get(cid, 0.0) + v
        if not scores:
            return []
        ids = sorted(scores, key=lambda i: -scores[i])  # stable: ties keep first-seen order
        if fuse == "file":
            ids = _file_order(conn, ids, scores, kw_lists, vec_lists, rrf_k, vec_weight, file_pool)
        base = os.path.dirname(db_path_of(conn))
        results, per = [], {}
        for start in range(0, len(ids), 200):   # rows for the best ids only: a vector pool of "all" lists every chunk
            block = ids[start:start + 200]
            meta = {
                r[0]: r
                for r in conn.execute(
                    "SELECT c.id, f.name, c.loc, c.kind, c.text, c.image_path FROM chunks c "
                    "JOIN files f ON f.id = c.file_id WHERE c.id IN (%s)" % ",".join("?" * len(block)),
                    block,
                )
            }
            for cid in block:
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
                    return results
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


def sql(db, query, max_rows=50, timeout_s=2.0):  # same 2 s as the harness tool limit, so no query outlives its answer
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

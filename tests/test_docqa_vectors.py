"""Semantic search in docqa.store / docqa.embed / docqa.ingest, with a tiny fake embedding model
(no download, no network): vectors for every chunk, hybrid fusion, fallbacks, meta mismatch.
Run: ./venv/bin/python tests/test_docqa_vectors.py"""
import io
import logging
import os
import sqlite3
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from docqa import embed, ingest, store, vision
from test_docqa_ingest import make_synthetic, quiet_run  # noqa: E402  (also disables the embedder)

# Four made-up "meaning" axes: words in one list land on the same axis, so a query can share
# meaning with a chunk while sharing no word with it.
AXES = [
    {"car", "automobile", "vehicle", "truck"},
    {"money", "cash", "budget", "income"},
    {"cat", "kitten", "feline"},
]


class FakeModel:
    dim = 4

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().replace("\n", " ").split():
                w = w.strip(".,?!:;()[]\"'")
                axis = next((a for a, s in enumerate(AXES) if w in s), 3)
                out[i, axis] += 1.0
        return out


def fake(name="fake-4"):
    return embed.Embedder(FakeModel(), name)


def build(chunks, embedder=None):
    """chunks: list of (file, text, kind).  Adds them, embeds, returns the db path."""
    embed.set_embedder(embedder or fake())
    d = tempfile.mkdtemp()
    path = os.path.join(d, "docs.sqlite")
    conn = store.open_db(path)
    ids = {}
    for name, text, kind in chunks:
        if name not in ids:
            ids[name] = conn.execute("INSERT INTO files(name, status) VALUES (?, 'ingested')", (name,)).lastrowid
        store.add_chunk(conn, ids[name], "", "", kind, text)
    store.embed_pending(conn)
    conn.commit()
    conn.close()
    return path


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


def capture():
    h = Capture()
    logging.getLogger("docqa").addHandler(h)
    return h


def test_vectors_for_every_chunk():
    embed.set_embedder(fake())
    d = tempfile.mkdtemp()
    src = os.path.join(d, "corpus")
    os.makedirs(src)
    make_synthetic(src)
    db = os.path.join(d, "out", "docs.sqlite")

    async def fake_caption_many(items, on_done, model=None, concurrency=16, client=None, sleep=None):
        for image_id, path in items:
            on_done(image_id, "A blue giraffe photo. Text: GIRAFFE-77", 0.002, None)

    real = vision.caption_many
    vision.caption_many = fake_caption_many
    try:
        result, _ = quiet_run(src, db, vision=True)
    finally:
        vision.caption_many = real
    conn = sqlite3.connect(db)
    kinds = dict(conn.execute("SELECT kind, count(*) FROM chunks GROUP BY kind").fetchall())
    assert kinds.get("caption", 0) >= 2 and kinds.get("schema", 0) >= 1 and kinds.get("text", 0) >= 1, kinds
    n_chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    missing = conn.execute("SELECT count(*) FROM chunks c LEFT JOIN vectors v ON v.chunk_id=c.id "
                           "WHERE v.chunk_id IS NULL").fetchone()[0]
    assert n_chunks == result["chunks"] and missing == 0, (n_chunks, missing)
    assert conn.execute("SELECT count(*) FROM vectors").fetchone()[0] == n_chunks
    blob = conn.execute("SELECT v FROM vectors LIMIT 1").fetchone()[0]
    v = np.frombuffer(blob, np.float16)
    assert v.shape == (4,) and abs(float(np.linalg.norm(v.astype(np.float32))) - 1) < 1e-2
    assert dict(conn.execute("SELECT key, value FROM meta").fetchall()) == {"embed_model": "fake-4", "embed_dim": "4"}
    assert result["embed_s"] >= 0
    print("ok vector for every chunk (text, schema card, caption)")


def test_hybrid_fusion_order():
    path = build([
        ("garage.txt", "vehicle garage", "text"),           # shares meaning with the query, no word
        ("cat.txt", "parked cat", "text"),                  # shares the word "parked" with the query
        ("bank.txt", "cash income", "text"),
    ])
    q = "parked automobile"
    assert [h["file"] for h in store.search(path, [q], k=8)][:2] == ["cat.txt", "garage.txt"]  # both lists beat one
    os.environ["WATSON_SEARCH"] = "bm25"
    try:
        assert [h["file"] for h in store.search(path, [q], k=8)] == ["cat.txt"]       # keyword alone misses it
    finally:
        del os.environ["WATSON_SEARCH"]
    # a vector-only hit can enter the top k when keyword search finds nothing at all
    assert store.search(path, ["automobile"], k=1)[0]["file"] == "garage.txt"
    # several phrasings: per-query lists are all fused
    r = store.search(path, ["automobile", "feline"], k=8)
    assert {h["file"] for h in r[:2]} == {"garage.txt", "cat.txt"}, r
    # per-file cap still applies to vector hits
    path = build([("same.txt", "vehicle %d" % i, "text") for i in range(5)] + [("o.txt", "truck", "text")])
    r = store.search(path, ["automobile"], k=8, per_file=2)
    assert [h["file"] for h in r].count("same.txt") == 2 and len(r) == 3, r
    print("ok hybrid fusion")


def test_fusion_modes():
    """quota: keyword keeps its top k-q, vector-only hits fill the last q (q=3 for k=8)."""
    chunks = [("kw%02d.txt" % i, "parked lot %d" % i, "text") for i in range(10)]
    chunks += [("vec%d.txt" % i, "vehicle car " + "car " * i, "text") for i in range(4)]
    path = build(chunks)
    q = "parked automobile truck"

    def run(mode, **kw):
        os.environ["WATSON_FUSION"] = mode
        try:
            return [h["file"] for h in store.search(path, [q], **kw)]
        finally:
            del os.environ["WATSON_FUSION"]

    kw_rank = run("bm25")
    assert len(kw_rank) == 8 and all(f.startswith("kw") for f in kw_rank), kw_rank
    got = run("quota")
    assert got[:5] == kw_rank[:5], got                      # keyword top k-q untouched, in order
    assert len(got[5:]) == 3 and all(f.startswith("vec") for f in got[5:]), got  # then q vector-only hits
    assert len(set(got)) == 8
    assert sum(f.startswith("vec") for f in run("quota", k=4)) == 1   # q = 1 for k = 4
    # per-file cap holds for the quota fill too
    path = build([("a.txt", "vehicle car", "text"), ("a.txt", "vehicle car car", "text"),
                  ("a.txt", "vehicle car car car", "text"), ("kw.txt", "parked", "text")])
    os.environ["WATSON_FUSION"] = "quota"
    try:
        r = store.search(path, [q], k=8, per_file=2)
    finally:
        del os.environ["WATSON_FUSION"]
    assert [h["file"] for h in r].count("a.txt") == 2 and r[0]["file"] == "kw.txt", r
    # fewer vector hits than q: filled by further keyword results
    path = build(chunks[:10])
    got = run("quota")
    assert len(got) == 8 and len(set(got)) == 8, got
    # shortfall of keyword hits: vector hits take the free slots
    path = build(chunks[:2] + chunks[10:])
    got = run("quota")
    assert got[:2] == ["kw00.txt", "kw01.txt"] and len(got) == 6 and set(got[2:]) == {"vec0.txt", "vec1.txt", "vec2.txt", "vec3.txt"}, got
    # gated: vector hits only from files BM25 also found
    path = build(chunks)
    got = run("gated")
    assert all(f.startswith("kw") for f in got), got
    # unknown mode falls back to the default instead of failing
    os.environ["WATSON_FUSION"] = "nonsense"
    try:
        assert store.fusion_mode() == store.DEFAULT_FUSION
    finally:
        del os.environ["WATSON_FUSION"]
    print("ok fusion modes (bm25, quota, gated)")


def test_index_refresh_on_growth():
    path = build([("a.txt", "vehicle", "text")])
    assert [h["file"] for h in store.search(path, ["automobile"])] == ["a.txt"]
    conn = store.open_db(path)
    fid = conn.execute("INSERT INTO files(name, status) VALUES ('late.txt','ingested')").lastrowid
    store.add_chunk(conn, fid, "", "", "caption", "late.txt (image)\ntruck")
    assert store.embed_pending(conn) == 1
    conn.commit()
    conn.close()
    assert {h["file"] for h in store.search(path, ["automobile"])} == {"a.txt", "late.txt"}
    print("ok index refresh when vectors are added")


def test_fallback_without_embedder():
    path = build([("garage.txt", "vehicle garage", "text"), ("cat.txt", "parked cat", "text")])
    h = capture()
    try:
        embed.set_embedder(None)   # what get() leaves behind when the model cannot load
        r = store.search(path, ["parked automobile"])
        assert [x["file"] for x in r] == ["cat.txt"], r
        assert store.search(path, ["automobile"]) == []
        # a real load failure: missing package, then missing model folder; logged once, never raised
        embed.reset()
        real = sys.modules.get("model2vec")
        sys.modules["model2vec"] = None   # makes "import model2vec" raise ImportError
        try:
            assert embed.get() is None and embed.get() is None
            assert [x["file"] for x in store.search(path, ["parked automobile"])] == ["cat.txt"]
        finally:
            if real is None:
                del sys.modules["model2vec"]
            else:
                sys.modules["model2vec"] = real
        assert len([m for m in h.msgs if "embedder unavailable" in m]) == 1, h.msgs
        embed.reset()
        os.environ["WATSON_EMBED_MODEL"] = os.path.join(tempfile.mkdtemp(), "no-such-model")
        try:
            assert embed.get() is None
            assert [x["file"] for x in store.search(path, ["parked automobile"])] == ["cat.txt"]
        finally:
            del os.environ["WATSON_EMBED_MODEL"]
        # embedding at ingest time is a quiet no-op as well
        conn = store.open_db(path)
        assert store.embed_pending(conn) == 0
        conn.close()
    finally:
        logging.getLogger("docqa").removeHandler(h)
        embed.set_embedder(None)
    print("ok falls back to BM25 when the embedder is missing")


def test_meta_mismatch():
    path = build([("garage.txt", "vehicle garage", "text"), ("cat.txt", "parked cat", "text")])
    h = capture()
    try:
        # same name, same dim: used
        embed.set_embedder(fake("fake-4"))
        assert store.search(path, ["automobile"])[0]["file"] == "garage.txt"
        # another model name: vectors are ignored, keyword search still works, one warning
        embed.set_embedder(fake("other-model"))
        assert store.search(path, ["automobile"]) == []
        assert [x["file"] for x in store.search(path, ["parked"])] == ["cat.txt"]
        store.search(path, ["parked"])
        assert len([m for m in h.msgs if "semantic search off" in m]) == 1, h.msgs
        conn = store.open_db(path)
        assert store.meta_mismatch(conn, embed.get()) and "fake-4" in store.meta_mismatch(conn, embed.get())
        fid = conn.execute("INSERT INTO files(name, status) VALUES ('new.txt','ingested')").lastrowid
        store.add_chunk(conn, fid, "", "", "text", "new truck")
        assert store.embed_pending(conn) == 0   # refuses to mix models inside one db
        assert conn.execute("SELECT count(*) FROM vectors").fetchone()[0] == 2
        conn.close()
        # same name, different dimension
        other = fake("fake-4")
        other.dim = 5
        embed.set_embedder(other)
        conn = store.open_db(path)
        assert "4" in store.meta_mismatch(conn, other)
        conn.close()
        # a db with no vectors at all (older db, or embedding was off): keyword only
        embed.set_embedder(None)
        plain = build([("x.txt", "vehicle", "text")])
        embed.set_embedder(fake())
        conn = sqlite3.connect(plain)
        conn.execute("DELETE FROM vectors")
        conn.execute("DELETE FROM meta")
        conn.commit()
        conn.close()
        assert store.search(plain, ["automobile"]) == []
        assert [x["file"] for x in store.search(plain, ["vehicle"])] == ["x.txt"]
    finally:
        logging.getLogger("docqa").removeHandler(h)
        embed.set_embedder(None)
    print("ok meta mismatch")


def test_model_name_and_resolve():
    assert embed.model_name("minishlab/potion-base-8M") == "potion-base-8M"
    assert embed.model_name("/x/models/potion-base-8M/") == "potion-base-8M"
    os.environ["WATSON_EMBED_MODEL"] = "/somewhere/else"
    try:
        assert embed.resolve() == "/somewhere/else"
    finally:
        del os.environ["WATSON_EMBED_MODEL"]
    print("ok model name + resolve")


def test_search_speed_12k():
    """Dot product of one query against 12k random 256-d vectors."""
    import time

    class Rand:
        dim = 256

        def encode(self, texts):
            return np.random.default_rng(abs(hash(texts[0])) % 2**32).standard_normal((len(texts), 256))

    embed.set_embedder(embed.Embedder(Rand(), "rand"))
    d = tempfile.mkdtemp()
    path = os.path.join(d, "docs.sqlite")
    conn = store.open_db(path)
    fid = conn.execute("INSERT INTO files(name, status) VALUES ('a.txt','ingested')").lastrowid
    rng = np.random.default_rng(0)
    v = rng.standard_normal((12000, 256)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    conn.executemany("INSERT INTO chunks(id, file_id, kind, text) VALUES (?,?,?,?)",
                     [(i + 1, fid, "text", "t%d" % i) for i in range(12000)])
    conn.executemany("INSERT INTO vectors(chunk_id, v) VALUES (?,?)",
                     [(i + 1, v[i].astype(np.float16).tobytes()) for i in range(12000)])
    conn.execute("INSERT INTO meta VALUES ('embed_model','rand'), ('embed_dim','256')")
    conn.commit()
    conn.close()
    t = time.perf_counter()
    store.search(path, ["first"])           # includes loading 12k vectors from SQLite
    cold = (time.perf_counter() - t) * 1000
    ro = store.connect_ro(path)
    ts = []
    for i in range(50):
        t = time.perf_counter()
        store.vector_hits(ro, ["q%d" % i])
        ts.append((time.perf_counter() - t) * 1000)
    ro.close()
    ts.sort()
    print("ok vector search 12k x 256: first search (incl. load) %.0f ms, then median %.2f ms, p95 %.2f ms"
          % (cold, ts[25], ts[47]))
    embed.set_embedder(None)


if __name__ == "__main__":
    test_vectors_for_every_chunk()
    test_hybrid_fusion_order()
    test_fusion_modes()
    test_index_refresh_on_growth()
    test_fallback_without_embedder()
    test_meta_mismatch()
    test_model_name_and_resolve()
    test_search_speed_12k()
    print("ALL OK")

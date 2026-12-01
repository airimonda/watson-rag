"""docqa.embed backends: query/passage prefixes, the vector pool, and the ONNX encoder against
sentence-transformers (skipped when the model folder is not downloaded).
Run: ./.venv/bin/python tests/test_docqa_embed.py"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from docqa import embed, store  # noqa: E402
from test_docqa_vectors import FakeModel, build  # noqa: E402  (also disables the embedder)

ONNX_DIR = os.path.join(embed.MODELS_DIR, "snowflake-arctic-embed-s")


class Recorder:
    """A model that remembers the exact strings it was asked to encode."""

    def __init__(self):
        self.seen = []

    def encode(self, texts):
        self.seen.append(list(texts))
        return np.ones((len(texts), 3), np.float32)


def test_prefixes_apply_to_queries_only():
    rec = Recorder()
    e = embed.Embedder(rec, "m", query_prefix="Q: ", passage_prefix="P: ")
    rec.seen.clear()
    e.encode(["a", "b"])
    e.encode_query(["c"])
    e.encode_batched(["d", "e", "f"], batch=2)
    assert rec.seen == [["P: a", "P: b"], ["Q: c"], ["P: d", "P: e"], ["P: f"]], rec.seen
    plain = embed.Embedder(rec, "m")      # Model2Vec case: no prefixes, both paths identical
    rec.seen.clear()
    plain.encode(["x"])
    plain.encode_query(["x"])
    assert rec.seen == [["x"], ["x"]] and plain.query_prefix == "" and plain.passage_prefix == ""
    assert e.dim == 3 and abs(np.linalg.norm(e.encode(["a"])[0]) - 1) < 1e-6


def test_store_searches_with_the_query_prefix():
    class Spy(FakeModel):
        def __init__(self):
            self.seen = []

        def encode(self, texts):
            self.seen.append(list(texts))
            return super().encode([t.replace("QPFX ", "") for t in texts])

    spy = Spy()
    emb = embed.Embedder(spy, "fake-4", query_prefix="QPFX ", passage_prefix="")
    path = build([("a.txt", "the car is red", "text"), ("b.txt", "cash and budget", "text")], emb)
    spy.seen.clear()
    embed.set_embedder(emb)
    hits = store.search(path, ["automobile"], k=2, per_file=1)
    assert spy.seen == [["QPFX automobile"]], spy.seen
    assert hits[0]["file"] == "a.txt"
    embed.set_embedder(None)


def test_vec_pool_all_ranks_every_chunk():
    path = build([("f%d.txt" % i, "car word%d" % i, "text") for i in range(30)])
    conn = store.connect_ro(path)
    try:
        assert len(store.vector_hits(conn, ["car"], 20)[0]) == 20
        assert len(store.vector_hits(conn, ["car"], None)[0]) == 30
        assert len(store.vector_hits(conn, ["car"], 5)[0]) == 5
    finally:
        conn.close()
    embed.set_embedder(None)


def test_file_level_fusion_matches_the_page_fusion_of_the_offline_scripts():
    words = ["car", "money", "cat", "other"]
    chunks = []
    for i in range(40):   # 40 files, 1-3 chunks each, a mix of the four meanings
        for j in range(1 + i % 3):
            chunks.append(("f%02d.txt" % i, "%s %s item%d" % (words[(i + j) % 4], words[(i * 3 + j) % 4], i), "text"))
    path = build(chunks)
    q = "car money budget"
    conn = store.connect_ro(path)
    try:
        file_of = {r[0]: r[1] for r in conn.execute("SELECT c.id, f.name FROM chunks c JOIN files f ON f.id=c.file_id")}
        bm = [r[0] for r in conn.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT 50",
                                         (store.fts_query(q),))]
        dense = store.vector_hits(conn, [q], None)[0]
    finally:
        conn.close()
    pages = lambda ids, n=None: list(dict.fromkeys(file_of[c] for c in ids))[:n]   # noqa: E731
    bm_pages, dn_pages = pages(bm), pages(dense, 100)
    score = {}
    for r, f in enumerate(bm_pages):
        score[f] = score.get(f, 0.0) + 1.0 / (61 + r)
    for r, f in enumerate(dn_pages):
        score[f] = score.get(f, 0.0) + 1.0 / (61 + r)
    first = {}
    for i, f in enumerate(bm_pages + dn_pages):
        first.setdefault(f, i)
    want = sorted(score, key=lambda f: (-score[f], first[f]))[:10]
    got = [h["file"] for h in store.search(path, [q], k=10, per_file=1, vec_pool=None, fuse="file")]
    assert got == want, (got, want)
    chunk_level = [h["file"] for h in store.search(path, [q], k=10, per_file=1, vec_pool=None)]
    assert len(set(got)) == 10 and len(set(chunk_level)) == 10
    # the default is unchanged: chunk level, vector pool 20
    assert [h["chunk_id"] for h in store.search(path, [q], k=5)] == [h["chunk_id"] for h in store.search(path, [q], k=5, fuse="chunk", vec_pool=20)]
    embed.set_embedder(None)


def test_onnx_settings_from_a_folder():
    with tempfile.TemporaryDirectory() as d:
        assert embed.onnx_files(d) is None                      # not an ONNX folder: Model2Vec path
        os.makedirs(os.path.join(d, "onnx"))
        open(os.path.join(d, "onnx", "model.onnx"), "w").close()
        assert embed.onnx_files(d) is None                      # no tokenizer yet
        open(os.path.join(d, "tokenizer.json"), "w").close()
        onnx, tok, st = embed.onnx_files(d)
        assert onnx.endswith("onnx/model.onnx") and tok.endswith("tokenizer.json")
        assert st["pooling"] == "cls" and st["query_prefix"] == ""
        with open(os.path.join(d, "watson_embed.json"), "w") as f:
            f.write('{"query_prefix": "q: ", "pooling": "mean"}')
        assert embed.onnx_files(d)[2]["query_prefix"] == "q: " and embed.onnx_files(d)[2]["pooling"] == "mean"
    assert embed.ONNX_MODELS["snowflake-arctic-embed-s"]["query_prefix"] == \
        "Represent this sentence for searching relevant passages: "
    assert embed.ONNX_MODELS["snowflake-arctic-embed-s"]["passage_prefix"] == ""


def sample_texts(n=40):
    """Real paragraphs: the repo's own docs, so no extra data is needed."""
    out = []
    for name in ("README.md", "concepts_brief.md", "comprehension_report.md", "critic_report.md"):
        path = os.path.join(ROOT, name)
        if os.path.exists(path):
            out += [p.strip() for p in open(path, encoding="utf-8").read().split("\n\n") if len(p.strip()) > 80]
    return out[:n]


def test_onnx_matches_sentence_transformers():
    if not os.path.exists(os.path.join(ONNX_DIR, "onnx", "model.onnx")):
        print("skip test_onnx_matches_sentence_transformers: run python -m docqa.fetch_models --model Snowflake/snowflake-arctic-embed-s")
        return
    try:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer("Snowflake/snowflake-arctic-embed-s", device="cpu")
    except Exception as e:  # not installed or not cached: the bench script does the same check on real chunks
        print("skip test_onnx_matches_sentence_transformers (%s)" % type(e).__name__)
        return
    emb = embed.load(ONNX_DIR)
    assert emb.name == "snowflake-arctic-embed-s" and emb.dim == 384
    texts = sample_texts()
    assert len(texts) >= 20
    a = emb.encode(texts)
    b = st.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    cos = (a * b).sum(1)
    assert cos.min() >= 0.999, cos.min()
    queries = ["How is the harness fed with search results?", "what does the store keep"]
    qa = emb.encode_query(queries)
    qb = st.encode([emb.query_prefix + q for q in queries], normalize_embeddings=True, convert_to_numpy=True)
    assert ((qa * qb).sum(1)).min() >= 0.999
    assert not np.allclose(qa, emb.encode(queries)), "query and passage encodings must differ (the prefix)"
    # batch composition and order do not change a vector
    mixed = emb.encode(texts[::-1])
    assert np.allclose(mixed[::-1], a, atol=1e-4)
    print("ok onnx parity: min cosine %.6f over %d paragraphs" % (cos.min(), len(texts)))


TESTS = [test_prefixes_apply_to_queries_only, test_store_searches_with_the_query_prefix, test_vec_pool_all_ranks_every_chunk,
         test_file_level_fusion_matches_the_page_fusion_of_the_offline_scripts, test_onnx_settings_from_a_folder, test_onnx_matches_sentence_transformers]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok", t.__name__)
    print("all %d passed" % len(TESTS))

#!/usr/bin/env python3
"""Check the ONNX embedding backend against sentence-transformers (torch) on real chunk texts.

Takes N chunks from a pack db (passages, no prefix) and N questions (with the query prefix), embeds
both ways and reports the cosine between the two vectors of each text. Pass bar: min cosine >= 0.999.
Also reports how many of the 10 nearest chunks (by cosine to the question) the two backends share.

    python bench/embed_onnx_parity.py [--db ~/crb-tune-index/potion-base-8M/vidore_v3_pharmaceuticals/docs.sqlite] [-n 100]
"""
import argparse
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from docqa import embed  # noqa: E402

HF_ID = "Snowflake/snowflake-arctic-embed-s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="~/crb-tune-index/potion-base-8M/vidore_v3_pharmaceuticals/docs.sqlite")
    ap.add_argument("--model", default=str(ROOT / "models" / "snowflake-arctic-embed-s"))
    ap.add_argument("-n", type=int, default=100)
    a = ap.parse_args()
    conn = sqlite3.connect(os.path.expanduser(a.db))
    rows = conn.execute("SELECT text FROM chunks ORDER BY id").fetchall()
    step = max(1, len(rows) // a.n)
    texts = [r[0] for r in rows[::step][:a.n]]
    queries = ["What is the recommended dose?", "Which adverse reactions were reported most often?",
               "How is the drug stored and for how long?", "What did the clinical trial show about efficacy?"]
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(HF_ID, device="cpu")
    onnx = embed.load(a.model)
    p_st = st.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=16)
    q_st = st.encode([onnx.query_prefix + q for q in queries], normalize_embeddings=True, convert_to_numpy=True)
    p_ox, q_ox = onnx.encode(texts), onnx.encode_query(queries)
    cos_p = (p_st * p_ox).sum(1)
    cos_q = (q_st * q_ox).sum(1)
    overlap = [len(set(np.argsort(-(p_st @ q_st[i]))[:10]) & set(np.argsort(-(p_ox @ q_ox[i]))[:10]))
               for i in range(len(queries))]
    print("passages: n %d, cosine min %.6f mean %.6f" % (len(texts), cos_p.min(), cos_p.mean()))
    print("queries : n %d, cosine min %.6f mean %.6f" % (len(queries), cos_q.min(), cos_q.mean()))
    print("top-10 overlap between backends per query:", overlap)
    ok = min(cos_p.min(), cos_q.min()) >= 0.999
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

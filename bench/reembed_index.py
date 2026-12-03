#!/usr/bin/env python3
"""Copy pack indexes and re-embed their chunks with the embedder named by WATSON_EMBED_MODEL.

The source dbs are never modified: each docs.sqlite is copied with SQLite's backup API, its vectors and
embed meta rows are dropped, and docqa.store.embed_pending (the code path ingest uses) embeds every chunk.
Prints time and chunks/s per pack.

    WATSON_EMBED_MODEL=models/snowflake-arctic-embed-s python bench/reembed_index.py \\
        --src ~/crb-tune-index/potion-base-8M --dst ~/crb-tune-index/arctic-s-onnx
"""
import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from docqa import embed, store  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--packs", default="")
    a = ap.parse_args()
    src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
    if src.resolve() == dst.resolve():
        sys.exit("--dst must differ from --src")
    emb = embed.get()
    if emb is None:
        sys.exit("no embedder could be loaded (check WATSON_EMBED_MODEL)")
    print("embedder %s dim %d" % (emb.name, emb.dim), flush=True)
    packs = a.packs.split(",") if a.packs else sorted(p.name for p in src.iterdir() if (p / "docs.sqlite").exists())
    total_n, total_s = 0, 0.0
    for name in packs:
        out = dst / name / "docs.sqlite"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        s = sqlite3.connect("file:%s?mode=ro" % (src / name / "docs.sqlite"), uri=True)
        conn = store.open_db(str(out))
        s.backup(conn)
        s.close()
        conn.execute("DELETE FROM vectors")
        conn.execute("DELETE FROM meta WHERE key IN ('embed_model', 'embed_dim')")
        conn.commit()
        t = time.perf_counter()
        n = store.embed_pending(conn)
        conn.commit()
        dt = time.perf_counter() - t
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.close()
        total_n, total_s = total_n + n, total_s + dt
        print("%-28s %6d chunks  %7.1f s  %5.1f chunks/s" % (name, n, dt, n / dt if dt else 0), flush=True)
    print("total %d chunks  %.1f s  %.1f chunks/s" % (total_n, total_s, total_n / total_s if total_s else 0))


if __name__ == "__main__":
    main()

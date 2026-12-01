#!/usr/bin/env python3
"""Offline test of LLM reranking for retrieval. No judges: scored with crb's nDCG@10 on the tuning packs.

BM25 (today's settings) gives the top `--cands` pages; the model reads a short excerpt of each and returns
the 10 most useful page numbers, best first; the rest keep their BM25 order. Reports nDCG@10 before/after
per pack, the rerank call's latency and cost. Results are cached per (pack, qid) in --cache.

    python bench/rerank_offline.py [--per-pack 50] [--cands 30] [--effort low]
"""
import argparse
import asyncio
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from sweep_retrieval2 import TRAIN, VALID, Pack, ndcg_at_k  # noqa: E402
from sweep_retrieval import load_pack, page_id  # noqa: E402
from docqa import llm as llm_mod  # noqa: E402

PROMPT = """You rank document pages for a question. Each page is shown as [number] followed by an excerpt.
Pick the pages most likely to contain the answer or the evidence needed for it. Prefer pages whose content \
matches what the question asks about (the entity, the period, the measure), not pages that only share words.
Reply with the numbers of the 10 best pages, best first, separated by commas, and nothing else."""


def page_texts(conn, files, chars):
    out = {}
    for f in files:
        rows = conn.execute("SELECT c.text FROM chunks c JOIN files fl ON fl.id=c.file_id WHERE fl.name=? ORDER BY c.id",
                            (f,)).fetchall()
        text = " ".join(" ".join(r[0].split()) for r in rows)
        out[f] = text[:chars]
    return out


def bm25_pages(pack, q, pool=50):
    ids = pack.hits(q, pool, "base", False)
    pages = []
    for cid in ids:
        f = pack.file_of[cid]
        if f not in pages:
            pages.append(f)
    return pages


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/crb-tune")
    ap.add_argument("--index-root", default="~/crb-tune-index/potion-base-8M")
    ap.add_argument("--per-pack", type=int, default=50)
    ap.add_argument("--valid-n", type=int, default=100)
    ap.add_argument("--cands", type=int, default=30)
    ap.add_argument("--chars", type=int, default=600)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--model", default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--cache", default=str(ROOT / "eval" / "tune" / "sweeps" / "rerank_offline_cache.jsonl"))
    a = ap.parse_args()
    data, ix = Path(a.data).expanduser(), Path(a.index_root).expanduser()
    tag = "%s|%s|%d|%d" % (a.model or llm_mod.default_model(), a.effort, a.cands, a.chars)
    cache = {}
    if os.path.exists(a.cache):
        for r in map(json.loads, open(a.cache)):
            if r["tag"] == tag:
                cache[(r["pack"], r["qid"])] = r
    llm = llm_mod.LLM(model=a.model, fallback=None)
    sem = asyncio.Semaphore(a.concurrency)
    out = open(a.cache, "a")
    report = {}
    for pname in TRAIN + [VALID]:
        n = a.valid_n if pname == VALID else a.per_pack
        qs = load_pack(data, pname)[:n]
        pack = Pack(str(ix / pname / "docs.sqlite"), qs)

        async def one(qid, q, rel):
            pages = bm25_pages(pack, q)
            cands = pages[:a.cands]
            key = (pname, qid)
            if key not in cache:
                texts = page_texts(pack.conn, cands, a.chars)
                listing = "\n".join("[%d] %s" % (i + 1, texts[f]) for i, f in enumerate(cands))
                t = time.monotonic()
                try:
                    async with sem:
                        res = await llm.complete([{"role": "system", "content": PROMPT},
                                                  {"role": "user", "content": "QUESTION: %s\n\nPAGES:\n%s" % (q, listing)}],
                                                 max_tokens=1200, effort=a.effort)
                    text, cost, err = res["text"], res.get("cost", 0.0), None
                except Exception as e:
                    text, cost, err = "", 0.0, str(e)[:200]
                order = []
                for m in re.findall(r"\d+", text):
                    i = int(m) - 1
                    if 0 <= i < len(cands) and i not in order:
                        order.append(i)
                rec = {"tag": tag, "pack": pname, "qid": qid, "order": order[:10], "ms": round((time.monotonic() - t) * 1000),
                       "cost": cost, "error": err}
                cache[key] = rec
                out.write(json.dumps(rec) + "\n")
                out.flush()
            order = cache[key]["order"]
            picked = [cands[i] for i in order]
            reranked = picked + [f for f in pages if f not in picked]
            before = ndcg_at_k([page_id(f) for f in pages][:10], rel, 10)
            after = ndcg_at_k([page_id(f) for f in reranked][:10], rel, 10)
            return before, after, cache[key]

        res = await asyncio.gather(*(one(*x) for x in qs))
        res = [r for r in res if r[0] is not None]
        b = 100 * sum(r[0] for r in res) / len(res)
        af = 100 * sum(r[1] for r in res) / len(res)
        report[pname] = (len(res), b, af)
        print("%-28s n %3d  nDCG@10 %5.2f -> %5.2f  (%+.2f)" % (pname, len(res), b, af, af - b), flush=True)
    await llm.aclose()
    out.close()
    recs = [r for r in cache.values()]
    ms = sorted(r["ms"] for r in recs if r["ms"])
    tr = [report[p] for p in TRAIN]
    print("train mean %.2f -> %.2f; packs better %d/4" % (sum(x[1] for x in tr) / 4, sum(x[2] for x in tr) / 4,
                                                         sum(x[2] > x[1] for x in tr)))
    print("rerank latency p50 %.1f s p90 %.1f s; errors %d; empty orders %d; cost $%.3f"
          % (ms[len(ms) // 2] / 1000, ms[int(len(ms) * .9)] / 1000, sum(1 for r in recs if r["error"]),
             sum(1 for r in recs if not r["order"]), sum(r["cost"] or 0 for r in recs)))


if __name__ == "__main__":
    asyncio.run(main())

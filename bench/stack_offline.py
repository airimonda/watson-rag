#!/usr/bin/env python3
"""Offline test of two retrieval stacks, scored with crb's nDCG@10 on the tuning packs. No judges.

First stage for both: BM25 + snowflake-arctic-embed-s dense pages, weighted RRF (dense weight 1), top --cands pages.
  A: minimax (reasoning low) picks the 10 best pages from 600-character excerpts (same prompt as rerank_offline.py).
  B: cross-encoder ms-marco-MiniLM-L-6-v2 on CPU (4 threads) scores 1500-character excerpts and reorders the pages.
Pages beyond the candidates keep their fused order. Same questions as rerank_offline.py (50 per train pack, 100
pharmaceuticals). Needs the cached chunk embeddings from bench/embed_swap_offline.py. LLM results are cached.

    python bench/stack_offline.py [--per-pack 50] [--valid-n 100] [--cands 30]
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from sweep_retrieval2 import TRAIN, VALID, Pack, ndcg_at_k  # noqa: E402
from sweep_retrieval import load_pack, page_id  # noqa: E402
from rerank_offline import PROMPT, bm25_pages, page_texts  # noqa: E402
from embed_swap_offline import MODELS, PageIndex, chunk_rows, fuse  # noqa: E402
from docqa import llm as llm_mod  # noqa: E402

EMBED = "snowflake-arctic-embed-s"
CE = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def pct(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(len(vals) * q))]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/crb-tune")
    ap.add_argument("--index-root", default="~/crb-tune-index/potion-base-8M")
    ap.add_argument("--dense-root", default="~/crb-tune-index/dense")
    ap.add_argument("--per-pack", type=int, default=50)
    ap.add_argument("--valid-n", type=int, default=100)
    ap.add_argument("--cands", type=int, default=30)
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--cache", default=str(ROOT / "eval" / "tune" / "sweeps" / "stack_offline_cache.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "tune" / "sweeps"))
    a = ap.parse_args()
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    torch.set_num_threads(4)
    data, ix, dense_root = (Path(p).expanduser() for p in (a.data, a.index_root, a.dense_root))
    hf_id, qpre, _ = MODELS[EMBED]
    embedder = SentenceTransformer(hf_id, device="cpu")
    ce = CrossEncoder(CE, device="cpu")
    llm = llm_mod.LLM(fallback=None)
    tag = "fused-%s-w%g|%s|low|%d|600" % (EMBED, a.weight, llm_mod.default_model(), a.cands)
    cache = {}
    if os.path.exists(a.cache):
        for r in map(json.loads, open(a.cache)):
            if r["tag"] == tag:
                cache[(r["pack"], r["qid"])] = r
    out = open(a.cache, "a")
    sem = asyncio.Semaphore(a.concurrency)
    systems = ["bm25", "fused", "A_fused_llm", "B_fused_minilm"]
    scores, ce_ms, q_ms = {}, [], []
    for pname in TRAIN + [VALID]:
        n = a.valid_n if pname == VALID else a.per_pack
        pack = Pack(str(ix / pname / "docs.sqlite"), load_pack(data, pname)[:n])
        ids, texts = chunk_rows(pack)
        emb = np.load(dense_root / EMBED / (pname + ".npy")).astype(np.float32)
        if len(emb) != len(ids):
            sys.exit("%s: cached embeddings (%d) do not match chunks (%d); rerun embed_swap_offline.py" % (pname, len(emb), len(ids)))
        pindex = PageIndex(pack, ids)

        async def one(qid, q, rel):
            bm = bm25_pages(pack, q)
            if ndcg_at_k([page_id(f) for f in bm][:10], rel, 10) is None:
                return None
            t = time.monotonic()
            qv = embedder.encode([qpre + q], normalize_embeddings=True, convert_to_numpy=True)[0]
            fused = fuse(bm, pindex.rank(emb @ qv), a.weight)
            q_ms.append((time.monotonic() - t) * 1000)
            cands = fused[:a.cands]
            rest = fused[a.cands:]
            # B: cross-encoder on CPU
            long_texts = page_texts(pack.conn, cands, 1500)
            t = time.monotonic()
            s = ce.predict([(q, long_texts[f]) for f in cands], batch_size=len(cands), show_progress_bar=False)
            ce_ms.append((time.monotonic() - t) * 1000)
            b_order = [cands[i] for i in np.argsort(-np.asarray(s), kind="stable")] + rest
            # A: LLM picks the 10 best
            key = (pname, qid)
            if key not in cache:
                short = page_texts(pack.conn, cands, 600)
                listing = "\n".join("[%d] %s" % (i + 1, short[f]) for i, f in enumerate(cands))
                t = time.monotonic()
                try:
                    async with sem:
                        res = await llm.complete([{"role": "system", "content": PROMPT},
                                                  {"role": "user", "content": "QUESTION: %s\n\nPAGES:\n%s" % (q, listing)}],
                                                 max_tokens=1200, effort="low")
                    text, cost, err = res["text"], res.get("cost", 0.0), None
                except Exception as e:  # noqa: BLE001
                    text, cost, err = "", 0.0, str(e)[:200]
                order = []
                for m in re.findall(r"\d+", text):
                    i = int(m) - 1
                    if 0 <= i < len(cands) and i not in order:
                        order.append(i)
                rec = {"tag": tag, "pack": pname, "qid": qid, "order": order[:10],
                       "ms": round((time.monotonic() - t) * 1000), "cost": cost, "error": err}
                cache[key] = rec
                out.write(json.dumps(rec) + "\n")
                out.flush()
            picked = [cands[i] for i in cache[key]["order"]]
            a_order = picked + [f for f in fused if f not in picked]
            return {name: ndcg_at_k([page_id(f) for f in order][:10], rel, 10)
                    for name, order in zip(systems, [bm, fused, a_order, b_order])}

        rows = [r for r in await asyncio.gather(*(one(*x) for x in pack.qs)) if r]
        scores[pname] = {s: 100 * sum(r[s] for r in rows) / len(rows) for s in systems}
        print("%-28s n %3d  " % (pname, len(rows)) + "  ".join("%s %.2f" % (s, scores[pname][s]) for s in systems), flush=True)
    await llm.aclose()
    out.close()

    recs = list(cache.values())
    llm_ms = [r["ms"] for r in recs if r["ms"]]
    cost = sum(r["cost"] or 0 for r in recs)
    train = {s: sum(scores[p][s] for p in TRAIN) / len(TRAIN) for s in systems}
    stamp = time.strftime("%Y%m%d-%H%M")
    lines = ["# Retrieval stacks: BM25 + %s fusion, then LLM or MiniLM rerank (page nDCG@10)" % EMBED, "",
             "Questions: %d per train pack, %d %s. Fusion weight %g, %d candidates. Earlier reference rows: LLM rerank "
             "on BM25 28.41 / 64.56, MiniLM on BM25 25.52 / 58.77." % (a.per_pack, a.valid_n, VALID, a.weight, a.cands), "",
             "| system | " + " | ".join(p.replace("vidore_v3_", "") for p in TRAIN) + " | train mean | pharma |",
             "|" + "---|" * (len(TRAIN) + 3)]
    for s in systems:
        lines.append("| %s | " % s + " | ".join("%.2f" % scores[p][s] for p in TRAIN) + " | %.2f | %.2f |" % (train[s], scores[VALID][s]))
    lines += ["", "Latency (Mac): query embed + fusion p50 %.0f ms; MiniLM CPU 4 threads p50 %.0f ms / p90 %.0f ms; "
              "LLM rerank p50 %.1f s / p90 %.1f s (concurrency %d, so queueing included). LLM cost $%.3f, errors %d."
              % (pct(q_ms, .5), pct(ce_ms, .5), pct(ce_ms, .9), pct(llm_ms, .5) / 1000, pct(llm_ms, .9) / 1000,
                 a.concurrency, cost, sum(1 for r in recs if r["error"]))]
    Path(a.out_dir, "stack_%s.md" % stamp).write_text("\n".join(lines) + "\n")
    Path(a.out_dir, "stack_%s.json" % stamp).write_text(json.dumps({"scores": scores, "train": train, "cost": cost}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(main())

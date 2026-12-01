#!/usr/bin/env python3
"""Offline test of LLM query rewriting for BM25 page retrieval. No judges: scored with crb's nDCG@10.

For every question the model writes 3 alternative keyword queries. Three variants are scored with
Watson's BM25 setup (same question sets, stop words, pool 50 and page ranking as bench/rerank_offline.py):

  original       the question alone (must reproduce train mean 22.04, pharmaceuticals 55.65)
  fused          original + 3 rewrites, chunk RRF scores summed over the queries as store.search does
                 (1/(60+rank+1) per query), a page scores as its best chunk
  rewrites_only  the 3 rewrites without the original

Also reports gold_in_context (a gold page among the 12 prefetched chunks, at most 3 per page) and the
latency / cost of the rewrite call. The first --timing-n questions (spread over the packs) are called
one at a time for honest latency; the rest run --concurrency at a time. Results are cached in --cache.
Writes eval/tune/sweeps/rewrite_<YYYYMMDD-HHMM>.md and .json.

    python bench/rewrite_offline.py [--per-pack 50] [--effort low]
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from sweep_retrieval2 import TRAIN, VALID, Pack, ndcg_at_k, RRF_K, PREFETCH_K, PER_FILE  # noqa: E402
from sweep_retrieval import load_pack, page_id  # noqa: E402
from docqa import llm as llm_mod  # noqa: E402
from docqa.harness import REWRITE_PROMPT as PROMPT, parse_rewrites  # noqa: E402

SELF_CHECK = {"train": 22.04, "pharma": 55.65}
VARIANTS = ["original", "fused", "rewrites_only"]


def rank(pack, queries):
    """-> (pages best first, prefetch page list). Chunk scores summed over queries, page = best chunk."""
    score, first = {}, {}
    for q in queries:
        for r, cid in enumerate(pack.hits(q, 50, "base", False)):
            score[cid] = score.get(cid, 0.0) + 1.0 / (RRF_K + r + 1)
            first.setdefault(cid, len(first))
    chunks = sorted(score, key=lambda c: (-score[c], first[c]))
    pages, per_page = [], {}
    for cid in chunks:
        f = pack.file_of[cid]
        if f not in per_page:
            pages.append(f)
        per_page.setdefault(f, []).append(cid)
    ctx = []
    for f in pages:
        ctx += [f] * min(PER_FILE, len(per_page[f]))
        if len(ctx) >= PREFETCH_K:
            break
    return pages, ctx[:PREFETCH_K]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/crb-tune")
    ap.add_argument("--index-root", default="~/crb-tune-index/potion-base-8M")
    ap.add_argument("--per-pack", type=int, default=50)
    ap.add_argument("--valid-n", type=int, default=100)
    ap.add_argument("--timing-n", type=int, default=30)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--model", default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-cost", type=float, default=0.50)
    ap.add_argument("--no-llm", action="store_true", help="only score the original variant (self-check)")
    ap.add_argument("--cache", default=str(ROOT / "eval" / "tune" / "sweeps" / "rewrite_offline_cache.jsonl"))
    a = ap.parse_args()
    data, ix = Path(a.data).expanduser(), Path(a.index_root).expanduser()
    model = a.model or llm_mod.default_model()
    tag = "%s|%s" % (model, a.effort)
    cache = {}
    if os.path.exists(a.cache):
        for r in map(json.loads, open(a.cache)):
            if r["tag"] == tag and not r["error"]:
                cache[(r["pack"], r["qid"])] = r
    packs, items = {}, []
    for pname in TRAIN + [VALID]:
        n = a.valid_n if pname == VALID else a.per_pack
        qs = load_pack(data, pname)[:n]
        packs[pname] = Pack(str(ix / pname / "docs.sqlite"), qs)
        items += [(pname, qid, q) for qid, q, _ in qs]
    # timing subset: the first few questions of every pack, sequential
    per = max(1, a.timing_n // len(packs))
    timing_keys = set()
    for pname in packs:
        timing_keys.update((pname, qid) for qid, _, _ in packs[pname].qs[:per])
    llm = llm_mod.LLM(model=model, fallback=None)
    out = open(a.cache, "a")
    spent = [sum(r["cost"] or 0 for r in cache.values())]
    sem = asyncio.Semaphore(a.concurrency)

    async def rewrite(pname, qid, q):
        key = (pname, qid)
        if key in cache or a.no_llm:
            return
        if spent[0] > a.max_cost:
            raise SystemExit("cost cap %.2f reached" % a.max_cost)
        t = time.monotonic()
        try:
            res = await llm.complete([{"role": "system", "content": PROMPT}, {"role": "user", "content": q}],
                                     max_tokens=400, effort=a.effort)
            text, cost, err = res["text"], res.get("cost") or 0.0, None
        except Exception as e:
            text, cost, err = "", 0.0, str(e)[:200]
        rec = {"tag": tag, "pack": pname, "qid": qid, "rewrites": parse_rewrites(text), "raw": text,
               "ms": round((time.monotonic() - t) * 1000), "cost": cost, "error": err,
               "sequential": key in timing_keys}
        spent[0] += cost
        if not err:
            cache[key] = rec
        out.write(json.dumps(rec) + "\n")
        out.flush()

    seq = [x for x in items if (x[0], x[1]) in timing_keys]
    rest = [x for x in items if (x[0], x[1]) not in timing_keys]
    for x in seq:
        await rewrite(*x)

    async def guarded(x):
        async with sem:
            await rewrite(*x)
    await asyncio.gather(*(guarded(x) for x in rest))
    await llm.aclose()
    out.close()

    per_pack = {}
    for pname, pack in packs.items():
        sc = {v: ([], []) for v in VARIANTS}
        failed = 0
        for qid, q, rel in pack.qs:
            rw = cache.get((pname, qid), {}).get("rewrites") or []
            if not rw:
                failed += 1
            for v, queries in (("original", [q]), ("fused", [q] + rw), ("rewrites_only", rw or [q])):
                pages, ctx = rank(pack, queries)
                nd = ndcg_at_k([page_id(f) for f in pages][:10], rel, 10)
                if nd is not None:
                    sc[v][0].append(nd)
                    sc[v][1].append(1.0 if any(page_id(f) in rel for f in ctx) else 0.0)
        per_pack[pname] = {"n": len(sc["original"][0]), "no_rewrites": failed,
                           **{v: {"ndcg10": 100 * sum(sc[v][0]) / len(sc[v][0]),
                                  "gold_in_context": sum(sc[v][1]) / len(sc[v][1])} for v in VARIANTS}}

    def mean(v, k):
        return sum(per_pack[p][v][k] for p in TRAIN) / len(TRAIN)

    def pct(xs, p):
        return xs[min(len(xs) - 1, int(len(xs) * p))] / 1000 if xs else float("nan")

    wanted = {(p, q) for p, q, _ in items}
    recs = [r for k, r in cache.items() if k in wanted]
    seq_ms = sorted(r["ms"] for r in recs if r["sequential"])
    all_ms = sorted(r["ms"] for r in recs)
    cost = sum(r["cost"] for r in recs)
    summary = {
        "model": model, "effort": a.effort, "calls": len(recs), "cost_usd": round(cost, 5),
        "cost_per_call_usd": round(cost / max(1, len(recs)), 6),
        "latency_sequential_s": {"n": len(seq_ms), "p50": pct(seq_ms, .5), "p90": pct(seq_ms, .9)},
        "latency_concurrent_s": {"n": len(all_ms), "p50": pct(all_ms, .5), "p90": pct(all_ms, .9)},
        "train_mean": {v: {"ndcg10": mean(v, "ndcg10"), "gold_in_context": mean(v, "gold_in_context")} for v in VARIANTS},
        "pharma": {v: per_pack[VALID][v] for v in VARIANTS}, "per_pack": per_pack,
        "self_check": {"train": mean("original", "ndcg10"), "pharma": per_pack[VALID]["original"]["ndcg10"],
                       "expected": SELF_CHECK},
    }
    ok = (abs(summary["self_check"]["train"] - SELF_CHECK["train"]) <= 0.1
          and abs(summary["self_check"]["pharma"] - SELF_CHECK["pharma"]) <= 0.1)
    print("self-check original: train %.2f (22.04), pharma %.2f (55.65) -> %s"
          % (summary["self_check"]["train"], summary["self_check"]["pharma"], "OK" if ok else "MISMATCH"))
    if a.no_llm:
        return
    stamp = time.strftime("%Y%m%d-%H%M")
    base = ROOT / "eval" / "tune" / "sweeps" / ("rewrite_%s" % stamp)
    json.dump(summary, open(str(base) + ".json", "w"), indent=1)
    lines = ["# Query rewriting for BM25 page retrieval (offline, %s)" % stamp, "",
             "Model %s, reasoning effort %s, 3 rewrites per question, no judge calls. nDCG@10 (0-100) with crb's scorer; "
             "gold_in_context = a gold page among the %d prefetched chunks (max %d per page)." % (model, a.effort, PREFETCH_K, PER_FILE),
             "Self-check of `original` vs BM25 reference (train 22.04, pharma 55.65): train %.2f, pharma %.2f -> %s."
             % (summary["self_check"]["train"], summary["self_check"]["pharma"], "OK" if ok else "MISMATCH"), "",
             "| pack | n | no rewrites | original nDCG / ctx | fused nDCG / ctx | rewrites-only nDCG / ctx |", "|---|---|---|---|---|---|"]
    for p in TRAIN + [VALID]:
        r = per_pack[p]
        lines.append("| %s%s | %d | %d | %s |" % (p, " (validation)" if p == VALID else "", r["n"], r["no_rewrites"],
                     " | ".join("%.2f / %.3f" % (r[v]["ndcg10"], r[v]["gold_in_context"]) for v in VARIANTS)))
    lines.append("| train mean | | | %s |" % " | ".join("%.2f / %.3f" % (mean(v, "ndcg10"), mean(v, "gold_in_context")) for v in VARIANTS))
    lines += ["", "Packs where fused beats original (train): %d/4; rewrites-only beats original: %d/4."
              % (sum(per_pack[p]["fused"]["ndcg10"] > per_pack[p]["original"]["ndcg10"] for p in TRAIN),
                 sum(per_pack[p]["rewrites_only"]["ndcg10"] > per_pack[p]["original"]["ndcg10"] for p in TRAIN)),
              "", "## Rewrite call", "",
              "- calls: %d, cost $%.4f total, $%.5f per call" % (len(recs), cost, cost / max(1, len(recs))),
              "- latency, one call at a time (n=%d): p50 %.2f s, p90 %.2f s" % (len(seq_ms), pct(seq_ms, .5), pct(seq_ms, .9)),
              "- latency, %d at a time (n=%d): p50 %.2f s, p90 %.2f s" % (a.concurrency, len(all_ms), pct(all_ms, .5), pct(all_ms, .9)),
              "", "## Sample rewrites", ""]
    qtext = {(p, qid): q for p, qid, q in items}
    for r in recs[:6]:
        lines.append("- %s -> %s" % (qtext[(r["pack"], r["qid"])], " / ".join(r["rewrites"])))
    open(str(base) + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", str(base) + ".md")


if __name__ == "__main__":
    asyncio.run(main())

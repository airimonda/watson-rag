#!/usr/bin/env python3
"""Does the wired stack A reproduce the offline numbers of bench/stack_offline.py? No judges.

The pages come from the adapter's own retrieve call (bench/crb_adapter.do_retrieve: docqa.store.search
with per_file=1, then docqa.rerank when WATSON_RERANK=llm), run on the arctic-embed indexes that
bench/reembed_index.py builds. Same questions as stack_offline.py (50 per training pack, 100 pharmaceuticals),
scored with crb's nDCG@10 over the first 10 pages. Three systems:

  bm25     WATSON_SEARCH=bm25 (keyword search only)
  fused    BM25 + snowflake-arctic-embed-s, weighted RRF with the dense list over every chunk
  rerank   fused, then the LLM picks the 10 best of the top 30 pages (docqa.rerank)

Pass bars against the offline run (eval/tune/sweeps/stack_20261201-2234.md): fusion within 0.5 and
fusion + rerank within 1.5 of 29.62 / 58.70 and 34.24 / 67.65 (LLM noise).

Also measures the rerank call sequentially (concurrency 1) on --latency-n pharmaceuticals questions:
p50 / p90 of the call, how many took longer than the 4 s default timeout, and the cost.

    [CRB_FUSE=chunk|file] python bench/stack_wired_check.py [--index-root ~/crb-tune-index/arctic-s-onnx] [--fusion-only]
        [--concurrency 8] [--timeout 30] [--latency-n 30]

Settings used unless already in the environment: WATSON_EMBED_MODEL=models/snowflake-arctic-embed-s,
WATSON_VEC_POOL=all, WATSON_RERANK=llm. --timeout sets WATSON_RERANK_TIMEOUT for the quality run (default 30, so a slow API
call does not hide what the stack can do; the latency run reports how often 4 s would have been too short).
"""
import argparse
import asyncio
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

OFFLINE = {"bm25": (22.04, 55.65), "fused": (29.62, 58.70), "rerank": (34.24, 67.65)}
BARS = {"bm25": 0.1, "fused": 0.5, "rerank": 1.5}


def pct(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(len(vals) * q))] if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/crb-tune")
    ap.add_argument("--index-root", default="~/crb-tune-index/arctic-s-onnx")
    ap.add_argument("--per-pack", type=int, default=50)
    ap.add_argument("--valid-n", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--latency-n", type=int, default=30)
    ap.add_argument("--fusion-only", action="store_true", help="skip every LLM call (bm25 and fused only)")
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "tune" / "sweeps"))
    a = ap.parse_args()
    os.environ.setdefault("WATSON_EMBED_MODEL", str(ROOT / "models" / "snowflake-arctic-embed-s"))
    os.environ.setdefault("WATSON_VEC_POOL", "all")
    os.environ["WATSON_RERANK_TIMEOUT"] = str(a.timeout)
    os.environ.pop("WATSON_SEARCH", None)
    if not a.fusion_only:
        os.environ.setdefault("WATSON_RERANK", "llm")   # so the adapter version string says what ran

    import crb_adapter
    from docqa import embed, rerank, store
    from sweep_retrieval import load_pack
    from sweep_retrieval2 import TRAIN, VALID, ndcg_at_k

    crb_adapter.DATA = Path(a.index_root).expanduser()
    data = Path(a.data).expanduser()
    calls = []            # one record per rerank call: seconds, cost, error
    real_rerank = rerank.rerank

    async def timed_rerank(llm, question, candidates, **kw):
        stats = {}
        t = time.monotonic()
        out = await real_rerank(llm, question, candidates, stats=stats, **kw)
        calls.append({"s": time.monotonic() - t, **stats})
        return out

    rerank.rerank = timed_rerank
    emb = embed.get()
    if emb is None:
        sys.exit("no embedder: check WATSON_EMBED_MODEL")
    print("embedder %s dim %d; adapter version %s; fusion %s; vec pool %s; rerank timeout %.0f s"
          % (emb.name, emb.dim, crb_adapter.VERSION, crb_adapter.FUSE, store.default_vec_pool(), a.timeout), flush=True)

    def pages(collection, q, system):
        if system == "bm25":
            os.environ["WATSON_SEARCH"] = "bm25"
        else:
            os.environ.pop("WATSON_SEARCH", None)
        rerank.ENABLED = system == "rerank"
        return crb_adapter.do_retrieve(collection, q, 10)

    systems = ["bm25", "fused"] + ([] if a.fusion_only else ["rerank"])
    scores, search_ms = {}, []
    for pname in TRAIN + [VALID]:
        n = a.valid_n if pname == VALID else a.per_pack
        qs = load_pack(data, pname)[:n]
        rows = []
        # bm25 and fused are cheap and run in this thread (the env switches are process-wide, so no overlap)
        per_q = {}
        for system in ("bm25", "fused"):
            for qid, q, rel in qs:
                t = time.monotonic()
                per_q[(system, qid)] = pages(pname, q, system)
                if system == "fused":
                    search_ms.append((time.monotonic() - t) * 1000)
        if "rerank" in systems:
            rerank.ENABLED = True
            os.environ.pop("WATSON_SEARCH", None)
            with ThreadPoolExecutor(a.concurrency) as ex:
                futs = {qid: ex.submit(crb_adapter.do_retrieve, pname, q, 10) for qid, q, rel in qs}
                for qid, f in futs.items():
                    per_q[("rerank", qid)] = f.result()
        for qid, q, rel in qs:
            r = {s: ndcg_at_k(per_q[(s, qid)][:10], rel, 10) for s in systems}
            if r["bm25"] is not None:
                rows.append(r)
        scores[pname] = {s: 100 * sum(r[s] for r in rows) / len(rows) for s in systems}
        scores[pname]["n"] = len(rows)
        print("%-28s n %3d  " % (pname, len(rows)) + "  ".join("%s %.2f" % (s, scores[pname][s]) for s in systems), flush=True)

    train = {s: sum(scores[p][s] for p in TRAIN) / len(TRAIN) for s in systems}
    pharma = {s: scores[VALID][s] for s in systems}
    quality_calls = list(calls)

    # sequential rerank latency on pharmaceuticals questions
    lat = []
    if not a.fusion_only and a.latency_n:
        calls.clear()
        rerank.ENABLED = True
        os.environ.pop("WATSON_SEARCH", None)
        for qid, q, rel in load_pack(data, VALID)[:a.latency_n]:
            t = time.monotonic()
            crb_adapter.do_retrieve(VALID, q, 10)
            lat.append(time.monotonic() - t)
        lat_calls = list(calls)

    lines = ["# Stack A wired into the adapter: parity with the offline stack test (page nDCG@10)", "",
             "Pages from `crb_adapter.do_retrieve` (store.search per_file=1, then docqa.rerank) on indexes embedded with the ONNX "
             "backend (%s, dim %d, query prefix, dense list over %s chunks, fusion at %s level). Adapter version `%s`. Questions: %d per training "
             "pack, %d %s." % (emb.name, emb.dim, "all" if store.default_vec_pool() is None else store.default_vec_pool(),
                               crb_adapter.FUSE, crb_adapter.VERSION, a.per_pack, a.valid_n, VALID), "",
             "| system | " + " | ".join(p.replace("vidore_v3_", "") for p in TRAIN) + " | train mean | pharma | offline train / pharma | gap | bar | pass |",
             "|" + "---|" * (len(TRAIN) + 7)]
    all_pass = True
    for s in systems:
        off_t, off_p = OFFLINE[s]
        gap = max(abs(train[s] - off_t), abs(pharma[s] - off_p))
        ok = gap <= BARS[s]
        all_pass &= ok
        lines.append("| %s | " % s + " | ".join("%.2f" % scores[p][s] for p in TRAIN)
                     + " | %.2f | %.2f | %.2f / %.2f | %.2f | %.1f | %s |" % (train[s], pharma[s], off_t, off_p, gap, BARS[s], "yes" if ok else "NO"))
    lines += ["", "Fusion query path (embed + search + page dedupe, Mac CPU): p50 %.0f ms, p90 %.0f ms." % (pct(search_ms, .5), pct(search_ms, .9))]
    if quality_calls:
        errs = [c["error"] for c in quality_calls if c["error"]]
        lines.append("Quality run: %d rerank calls at concurrency %d, timeout %.0f s, %d without a usable reply (%s), cost $%.4f."
                     % (len(quality_calls), a.concurrency, a.timeout, len(errs), ", ".join(sorted(set(errs))) or "none",
                        sum(c["cost"] for c in quality_calls)))
    if lat:
        ms = [c["s"] * 1000 for c in lat_calls]
        lines.append("Sequential rerank latency, %d pharmaceuticals questions (concurrency 1, timeout %.0f s): call p50 %.2f s, p90 %.2f s, max %.2f s; "
                     "%d of %d took longer than the 4 s default timeout; whole /retrieve p50 %.2f s, p90 %.2f s; cost $%.4f."
                     % (len(lat_calls), a.timeout, pct(ms, .5) / 1000, pct(ms, .9) / 1000, max(ms) / 1000, sum(1 for m in ms if m > 4000),
                        len(ms), pct(lat, .5), pct(lat, .9), sum(c["cost"] for c in lat_calls)))
    lines.append("")
    lines.append("Result: %s" % ("PASS, the wired stack reproduces the offline numbers within the bars." if all_pass else "MISSED a bar, see the gap column."))
    stamp = time.strftime("%Y%m%d-%H%M")
    Path(a.out_dir, "stack_wired_%s.md" % stamp).write_text("\n".join(lines) + "\n")
    Path(a.out_dir, "stack_wired_%s.json" % stamp).write_text(json.dumps(
        {"scores": scores, "train": train, "pharma": pharma, "version": crb_adapter.VERSION,
         "latency_s": lat, "rerank_calls": quality_calls, "latency_calls": lat_calls if lat else []}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Offline test of pretrained cross-encoder reranking for retrieval, scored with crb's nDCG@10 on the tuning packs.

Mirrors bench/rerank_offline.py (same questions, same BM25 pages, same --cands) but replaces the LLM with a
cross-encoder that scores (question, page excerpt) pairs. Variants per model x chars:
  replace: top --cands pages reordered by CE score; pages beyond keep BM25 order
  fusion : top --cands pages reordered by RRF (k=60) of BM25 rank and CE rank
The sweep runs on MPS. Then the best 2 models (by train mean) are timed on CPU with 4 threads (rough Pi 5 proxy).
Writes eval/tune/sweeps/rerank_ce_<stamp>.md and .json.

    python bench/rerank_ce_offline.py [--per-pack 50] [--cands 30] [--chars 600 1500]
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from sweep_retrieval2 import TRAIN, VALID, Pack, ndcg_at_k  # noqa: E402
from sweep_retrieval import load_pack, page_id  # noqa: E402
from rerank_offline import page_texts, bm25_pages  # noqa: E402

MODELS = ["cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base", "BAAI/bge-reranker-v2-m3",
          "mixedbread-ai/mxbai-rerank-xsmall-v1"]
RRF_K = 60


def reorder(cands, ce, mode):
    """cands in BM25 order, ce = score per cand. Returns reordered cands."""
    ce_rank = {i: r for r, i in enumerate(sorted(range(len(cands)), key=lambda i: -ce[i]))}
    if mode == "replace":
        idx = sorted(range(len(cands)), key=lambda i: ce_rank[i])
    else:
        idx = sorted(range(len(cands)), key=lambda i: -(1 / (RRF_K + i + 1) + 1 / (RRF_K + ce_rank[i] + 1)))
    return [cands[i] for i in idx]


def rss_mb():
    return psutil.Process().memory_info().rss / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/crb-tune")
    ap.add_argument("--index-root", default="~/crb-tune-index/potion-base-8M")
    ap.add_argument("--per-pack", type=int, default=50)
    ap.add_argument("--valid-n", type=int, default=100)
    ap.add_argument("--cands", type=int, default=30)
    ap.add_argument("--chars", type=int, nargs="+", default=[600, 1500])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--timing-n", type=int, default=50)
    a = ap.parse_args()
    from sentence_transformers import CrossEncoder
    data, ix = Path(a.data).expanduser(), Path(a.index_root).expanduser()
    packs = {}
    for pname in TRAIN + [VALID]:
        qs = load_pack(data, pname)[:a.valid_n if pname == VALID else a.per_pack]
        pack = Pack(str(ix / pname / "docs.sqlite"), qs)
        items = []
        for qid, q, rel in qs:
            pages = bm25_pages(pack, q)
            texts = page_texts(pack.conn, pages[:a.cands], max(a.chars))
            items.append((q, rel, pages, texts))
        packs[pname] = items

    def score(variant):
        out = {}
        for pname, items in packs.items():
            vals = []
            for q, rel, pages, texts in items:
                if ndcg_at_k([page_id(f) for f in pages][:10], rel, 10) is None:
                    continue  # same filter as rerank_offline.py
                vals.append(ndcg_at_k([page_id(f) for f in variant(pname, q, pages)][:10], rel, 10))
            out[pname] = 100 * sum(vals) / len(vals)
        return out

    def summarize(per):
        return {"packs": {p: round(v, 2) for p, v in per.items()},
                "train_mean": round(sum(per[p] for p in TRAIN) / len(TRAIN), 2), "pharma": round(per[VALID], 2)}

    results = {"bm25": summarize(score(lambda p, q, pages: pages))}
    print("BM25", results["bm25"], flush=True)
    failed = {}
    for m in a.models:
        try:
            ce = CrossEncoder(m, device=a.device, max_length=512)
        except Exception as e:
            failed[m] = str(e)[:200].replace("\n", " ")
            print("SKIP", m, failed[m], flush=True)
            continue
        for chars in a.chars:
            cache = {}
            t0 = time.monotonic()
            for pname, items in packs.items():
                for q, rel, pages, texts in items:
                    c = pages[:a.cands]
                    cache[(pname, q)] = [float(s) for s in ce.predict([(q, texts[f][:chars]) for f in c],
                                                                       batch_size=a.batch, show_progress_bar=False)]
            for mode in ("replace", "fusion"):
                res = summarize(score(lambda p, q, pages, mode=mode: reorder(pages[:a.cands], cache[(p, q)], mode)
                                      + pages[a.cands:]))
                res["sweep_s"] = round(time.monotonic() - t0)
                results["%s|%d|%s" % (m, chars, mode)] = res
                print(m, chars, mode, res, flush=True)
        del ce
        if a.device == "mps":
            torch.mps.empty_cache()

    # CPU latency for the best 2 models (by best train mean over their configs)
    best = {}
    for k, v in results.items():
        if k == "bm25":
            continue
        m, chars, mode = k.split("|")
        if m not in best or v["train_mean"] > best[m][1]:
            best[m] = (int(chars), v["train_mean"])
    top2 = sorted(best, key=lambda m: -best[m][1])[:2]
    torch.set_num_threads(4)
    lat = {}
    qs = [(q, pages[:a.cands], texts) for q, rel, pages, texts in packs[VALID]][:a.timing_n]
    for m in top2:
        chars = best[m][0]
        before = rss_mb()
        ce = CrossEncoder(m, device="cpu", max_length=512)
        after = rss_mb()
        params = sum(p.numel() for p in ce.model.parameters())
        ce.predict([(qs[0][0], qs[0][2][f][:chars]) for f in qs[0][1]], batch_size=a.cands, show_progress_bar=False)  # warmup
        ts = []
        for q, c, texts in qs:
            t = time.monotonic()
            ce.predict([(q, texts[f][:chars]) for f in c], batch_size=a.cands, show_progress_bar=False)
            ts.append(time.monotonic() - t)
        ts.sort()
        lat[m] = {"chars": chars, "p50_s": round(ts[len(ts) // 2], 3), "p90_s": round(ts[int(len(ts) * .9)], 3),
                  "params_M": round(params / 1e6, 1), "fp32_MB": round(params * 4 / 2**20),
                  "rss_delta_MB": round(after - before), "n": len(ts)}
        print(m, lat[m], flush=True)
        del ce

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    outdir = ROOT / "eval" / "tune" / "sweeps"
    (outdir / ("rerank_ce_%s.json" % stamp)).write_text(json.dumps(
        {"results": results, "latency": lat, "failed": failed, "args": vars(a)}, indent=1))
    short = {p: p.replace("vidore_v3_", "") for p in TRAIN + [VALID]}
    L = ["# Cross-encoder reranking, offline (%s)" % stamp, "",
         "BM25 top %d pages, excerpt chars as listed, same questions as rerank_offline.py (%d per train pack, %d pharma). "
         "nDCG@10 x100. LLM rerank reference: train mean 28.41, pharma 64.56." % (a.cands, a.per_pack, a.valid_n), "",
         "| config | " + " | ".join(short[p] for p in TRAIN) + " | train mean | pharma (valid) |",
         "|---|" + "---|" * (len(TRAIN) + 2)]
    for k, v in results.items():
        name = "BM25" if k == "bm25" else k.replace("|", " / ")
        L.append("| %s | %s | %.2f | %.2f |" % (name, " | ".join("%.2f" % v["packs"][p] for p in TRAIN),
                                                  v["train_mean"], v["pharma"]))
    L += ["", "## CPU latency (4 threads, %d pairs per question in one batch, %d questions)" % (a.cands, a.timing_n), "",
          "| model | chars | p50 s | p90 s | params M | fp32 MB | RSS delta MB |", "|---|---|---|---|---|---|---|"]
    for m, v in lat.items():
        L.append("| %s | %d | %.3f | %.3f | %s | %s | %s |" % (m, v["chars"], v["p50_s"], v["p90_s"], v["params_M"],
                                                               v["fp32_MB"], v["rss_delta_MB"]))
    if failed:
        L += ["", "Skipped: " + "; ".join("%s (%s)" % kv for kv in failed.items())]
    (outdir / ("rerank_ce_%s.md" % stamp)).write_text("\n".join(L) + "\n")
    print("wrote", outdir / ("rerank_ce_%s.md" % stamp))


if __name__ == "__main__":
    main()

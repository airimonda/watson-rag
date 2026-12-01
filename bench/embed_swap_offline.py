#!/usr/bin/env python3
"""Offline test of pretrained dense embedding models for page retrieval. No LLM calls.

Replaces the Model2Vec static vectors with a pretrained sentence-embedding model and scores crb's nDCG@10
of the page list on the tuning packs (same questions and order as bench/rerank_offline.py: 50 per training
pack, 100 for the validation pack). Per model it reports:

  dense    pages ranked by their best chunk's cosine to the query
  fusion   weighted RRF (k=60) of the BM25 page ranking (rerank_offline.bm25_pages) and the dense page
           ranking, dense weight 0.5 / 1 / 2 (BM25 weight 1)

plus query-encode latency on CPU, corpus-encode throughput on MPS and CPU (Pi ingest cost proxy) and model
RAM. Chunk embeddings are cached under --dense-root/<model>/<pack>.npy (outside the repo).
Results go to eval/tune/sweeps/embed_swap_<time>.md and .json.

    python bench/embed_swap_offline.py [--models bge-small-en-v1.5,e5-small-v2,...] [--per-pack 50] [--valid-n 100]
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from sweep_retrieval2 import TRAIN, VALID, Pack, ndcg_at_k  # noqa: E402
from sweep_retrieval import load_pack, page_id  # noqa: E402
from rerank_offline import bm25_pages  # noqa: E402

BGE_Q = "Represent this sentence for searching relevant passages: "
MODELS = {  # short name -> (hf id, query prefix, passage prefix)
    "bge-small-en-v1.5": ("BAAI/bge-small-en-v1.5", BGE_Q, ""),
    "e5-small-v2": ("intfloat/e5-small-v2", "query: ", "passage: "),
    "snowflake-arctic-embed-s": ("Snowflake/snowflake-arctic-embed-s", BGE_Q, ""),
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", "", ""),
    "bge-base-en-v1.5": ("BAAI/bge-base-en-v1.5", BGE_Q, ""),
}
WEIGHTS = [0.5, 1.0, 2.0]
RRF_K = 60
SELF_CHECK = {"train": 22.04, "valid": 55.65}


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def chunk_rows(pack):
    rows = pack.conn.execute("SELECT id, text FROM chunks ORDER BY id").fetchall()
    return [r[0] for r in rows], [r[1] for r in rows]


def encode_pack(model, passage_prefix, texts, path, batch):
    if path.exists():
        e = np.load(path)
        if len(e) == len(texts):
            return e.astype(np.float32)
    e = model.encode([passage_prefix + x for x in texts], batch_size=batch, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, e.astype(np.float16))
    return e.astype(np.float32)


class PageIndex:
    """Chunk -> page mapping so a page's score is the max over its chunks."""
    def __init__(self, pack, ids):
        names = [pack.file_of[i] for i in ids]
        self.pages = sorted(set(names))
        idx = {f: i for i, f in enumerate(self.pages)}
        page_of = np.array([idx[n] for n in names])
        self.order = np.argsort(page_of, kind="stable")
        sorted_pages = page_of[self.order]
        self.starts = np.flatnonzero(np.r_[True, sorted_pages[1:] != sorted_pages[:-1]])

    def rank(self, chunk_scores, n=100):
        ps = np.maximum.reduceat(chunk_scores[self.order], self.starts)
        top = np.argsort(-ps, kind="stable")[:n]
        return [self.pages[i] for i in top]


def fuse(bm25, dense, w):
    score = {}
    for r, f in enumerate(bm25):
        score[f] = score.get(f, 0.0) + 1.0 / (RRF_K + r + 1)
    for r, f in enumerate(dense):
        score[f] = score.get(f, 0.0) + w / (RRF_K + r + 1)
    first = {}
    for i, f in enumerate(bm25 + dense):
        first.setdefault(f, i)
    return sorted(score, key=lambda f: (-score[f], first[f]))


def score_pack(pack, qs, pindex, emb, qemb):
    """Per-question nDCG@10 for each system, plus the dense-finds-what-BM25-misses flags."""
    rows = []
    for (qid, q, rel), qv in zip(qs, qemb):
        bm = bm25_pages(pack, q)
        base = ndcg_at_k([page_id(f) for f in bm][:10], rel, 10)
        if base is None:
            continue
        dense = pindex.rank(emb @ qv)
        r = {"bm25": base, "dense": ndcg_at_k([page_id(f) for f in dense][:10], rel, 10)}
        for w in WEIGHTS:
            r["fuse%g" % w] = ndcg_at_k([page_id(f) for f in fuse(bm, dense, w)][:10], rel, 10)
        gold_dense10 = any(page_id(f) in rel for f in dense[:10])
        gold_bm30 = any(page_id(f) in rel for f in bm[:30])
        r["dense_only_find"] = gold_dense10 and not gold_bm30
        r["bm_miss30"] = not gold_bm30
        rows.append(r)
    return rows


def mean(rows, key):
    return 100 * sum(r[key] for r in rows) / len(rows)


def speed_tests(st_cls, hf_id, qprefix, ppref, sample_texts, queries, gpu_device):
    import torch
    out = {}
    torch.set_num_threads(4)
    r0 = rss_mb()
    cpu = st_cls(hf_id, device="cpu")
    out["params_mb"] = sum(p.numel() * p.element_size() for p in cpu.parameters()) / 1e6
    lat = []
    cpu.encode([qprefix + queries[0]], convert_to_numpy=True)  # warm up
    for q in queries[:50]:
        t = time.perf_counter()
        cpu.encode([qprefix + q], convert_to_numpy=True)
        lat.append((time.perf_counter() - t) * 1000)
    lat.sort()
    out["q_p50_ms"], out["q_p90_ms"] = lat[len(lat) // 2], lat[int(len(lat) * 0.9)]
    t = time.perf_counter()
    cpu.encode([ppref + x for x in sample_texts], batch_size=32, show_progress_bar=False)
    out["cpu_cps"] = len(sample_texts) / (time.perf_counter() - t)
    out["rss_mb"] = rss_mb() - r0  # peak RSS growth: includes encoding activations, so an upper bound
    del cpu
    gpu = st_cls(hf_id, device=gpu_device)
    if gpu_device == "mps":
        gpu.half()
    gpu.encode([ppref + x for x in sample_texts[:32]], batch_size=32, show_progress_bar=False)  # warm up
    t = time.perf_counter()
    gpu.encode([ppref + x for x in sample_texts], batch_size=64, show_progress_bar=False)
    out["mps_cps"] = len(sample_texts) / (time.perf_counter() - t)
    del gpu
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/crb-tune")
    ap.add_argument("--index-root", default="~/crb-tune-index/potion-base-8M")
    ap.add_argument("--dense-root", default="~/crb-tune-index/dense")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--per-pack", type=int, default=50)
    ap.add_argument("--valid-n", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "tune" / "sweeps"))
    a = ap.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer
    data, ix, dense_root = Path(a.data).expanduser(), Path(a.index_root).expanduser(), Path(a.dense_root).expanduser()
    names = TRAIN + [VALID]
    packs, texts, pidx = {}, {}, {}
    for p in names:
        n = a.valid_n if p == VALID else a.per_pack
        packs[p] = Pack(str(ix / p / "docs.sqlite"), load_pack(data, p)[:n])
        ids, texts[p] = chunk_rows(packs[p])
        pidx[p] = PageIndex(packs[p], ids)

    # Self-check: BM25 reproduces the reference numbers.
    bm = {}
    for p in names:
        vals = [ndcg_at_k([page_id(f) for f in bm25_pages(packs[p], q)][:10], rel, 10) for _, q, rel in packs[p].qs]
        vals = [v for v in vals if v is not None]
        bm[p] = 100 * sum(vals) / len(vals)
    bm_train = sum(bm[p] for p in TRAIN) / len(TRAIN)
    print("BM25 self-check: train mean %.2f (ref %.2f), %s %.2f (ref %.2f)"
          % (bm_train, SELF_CHECK["train"], VALID, bm[VALID], SELF_CHECK["valid"]), flush=True)
    if a.per_pack == 50 and a.valid_n == 100 and (abs(bm_train - SELF_CHECK["train"]) > 0.1 or abs(bm[VALID] - SELF_CHECK["valid"]) > 0.1):
        sys.exit("self-check failed: BM25 numbers differ from reference by more than 0.1")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    results, skipped, speed = {}, {}, {}
    for short in a.models.split(","):
        hf_id, qpre, ppre = MODELS[short]
        try:
            model = SentenceTransformer(hf_id, device=device)
            if device == "mps":
                model.half()  # fp16 on MPS is about 3.5x faster than fp32 and does not change the rankings noticeably
        except Exception as e:  # noqa: BLE001
            skipped[short] = str(e)[:200]
            print("SKIP %s: %s" % (short, skipped[short]), flush=True)
            continue
        t0 = time.time()
        res = {}
        for p in names:
            emb = encode_pack(model, ppre, texts[p], dense_root / short / (p + ".npy"), a.batch)
            qs = packs[p].qs
            qemb = model.encode([qpre + q for _, q, _ in qs], normalize_embeddings=True, convert_to_numpy=True,
                                show_progress_bar=False).astype(np.float32)
            res[p] = score_pack(packs[p], qs, pidx[p], emb, qemb)
        results[short] = res
        del model
        print("%s (%.0fs): " % (short, time.time() - t0) + "  ".join(
            "%s train %.2f pharma %.2f" % (s, sum(mean(res[p], s) for p in TRAIN) / 4, mean(res[VALID], s))
            for s in ["dense"] + ["fuse%g" % w for w in WEIGHTS]), flush=True)
        queries = [q for _, q, _ in packs[VALID].qs]
        speed[short] = speed_tests(SentenceTransformer, hf_id, qpre, ppre, texts[TRAIN[0]][:500], queries, device)
        print("  speed", {k: round(v, 1) for k, v in speed[short].items()}, flush=True)

    stamp = time.strftime("%Y%m%d-%H%M")
    systems = ["dense"] + ["fuse%g" % w for w in WEIGHTS]
    lines = ["# Pretrained dense embeddings vs BM25 (page nDCG@10)", "",
             "Questions: %d per training pack, %d for %s (same as rerank_offline). Fusion = weighted RRF k=60, BM25 weight 1, "
             "weight shown = dense. Embedding device: %s." % (a.per_pack, a.valid_n, VALID, device), "",
             "BM25 self-check: train mean %.2f (ref %.2f), pharma %.2f (ref %.2f)." % (bm_train, SELF_CHECK["train"], bm[VALID], SELF_CHECK["valid"]),
             "", "| model | system | " + " | ".join(p.replace("vidore_v3_", "") for p in TRAIN) + " | train mean | pharma |",
             "|" + "---|" * (len(TRAIN) + 4),
             "| BM25 | bm25 | " + " | ".join("%.2f" % bm[p] for p in TRAIN) + " | %.2f | %.2f |" % (bm_train, bm[VALID])]
    summary = {"bm25": {"per_pack": bm, "train_mean": bm_train}}
    for short, res in results.items():
        summary[short] = {}
        for s in systems:
            per = {p: mean(res[p], s) for p in names}
            tm = sum(per[p] for p in TRAIN) / len(TRAIN)
            summary[short][s] = {"per_pack": per, "train_mean": tm}
            lines.append("| %s | %s | " % (short, s.replace("fuse", "fusion w=")) + " | ".join("%.2f" % per[p] for p in TRAIN)
                         + " | %.2f | %.2f |" % (tm, per[VALID]))
    if results:
        n_valid = len(next(iter(results.values()))[VALID])
        lines += ["", "## Pharma: does dense find pages BM25 misses?", "",
                  "Gold page in dense top 10 but not in BM25 top 30 pages (n = %d questions)." % n_valid, "",
                  "| model | dense-only finds | BM25 misses gold in top 30 |", "|---|---|---|"]
        for short, res in results.items():
            rows = res[VALID]
            summary[short]["pharma_dense_only_find"] = sum(r["dense_only_find"] for r in rows)
            summary[short]["pharma_bm_miss30"] = sum(r["bm_miss30"] for r in rows)
            lines.append("| %s | %d | %d |" % (short, summary[short]["pharma_dense_only_find"], summary[short]["pharma_bm_miss30"]))
    lines += ["", "## Cost (CPU = 4 threads; throughput on a 500-chunk sample of the energy pack)", "",
              "| model | query p50 ms | query p90 ms | MPS chunks/s | CPU chunks/s | weights MB | peak RSS added MB |", "|---|---|---|---|---|---|---|"]
    for short, s in speed.items():
        lines.append("| %s | %.1f | %.1f | %.0f | %.1f | %.0f | %.0f |" % (short, s["q_p50_ms"], s["q_p90_ms"], s["mps_cps"], s["cpu_cps"], s["params_mb"], s["rss_mb"]))
    if skipped:
        lines += ["", "Skipped: " + "; ".join("%s (%s)" % kv for kv in skipped.items())]
    out = Path(a.out_dir)
    (out / ("embed_swap_%s.md" % stamp)).write_text("\n".join(lines) + "\n")
    json.dump({"summary": summary, "speed": speed, "skipped": skipped}, open(out / ("embed_swap_%s.json" % stamp), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

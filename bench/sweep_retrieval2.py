#!/usr/bin/env python3
"""Free retrieval sweep, round 2: how BM25 hits are turned into a page ranking. No LLM calls.

Round 1 (bench/sweep_retrieval.py) picked BM25 alone with prefetch 12. This round tries three general
mechanisms on the same indexes and the same scoring (crb's nDCG@10 of the /retrieve page list, and
gold_in_context = a gold page among the 12 prefetched chunks, at most 3 per page):

  agg      how a page's score is built from its chunks' RRF scores:
           max (today: the best chunk only), sum2 / sum3 (the best 2 / 3 chunks added up)
  pool     how many BM25 chunks are read per question (50 today; aggregation needs more)
  stop     "base" (today's stop words) or "+instr" (also drop instruction words such as explain,
           describe, compare, list, identify: they say what to do, not what to find)
  phrase   also match adjacent word pairs of the question as exact phrases (FTS5 "a b")

Choice rule, as in round 1: a variant beats the current one if, on the 4 training packs, mean nDCG@10
rises by at least 0.5 points, it is not worse on at least 3 of the 4 packs, and mean gold_in_context does
not fall by more than 0.01. The validation pack (pharmaceuticals) is scored for every variant but never
used to choose; the current setup must reproduce round 1's 58.35 there (self-check).

    python bench/sweep_retrieval2.py [--index-root ~/crb-tune-index/potion-base-8M] [--data ~/crb-tune]
"""
import argparse
import itertools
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
for p in (os.path.expanduser("~/Code/me4-rag-bench/.claude/worktrees/custom-sample"), os.path.expanduser("~/Code/me4-rag-bench")):
    if os.path.isdir(os.path.join(p, "crb")):
        sys.path.insert(0, p)
        break
from crb.score.retrieval import ndcg_at_k  # noqa: E402
from docqa import store  # noqa: E402
from sweep_retrieval import load_pack, page_id  # noqa: E402

TRAIN = ["vidore_v3_energy", "vidore_v3_finance_en", "vidore_v3_industrial", "vidore_v3_physics"]
VALID = "vidore_v3_pharmaceuticals"
SELF_CHECK = 58.35
RRF_K, PREFETCH_K, PER_FILE = 60, 12, 3
INSTRUCTION_WORDS = set(
    "explain describe compare contrast list identify provide give tell show discuss summarize summarise "
    "outline according mention mentioned regarding".split())
CURRENT = {"agg": "max", "pool": 50, "stop": "base", "phrase": False}
GRID = {"agg": ["max", "sum2", "sum3"], "pool": [50, 100, 200], "stop": ["base", "+instr"], "phrase": [False, True]}


def match_query(text, stop, phrase, max_terms=40):
    words = re.findall(r"[^\W_]+", text.lower())
    drop = store.STOPWORDS | (INSTRUCTION_WORDS if stop == "+instr" else set())
    keep = [(w not in drop and (len(w) > 1 or w.isdigit())) for w in words]
    terms = [w for w, k in zip(words, keep) if k]
    if not terms:
        terms = [w for w in words if len(w) > 1]
    seen, out = set(), []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append('"%s"' % t)
    out = out[:max_terms]
    if phrase:
        pairs = []
        for (a, ka), (b, kb) in zip(zip(words, keep), list(zip(words, keep))[1:]):
            if ka and kb and '"%s %s"' % (a, b) not in pairs:
                pairs.append('"%s %s"' % (a, b))
        out += pairs[:20]
    return " OR ".join(out)


class Pack:
    def __init__(self, db, questions):
        self.conn = sqlite3.connect(db)
        self.file_of = dict(self.conn.execute("SELECT c.id, f.name FROM chunks c JOIN files f ON f.id=c.file_id"))
        self.qs = questions
        self.cache = {}

    def hits(self, q, pool, stop, phrase):
        key = (q, pool, stop, phrase)
        if key not in self.cache:
            m = match_query(q, stop, phrase)
            self.cache[key] = [r[0] for r in self.conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                (m, pool))] if m else []
        return self.cache[key]

    def score(self, v):
        top_n = {"max": 1, "sum2": 2, "sum3": 3}[v["agg"]]
        nd, hit = [], []
        for _qid, q, rel in self.qs:
            ids = self.hits(q, v["pool"], v["stop"], v["phrase"])
            chunk_score = {cid: 1.0 / (RRF_K + r + 1) for r, cid in enumerate(ids)}
            per_page = {}
            for cid in ids:                        # best first
                per_page.setdefault(self.file_of[cid], []).append(chunk_score[cid])
            page_score = {f: sum(s[:top_n]) for f, s in per_page.items()}
            first_seen = {f: i for i, f in enumerate(per_page)}
            pages = sorted(per_page, key=lambda f: (-page_score[f], first_seen[f]))
            listing = [page_id(f) for f in pages][:10]
            # prefetch: chunks in page order, best chunk first within a page, at most PER_FILE per page
            ctx = []
            for f in pages:
                ctx += [page_id(f)] * min(PER_FILE, len(per_page[f]))
                if len(ctx) >= PREFETCH_K:
                    break
            ctx = ctx[:PREFETCH_K]
            r = ndcg_at_k(listing, rel, 10)
            if r is not None:
                nd.append(r)
                hit.append(1.0 if any(p in rel for p in ctx) else 0.0)
        return {"n": len(nd), "ndcg10": 100 * sum(nd) / len(nd), "gold_in_context": sum(hit) / len(hit)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/crb-tune")
    ap.add_argument("--index-root", default="~/crb-tune-index/potion-base-8M")
    ap.add_argument("--out", default=str(ROOT / "eval" / "tune" / "sweeps" / ("retrieval2_%s.json" % time.strftime("%Y%m%d-%H%M"))))
    a = ap.parse_args()
    data, ix = Path(a.data).expanduser(), Path(a.index_root).expanduser()
    t0 = time.time()
    packs = {p: Pack(str(ix / p / "docs.sqlite"), load_pack(data, p)) for p in TRAIN + [VALID]}

    rows = []
    for combo in itertools.product(*GRID.values()):
        v = dict(zip(GRID, combo))
        res = {p: packs[p].score(v) for p in packs}
        rows.append((v, res))

    def train_mean(res, key):
        return sum(res[p][key] for p in TRAIN) / len(TRAIN)

    cur = next(r for v, r in rows if v == CURRENT)
    check = cur[VALID]["ndcg10"]
    print("self-check: current setup on %s nDCG@10 %.2f (round 1: %.2f)" % (VALID, check, SELF_CHECK))
    if abs(check - SELF_CHECK) > 0.5:
        sys.exit("self-check failed: this sweep does not reproduce Watson's ranking")

    print("\n%-6s %4s %-6s %-6s | %s | %8s %6s | %s" % ("agg", "pool", "stop", "phrase", "train nDCG / ctx",
                                                         "beats?", "packs", "pharma nDCG / ctx"))
    best_v, best_r = CURRENT, cur
    out = []
    for v, r in sorted(rows, key=lambda x: -train_mean(x[1], "ndcg10")):
        gain = train_mean(r, "ndcg10") - train_mean(cur, "ndcg10")
        ok_packs = sum(r[p]["ndcg10"] >= cur[p]["ndcg10"] - 1e-9 for p in TRAIN)
        ctx_drop = train_mean(cur, "gold_in_context") - train_mean(r, "gold_in_context")
        beats = gain >= 0.5 and ok_packs >= 3 and ctx_drop <= 0.01
        print("%-6s %4d %-6s %-6s | %5.2f / %.3f | %8s %3d/4 | %5.2f / %.3f"
              % (v["agg"], v["pool"], v["stop"], v["phrase"], train_mean(r, "ndcg10"), train_mean(r, "gold_in_context"),
                 ("yes +%.2f" % gain) if beats else "%+.2f" % gain, ok_packs, r[VALID]["ndcg10"], r[VALID]["gold_in_context"]))
        if beats and train_mean(r, "ndcg10") > train_mean(best_r, "ndcg10"):
            best_v, best_r = v, r
        out.append({"variant": v, "results": r})
    print("\nwinner on train:", best_v)
    for p in TRAIN + [VALID]:
        print("  %-28s nDCG %.2f -> %.2f   ctx %.3f -> %.3f" % (p, cur[p]["ndcg10"], best_r[p]["ndcg10"],
                                                              cur[p]["gold_in_context"], best_r[p]["gold_in_context"]))
    json.dump({"current": CURRENT, "winner": best_v, "rows": out, "runtime_s": round(time.time() - t0, 1)},
              open(a.out, "w"), indent=1)
    print("saved", a.out, "in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()

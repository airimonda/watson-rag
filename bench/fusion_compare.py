"""Compare search fusion variants (WATSON_FUSION) on question sets.

  python bench/fusion_compare.py NAME=<docs.sqlite>:<questions.jsonl> [NAME=... ...] [--variants bm25,rrf,quota,gated]

For each set prints one table: per variant, how many questions have their answer chunk in the
top 8 (every `accept` string present in the combined top-8 text, commas in numbers ignored)
and their source file among the top 3 results, plus wins/losses against bm25 on the first
metric.  Questions without sources or accept strings (web, not_in_docs) are skipped.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docqa import store  # noqa: E402


def norm(s):
    return re.sub(r"(?<=\d),(?=\d)", "", s.lower())


def run_set(name, db, qfile, variants, k=8):
    qs = [json.loads(l) for l in open(qfile)]
    qs = [q for q in qs if q.get("sources") and q.get("accept")]
    chunk, top3 = {}, {}
    for v in variants:
        os.environ["WATSON_FUSION"] = v
        chunk[v], top3[v] = [], []
        for q in qs:
            hits = store.search(db, [q["question"]], k=k)
            blob = norm(" ".join(h["text"] for h in hits))
            chunk[v].append(all(norm(x) in blob for x in q["accept"]))
            want = {s["file"] for s in q["sources"]}
            top3[v].append(bool(want & {h["file"] for h in hits[:3]}))
    n = len(qs)
    print("\n### %s (n=%d)\n" % (name, n))
    print("| variant | answer chunk in top %d | right file in top 3 | vs bm25 (chunk): wins / losses |\n|---|---|---|---|" % k)
    base = chunk.get("bm25")
    for v in variants:
        wl = ""
        if base and v != "bm25":
            wl = "+%d / -%d" % (sum(a and not b for a, b in zip(chunk[v], base)),
                                sum(b and not a for a, b in zip(chunk[v], base)))
        print("| %s | %d/%d | %d/%d | %s |" % (v, sum(chunk[v]), n, sum(top3[v]), n, wl))
    return {v: (sum(chunk[v]), sum(top3[v]), n) for v in variants}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", help="NAME=db:questions.jsonl")
    ap.add_argument("--variants", default=",".join(store.FUSIONS))
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    variants = a.variants.split(",")
    for s in a.sets:
        name, _, rest = s.partition("=")
        db, _, qfile = rest.rpartition(":")
        run_set(name, db, qfile, variants, a.k)


if __name__ == "__main__":
    main()

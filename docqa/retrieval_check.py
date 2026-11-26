"""Measure retrieval only: for each gold question, is a cited source file in the top-k results?

    python -m docqa.retrieval_check data/docs.sqlite [--questions eval/questions.jsonl] [--k 8]

Questions of type not_in_docs and web are left out (they have no document answer to find).
Nothing here is tuned to the questions; it just calls store.search([question]).
"""
import argparse
import collections
import json

from docqa import store

SKIP_TYPES = {"not_in_docs", "web"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--misses", action="store_true", help="list the questions that missed")
    a = ap.parse_args(argv)

    with open(a.questions, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    hits, totals, missed = collections.Counter(), collections.Counter(), []
    for q in questions:
        if q["type"] in SKIP_TYPES:
            continue
        wanted = {s["file"] for s in q["sources"]}
        got = {r["file"] for r in store.search(a.db, [q["question"]], k=a.k)}
        totals[q["type"]] += 1
        if wanted & got:
            hits[q["type"]] += 1
        else:
            missed.append((q["id"], q["type"], q["question"], sorted(wanted)))

    print("| type | questions | hit | recall@%d |" % a.k)
    print("|---|---|---|---|")
    for t in sorted(totals):
        print("| %s | %d | %d | %.0f%% |" % (t, totals[t], hits[t], 100 * hits[t] / totals[t]))
    n, h = sum(totals.values()), sum(hits.values())
    print("| **all** | %d | %d | %.0f%% |" % (n, h, 100 * h / max(n, 1)))
    if a.misses:
        for m in missed:
            print("miss", m)


if __name__ == "__main__":
    main()

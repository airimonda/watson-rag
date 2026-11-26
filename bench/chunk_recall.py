"""Answer-chunk recall: is the chunk that holds the answer among the top-k search hits?

  python bench/chunk_recall.py --db <docs.sqlite> --questions questions_paraphrased.jsonl [--k 8]

Uses each question's `accept` strings: a hit set counts when all of them appear in the
combined text of the top-k chunks (commas inside numbers ignored). Reports the original
wording (`original` field, if present) and the question as given, per type.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docqa import store  # noqa: E402


def norm(s):
    return re.sub(r"(?<=\d),(?=\d)", "", s.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    rows = collections.defaultdict(lambda: [0, 0, 0])
    for line in open(a.questions):
        q = json.loads(line)
        r = rows[q["type"]]
        r[0] += 1
        for col, text in ((1, q.get("original", q["question"])), (2, q["question"])):
            blob = norm(" ".join(h["text"] for h in store.search(a.db, [text], k=a.k)))
            if all(norm(x) in blob for x in q["accept"]):
                r[col] += 1
    print("| type | n | answer chunk in top %d: original | paraphrased |\n|---|---|---|---|" % a.k)
    tot = [0, 0, 0]
    for t, (n, o, p) in rows.items():
        tot = [tot[0] + n, tot[1] + o, tot[2] + p]
        print("| %s | %d | %d/%d | %d/%d |" % (t, n, o, n, p, n))
    print("| **all** | %d | %d/%d | %d/%d |" % (tot[0], tot[1], tot[0], tot[2], tot[0]))


if __name__ == "__main__":
    main()

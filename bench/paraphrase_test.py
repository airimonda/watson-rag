"""Paraphrase test: does keyword (BM25) search still find the right file when a
question uses different words from the document?

  make:  python bench/paraphrase_test.py make  --questions eval/scale/questions.jsonl --out eval/scale/questions_paraphrased.jsonl
  score: python bench/paraphrase_test.py score --db <docs.sqlite> --questions eval/scale/questions_paraphrased.jsonl

`make` picks 5 questions per file type and asks an LLM (one call) to rewrite each the way a
person might say it, keeping the entity name exactly and avoiding the field's own words.
`score` reports recall@8 (right source file in the top 8) for the original and the
paraphrased wording, per type.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Words the documents use for each field; a paraphrase must not use them.
BANNED = {
    "budget": ["budget", "budgeted"],
    "headcount": ["headcount", "staff", "employees", "head count"],
    "capacity": ["capacity", "storage", "pallet positions", "pallet"],
    "ontime": ["on-time", "on time", "delivery rate", "on-time rate"],
    "opened": ["opened", "opening", "open"],
    "manager": ["manager", "managed", "site manager"],
}

PROMPT = """Rewrite each question the way a person might naturally ask it out loud, using DIFFERENT words.
Rules:
- Keep the place name (for example "Zapraor Yard") exactly as written.
- Keep the meaning and any time period (quarter, year) the same.
- Do NOT use any of the banned words listed for that question (in any form).
- One sentence each, no numbers you invent.
Return one line per question, in the same order, exactly as: <id> | <rewritten question>
No other text.

Questions:
"""


def pick(questions, per_type=5):
    seen = collections.Counter()
    out = []
    for q in questions:
        if seen[q["type"]] < per_type:
            seen[q["type"]] += 1
            out.append(q)
    return out


def make(a):
    from docqa import openrouter
    import httpx

    qs = pick([json.loads(l) for l in open(a.questions)])
    lines = ["%s | banned: %s | %s" % (q["id"], ", ".join(BANNED[q["field"]]), q["question"]) for q in qs]
    body = {"model": a.model, "temperature": 0, "max_tokens": 6000,
            "messages": [{"role": "user", "content": PROMPT + "\n".join(lines)}]}
    r = httpx.post(openrouter.URL,
                   headers={"Authorization": "Bearer " + openrouter.api_key()}, json=body, timeout=120)
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    rewritten = {}
    for line in text.splitlines():
        if "|" in line:
            qid, _, rest = line.partition("|")
            rewritten[qid.strip().strip("*` ")] = rest.strip()
    bad = 0
    with open(a.out, "w") as f:
        for q in qs:
            p = dict(q, original=q["question"], question=rewritten[q["id"]])
            low = p["question"].lower()
            hits = [w for w in BANNED[q["field"]] if w in low]
            if hits:
                bad += 1
                print("still uses banned words", hits, "->", p["question"])
            f.write(json.dumps(p) + "\n")
    print("wrote", a.out, len(qs), "questions;", bad, "kept a banned word")


def score(a):
    from docqa import store

    rows = collections.defaultdict(lambda: [0, 0, 0])  # type -> [n, hit original, hit paraphrase]
    misses = []
    for line in open(a.questions):
        q = json.loads(line)
        want = {s["file"] for s in q["sources"]}
        r = rows[q["type"]]
        r[0] += 1
        for col, text in ((1, q["original"]), (2, q["question"])):
            files = {h["file"] for h in store.search(a.db, [text], k=8)}
            if want & files:
                r[col] += 1
            elif col == 2:
                misses.append("%s %s: %s" % (q["id"], q["type"], text))
    print("| type | n | original recall@8 | paraphrased recall@8 |\n|---|---|---|---|")
    tot = [0, 0, 0]
    for t, (n, o, p) in rows.items():
        tot = [tot[0] + n, tot[1] + o, tot[2] + p]
        print("| %s | %d | %d%% | %d%% |" % (t, n, 100 * o // n, 100 * p // n))
    print("| **all** | %d | %d%% | %d%% |" % (tot[0], 100 * tot[1] // tot[0], 100 * tot[2] // tot[0]))
    print("\nparaphrase misses:")
    for m in misses:
        print(" ", m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "score"])
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out")
    ap.add_argument("--db")
    ap.add_argument("--model", default="google/gemini-3.5-flash-lite")
    a = ap.parse_args()
    make(a) if a.mode == "make" else score(a)

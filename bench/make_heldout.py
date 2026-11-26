"""Build the held-out retrieval question set from a folder of real documents (arXiv papers).

  python bench/make_heldout.py --db <docs.sqlite> --out eval/heldout/questions.jsonl [--n 60 --seed 7]

Picks random text chunks (seeded; no reference lists, front matter, tables or short chunks),
asks an LLM for one spoken question per chunk that the passage answers but that uses
different words from it, then keeps a question only when it passes mechanical checks:
  - every `accept` string occurs verbatim in the chunk,
  - the accept strings are distinctive (together they occur in at most 3 chunks of the db),
  - the question shares no run of 3 content words with the passage or the paper title.
Failed picks are replaced by fresh random chunks.  See eval/heldout/README.md: this set is
for choosing between search designs once, and must never be used to tune anything.
"""
import argparse
import collections
import json
import random
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROMPT = """You help build a test for a document search engine. Below is one passage from a document.
Write ONE question that a curious person might ask out loud, which this passage answers.

Rules:
- Use DIFFERENT words from the passage: never copy any run of 3 or more consecutive words, and use everyday synonyms instead of its technical wording where you can.
- Do NOT use the document's title, author names, or the words "passage", "text", "paper" or "document".
- The question must still make sense on its own and be specific enough to tell this passage apart from other documents on similar topics (name the subject in your own words).
- Ask about a concrete fact, number, name, method, cause or finding stated in the passage.
- Give a short answer (a few words), and 1 to 3 `accept` strings: short exact substrings copied character for character from the passage that must appear in a correct answer (a number, a name, a key term). No generic words.

Return only JSON: {"question": "...", "answer": "...", "accept": ["..."]}

Passage (its first line may be the document's title, which you must not reuse):
"""

STOP = set("a an the of in on at to for from by with and or but is are was were be been being as that this these those it its "
           "than then which who whom whose what when where why how do does did can could would should will may might not no "
           "into over under between about across per via has have had".split())


def words(text):
    return re.findall(r"[a-z0-9]+(?:[-'.][a-z0-9]+)*", text.lower())


def grams(text, n=3):
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def content_grams(text, n=3):
    """Word triples that contain at least one non-stop word (all-stopword runs are harmless)."""
    return {g for g in grams(text, n) if any(x not in STOP for x in g)}


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"(?<=\d),(?=\d)", "", s.lower())).strip()


REF_HINT = re.compile(r"(\bet al\b|\barXiv\b|\bdoi\b|\bvol\.|\bpp\.|\bProc\.|\bJournal\b|\b(19|20)\d\d\)?[.,;]\s)", re.I)


def looks_bad(text, idx_in_file):
    """Skip front matter, reference lists, tables and other non-prose chunks."""
    if idx_in_file < 2:
        return True
    body = text
    if len(body) < 400:
        return True
    if re.search(r"^\W*(#+\s*)?(references|bibliography|acknowledg\w*|appendix)\b", body, re.I | re.M):
        return True
    if len(REF_HINT.findall(body)) >= 6:
        return True
    letters = sum(c.isalpha() for c in body)
    if letters / len(body) < 0.6:
        return True
    if re.search(r"@[a-z0-9-]+\.[a-z]{2,}", body, re.I) or re.search(r"(?i)\b(keywords?|abstract|correspondence)\s*[:.—-]", body):
        return True
    return False


def ask(model, key, passage):
    import httpx
    from docqa import openrouter

    body = {"model": model, "temperature": 0.7, "max_tokens": 400,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": PROMPT + passage}]}
    for attempt in range(4):
        r = httpx.post(openrouter.URL, headers={"Authorization": "Bearer " + key}, json=body, timeout=90)
        if r.status_code == 200:
            break
        if not openrouter.retryable(r.status_code, r.text):
            r.raise_for_status()
        time.sleep(2 + 3 * attempt)
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"].strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    return json.loads(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--per_file", type=int, default=4, help="at most this many questions per document")
    ap.add_argument("--model", default="google/gemini-3.5-flash-lite")
    a = ap.parse_args()

    from docqa import openrouter
    key = openrouter.api_key()
    if not key:
        sys.exit("no OpenRouter key")
    conn = sqlite3.connect("file:%s?mode=ro" % a.db, uri=True)
    rows = conn.execute("SELECT c.id, f.name, c.loc, c.text FROM chunks c JOIN files f ON f.id = c.file_id "
                        "WHERE c.kind = 'text' ORDER BY f.id, c.id").fetchall()
    alltext = [norm(r[3]) for r in rows]
    pos, seen = {}, collections.Counter()
    for r in rows:
        pos[r[0]] = seen[r[1]]
        seen[r[1]] += 1
    cands = [r for r in rows if not looks_bad(r[3], pos[r[0]])]
    print("%d text chunks, %d usable" % (len(rows), len(cands)))
    rng = random.Random(a.seed)
    rng.shuffle(cands)

    out, per, tries, why = [], collections.Counter(), 0, collections.Counter()
    for cid, file, loc, text in cands:
        if len(out) >= a.n:
            break
        if per[file] >= a.per_file:
            continue
        tries += 1
        title = text.strip().splitlines()[0]
        try:
            d = ask(a.model, key, text)
            q, ans, acc = str(d["question"]).strip(), str(d["answer"]).strip(), [str(x) for x in d["accept"]][:3]
        except Exception as e:
            why["llm/json: " + type(e).__name__] += 1
            continue
        body = norm(text)
        if not q or not acc or not all(len(x.strip()) >= 3 for x in acc):
            why["empty/short accept"] += 1
            continue
        if not all(norm(x) in body for x in acc):
            why["accept not in chunk"] += 1
            continue
        if sum(all(norm(x) in t for x in acc) for t in alltext) > 3:
            why["accept not distinctive"] += 1
            continue
        if content_grams(q) & (content_grams(text) | content_grams(title)):
            why["copied 3-word phrase"] += 1
            continue
        if re.search(r"\b(passage|paper|document|the text|the authors?|et al)\b|\w's (team|group|lab|study|work)", q, re.I):
            why["mentions the document or an author"] += 1
            continue
        per[file] += 1
        out.append({"id": "h%02d" % (len(out) + 1), "question": q, "answer": ans, "accept": acc,
                    "sources": [{"file": file, "where": loc}], "chunk_id": cid, "type": "heldout"})
        print(out[-1]["id"], file, "|", q)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print("wrote %d questions from %d tries; rejected: %s" % (len(out), tries, dict(why)))


if __name__ == "__main__":
    main()

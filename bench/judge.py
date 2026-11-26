"""Re-score a run_eval output with an LLM judge (meaning, not exact strings).

  python bench/judge.py results/heldout_eval_r1.json [--model google/gemini-3.5-flash-lite]

The strict scorer needs the gold `accept` strings verbatim, which is right for numbers
in our template corpora but too strict for natural questions on real documents
("43 research papers" vs "43 studies"). The judge sees the question, the gold answer
and Watson's SAY + SHOW, and answers CORRECT / PARTIAL / WRONG. One call per question.
Writes <input>.judged.json and prints strict vs judged accuracy.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docqa import openrouter  # noqa: E402

PROMPT = """You grade a voice assistant's answer against a reference answer.
Question: {q}
Reference answer: {gold}
Assistant answer (spoken part, then screen part):
{ans}

Reply with exactly one word first: CORRECT if the assistant's answer states the same fact as the
reference (different wording is fine, extra correct detail is fine), PARTIAL if it is related but
misses or blurs the key fact, WRONG if it is different, missing, or says it cannot find it.
Then one short reason."""


async def grade(client, sem, model, r):
    ans = (r.get("say") or "") + "\n" + (r.get("show") or "")
    body = {"model": model, "temperature": 0, "max_tokens": 60,
            "messages": [{"role": "user", "content": PROMPT.format(q=r["question"], gold=r["gold"], ans=ans[:3000])}]}
    async with sem:
        for attempt in range(6):
            resp = await client.post(openrouter.URL, json=body,
                                     headers={"Authorization": "Bearer " + openrouter.api_key()}, timeout=60)
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"].strip()
                verdict = text.split()[0].strip(".:*").upper() if text else "WRONG"
                return verdict if verdict in ("CORRECT", "PARTIAL", "WRONG") else "WRONG", text
            if not openrouter.retryable(resp.status_code, resp.text) and resp.status_code < 500 and resp.status_code != 429:
                break
            await asyncio.sleep(1 + attempt)
    return "WRONG", "judge failed"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--model", default="google/gemini-3.5-flash-lite")
    a = ap.parse_args()
    data = json.load(open(a.results))
    rows = data["results"]
    sem = asyncio.Semaphore(8)
    async with httpx.AsyncClient() as client:
        verdicts = await asyncio.gather(*(grade(client, sem, a.model, r) for r in rows))
    counts = {"CORRECT": 0, "PARTIAL": 0, "WRONG": 0}
    for r, (v, why) in zip(rows, verdicts):
        r["judge"], r["judge_why"] = v, why
        counts[v] += 1
    strict = sum(1 for r in rows if r.get("correct"))
    n = len(rows)
    print("strict scorer: %d/%d (%d%%)" % (strict, n, 100 * strict // n))
    print("judge: correct %d, partial %d, wrong %d  ->  %d%% correct" % (
        counts["CORRECT"], counts["PARTIAL"], counts["WRONG"], 100 * counts["CORRECT"] // n))
    disagree = [r for r in rows if r.get("correct") != (r["judge"] == "CORRECT")]
    print("strict vs judge disagree on %d questions" % len(disagree))
    for r in rows:
        if r["judge"] != "CORRECT":
            print("  %s %s | %s" % (r["id"], r["judge"], r["judge_why"][:150].replace("\n", " ")))
    out = a.results.replace(".json", ".judged.json")
    json.dump(data, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    asyncio.run(main())

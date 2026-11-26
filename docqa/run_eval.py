"""Score Watson's harness on the gold questions.

    python -m docqa.run_eval --db data/docs.sqlite --questions eval/questions.jsonl \\
        [--types chart,table] [--per-type N] [--limit N] [--out results/harness_eval.json]

Questions run one after another (so timings are not disturbed by each other).  The JSON file
keeps every reply, the tools used and pass/fail so the misses can be read one by one.

How a reply is scored (text = SAY + SHOW, lowercased, thousands commas removed, spaces collapsed):
  * normal question: correct when every string in `accept` appears in the text;
  * type web: the same, and the web tool must have been used;
  * type not_in_docs: correct when the reply says the information is not in the documents (or
    that it could not find it) and the SAY part states none of the question's `absent_terms`
    outside a sentence that is itself the refusal ("I could not find a ticker" is fine, a
    stated ticker is not).
"""
import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time

from docqa import harness, llm

REFUSALS = [
    "not in the document", "not in the documents", "isn't in the document", "is not in the document",
    "not in your document", "not found in the document", "not available in the document",
    "not mentioned", "isn't mentioned", "no mention", "not stated", "not specified", "not provided",
    "couldn't find", "could not find", "can't find", "cannot find", "did not find", "didn't find",
    "unable to find", "no information", "no record", "do not contain", "does not contain",
    "don't contain", "doesn't contain", "not covered", "not listed", "not included", "no data",
]


def normalise(text):
    text = (text or "").lower().replace("’", "'").replace(" ", " ")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)   # 4,850,000 -> 4850000
    return re.sub(r"\s+", " ", text).strip()


def is_refusal(text):
    t = normalise(text)
    return any(p in t for p in REFUSALS)


def score(q, say, show, used_web):
    """Returns (correct, reason)."""
    if q["type"] == "not_in_docs":
        if not is_refusal(say + " " + show):
            return False, "does not say it is missing"
        kept = [s for s in re.split(r"(?<=[.!?])\s+", say) if not is_refusal(s)]
        said = normalise(" ".join(kept))
        for term in q.get("absent_terms", []):
            if normalise(term) in said:
                return False, "states absent term %r" % term
        return True, ""
    text = normalise(say + " " + show)
    missing = [a for a in q["accept"] if normalise(a) not in text]
    if missing:
        return False, "missing %s" % missing
    if q["type"] == "web" and not used_web:
        return False, "answered without using the web"
    return True, ""


def percentile(values, pct):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, int(round(pct / 100 * (len(values) - 1) + 0.4999)))]


def stats_of(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"median": None, "p95": None}
    return {"median": statistics.median(values), "p95": percentile(values, 95)}


def summarise(rows):
    by_type = {}
    for r in rows:
        t = by_type.setdefault(r["type"], {"n": 0, "correct": 0})
        t["n"] += 1
        t["correct"] += r["correct"]
    for t in by_type.values():
        t["accuracy"] = round(t["correct"] / t["n"], 3)
    return {
        "n": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "accuracy": round(sum(r["correct"] for r in rows) / max(1, len(rows)), 3),
        "by_type": by_type,
        "first_say_ms": stats_of([r["first_say_ms"] for r in rows]),
        "first_audio_ms": stats_of([r["first_audio_ms"] for r in rows]),
        "total_ms": stats_of([r["total_ms"] for r in rows]),
        "rounds": stats_of([r["rounds"] for r in rows]),
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
        "web_cost_usd": round(sum(r["web_cost_usd"] for r in rows), 4),
        "errors": sum(1 for r in rows if r["error"]),
        "first_say_p90_ms": percentile([r["first_say_ms"] for r in rows], 90),
        "rounds_distribution": {k: sum(1 for r in rows if r["rounds"] == k) for k in sorted({r["rounds"] for r in rows})},
        "other_model_calls": sum(1 for r in rows for m in (r.get("timings") or {}).get("models", [])
                                 if m and m != llm.default_model()),  # fallback model answered
    }


def print_summary(s):
    print("\n%-14s %4s %8s %9s" % ("type", "n", "correct", "accuracy"))
    for t, v in s["by_type"].items():
        print("%-14s %4d %8d %8.0f%%" % (t, v["n"], v["correct"], 100 * v["accuracy"]))
    print("%-14s %4d %8d %8.0f%%" % ("ALL", s["n"], s["correct"], 100 * s["accuracy"]))
    for key in ("first_say_ms", "first_audio_ms", "total_ms", "rounds"):
        print("%-15s median %s   p95 %s" % (key, s[key]["median"], s[key]["p95"]))
    print("first_say p90 %s, rounds %s, calls answered by another model %s" % (
        s["first_say_p90_ms"], s["rounds_distribution"], s["other_model_calls"]))
    print("cost $%.4f (web tool $%.4f), errors %d" % (s["cost_usd"], s["web_cost_usd"], s["errors"]))


def knobs():
    """The general settings this run used (env vars), recorded in the output file."""
    return {"model": llm.default_model(), "provider_sort": llm.provider_sort(),
            "max_rounds": harness.max_rounds(), "prefetch_k": harness.prefetch_k(),
            "reasoning_effort": llm.reasoning_effort()}


async def run_all(db, questions, out_path, model_name):
    rows = []
    try:
        for i, q in enumerate(questions, 1):
            try:
                done = await harness.answer(db, q["question"])
            except Exception as e:  # keep going; the miss is recorded
                done = {"say": "", "show": "", "rounds": 0, "used_web": False, "timings": {}, "cost_usd": 0.0,
                        "web_cost_usd": 0.0, "steps": [], "error": "%s: %s" % (type(e).__name__, e), "citations": []}
            ok, why = score(q, done["say"], done["show"], done["used_web"])
            tm = done["timings"]
            rows.append({
                "id": q["id"], "type": q["type"], "question": q["question"], "gold": q["answer"],
                "correct": ok, "why": why, "say": done["say"], "show": done["show"],
                "tools": [s["tool"] for s in done["steps"]], "used_web": done["used_web"],
                "rounds": done["rounds"], "first_say_ms": tm.get("first_say_ms"),
                "first_audio_ms": tm.get("first_audio_ms"), "total_ms": tm.get("total_ms"),
                "cost_usd": done["cost_usd"], "web_cost_usd": done["web_cost_usd"],
                "citations": done["citations"], "error": done["error"],
                "timings": tm,   # rounds_ms, first_token_rounds_ms (model wait per round), models, ...
            })
            print("%s %-4s %-12s %s r=%d %s  %s%s" % (
                "ok  " if ok else "MISS", q["id"], q["type"], "%5s ms" % tm.get("total_ms"), done["rounds"],
                ",".join(rows[-1]["tools"]) or "-", done["say"][:70], "" if ok else "   <- " + why), flush=True)
    finally:
        await llm.close_default()
        summary = summarise(rows)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"model": model_name, "knobs": knobs(), "summary": summary, "results": rows}, f, indent=1, ensure_ascii=False)
    print_summary(summary)
    print("wrote %s" % out_path)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/docs.sqlite")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--types", help="comma-separated question types to run")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--per-type", type=int, help="keep only the first N questions of each type "
                                                 "(applied before --limit)")
    ap.add_argument("--out", default="results/harness_eval.json")
    args = ap.parse_args()
    with open(args.questions, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    if args.types:
        wanted = set(args.types.split(","))
        questions = [q for q in questions if q["type"] in wanted]
    if args.per_type:
        seen = {}
        kept = []
        for q in questions:
            seen[q["type"]] = seen.get(q["type"], 0) + 1
            if seen[q["type"]] <= args.per_type:
                kept.append(q)
        questions = kept
    if args.limit:
        questions = questions[:args.limit]
    asyncio.run(run_all(args.db, questions, args.out, llm.default_model()))


if __name__ == "__main__":
    sys.exit(main())

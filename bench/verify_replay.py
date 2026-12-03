#!/usr/bin/env python3
"""Replay the answer check (docqa.verify) on a finished crb run, without new judge calls.

For every scored answer it rebuilds the excerpts Watson saw (gold: the given pages plus their chart
readings; e2e: a search of the collection db; web: the question's HTML pages ingested and searched),
asks the checker for a verdict, and re-scores the run as if the gated verdicts had been sent as
"I don't know." (score 0). The judges' existing scores are reused for everything else.

    python bench/verify_replay.py RUN_DIR --data ~/crb-tune --db PHARMA_DB [--model M] [--limit N]

Results are cached in RUN_DIR/verify_replay.jsonl, so a rerun only checks what is new.
Tool calls Watson made in the run are not replayed; instead the search also runs with the answer's own
text (top REPLAY_K), which finds the passages a tool call would have found.
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("WATSON_SEARCH", "bm25")
os.environ.setdefault("WATSON_PREFETCH_K", "12")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import crb_adapter as A  # noqa: E402
from docqa import harness, store, verify  # noqa: E402

store.STRICT = False   # replay runs keyword-only; no embedder needed


REPLAY_K = 20   # Watson also searched with tools during the run; the answer's own words find those passages


def excerpts_for(qid, axis, q, pack_dir, pharma_db, chart_db, answer=""):
    question = q["question"]
    queries = [question] + ([answer[:600]] if answer else [])
    if axis == 2:
        hits = []
        charts = {}
        if chart_db:
            conn = store.connect_ro(chart_db)
            want = {p + ".md" for p in q["gold_pages"]}
            charts = {n[:-3]: t for n, t in conn.execute(
                "SELECT f.name, c.text FROM chunks c JOIN files f ON f.id=c.file_id WHERE c.kind='chart'")
                if n in want}
            conn.close()
        for p in q["gold_pages"]:
            md = (pack_dir / "pages" / (p + ".md")).read_text()
            hits.append({"file": p + ".md", "loc": "", "kind": "text", "text": md})
            if p in charts:
                hits.append({"file": p + ".md", "loc": "", "kind": "chart", "text": charts[p]})
        return question, harness.format_hits(hits)
    if axis == 3:
        return question, harness.format_hits(store.search(pharma_db, queries, REPLAY_K))
    files = sorted((pack_dir / "web" / qid).glob("*.html"))
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "docs.sqlite"
        if files:
            A.build_db(files, db)
            hits = store.search(str(db), queries, REPLAY_K)
        else:
            hits = []
    if q.get("query_time"):
        question = "(Asked at %s.) %s" % (q["query_time"], question)
    return question, harness.format_hits(hits)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data", default="~/crb-tune")
    ap.add_argument("--db", required=True, help="the ViDoRe collection db the run used (for e2e and chart readings)")
    ap.add_argument("--pack", default="vidore_v3_pharmaceuticals")
    ap.add_argument("--web-pack", default="crag_tune")
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=0, help="check only the first N answers per axis")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--effort", default=None, help="reasoning effort for the check (\"\" = off); default verify.EFFORT")
    a = ap.parse_args()
    if a.effort is not None:
        verify.EFFORT = a.effort
    run, data = Path(a.run).expanduser(), Path(a.data).expanduser()
    db = str(Path(a.db).expanduser())

    Q = {}
    for pack in (a.pack, a.web_pack):
        for q in map(json.loads, open(data / "packs" / pack / "questions.jsonl")):
            Q[q["qid"]] = (pack, q)
    scores = defaultdict(list)
    for j in map(json.loads, open(run / "judgments.jsonl")):
        if j["axis"] in (2, 3, 4):
            scores[(j["qid"], j["axis"])].append(j["score"])
    answers = {(r["qid"], r["axis"]): r.get("answer") or "" for r in map(json.loads, open(run / "answers.jsonl"))
               if r["axis"] in (2, 3, 4) and not r.get("warmup")}
    tag = ("_" + a.model.replace("/", "_") if a.model else "") + ("_effort-" + (a.effort or "off") if a.effort is not None else "")
    cache_path = run / ("verify_replay%s.jsonl" % tag)
    cache = {}
    if cache_path.exists():
        for r in map(json.loads, open(cache_path)):
            cache[(r["qid"], r["axis"])] = r

    todo, per_axis = [], defaultdict(int)
    for key in sorted(scores):
        if key in cache or key not in answers:
            continue
        if answers[key].strip().lower().startswith("i don't know"):
            continue
        if a.limit and per_axis[key[1]] >= a.limit:
            continue
        per_axis[key[1]] += 1
        todo.append(key)
    print("checking %d answers (%d cached)" % (len(todo), len(cache)), flush=True)

    sem = asyncio.Semaphore(a.concurrency)
    llm = verify.llm_mod.LLM(model=a.model, fallback=None) if a.model else verify.llm_mod.LLM(fallback=None)
    out = open(cache_path, "a")

    async def one(key):
        qid, axis = key
        pack, q = Q[qid]
        question, ex = excerpts_for(qid, axis, q, data / "packs" / pack, db, db, answers[key])
        async with sem:
            res = await verify.check(question, answers[key], ex, llm=llm)
        rec = dict(qid=qid, axis=axis, **res)
        cache[key] = rec
        out.write(json.dumps(rec) + "\n")
        out.flush()

    await asyncio.gather(*(one(k) for k in todo))
    await llm.aclose()
    out.close()

    names = {2: "gold pages", 3: "end to end", 4: "CRAG truthfulness"}
    for gate_name, gate in (("UNSUPPORTED", {"UNSUPPORTED"}), ("UNSUPPORTED+PARTIAL", {"UNSUPPORTED", "PARTIAL"})):
        print("\ngate:", gate_name)
        for axis in (2, 3, 4):
            keys = [k for k in scores if k[1] == axis]
            checked = [k for k in keys if k in cache]
            if not checked:
                continue
            base = statistics.mean(statistics.mean(scores[k]) for k in checked)
            gated = statistics.mean(0.0 if cache[k]["verdict"] in gate else statistics.mean(scores[k])
                                    for k in checked)
            refused = [k for k in checked if cache[k]["verdict"] in gate]
            right = sum(1 for k in refused if statistics.mean(scores[k]) > 0)
            wrong = sum(1 for k in refused if statistics.mean(scores[k]) < 0 or
                        (axis != 4 and statistics.mean(scores[k]) == 0))
            print("  %-18s n %3d  %5.1f -> %5.1f  refused %3d (was right/partly right %d, was wrong %d)"
                  % (names[axis], len(checked), base * 100, gated * 100, len(refused), right, wrong))
    ms = [r["ms"] for r in cache.values() if r.get("ms")]
    errors = sum(1 for r in cache.values() if r.get("error") or not r.get("verdict"))
    cost = sum(r.get("cost") or 0 for r in cache.values())
    if ms:
        ms.sort()
        print("\ncheck latency p50 %.1f s, p90 %.1f s; %d unreadable or failed; cost $%.3f"
              % (ms[len(ms) // 2] / 1000, ms[int(len(ms) * 0.9)] / 1000, errors, cost))


if __name__ == "__main__":
    asyncio.run(main())

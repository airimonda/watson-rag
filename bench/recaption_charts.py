#!/usr/bin/env python3
"""Re-read the charts of chosen pages with the current chart prompt (WATSON_CHART_PROMPT) into a copy of a db.

Cheap A/B of a chart-prompt change: only the pages behind a set of questions are re-read, not the pack.
Only the text of existing (chart) chunks changes; vectors are left as they were, so use the copy for gold
mode (which reads chart text, not vectors), not for retrieval.

    WATSON_CHART_PROMPT=v2 .venv/bin/python bench/recaption_charts.py --src SRC.sqlite --dst DST.sqlite \\
        --questions RUN/replay_gold_base/answers.jsonl [--pack ~/crb-tune/packs/vidore_v3_pharmaceuticals]
"""
import argparse
import asyncio
import json
import sqlite3
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docqa import vision  # noqa: E402
from docqa.openrouter import api_key  # noqa: E402


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--questions", required=True, help="answers.jsonl whose qids pick the pages")
    ap.add_argument("--pack", default=str(Path.home() / "crb-tune/packs/vidore_v3_pharmaceuticals"))
    a = ap.parse_args()
    pack = Path(a.pack).expanduser()
    qids = {json.loads(l)["qid"] for l in open(Path(a.questions).expanduser())}
    pages = set()
    for q in map(json.loads, open(pack / "questions.jsonl")):
        if q["qid"] in qids:
            pages.update(q.get("gold_pages") or [])

    src = sqlite3.connect(Path(a.src).expanduser())
    dst = sqlite3.connect(Path(a.dst).expanduser())
    src.backup(dst)
    src.close()
    rows = [(cid, name, text) for cid, name, text in dst.execute(
        "SELECT c.id, f.name, c.text FROM chunks c JOIN files f ON f.id=c.file_id WHERE c.kind='chart'")
        if name[:-3] in pages]
    print("prompt %s: re-reading %d chart pages of %d questions" %
          ("v2" if vision.PROMPTS["chart"] is vision.CHART_PROMPT_V2 else "v1", len(rows), len(qids)), flush=True)

    key, sem, total = api_key(), asyncio.Semaphore(6), 0.0
    async with httpx.AsyncClient(timeout=120) as client:
        async def one(row):
            cid, name, old = row
            text, cost = await vision.caption_one(client, sem, str(pack / "pages" / (name[:-3] + ".png")),
                                                  vision.default_model(), key, kind="chart")
            head = old.split("\n", 1)[0]
            return cid, (head + "\n" + text) if head.endswith("(chart)") else text, cost
        results = await asyncio.gather(*(one(r) for r in rows))
    for cid, text, cost in results:
        dst.execute("UPDATE chunks SET text=? WHERE id=?", (text, cid))
        total += cost
    dst.commit()
    dst.close()
    print("done: %d chunks rewritten, $%.3f" % (len(results), total))


if __name__ == "__main__":
    asyncio.run(main())

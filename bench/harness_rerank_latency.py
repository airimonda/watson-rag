#!/usr/bin/env python3
"""How much does WATSON_RERANK=llm delay the first spoken sentence of a real answer?

Runs docqa.harness.answer (the voice path: prefetch, filler, streamed SAY/SHOW, tools without the web) on the
first N questions of a crb pack, once with the rerank off and once on, alternating, and prints per-question
first_audio_ms (the filler), first_say_ms (the first sentence of the answer), rerank_ms and cost. These are
real model calls: about $0.005 per answer.

    WATSON_EMBED_MODEL=models/snowflake-arctic-embed-s WATSON_VEC_POOL=all \\
      python bench/harness_rerank_latency.py --db ~/crb-tune-index/arctic-s-onnx/vidore_v3_pharmaceuticals/docs.sqlite -n 5
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
os.environ.setdefault("WATSON_EMBED_MODEL", str(ROOT / "models" / "snowflake-arctic-embed-s"))
os.environ.setdefault("WATSON_VEC_POOL", "all")
from docqa import harness, llm as llm_mod, rerank  # noqa: E402
from sweep_retrieval import load_pack  # noqa: E402


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="~/crb-tune-index/arctic-s-onnx/vidore_v3_pharmaceuticals/docs.sqlite")
    ap.add_argument("--data", default="~/crb-tune")
    ap.add_argument("--pack", default="vidore_v3_pharmaceuticals")
    ap.add_argument("-n", type=int, default=5)
    a = ap.parse_args()
    db = os.path.expanduser(a.db)
    qs = [q for _, q, _ in load_pack(os.path.expanduser(a.data), a.pack)[:a.n]]
    tools = [t for t in harness.TOOLS if t["function"]["name"] != "web"]
    llm = llm_mod.default_llm()
    rows = []
    await harness.answer(db, "warm up the connection", llm=llm, tools=tools)   # first call pays the TLS handshake
    for q in qs:
        for on in (False, True):
            rerank.ENABLED = on
            done = await harness.answer(db, q, llm=llm, tools=tools)
            t = done["timings"]
            rows.append({"q": q[:60], "rerank": on, "first_audio_ms": t.get("first_audio_ms"), "first_say_ms": t.get("first_say_ms"),
                         "rerank_ms": t.get("rerank_ms"), "rerank_error": t.get("rerank_error"), "retrieve_ms": t["retrieve_ms"],
                         "total_ms": t["total_ms"], "cost_usd": done["cost_usd"], "rounds": done["rounds"]})
            print(json.dumps(rows[-1]), flush=True)
    await llm_mod.close_default()
    for on in (False, True):
        sel = [r for r in rows if r["rerank"] == on and r["first_say_ms"]]
        sel_ms = sorted(r["first_say_ms"] for r in sel)
        print("rerank %-3s first_say p50 %5d ms  mean %5.0f ms  (n %d)  total_ms mean %5.0f  cost mean $%.4f"
              % ("on" if on else "off", sel_ms[len(sel_ms) // 2], sum(sel_ms) / len(sel_ms), len(sel),
                 sum(r["total_ms"] for r in sel) / len(sel), sum(r["cost_usd"] for r in sel) / len(sel)))


if __name__ == "__main__":
    asyncio.run(main())

"""Ask Watson one question from the command line.

    python -m docqa.ask --db data/docs.sqlite "How many reefer trucks are in the fleet?"

Prints each tool step as it finishes, the SAY sentences as they would be spoken, the SHOW
text, and the timings.
"""
import argparse
import asyncio
import json
import sys
import time

from docqa import harness, llm


async def main_async(db, question):
    t0 = time.monotonic()

    def stamp():
        return "%5.2fs" % (time.monotonic() - t0)

    def on_event(ev):
        if ev["type"] == "say":
            print("%s  SAY%s: %s" % (stamp(), " (filler)" if ev.get("filler") else "", ev["text"]), flush=True)
        elif ev["type"] == "step":
            print("%s  step %s %s (%d ms)" % (stamp(), ev["tool"], json.dumps(ev["args"], ensure_ascii=False), ev["ms"]), flush=True)

    try:
        done = await harness.answer(db, question, on_event=on_event)
    finally:
        await llm.close_default()
    print("\nSHOW:\n" + done["show"])
    print("\ncitations: %s" % (done["citations"] or "-"))
    print("rounds=%d used_web=%s cost=$%.5f (web $%.5f) error=%s"
          % (done["rounds"], done["used_web"], done["cost_usd"], done["web_cost_usd"], done["error"]))
    print("timings: %s" % json.dumps(done["timings"]))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/docs.sqlite")
    ap.add_argument("question", nargs="+")
    args = ap.parse_args()
    asyncio.run(main_async(args.db, " ".join(args.question)))


if __name__ == "__main__":
    sys.exit(main())

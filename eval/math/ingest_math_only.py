"""Build the "with math captions" db for the A/B comparison.

  python eval/math/ingest_math_only.py <pdf folder> <db path>

Runs the normal ingest, but only the math pages go to the vision model; figure/scan pages stay "pending"
exactly as in a --no-vision db, so the only difference from the text-only db is the math captions.
Prints the ingest result (time, math pages, cost).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from docqa import ingest, vision  # noqa: E402


def main(src, db):
    real = vision.caption_many

    async def math_only(items, on_done, **kw):
        await real([i for i in items if len(i) > 2 and i[2] == "math"], on_done, **kw)

    vision.caption_many = math_only
    t = time.time()
    result = ingest.run(src, db, vision=True, out=open("/dev/null", "w"))
    result["wall_s"] = round(time.time() - t, 1)
    print(json.dumps(result))


if __name__ == "__main__":
    main(*sys.argv[1:3])

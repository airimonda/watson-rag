#!/usr/bin/env python
"""Build the ~1 GB "scale" corpus: 12 file types x 40 files, one gold question per file.

    python eval/scale/make_scale_corpus.py --out /path/to/scale_corpus [--only pdf,docx] [--per-type 40]

Writes <out>/<type>_NNN.<ext> (flat folder), <out>/../scale_corpus.zip, and questions.jsonl next
to this script (eval/scale/questions.jsonl).  Nothing generated is meant to be committed.
Run it with the generator env (python-docx, python-pptx, openpyxl, matplotlib, pillow, pymupdf).
Deterministic: every file is seeded from its type and number.
"""
import argparse
import collections
import json
import multiprocessing
import os
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import builders  # noqa: E402
import entities  # noqa: E402


def build_one(args):
    """Worker: build one file.  Returns (file, bytes, seconds)."""
    p, out_dir = args
    t0 = time.time()
    path = os.path.join(out_dir, p["file"])
    builders.BUILDERS[p["type"]](p, path)
    return p["file"], os.path.getsize(path), time.time() - t0


def make_zip(out_dir, zip_path):
    """Zip the corpus folder with the files at the zip root (names match questions.jsonl)."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name in sorted(os.listdir(out_dir)):
            z.write(os.path.join(out_dir, name), name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="corpus folder to create")
    ap.add_argument("--only", help="comma-separated types to build (default: all)")
    ap.add_argument("--per-type", type=int, default=entities.PER_TYPE, help="files per type (default 40)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args()

    plan = [p for p in entities.plan() if p["index"] < a.per_type]
    if a.only:
        keep = set(a.only.split(","))
        plan = [p for p in plan if p["type"] in keep]
    os.makedirs(a.out, exist_ok=True)
    # the question file always covers the whole plan (so it stays stable between partial runs)
    qpath = os.path.join(HERE, "questions.jsonl")
    if not a.only and a.per_type == entities.PER_TYPE:
        with open(qpath, "w", encoding="utf-8") as f:
            for p in plan:
                f.write(json.dumps(entities.question_record(p), ensure_ascii=False) + "\n")

    t0 = time.time()
    by_type, secs = collections.Counter(), collections.defaultdict(float)
    done = 0
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        for name, size, sec in pool.imap_unordered(build_one, [(p, a.out) for p in plan], chunksize=1):
            typ = name.rsplit("_", 1)[0]
            by_type[typ] += size
            secs[typ] += sec
            done += 1
            if done % 20 == 0 or done == len(plan):
                print("%d/%d files, %.0f s" % (done, len(plan), time.time() - t0), flush=True)
    gen_s = time.time() - t0
    if not a.no_zip:
        make_zip(a.out, os.path.join(os.path.dirname(os.path.abspath(a.out)), "scale_corpus.zip"))

    total = sum(by_type.values())
    print("\n%-12s %10s %10s" % ("type", "MB", "cpu s"))
    for t in entities.TYPES:
        if t in by_type:
            print("%-12s %10.1f %10.1f" % (t, by_type[t] / 1e6, secs[t]))
    print("%-12s %10.1f   generation wall time %.0f s" % ("TOTAL", total / 1e6, gen_s))
    print("total bytes", total)


if __name__ == "__main__":
    main()

"""One table per file type: which type of document is the weak spot?

    python -m docqa.type_report --db data/docs.sqlite --ingest-log ingest.jsonl \\
        --questions eval/scale/questions.jsonl [--answers results/harness_eval.json] [--k 8]

Inputs
  --db           the SQLite file made by docqa.ingest
  --ingest-log   the progress lines docqa.ingest printed (one JSON object per line)
  --questions    gold questions; every question's first source file also tells us the file's TYPE
                 (so pdf and pdf_scanned, both ".pdf", get separate rows)
  --answers      optional output of docqa.run_eval; adds answer accuracy per type

One markdown row per type: files ok / skipped / error, size in MB, parse seconds (total and the
median per file, from the ingest log), chunks, images queued / captioned, recall@k (does
store.search([question]) return the source file in its top k, the same test as docqa.retrieval_check)
and answer accuracy.  Questions whose source file is not in the database (a partial ingest) are left
out of recall and accuracy.  Notes about how the numbers were made go to stderr, so stdout is just the table.
"""
import argparse
import collections
import json
import os
import statistics
import sys

from docqa import store
from docqa.retrieval_check import SKIP_TYPES


def load_questions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_types(questions):
    """{source file name: type}, from the questions (every file has one gold question)."""
    out = {}
    for q in questions:
        for s in q["sources"]:
            out.setdefault(s["file"], q["type"])
    return out


def per_file_seconds(log_path, names):
    """{file name: parse seconds} from the cumulative "elapsed_s" in the ingest progress lines.

    names: the files in the order they were processed (the db's file ids).  Each phase "A" line
    says how many files are done and how long it took so far; the time between two lines is
    spread over the files finished in between.  The ingest prints a line at most once a second,
    so several fast files can share one line, and then they split its time equally.
    """
    points = []                                      # (files_done, elapsed_s, file named in the line)
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("phase") == "A" and "files_done" in ev and "elapsed_s" in ev:
                points.append((ev["files_done"], ev["elapsed_s"], ev.get("file")))
    seconds = {}
    prev_done, prev_t = 0, None
    for done, t, named in points:
        if prev_t is None:                           # first line: the clock starts here
            prev_done, prev_t = done, t
            continue
        if done <= prev_done:
            continue
        batch = names[prev_done:done]
        if named and named in names and named not in batch:      # order does not match: trust the name
            batch = [named]
        for n in batch:
            seconds[n] = seconds.get(n, 0.0) + (t - prev_t) / len(batch)
        prev_done, prev_t = done, t
    return seconds


def db_rows(db):
    """Per-file rows plus the image counts, from the ingest database."""
    conn = store.connect_ro(db)
    try:
        files = conn.execute("SELECT id, name, ext, bytes, status, n_chunks FROM files ORDER BY id").fetchall()
        queued, captioned = collections.Counter(), collections.Counter()
        for fid, status, chunk_id in conn.execute("SELECT file_id, status, chunk_id FROM images"):
            if status in ("pending", "done", "error"):
                queued[fid] += 1
            if chunk_id is not None:
                captioned[fid] += 1
    finally:
        conn.close()
    return files, queued, captioned


def recall_hits(db, questions, k):
    """{question id: True/False}: is a source file of the question among the top k search results?"""
    hits = {}
    for q in questions:
        wanted = {s["file"] for s in q["sources"]}
        got = {r["file"] for r in store.search(db, [q["question"]], k=k)}
        hits[q["id"]] = bool(wanted & got)
    return hits


def load_answers(path):
    """{question id: correct} from a docqa.run_eval output file."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {r["id"]: bool(r["correct"]) for r in data["results"]}


def pct(hit, n):
    return "-" if not n else "%.0f%% (%d/%d)" % (100.0 * hit / n, hit, n)


def median(values):
    return statistics.median(values) if values else 0.0


def build_rows(db, log_path, questions, answers=None, k=8):
    """Returns (header, rows, notes).  rows is a list of lists of strings, the last row is the total."""
    types_of = file_types(questions)
    files, queued, captioned = db_rows(db)
    names = [f[1] for f in files]
    secs = per_file_seconds(log_path, names)

    by_type = collections.defaultdict(lambda: collections.defaultdict(float))
    seconds_list = collections.defaultdict(list)
    for fid, name, ext, size, status, n_chunks in files:
        if status == "unpacked":                      # a zip we opened, not a document
            continue
        typ = types_of.get(name, "other(%s)" % (ext or "?"))
        d = by_type[typ]
        d["files"] += 1
        d[{"ingested": "ok", "skipped": "skipped", "error": "error"}.get(status, "error")] += 1
        d["bytes"] += size or 0
        d["chunks"] += n_chunks or 0
        d["queued"] += queued[fid]
        d["captioned"] += captioned[fid]
        if name in secs:
            d["secs"] += secs[name]
            seconds_list[typ].append(secs[name])

    present = {f[1] for f in files}
    usable = [q for q in questions if q["type"] not in SKIP_TYPES and q["sources"][0]["file"] in present]
    hits = recall_hits(db, usable, k)
    rec = collections.defaultdict(lambda: [0, 0])     # type -> [hits, n]
    acc = collections.defaultdict(lambda: [0, 0])
    for q in usable:
        rec[q["type"]][1] += 1
        rec[q["type"]][0] += hits[q["id"]]
        if answers is not None and q["id"] in answers:
            acc[q["type"]][1] += 1
            acc[q["type"]][0] += answers[q["id"]]

    header = ["type", "files", "ok", "skipped", "error", "MB", "parse s", "median s/file", "chunks",
              "img queued", "img captioned", "recall@%d" % k]
    if answers is not None:
        header.append("answer acc")
    order = [t for t in dict.fromkeys(q["type"] for q in questions) if t in by_type]
    order += sorted(t for t in by_type if t not in order)
    rows, total = [], collections.defaultdict(float)
    all_secs = []
    for typ in order:
        d = by_type[typ]
        row = [typ, "%d" % d["files"], "%d" % d["ok"], "%d" % d["skipped"], "%d" % d["error"],
               "%.1f" % (d["bytes"] / 1e6), "%.1f" % d["secs"], "%.2f" % median(seconds_list[typ]),
               "%d" % d["chunks"], "%d" % d["queued"], "%d" % d["captioned"], pct(*rec[typ])]
        if answers is not None:
            row.append(pct(*acc[typ]))
        rows.append(row)
        for key in ("files", "ok", "skipped", "error", "bytes", "secs", "chunks", "queued", "captioned"):
            total[key] += d[key]
        all_secs += seconds_list[typ]
    last = ["**all**", "%d" % total["files"], "%d" % total["ok"], "%d" % total["skipped"], "%d" % total["error"],
            "%.1f" % (total["bytes"] / 1e6), "%.1f" % total["secs"], "%.2f" % median(all_secs),
            "%d" % total["chunks"], "%d" % total["queued"], "%d" % total["captioned"],
            pct(sum(v[0] for v in rec.values()), sum(v[1] for v in rec.values()))]
    if answers is not None:
        last.append(pct(sum(v[0] for v in acc.values()), sum(v[1] for v in acc.values())))
    rows.append(last)

    notes = []
    left_out = sum(1 for q in questions if q["type"] not in SKIP_TYPES and q["sources"][0]["file"] not in present)
    if left_out:
        notes.append("%d questions left out of recall/accuracy: their source file is not in the db" % left_out)
    if not secs:
        notes.append("no per-file timings found in the ingest log (expected phase A lines with files_done)")
    else:
        notes.append("parse seconds: from the ingest log's cumulative elapsed_s; files that finished inside "
                     "the same one-second log line share its time equally")
    if answers is not None and not acc:
        notes.append("the answers file holds no question ids that match --questions")
    return header, rows, notes


def markdown(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--ingest-log", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--answers", help="docqa.run_eval output json (adds answer accuracy)")
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args(argv)
    for path in (a.db, a.ingest_log, a.questions) + ((a.answers,) if a.answers else ()):
        if not os.path.exists(path):
            sys.exit("not found: %s" % path)
    answers = load_answers(a.answers) if a.answers else None
    header, rows, notes = build_rows(a.db, a.ingest_log, load_questions(a.questions), answers, a.k)
    print(markdown(header, rows))
    for n in notes:
        print("note: " + n, file=sys.stderr)


if __name__ == "__main__":
    main()

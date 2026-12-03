#!/usr/bin/env python3
"""Re-answer the questions of a finished crb tuning run on the Mac, judge them with crb's own judges,
and compare each question against the run (paired). No Pi, no re-ingest.

The answers go through the adapter's own answer_stream (same code path as on the Pi), with crb's own
request builders (gold_context, web_pages), so only the Watson settings in the environment differ.

    CRB_DATA=~/crb-tune WATSON_ANSWER_STYLE=all_points .venv/bin/python bench/answer_replay.py \\
        --tag all_points --axes 2 [--limit 50] [--crag-qtypes post-processing,aggregation]

Settings the Pi run used (stack B) are set here unless already in the environment.
--db is a copy of the Pi's pharmaceuticals index: text + table + chart chunks, arctic-s-int8-256 vectors.
Output: <baseline>/replay_<tag>/answers.jsonl, judgments.jsonl, compare.json. Answers and judgments
already in that folder are reused, so an interrupted replay resumes.

Scores: gold / e2e = share judged Correct (crb's "acc"); CRAG = accurate - incorrect per question.
Run-to-run noise is large (gold moved 56 -> 69 between Pi runs with no gold-path change), so read
wins / losses and the paired bootstrap P, not the headline difference alone.
"""
import argparse
import json
import os
import queue
import random
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path.home()
CRB_SRC = Path(os.environ.get("CRB_SRC", HOME / "Code/me4-rag-bench/.claude/worktrees/benchmarker"))

# Stack B (deploy/pi/kept_config.env), unless overridden.
os.environ.setdefault("WATSON_PREFETCH_K", "12")
os.environ.setdefault("CRB_CHART_VISION", "1")
os.environ.setdefault("WATSON_VEC_POOL", "all")
os.environ.setdefault("WATSON_RERANK", "llm")
os.environ.setdefault("CRB_DATA", str(HOME / "crb-tune"))
os.environ.setdefault("WATSON_EMBED_MODEL", str(ROOT / "models" / "arctic-s-int8-256"))

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(CRB_SRC))

PACK = "vidore_v3_pharmaceuticals"
WEB_PACK = "crag_tune"
AXIS_PACK = {2: PACK, 3: PACK, 4: WEB_PACK}
AXIS_MODE = {2: "gold", 3: "e2e", 4: "web"}
NAMES = {2: "gold pages", 3: "end to end", 4: "CRAG truthfulness"}


def load_jsonl(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def base_scores(run):
    """(qid, axis) -> score in the baseline run, from its judgments."""
    from crb.score import crag_eval
    vid, crag = {}, {}
    for j in load_jsonl(run / "judgments.jsonl"):
        if j["axis"] in (2, 3):
            vid[(j["qid"], j["axis"])] = 1.0 if j["label"] == "Correct" else 0.0
        elif j["axis"] == 4:
            crag.setdefault(j["qid"], []).append(j)
    for qid, lines in crag.items():
        o = crag_eval.outcome(lines)
        if o:
            vid[(qid, 4)] = o["score"]
    return vid


def ask(adapter, req):
    """One /answer call in-process: the text crb would have received, its latency and any error."""
    out = queue.Queue()
    t0 = time.monotonic()
    err = None
    try:
        adapter.answer_stream(req, out)
    except Exception as e:  # noqa: BLE001 - crb records adapter errors as unanswered
        err = "%s: %s" % (type(e).__name__, e)
    parts, first = [], None
    while not out.empty():
        kind, val = out.get()
        if kind == "delta":
            parts.append(val)
        elif kind == "error":
            err = val
    return {"answer": "".join(parts).strip() or None, "error": err, "ms": round((time.monotonic() - t0) * 1000)}


def bootstrap_p(diffs, n=10000, seed=0):
    """Share of paired bootstrap resamples whose mean difference is > 0."""
    if not diffs:
        return None
    rng = random.Random(seed)
    k = len(diffs)
    return sum(1 for _ in range(n) if sum(diffs[rng.randrange(k)] for _ in range(k)) > 0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=str(HOME / "crb-runs/202521746-tune/20261203-112356"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--axes", default="2")
    ap.add_argument("--limit", type=int, default=0, help="first N baseline questions per axis (0 = all)")
    ap.add_argument("--crag-qtypes", default="", help="comma list: only these CRAG qtypes")
    ap.add_argument("--db", default=str(HOME / "crb-tune-index/arctic-s-int8-256-charts/vidore_v3_pharmaceuticals/docs.sqlite"))
    ap.add_argument("--concurrency", type=int, default=6)
    a = ap.parse_args()

    run = Path(a.baseline).expanduser()
    outdir = run / ("replay_" + a.tag)
    outdir.mkdir(exist_ok=True)

    # The adapter reads its collection dbs from CRB_WATSON_DATA/<pack>/docs.sqlite.
    data = Path(tempfile.mkdtemp(prefix="replay_"))
    (data / PACK).mkdir()
    os.symlink(Path(a.db).expanduser(), data / PACK / "docs.sqlite")
    os.environ["CRB_WATSON_DATA"] = str(data)

    import crb_adapter as adapter  # noqa: E402  (reads the environment at import)
    from crb import runner  # noqa: E402
    from crb.score import crag_eval, judge as J  # noqa: E402
    from docqa import openrouter  # noqa: E402

    Q = {}
    for pack in (PACK, WEB_PACK):
        for q in load_jsonl(Path(os.environ["CRB_DATA"]) / "packs" / pack / "questions.jsonl"):
            Q[q["qid"]] = q
    axes = [int(x) for x in a.axes.split(",")]
    qtypes = {t for t in a.crag_qtypes.split(",") if t}
    base = base_scores(run)
    todo = []
    for ax in axes:
        keys = [r["qid"] for r in load_jsonl(run / "answers.jsonl") if r["axis"] == ax and not r.get("warmup")]
        keys = [k for k in dict.fromkeys(keys) if (k, ax) in base]
        if ax == 4 and qtypes:
            keys = [k for k in keys if Q[k].get("qtype") in qtypes]
        if a.limit:
            keys = keys[:a.limit]
        todo += [(k, ax) for k in keys]

    ans_path, jdg_path = outdir / "answers.jsonl", outdir / "judgments.jsonl"
    answers = {(r["qid"], r["axis"]): r for r in load_jsonl(ans_path)}
    judged = {}
    for j in load_jsonl(jdg_path):
        judged.setdefault((j["qid"], j["axis"]), []).append(j)
    lock = threading.Lock()
    # One judge cache per replay folder: parallel replays sharing crb's default cache db lost judgments.
    jd = J.Judge(key=openrouter.api_key(), cache=J.Cache(outdir / "judge_cache.sqlite"))

    def one(key):
        qid, ax = key
        q = Q[qid]
        if key not in answers:
            req = {"collection": AXIS_PACK[ax], "question": q["question"], "mode": AXIS_MODE[ax]}
            if ax == 2:
                req["context"] = runner.gold_context(PACK, q.get("gold_pages") or [])
            elif ax == 4:
                req["pages"] = runner.web_pages(WEB_PACK, qid)
                req["query_time"] = q.get("query_time")
            rec = dict(qid=qid, axis=ax, **ask(adapter, req))
            with lock:
                answers[key] = rec
                with open(ans_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if key not in judged:
            rec = answers[key]
            if ax == 4:
                lines, _ = crag_eval.grade(dict(qid=qid, question=q["question"], gold=q.get("answer"),
                                                alt_answers=q.get("alt_answers"), qtype=q.get("qtype"),
                                                answer=rec["answer"], error=rec["error"]), jd, J.CRAG_MODELS)
            else:
                v = jd.vidore(qid, q["question"], str(q.get("answer") or ""), rec["answer"] or "")
                if v.label is None:
                    print("  judge failed %s: %s" % (qid, v.error), flush=True)
                lines = [] if v.label is None else [{"qid": qid, "judge": J.VIDORE_MODEL, "label": v.label,
                                                     "score": J.VIDORE_SCORE[v.label], "raw": v.raw,
                                                     "cost_usd": v.cost}]
            lines = [dict(ln, axis=ax) for ln in lines]
            with lock:
                judged[key] = lines
                with open(jdg_path, "a") as f:
                    for ln in lines:
                        f.write(json.dumps(ln) + "\n")

    print("replay %s: %d questions (%d answered, %d judged already)" %
          (a.tag, len(todo), sum(k in answers for k in todo), sum(k in judged for k in todo)), flush=True)
    with ThreadPoolExecutor(a.concurrency) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 20 == 0:
                print("  %d / %d" % (i, len(todo)), flush=True)
    adapter.LOOP.stop() if hasattr(adapter.LOOP, "stop") else None

    report = {"tag": a.tag, "baseline": str(run), "env": {k: v for k, v in os.environ.items()
              if k.startswith(("WATSON_", "CRB_CHART"))}, "axes": {}}
    for ax in axes:
        keys = [k for k in todo if k[1] == ax and judged.get(k)]
        new = {}
        for k in keys:
            if ax == 4:
                o = crag_eval.outcome(judged[k])
                new[k] = o["score"] if o else None
            else:
                new[k] = 1.0 if judged[k][0]["label"] == "Correct" else 0.0
        keys = [k for k in keys if new[k] is not None]
        diffs = [new[k] - base[k] for k in keys]
        n = len(keys) or 1
        lat = sorted(answers[k]["ms"] for k in keys)
        report["axes"][NAMES[ax]] = {
            "n": len(keys),
            "baseline": round(100 * sum(base[k] for k in keys) / n, 1),
            "replay": round(100 * sum(new[k] for k in keys) / n, 1),
            "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs),
            "p_better": bootstrap_p(diffs),
            "errors": sum(1 for k in keys if answers[k]["error"]),
            "idk": sum(1 for k in keys if (answers[k]["answer"] or "").lower().startswith("i don't know")),
            "latency_ms_p50": lat[len(lat) // 2] if lat else None,
            "latency_ms_p90": lat[int(len(lat) * 0.9)] if lat else None,
            "judge_cost_usd": round(sum(ln.get("cost_usd") or 0 for k in keys for ln in judged[k]), 3),
        }
        if ax in (2, 3):
            labels = {}
            for k in keys:
                labels[judged[k][0]["label"]] = labels.get(judged[k][0]["label"], 0) + 1
            report["axes"][NAMES[ax]]["labels"] = labels
    (outdir / "compare.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["axes"], indent=1))


if __name__ == "__main__":
    main()

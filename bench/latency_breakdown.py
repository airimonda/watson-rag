"""Where does answer time go? Reads one or more run_eval outputs.

  python bench/latency_breakdown.py results/heldout_eval_r1.json [...]

Groups questions by number of rounds and shows medians of first SAY and total time,
plus per-round model time and first-token time when the timings carry them.
"""
import json
import statistics as st
import sys


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs)) if xs else None


for path in sys.argv[1:]:
    rows = json.load(open(path))["results"]
    print("==", path, len(rows), "questions")
    dist = {k: sum(1 for r in rows if r["rounds"] == k) for k in range(1, 6)}
    print("rounds:", dist)
    for k in range(1, 6):
        g = [r for r in rows if r["rounds"] == k]
        if g:
            print("  rounds=%d n=%2d  first SAY %6s ms  total %6s ms" % (
                k, len(g), med([r["first_say_ms"] for r in g]), med([r["total_ms"] for r in g])))
    t = [r.get("timings") or {} for r in rows]
    rounds_ms = [x for tt in t for x in (tt.get("rounds_ms") or [])]
    first_tok = [tt.get("first_token_ms") for tt in t]
    if rounds_ms:
        print("  per model call: median %s ms, p90 %s ms (n=%d)" % (
            med(rounds_ms), sorted(rounds_ms)[int(len(rounds_ms) * 0.9)], len(rounds_ms)))
    if any(first_tok):
        print("  first token of round 1: median %s ms" % med(first_tok))
    print("  sample row keys:", sorted(k for k in rows[0] if k not in ("say", "show", "question")))
    print("  sample timings:", json.dumps(t[0])[:400])

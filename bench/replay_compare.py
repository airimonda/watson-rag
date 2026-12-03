#!/usr/bin/env python3
"""Paired comparison of two answer_replay folders (a baseline replay and a variant) on the questions both judged.

    python bench/replay_compare.py RUN/replay_gold_base RUN/replay_gold_all_points [more variants ...]

Gold / e2e score = judged Correct; CRAG = accurate - incorrect (crb's outcome over both judges).
P = share of 10,000 paired bootstrap resamples where the variant is ahead.
"""
import json
import random
import sys
from pathlib import Path

LABEL = {"accurate": 1.0, "missing": 0.0, "incorrect": -1.0}


def scores(d):
    by = {}
    for j in map(json.loads, open(Path(d) / "judgments.jsonl")):
        by.setdefault((j["qid"], j["axis"]), []).append(j)
    out = {}
    for k, lines in by.items():
        if k[1] == 4:
            rule = [l for l in lines if l["judge"] == "rule"]
            use = rule[:1] or [l for l in lines if l["label"] in LABEL]
            out[k] = sum(LABEL[l["label"]] for l in use) / len(use)
        else:
            out[k] = 1.0 if lines[0]["label"] == "Correct" else 0.0
    return out


def meta(d):
    ans = {(r["qid"], r["axis"]): r for r in map(json.loads, open(Path(d) / "answers.jsonl"))}
    return ans


def p_better(diffs, n=10000):
    rng, k = random.Random(0), len(diffs)
    return sum(1 for _ in range(n) if sum(diffs[rng.randrange(k)] for _ in range(k)) > 0) / n


def main():
    base_dir, variants = sys.argv[1], sys.argv[2:]
    base, bans = scores(base_dir), meta(base_dir)
    for v in variants:
        s, ans = scores(v), meta(v)
        keys = sorted(set(base) & set(s))
        d = [s[k] - base[k] for k in keys]
        n = len(keys)
        lat_b = sorted(bans[k]["ms"] for k in keys)
        lat_v = sorted(ans[k]["ms"] for k in keys)
        idk_b = sum((bans[k]["answer"] or "").lower().startswith("i don't know") for k in keys)
        idk_v = sum((ans[k]["answer"] or "").lower().startswith("i don't know") for k in keys)
        print("%-28s n=%3d  base %5.1f -> %5.1f  (%+.1f)  wins %2d losses %2d  P %.2f  idk %d->%d  "
              "p50 %.1f->%.1f s  p90 %.1f->%.1f s" % (
                  Path(v).name.replace("replay_", ""), n, 100 * sum(base[k] for k in keys) / n,
                  100 * sum(s[k] for k in keys) / n, 100 * sum(d) / n, sum(x > 0 for x in d),
                  sum(x < 0 for x in d), p_better(d), idk_b, idk_v,
                  lat_b[n // 2] / 1000, lat_v[n // 2] / 1000, lat_b[int(n * .9)] / 1000, lat_v[int(n * .9)] / 1000))


if __name__ == "__main__":
    main()

"""Paired comparison of two crb runs on the same questions (for example a tuning look against
its baseline), from each run's judgments.jsonl.

Per axis it prints the score of both runs on the questions both runs have, the questions the new
run got right that the base got wrong (wins) and the reverse (losses), and the share of 10,000
paired bootstrap resamples (seed 0) in which the new run is ahead.

Scoring follows crb:
    axes 2-3 (ViDoRe gold pages, end to end): a question counts 1 if judged "Correct", else 0
             ("Partially Correct" counts 0), so the score is % correct.
    axis 4 (CRAG truthfulness): each judge row scores +1 accurate, -1 incorrect, 0 missing;
             a question's score is the mean over its judge rows; the axis score is the mean x 100.

Usage:
    python bench/compare_runs.py BASE_RUN_DIR NEW_RUN_DIR
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

AXES = {2: "gold pages (% correct)", 3: "end to end (% correct)", 4: "CRAG truthfulness"}
CRAG_SCORE = {"accurate": 1.0, "incorrect": -1.0, "hallucinated": -1.0, "missing": 0.0}


def question_scores(run_dir: Path) -> dict[int, dict[str, float]]:
    rows: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for line in (run_dir / "judgments.jsonl").open():
        j = json.loads(line)
        axis = int(j["axis"])
        label = str(j.get("label") or "")
        if axis in (2, 3):
            rows[axis][j["qid"]].append(1.0 if label == "Correct" else 0.0)
        elif axis == 4:
            rows[axis][j["qid"]].append(CRAG_SCORE.get(label.lower(), 0.0))
    return {axis: {q: sum(v) / len(v) for q, v in qs.items()} for axis, qs in rows.items()}


def paired(base: dict[str, float], new: dict[str, float], n_boot: int = 10000, seed: int = 0) -> dict:
    qids = sorted(set(base) & set(new))
    diffs = [new[q] - base[q] for q in qids]
    rng = random.Random(seed)
    ahead = 0
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(len(diffs))] for _ in diffs)
        ahead += s > 0
    return {
        "n": len(qids),
        "base": 100 * sum(base[q] for q in qids) / len(qids),
        "new": 100 * sum(new[q] for q in qids) / len(qids),
        "wins": sum(d > 0 for d in diffs),
        "losses": sum(d < 0 for d in diffs),
        "p_ahead": ahead / n_boot,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base", type=Path)
    ap.add_argument("new", type=Path)
    a = ap.parse_args()
    base, new = question_scores(a.base), question_scores(a.new)
    print(f"base {a.base.name}  vs  new {a.new.name}")
    print(f"{'axis':<26}{'n':>4}{'base':>8}{'new':>8}{'change':>8}{'wins':>6}{'losses':>8}{'P(new ahead)':>14}")
    for axis, name in AXES.items():
        if axis in base and axis in new:
            r = paired(base[axis], new[axis])
            print(f"{name:<26}{r['n']:>4}{r['base']:>8.1f}{r['new']:>8.1f}{r['new'] - r['base']:>+8.1f}"
                  f"{r['wins']:>6}{r['losses']:>8}{r['p_ahead']:>14.2f}")


if __name__ == "__main__":
    main()

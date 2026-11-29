"""Split the class RAG benchmark (crb) questions into a tuning pool and a sealed holdout.

"Touched" = Watson produced an answer for the question in an official run (axes 2-4), or the
question was shown in a report. The class-v1 answer sample is touched by definition. Questions
scored only by the retrieval axis (axis 1) count as untouched: that axis reports one aggregate
nDCG number, nobody looked at or tuned on single items.

The holdout is drawn ONLY from untouched questions, stratified by qtype (same rule as the crb
class-v1 sample, different seed). Everything else is the tuning pool.

Holdout size = the class-v1 answer sample size (100 HR, 100 CS, 400 CRAG), so holdout error bars
match the official report.

Shared evidence pages (ViDoRe): many questions cite the same pages. Tuning questions whose gold
pages overlap a holdout question's gold pages are listed in `tune_shares_pages`. They stay in
`tune` by default (prompt/chunking/top-k tuning does not memorize pages). Drop them when training
on question->page or question->answer pairs (reranker, embedder, LLM finetune), or run with
--page-guard to move them to `quarantine`.

Output: eval/crb_split/split.json with qids only (no question text), plus a sha256 of the sorted
holdout qids so later edits to the holdout are detectable.

Usage:
    python bench/make_crb_split.py --packs <dir with <pack>.jsonl> --sample <class-v1.json> \
        --runs <run dir> [<run dir> ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

SEED = 20261129
PACKS = ("vidore_v3_hr", "vidore_v3_computer_science", "crag_task1")
HOLDOUT_SIZE = {"vidore_v3_hr": 100, "vidore_v3_computer_science": 100, "crag_task1": 400}
OUT = Path(__file__).resolve().parent.parent / "eval" / "crb_split" / "split.json"
QID_RE = re.compile(r"\b(?:hr|cs)-\d+\b|crag-[0-9a-f-]{36}")


def stratified_sample(items: list[tuple[str, str]], n: int, seed: int) -> list[str]:
    """Same allocation rule as crb.data.sample.stratified_sample (proportional, largest remainder)."""
    total = len(items)
    if n >= total:
        return sorted(q for q, _ in items)
    groups: dict[str, list[str]] = {}
    for qid, stratum in items:
        groups.setdefault(stratum, []).append(qid)
    strata = sorted(groups)
    for s in strata:
        groups[s].sort()
    quota = {s: (n * len(groups[s])) // total for s in strata}
    rem = {s: (n * len(groups[s])) % total for s in strata}
    for s in sorted(strata, key=lambda s: (-rem[s], s))[: n - sum(quota.values())]:
        quota[s] += 1
    rng = random.Random(seed)
    chosen: list[str] = []
    for s in strata:
        chosen.extend(rng.sample(groups[s], quota[s]))
    return sorted(chosen)


def touched_in_runs(run_dirs: list[Path]) -> set[str]:
    """qids answered (axis 2-4) or named anywhere in a report/results file of the given runs."""
    out: set[str] = set()
    for d in run_dirs:
        for line in (d / "answers.jsonl").open():
            a = json.loads(line)
            if str(a.get("axis")) != "1":
                out.add(a["qid"])
        for name in ("report.html", "results.json", "summary.md"):
            p = d / name
            if p.exists():
                out.update(QID_RE.findall(p.read_text()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--packs", type=Path, required=True)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--page-guard", action="store_true", help="quarantine tune items sharing gold pages")
    args = ap.parse_args()

    sample = json.loads(args.sample.read_text())["packs"]
    touched_runs = touched_in_runs(args.runs)
    result: dict = {"seed": SEED, "rule": __doc__.split("\n\n")[1].replace("\n", " "),
                    "runs": [d.name for d in args.runs], "page_guard": args.page_guard, "packs": {}}
    for pack in PACKS:
        qs = [json.loads(l) for l in (args.packs / f"{pack}.jsonl").open()]
        by = {q["qid"]: q for q in qs}
        touched = (set(sample[pack]["answer"]) | touched_runs) & by.keys()
        untouched = [(q["qid"], q.get("qtype") or "unknown") for q in qs if q["qid"] not in touched]
        holdout = stratified_sample(untouched, HOLDOUT_SIZE[pack], SEED)
        hset = set(holdout)
        held_pages = {p for q in holdout for p in by[q].get("gold_pages") or []}
        tune, quarantine, shares = [], [], []
        for q in qs:
            if q["qid"] in hset:
                continue
            overlap = bool(set(q.get("gold_pages") or []) & held_pages)
            if overlap and args.page_guard:
                quarantine.append(q["qid"])
                continue
            tune.append(q["qid"])
            if overlap:
                shares.append(q["qid"])
        result["packs"][pack] = {
            "total": len(qs),
            "touched": len(touched),
            "holdout": holdout,
            "holdout_sha256": hashlib.sha256("\n".join(holdout).encode()).hexdigest(),
            "tune": sorted(tune),
            "tune_touched": sorted(set(tune) & touched),
            "tune_shares_pages": sorted(shares),
            "quarantine": sorted(quarantine),
        }
        print(f"{pack}: total {len(qs)}, touched {len(touched)}, holdout {len(holdout)}, "
              f"tune {len(tune)} (of which touched {len(set(tune) & touched)}), "
              f"shares pages {len(shares)}, quarantine {len(quarantine)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

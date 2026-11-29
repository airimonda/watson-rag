"""Build tuning data for the crb axes from datasets that are NOT in the benchmark.

The crb benchmark packs (vidore_v3_hr, vidore_v3_computer_science, crag_task1) stay frozen: they are
the final test set and Watson is never tuned on them. Tuning uses sibling data in the exact same
format, built with crb's own pack builders, so every crb axis can be measured the same way:

    axis 1-3 (retrieval, gold pages, end to end)
        train       ViDoRe V3 energy, finance_en, industrial, physics   (CC BY 4.0)
        validation  ViDoRe V3 pharmaceuticals                           (CC BY 4.0)
        Validation is a whole held-out domain, so it measures documents Watson never saw in tuning.
    axis 4 (CRAG web, truthfulness)
        CRAG split 0 (the CRAG validation split; crag_task1 uses split 1 only)  (CC BY-NC 4.0)
        400 questions stratified by qtype = validation, the rest = train.

Output (default root ~/crb-tune, never ~/crb-data):
    packs/<pack>/...                 same layout as crb packs
    samples/tune-train.json          crb sample format: {"seed", "packs": {pack: {"retrieval", "answer"}}}
    samples/tune-validation.json

Usage:
    python bench/build_tune_packs.py [--data ~/crb-tune] [--benchmark ~/crb-data] [--only PACK ...]
Needs crb importable (pip install the me4-rag-bench repo) and pyarrow.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from crb.data import crag, vidore

SEED = 20261129
VIDORE = {
    "vidore_v3_energy": ("energy", "train"),
    "vidore_v3_finance_en": ("fin", "train"),
    "vidore_v3_industrial": ("ind", "train"),
    "vidore_v3_physics": ("phys", "train"),
    "vidore_v3_pharmaceuticals": ("pharma", "validation"),
}
CRAG_PACK = "crag_tune"
CRAG_VALIDATION = 400
VIDORE_ANSWER_SAMPLE = 100  # answer axes on validation: same size as the benchmark sample
# Small samples for the tuning loop: answer axes call the LLM and the judge, so they are cut;
# retrieval (axis 1) uses no LLM and stays complete.
SMALL = {"tune-validation-small": {"vidore": 30, "crag": 60},
         "tune-train-small": {"vidore": 10, "crag": 40}}  # vidore: per pack


def stratified(items: list[tuple[str, str]], n: int, seed: int = SEED) -> list[str]:
    """Proportional per-stratum draw, largest remainder (same rule as crb class-v1)."""
    if n >= len(items):
        return sorted(q for q, _ in items)
    groups: dict[str, list[str]] = {}
    for qid, s in items:
        groups.setdefault(s, []).append(qid)
    strata = sorted(groups)
    for s in strata:
        groups[s].sort()
    total = len(items)
    quota = {s: n * len(groups[s]) // total for s in strata}
    rem = {s: n * len(groups[s]) % total for s in strata}
    for s in sorted(strata, key=lambda s: (-rem[s], s))[: n - sum(quota.values())]:
        quota[s] += 1
    rng = random.Random(seed)
    out: list[str] = []
    for s in strata:
        out.extend(rng.sample(groups[s], quota[s]))
    return sorted(out)


def load_questions(root: Path, pack: str) -> list[dict]:
    return [json.loads(l) for l in (root / "packs" / pack / "questions.jsonl").open()]


def build_crag(data: Path) -> None:
    # crb's CRAG builder keeps split == PUBLIC_SPLIT and writes packs/<PACK>; point both elsewhere.
    crag.PACK = CRAG_PACK
    crag.PUBLIC_SPLIT = 0
    crag.build(data)


def benchmark_overlap(data: Path, bench: Path) -> dict[str, list[str]]:
    """Tuning questions that also appear in the benchmark (same qid or same question text)."""
    bench_ids, bench_text = set(), set()
    for pack in ("vidore_v3_hr", "vidore_v3_computer_science", "crag_task1"):
        f = bench / "packs" / pack / "questions.jsonl"
        if f.exists():
            for q in map(json.loads, f.open()):
                bench_ids.add(q["qid"])
                bench_text.add(q["question"].strip().lower())
    out = {}
    for pack in [*VIDORE, CRAG_PACK]:
        hits = [q["qid"] for q in load_questions(data, pack)
                if q["qid"] in bench_ids or q["question"].strip().lower() in bench_text]
        out[pack] = sorted(hits)
    return out


def write_samples(data: Path, drop: dict[str, list[str]]) -> None:
    train: dict = {"seed": SEED, "packs": {}}
    val: dict = {"seed": SEED, "packs": {}}
    for pack, (_, split) in VIDORE.items():
        qs = [q for q in load_questions(data, pack) if q["qid"] not in set(drop.get(pack, []))]
        ids = sorted(q["qid"] for q in qs)
        if split == "train":
            train["packs"][pack] = {"retrieval": ids, "answer": ids}
        else:
            items = [(q["qid"], q.get("qtype") or "unknown") for q in qs]
            val["packs"][pack] = {"retrieval": ids, "answer": stratified(items, VIDORE_ANSWER_SAMPLE)}
    qs = [q for q in load_questions(data, CRAG_PACK) if q["qid"] not in set(drop.get(CRAG_PACK, []))]
    v = stratified([(q["qid"], q.get("qtype") or "unknown") for q in qs], CRAG_VALIDATION)
    vset = set(v)
    val["packs"][CRAG_PACK] = {"answer": v}
    train["packs"][CRAG_PACK] = {"answer": sorted(q["qid"] for q in qs if q["qid"] not in vset)}
    qtype = {q["qid"]: q.get("qtype") or "unknown"
             for pack in [*VIDORE, CRAG_PACK] for q in load_questions(data, pack)}
    out = [("tune-train", train), ("tune-validation", val)]
    for name, big in (("tune-train-small", train), ("tune-validation-small", val)):
        small: dict = {"seed": SEED, "packs": {}}
        for pack, e in big["packs"].items():
            n = SMALL[name]["crag" if pack == CRAG_PACK else "vidore"]
            small["packs"][pack] = dict(e, answer=stratified([(q, qtype[q]) for q in e["answer"]], n))
        out.append((name, small))
    (data / "samples").mkdir(parents=True, exist_ok=True)
    for name, obj in out:
        (data / "samples" / f"{name}.json").write_text(json.dumps(obj, indent=1) + "\n")
        sizes = {p: {k: len(v) for k, v in e.items()} for p, e in obj["packs"].items()}
        print(f"{name}: {json.dumps(sizes)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path.home() / "crb-tune")
    ap.add_argument("--benchmark", type=Path, default=Path.home() / "crb-data",
                    help="crb benchmark data root, for the overlap check")
    ap.add_argument("--only", nargs="*", help="build only these packs")
    ap.add_argument("--samples-only", action="store_true", help="skip downloads, rewrite samples")
    args = ap.parse_args()
    data = args.data.expanduser()
    if data.resolve() == args.benchmark.expanduser().resolve():
        raise SystemExit("--data must not be the benchmark data root")

    if not args.samples_only:
        for pack, (short, _) in VIDORE.items():
            if args.only and pack not in args.only:
                continue
            vidore.PACKS[pack] = {"repo": f"vidore/{pack}", "short": short}
            vidore.build(pack, data)
        if not args.only or CRAG_PACK in args.only:
            build_crag(data)

    for pack, (short, _) in VIDORE.items():
        vidore.PACKS.setdefault(pack, {"repo": f"vidore/{pack}", "short": short})
    drop = benchmark_overlap(data, args.benchmark.expanduser())
    for pack, ids in drop.items():
        print(f"overlap with benchmark, dropped: {pack} {len(ids)}")
    (data / "samples").mkdir(parents=True, exist_ok=True)
    (data / "samples" / "benchmark_overlap.json").write_text(json.dumps(drop, indent=1) + "\n")
    write_samples(data, drop)


if __name__ == "__main__":
    main()

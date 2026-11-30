#!/usr/bin/env python3
"""Free retrieval sweep for Watson: tune the search settings without calling any LLM.

What it does, in plain words
    Watson finds text with BM25 plus an embedding model, fused by reciprocal rank fusion.
    This script tries other embedding models and other search settings and measures, on the
    tuning packs in ~/crb-tune, two numbers per pack:
      ndcg10           mean nDCG@10 (crb's own scorer) of the page list /retrieve would return
                       (k=10, one chunk per page), 0-100.
      gold_in_context  share of questions (0-1) where at least one gold page is among the chunks
                       Watson reads first (the "prefetch" list: prefetch_k chunks, at most
                       per_file chunks from one page).

The rule (one setting at a time, one pass, deterministic)
    Start from today's Watson settings. For each setting in grid order, try each of its values
    and keep the best. A candidate replaces the current settings only if, on the 4 TRAIN packs:
      (a) mean gold_in_context rises by at least min_gain (0.01 = 1 point),
      (b) it is at least as good on at least 3 of the 4 packs (gold_in_context, pack by pack),
      (c) mean ndcg10 does not fall by more than max_ndcg_drop (0.5 points).
    Ties keep the current value. Each embedding model gets its own pass; the per-model winners
    are then compared to the defaults with the same rule. The validation pack
    (pharmaceuticals) is scored exactly twice, never used to choose: once for the defaults
    (self-check: must give ndcg10 49.44 +/- 0.5, else exit 2) and once for the final winner.

Usage
    python bench/sweep_retrieval.py                       # full sweep, all questions
    python bench/sweep_retrieval.py --packs-limit 20 --defaults-only   # quick smoke test
    options: --data ~/crb-tune  --index-root ~/crb-tune-index  --grid eval/tune/grid_retrieval.json
             --out eval/tune/sweeps/retrieval_<YYYYMMDD-HHMM>.csv

Outputs: the CSV (one row per setting and pack), eval/tune/candidates/retrieval_winner.json,
and a summary table on screen. Indexes live in <index-root>/<model name>/<pack>/docs.sqlite and
are reused on later runs. Nothing is written inside the data folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SELF_CHECK_EXPECTED = 49.44     # ndcg10 of Watson's defaults on pharmaceuticals, measured via crb on the Pi
SELF_CHECK_TOL = 0.5
SETTING_KEYS = ["embed_model", "vec_weight", "rrf_k", "pool", "vec_pool", "prefetch_k", "per_file"]
CSV_COLS = SETTING_KEYS + ["pack", "n", "ndcg10", "gold_in_context"]
BIG = 10 ** 6


# ------------------------------------------------------------------ the selection rule (pure)

def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def accept_candidate(current, cand, min_gain=0.01, max_ndcg_drop=0.5, min_packs_ok=3):
    """Should `cand` replace `current`?  Both map pack -> {"ndcg10": 0-100, "gold_in_context": 0-1}
    over the same train packs.  True only when all three hold:
      (a) mean gold_in_context gain >= min_gain,
      (b) cand >= current on gold_in_context on at least min_packs_ok packs,
      (c) mean ndcg10 drop <= max_ndcg_drop.
    A tie (or anything short of the gain) keeps the current setting."""
    packs = sorted(current)
    assert sorted(cand) == packs, "candidate and current must cover the same packs"
    eps = 1e-9
    gain = mean(cand[p]["gold_in_context"] for p in packs) - mean(current[p]["gold_in_context"] for p in packs)
    if gain < min_gain - eps:
        return False
    ok = sum(1 for p in packs if cand[p]["gold_in_context"] >= current[p]["gold_in_context"] - eps)
    if ok < min_packs_ok:
        return False
    drop = mean(current[p]["ndcg10"] for p in packs) - mean(cand[p]["ndcg10"] for p in packs)
    return drop <= max_ndcg_drop + eps


# ------------------------------------------------------------------ data + index

def page_id(file_name):
    """'Book__p24.md' -> 'Book__p24' (same as bench/crb_adapter.page_id)."""
    import re
    m = re.match(r"(.+?)\.(md|html?)\b", file_name)
    return m.group(1) if m else file_name.split(" ")[0]


def load_pack(data_dir, pack, limit=None):
    """-> [(qid, question, {page_id: score>0})] for questions that have a relevant page."""
    d = Path(data_dir) / "packs" / pack
    qrels = {}
    for line in open(d / "qrels.jsonl"):
        r = json.loads(line)
        if float(r.get("score", 1)) > 0:
            qrels.setdefault(str(r["qid"]), {})[str(r["page_id"])] = float(r.get("score", 1))
    out = []
    for line in open(d / "questions.jsonl"):
        q = json.loads(line)
        out.append((str(q["qid"]), q["question"], qrels.get(str(q["qid"]), {})))
    if limit:
        out = out[:limit]
    return [x for x in out if x[2]]


def build_db(src_files, db):
    """Run Watson's ingest over exactly these files (linked into a temp folder), no vision.
    Copy of bench/crb_adapter.build_db (that module starts a thread when imported)."""
    from docqa import ingest
    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=db.parent, prefix=".src_"))
    try:
        for f in src_files:
            os.symlink(f.resolve(), tmp / f.name)
        with open(os.devnull, "w") as quiet:
            return ingest.run(str(tmp), str(db), vision=False, out=quiet)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def ensure_index(data_dir, index_root, embed_model, pack):
    """Build (or reuse) <index_root>/<model basename>/<pack>/docs.sqlite; the env var picks the model."""
    from docqa import embed
    db = Path(index_root) / embed.model_name(embed_model) / pack / "docs.sqlite"
    done = db.parent / ".complete"
    if db.exists() and done.exists():
        return db
    pages = sorted((Path(data_dir) / "packs" / pack / "pages").glob("*.md"))
    if not pages:
        raise ValueError("no .md pages in %s" % (Path(data_dir) / "packs" / pack / "pages"))
    t = time.time()
    print("  ingest %s / %s (%d pages) ..." % (embed.model_name(embed_model), pack, len(pages)), flush=True)
    build_db(pages, db)
    done.write_text(datetime.now().isoformat())
    print("  ingest done in %.0f s" % (time.time() - t), flush=True)
    return db


def use_embedder(spec):
    """Point Watson at this embedding model; returns False when it cannot be loaded."""
    from docqa import embed
    os.environ["WATSON_EMBED_MODEL"] = spec
    embed.reset()
    return embed.get() is not None


# ------------------------------------------------------------------ scoring

class Scorer:
    """Scores (settings, pack) with a cache. One fused ranking per question is computed with
    k and per_file unbounded; the /retrieve list (k=10, per_file=1) and the prefetch list
    (prefetch_k, per_file) are cut from it exactly as store.search would cut them, so
    prefetch_k and per_file candidates cost nothing."""

    def __init__(self, data_dir, index_root, limit=None, verify=0):
        self.data_dir, self.index_root, self.limit, self.verify = data_dir, index_root, limit, verify
        self.packs = {}        # pack -> questions
        self.conns = {}        # (embed_model, pack) -> sqlite connection
        self.rankings = {}     # (embed_model, pack, vec_weight, rrf_k, pool, vec_pool) -> [files per question]
        self.results = {}      # (settings tuple, pack) -> metrics dict
        self.searches = 0

    def questions(self, pack):
        if pack not in self.packs:
            self.packs[pack] = load_pack(self.data_dir, pack, self.limit)
        return self.packs[pack]

    def conn(self, embed_model, pack):
        from docqa import store
        key = (embed_model, pack)
        if key not in self.conns:
            self.conns[key] = store.connect_ro(ensure_index(self.data_dir, self.index_root, embed_model, pack))
        return self.conns[key]

    def close(self, embed_model=None):
        for key in [k for k in self.conns if embed_model in (None, k[0])]:
            self.conns.pop(key).close()
        for key in [k for k in self.rankings if embed_model in (None, k[0])]:
            del self.rankings[key]

    def ranking(self, s, pack):
        from docqa import store
        vw = s["vec_weight"]
        # vec_weight 0 = BM25 alone: rrf_k and vec_pool cannot change the order
        key = (s["embed_model"], pack, vw, s["rrf_k"] if vw else 0, s["pool"], s["vec_pool"] if vw else 0)
        if key not in self.rankings:
            conn = self.conn(s["embed_model"], pack)
            ranks = []
            for _qid, q, _rel in self.questions(pack):
                hits = store.search(conn, [q], k=BIG, per_file=BIG, pool=s["pool"], rrf_k=s["rrf_k"],
                                    vec_pool=s["vec_pool"], vec_weight=vw)
                ranks.append([h["file"] for h in hits])
                self.searches += 1
            self.rankings[key] = ranks
        return self.rankings[key]

    def score(self, s, pack):
        key = (tuple(s[k] for k in SETTING_KEYS), pack)
        if key in self.results:
            return self.results[key]
        from crb.score.retrieval import ndcg_at_k
        qs = self.questions(pack)
        ranks = self.ranking(s, pack)
        nd, hit = [], []
        for i, ((qid, q, rel), files) in enumerate(zip(qs, ranks)):
            listing = list(dict.fromkeys(page_id(f) for f in files))[:10]       # k=10, per_file=1
            ctx, per = [], {}
            for f in files:                                                      # prefetch list
                if per.get(f, 0) >= s["per_file"]:
                    continue
                per[f] = per.get(f, 0) + 1
                ctx.append(page_id(f))
                if len(ctx) >= s["prefetch_k"]:
                    break
            nd.append(ndcg_at_k(listing, rel, 10))
            hit.append(1.0 if any(p in rel for p in ctx) else 0.0)
            if i < self.verify:                                                  # cut == real search
                self._verify(s, pack, q, listing, ctx)
        keep = [(a, b) for a, b in zip(nd, hit) if a is not None]
        n = len(keep)
        res = {"n": n, "ndcg10": 100 * mean(a for a, _ in keep), "gold_in_context": mean(b for _, b in keep)}
        self.results[key] = res
        return res

    def _verify(self, s, pack, q, listing, ctx):
        from docqa import store
        conn = self.conn(s["embed_model"], pack)
        kw = dict(pool=s["pool"], rrf_k=s["rrf_k"], vec_pool=s["vec_pool"], vec_weight=s["vec_weight"])
        a = list(dict.fromkeys(page_id(h["file"]) for h in store.search(conn, [q], k=10, per_file=1, **kw)))[:10]
        b = [page_id(h["file"]) for h in store.search(conn, [q], k=s["prefetch_k"], per_file=s["per_file"], **kw)]
        assert a == listing, "retrieve list differs from direct search"
        assert b == ctx, "prefetch list differs from direct search"

    def score_packs(self, s, packs):
        return {p: self.score(s, p) for p in packs}


# ------------------------------------------------------------------ sweep

def sweep_embedder(scorer, grid, embed_model, train, log):
    """Coordinate descent from the defaults with this embedder. Returns (defaults_metrics, best, best_metrics)."""
    cur = dict(grid["defaults"], embed_model=embed_model)
    cur_m = scorer.score_packs(cur, train)
    log(cur, cur_m)
    defaults_m = cur_m
    for name in grid["sweep_order"]:
        for v in grid["values"][name]:
            if v == cur[name]:
                continue
            cand = dict(cur, **{name: v})
            cand_m = scorer.score_packs(cand, train)
            log(cand, cand_m)
            if accept_candidate(cur_m, cand_m, grid["min_gain"], grid["max_ndcg_drop"]):
                # keep going from the new value; later values of this setting compare against it
                cur, cur_m = cand, cand_m
        print("    %-10s -> %s   gold %.3f  ndcg %.2f" % (name, cur[name], mean(m["gold_in_context"] for m in cur_m.values()),
                                                         mean(m["ndcg10"] for m in cur_m.values())), flush=True)
    return defaults_m, cur, cur_m


def fmt_row(s, pack, m):
    row = {k: s[k] for k in SETTING_KEYS}
    row.update(pack=pack, n=m["n"], ndcg10=round(m["ndcg10"], 3), gold_in_context=round(m["gold_in_context"], 4))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="~/crb-tune")
    ap.add_argument("--index-root", default="~/crb-tune-index")
    ap.add_argument("--grid", default=str(ROOT / "eval" / "tune" / "grid_retrieval.json"))
    ap.add_argument("--out", default=None, help="CSV path (default eval/tune/sweeps/retrieval_<YYYYMMDD-HHMM>.csv)")
    ap.add_argument("--packs-limit", type=int, default=None, help="only the first N questions of each pack (smoke test)")
    ap.add_argument("--defaults-only", action="store_true", help="score the defaults only, no sweep (smoke test)")
    ap.add_argument("--winner-json", default=str(ROOT / "eval" / "tune" / "candidates" / "retrieval_winner.json"))
    a = ap.parse_args(argv)

    data, index_root = os.path.expanduser(a.data), os.path.expanduser(a.index_root)
    grid = json.load(open(a.grid))
    train, val = grid["train_packs"], grid["validation_pack"]
    out = Path(a.out) if a.out else ROOT / "eval" / "tune" / "sweeps" / ("retrieval_%s.csv" % datetime.now().strftime("%Y%m%d-%H%M"))
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(a.winner_json).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    scorer = Scorer(data, index_root, a.packs_limit, verify=3)
    defaults = dict(grid["defaults"])

    fh = open(out, "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=CSV_COLS)
    writer.writeheader()
    written = set()

    def log(s, metrics):
        for pack, m in metrics.items():
            k = (tuple(s[x] for x in SETTING_KEYS), pack)
            if k not in written:
                written.add(k)
                writer.writerow(fmt_row(s, pack, m))
        fh.flush()

    # ---- self-check: defaults on the validation pack (scored once here)
    if not use_embedder(defaults["embed_model"]):
        print("cannot load the default embedder %s" % defaults["embed_model"])
        return 2
    val_default = scorer.score(defaults, val)
    log(defaults, {val: val_default})
    got = val_default["ndcg10"]
    print("self-check: defaults on %s: ndcg10 %.2f (expected %.2f +/- %.1f), gold_in_context %.3f, n=%d"
          % (val, got, SELF_CHECK_EXPECTED, SELF_CHECK_TOL, val_default["gold_in_context"], val_default["n"]), flush=True)
    if a.packs_limit:
        print("  (--packs-limit set: self-check is informational only)")
    elif abs(got - SELF_CHECK_EXPECTED) > SELF_CHECK_TOL:
        print("SELF-CHECK FAILED: got %.2f, expected %.2f +/- %.1f. Stopping; nothing was tuned." % (got, SELF_CHECK_EXPECTED, SELF_CHECK_TOL))
        fh.close()
        return 2

    # ---- per-embedder coordinate descent
    winners = []      # (settings, train metrics)
    default_train = None
    failed = []
    models = grid["embed_models"][:1] if a.defaults_only else grid["embed_models"]
    for model in models:
        print("== embedder %s" % model, flush=True)
        if not use_embedder(model):
            print("  could not load %s, skipped" % model)
            failed.append(model)
            continue
        try:
            if a.defaults_only:
                s = dict(defaults, embed_model=model)
                m = scorer.score_packs(s, train)
                log(s, m)
                d_m, best, best_m = m, s, m
            else:
                d_m, best, best_m = sweep_embedder(scorer, grid, model, train, log)
        finally:
            scorer.close(model)
        if default_train is None:
            default_train = d_m
        winners.append((best, best_m))
        print("  winner: %s" % {k: best[k] for k in SETTING_KEYS if k != "embed_model"}, flush=True)

    # ---- overall winner: per-embedder winners vs the defaults, same rule, in embedder order
    win, win_m = dict(defaults), default_train
    for s, m in winners:
        if accept_candidate(win_m, m, grid["min_gain"], grid["max_ndcg_drop"]):
            win, win_m = s, m

    # ---- validation pack, second and last time: the winner
    use_embedder(win["embed_model"])
    val_win = scorer.score(win, val)
    log(win, {val: val_win})
    scorer.close()
    fh.close()

    def metrics_of(s, packs):
        return {p: {k: round(v, 4) for k, v in scorer.score(s, p).items()} for p in packs}
    result = {
        "winner": win,
        "winner_train": metrics_of(win, train),
        "winner_validation": {val: {k: round(v, 4) for k, v in val_win.items()}},
        "defaults": defaults,
        "defaults_train": metrics_of(defaults, train),
        "defaults_validation": {val: {k: round(v, 4) for k, v in val_default.items()}},
        "rule": {"min_gain": grid["min_gain"], "max_ndcg_drop": grid["max_ndcg_drop"], "min_packs_ok": 3},
        "per_embedder_winners": [{"settings": s, "train": {p: {k: round(v, 4) for k, v in x.items()} for p, x in m.items()}}
                                 for s, m in winners],
        "embedders_failed": failed,
        "packs_limit": a.packs_limit,
        "self_check_ndcg10": round(got, 3),
        "runtime_s": round(time.time() - t0, 1),
        "csv": str(out),
    }
    json.dump(result, open(a.winner_json, "w"), indent=2)

    # ---- summary
    print("\nwinner:", json.dumps(win))
    print("\n| pack | defaults ndcg10 | winner ndcg10 | defaults gold_in_ctx | winner gold_in_ctx | n |")
    print("|---|---|---|---|---|---|")
    for p in train + [val]:
        d, w = scorer.results[(tuple(defaults[k] for k in SETTING_KEYS), p)], scorer.results[(tuple(win[k] for k in SETTING_KEYS), p)]
        print("| %s%s | %.2f | %.2f | %.3f | %.3f | %d |" % (p, " (validation)" if p == val else "", d["ndcg10"], w["ndcg10"],
                                                             d["gold_in_context"], w["gold_in_context"], d["n"]))
    print("| train mean | %.2f | %.2f | %.3f | %.3f | |" % (
        mean(default_train[p]["ndcg10"] for p in train), mean(win_m[p]["ndcg10"] for p in train),
        mean(default_train[p]["gold_in_context"] for p in train), mean(win_m[p]["gold_in_context"] for p in train)))
    print("\nruntime %.0f s, %d searches, csv %s, winner json %s" % (time.time() - t0, scorer.searches, out, a.winner_json))
    return 0


if __name__ == "__main__":
    sys.exit(main())

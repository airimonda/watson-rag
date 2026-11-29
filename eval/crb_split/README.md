# crb tuning pool and sealed holdout

`split.json` splits the class RAG benchmark (crb) questions into a **tuning pool** and a **sealed
holdout**. It holds question ids only. The question text lives in the crb packs
(`~/crb-data/packs/<pack>/questions.jsonl` on the Pi).

Built by `bench/make_crb_split.py` from the class-v1 sample and official run `20261128-071632`.

| Pack | Questions | Holdout | Tune pool | Tune items already answered in run 1 |
|---|---|---|---|---|
| vidore_v3_hr | 318 | 100 | 218 | 100 |
| vidore_v3_computer_science | 215 | 100 | 115 | 100 |
| crag_task1 | 1335 | 400 | 935 | 400 |

## Rules

1. The holdout was drawn only from questions Watson never answered and no report showed.
   Questions scored only by axis 1 (retrieval, one aggregate nDCG number) count as untouched.
2. Holdout size equals the class-v1 answer sample (100 / 100 / 400), so its error bars match the
   official report. Stratified by `qtype`, seed 20261129.
3. Never read, print, debug on, or tune against holdout questions. Tuning code should load
   `tune` only. `holdout_sha256` lets you check the holdout list was not edited.
4. Score the holdout once per finished candidate, not per experiment. Every look at holdout
   scores spends some of its value.
5. Shared evidence pages: many ViDoRe questions cite the same pages. `tune_shares_pages` lists
   tuning items whose gold pages overlap a holdout item's gold pages (HR 159, CS 88). Keep them
   for prompt, chunking, top-k or threshold tuning. Drop them when training on question->page or
   question->answer pairs (reranker, embedder, LLM finetune).

## What this changes about benchmark numbers

The tuning pool contains every class-v1 question. After tuning, an official `crb run` on class-v1
is no longer an honest score: it measures questions Watson was tuned on. Report the holdout score
as the real number. crb does not yet accept a custom sample, so a holdout-only run needs a
`--sample` option in crb first.

## Extra clean tuning data

The CRAG source file also has `split == 0` questions (the CRAG validation split, about 1.3k),
which the crb pack never uses. They are safe to add to the CRAG tuning pool.

## Regenerate

```
python bench/make_crb_split.py --packs <dir with vidore_v3_hr.jsonl, vidore_v3_computer_science.jsonl, crag_task1.jsonl> \
    --sample <class-v1.json> --runs ~/crb-runs/202521746/20261128-071632
```

Add `--page-guard` to move page-sharing tuning items to `quarantine` instead.

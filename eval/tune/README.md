# Tuning data for the crb axes

The crb benchmark (vidore_v3_hr, vidore_v3_computer_science, crag_task1) is the **test set**. Watson
is never tuned on it. Run it once per finished candidate.

Tuning uses sibling data in the same format, built with crb's own pack builders by
`bench/build_tune_packs.py` into `~/crb-tune` (not `~/crb-data`). Every crb axis works on it.

| Axis | Train | Validation |
|---|---|---|
| 1 retrieval, 2 gold pages, 3 end to end | ViDoRe V3 energy, finance_en, industrial, physics (English questions) | ViDoRe V3 pharmaceuticals: a whole domain held out, so it measures documents never seen in tuning (retrieval: all questions; answer axes: 100 stratified) |
| 4 CRAG web, truthfulness | 971 CRAG split 0 questions | 400 CRAG split 0 questions, stratified by qtype |

Licenses: ViDoRe V3 CC BY 4.0, CRAG CC BY-NC 4.0. CRAG split 0 is the CRAG validation split; the
benchmark pack uses split 1 only. The build drops any tuning question whose id or text also appears
in the benchmark (`samples/benchmark_overlap.json`).

## Build

```
pip install <path to me4-rag-bench> pyarrow
python bench/build_tune_packs.py --data ~/crb-tune --benchmark ~/crb-data
```

About 7 GB download, 6.3 GB on disk. Built 2026-11-29: energy 308, finance_en 309, industrial 283,
physics 302, pharmaceuticals 364 questions; CRAG split 0 1,371 questions; 0 overlap with the benchmark.

## Run the axes on it

Needs crb with `--sample` (me4-rag-bench PR #6):

```
CRB_DATA=~/crb-tune crb run --sample tune-validation --adapter http://127.0.0.1:8001
CRB_DATA=~/crb-tune crb run --sample tune-train      --adapter http://127.0.0.1:8001
```

Use `--smoke` for a 10-per-axis check. Answer axes call Watson's LLM and the judge, so the full
samples are expensive (600 answer calls for validation). For the tuning loop use the small samples:

| Sample | Retrieval (no LLM) | Gold + e2e answers | CRAG |
|---|---|---|---|
| `tune-validation-small` | 364 (all) | 30 | 60 |
| `tune-train-small` | 1,202 (all) | 10 per domain (40) | 40 |

Small samples give wide error bars (about +/-17 points at 30 answers), so use them to spot clear
gains, and confirm a finished candidate on the full `tune-validation` once.

## Rules

1. Tune on train. Pick between candidates on validation.
2. Run the crb benchmark only on a finished candidate, and never change Watson because of single
   benchmark questions.
3. Tune general mechanisms (prompts, chunking, top-k, thresholds, rerankers trained on train) so
   they carry over to unseen documents.

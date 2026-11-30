# Watson tuning loop

*   **Author:** Ailene Nunez
*   **Status:** Draft
*   **Date:** 2026-11-30

--------------------------------------------------------------------------------

## Overview

Watson is a document question-answering agent that runs on a Raspberry Pi 4. It answers questions
about documents it has never seen before, using search over those documents, a cloud LLM and a few
tools (`search_docs`, `sql`, `web`). This design adds a repeatable way to change Watson's settings
and prompts, measure the effect on data that is not the class benchmark, and keep only the changes
that help. The goal is that Watson's final class benchmark run, by 2026-12-05, scores above the
published median on every test.

## The Problem

Watson's first official benchmark run (2026-11-28) scored below the published median on 6 of 7
tests:

| Test | Watson | Published median | Gap |
|---|---|---|---|
| Finds the right pages, HR (nDCG@10) | 46.3 | 53.3 | -7.0 |
| Finds the right pages, CS | 56.5 | 70.9 | -14.4 |
| Answers from the right pages, HR (% correct) | 53.0 | 71.1 | -18.1 |
| Answers from the right pages, CS | 75.0 | 86.0 | -11.0 |
| Whole system, HR (% correct) | 54.0 | 63.5 | -9.5 |
| Whole system, CS | 72.0 | 82.8 | -10.8 |
| Avoids making things up, CRAG (truthfulness) | 20.5 | -13.9 | above |

Today there is no safe way to improve these numbers:

*   **Tuning on the benchmark would make its score meaningless.** The benchmark must stay a frozen
    test set, run once.
*   **Settings are scattered.** They are fixed constants in `docqa/harness.py` and
    `docqa/ingest.py`, unused function arguments in `docqa/store.py`, and environment variables.
    Two runs cannot be told apart by their settings.
*   **Measuring answers costs money and is noisy.** One small judged run on 30 questions cost
    $0.42, of which $0.25 was the judges. On 30 questions the error bars are about +/-16 points,
    larger than most single improvements.
*   **Nothing guards against silent mistakes.** Nothing stops a run at a budget, nothing stops an
    accidental run on the benchmark data, nothing checks tool choice, and a mismatched embedder
    quietly turns vector search off.
*   **The cause of misses is not where it looks.** In the tuning baseline, 3 of 13 whole-system
    misses were retrieval misses and 10 were generation or integration misses. A third of answers
    were judged "Partially Correct", which counts as wrong.

Proposed solution, in one paragraph: one settings file for Watson with a fingerprint recorded in
every result; guards for budget, data isolation, index consistency and tool choice; a free,
automatic sweep of search settings scored on the tuning data; a short list of hand-picked judged
changes to prompts, refusal behaviour, page images and model; and one confirmation run on the full
tuning validation set before one official benchmark run.

## Goals

*   **G1. Above the median on every benchmark test** in the official run by 2026-12-05. If not all
    seven can be reached, whole-system accuracy for HR and CS comes first, and CRAG truthfulness must
    stay above its median.
*   **G2. No tuning on the benchmark.** Every tuning and selection decision uses `~/crb-tune` only.
    The benchmark is run once, on the frozen final configuration.
*   **G3. Document-agnostic gains.** A change is kept only if it helps on the held-out
    pharmaceuticals domain (and, for search changes, on each of the 4 training domains held out in
    turn), not only on the domains it was tuned on.
*   **G4. At most $1 per tuning run**, including judge cost, enforced by the tooling. Two runs are
    exempt: the full `tune-validation` confirmation (about $2) and the official benchmark run (about
    $2.70).
*   **G5. Repeatable results.** Every result records the settings fingerprint, the git commit, and
    the model that actually answered each question.
*   **G6. Fits the Pi.** At least 1 GB of RAM free with no swap, measured on the full Watson process
    on the Pi 4.
*   **G7. Tool choice keeps working.** A fixed set of probe questions with expected and forbidden
    tools passes before and after every change to prompts or model.
*   **G8. Honest refusals.** When nothing in the documents (or, for CRAG, the given pages) answers a
    question, Watson says it does not know, and failure messages are reported as "I don't know"
    instead of being scored as wrong answers.
*   **G9. Latency is checked, not optimised.** p90 time to the first spoken word (the filler "Let me
    check." counts) is measured on the Pi and reported. Accuracy wins when the two conflict; the
    design target is about 5 s.

## Non-Goals

*   Tuning, debugging or reading single answers from the benchmark packs (`vidore_v3_hr`,
    `vidore_v3_computer_science`, `crag_task1`).
*   Searching chunk sizes. Benchmark and tuning pages are one page per file, so chunking barely acts
    there and would not carry over to demo-day PDFs, DOCX and XLSX files.
*   Training a reranker or embedder. At most one off-the-shelf reranker, and only if it is timed on
    the Pi first.
*   Changing tool descriptions or tool rules. They are kept out of the tuned settings so the
    website-publishing tool can be added later without re-tuning.
*   The website-publishing tool itself (separate design).
*   A general tuning framework, Bayesian search, or an experiment database.
*   Answering with CRAG's "invalid question" phrase for false premises.

## Open Questions

*   **Question 1: Fallback if search tuning finds no gain (affects section 5).** In run 1, plain BM25 beat Watson's
    hybrid search (BM25 + Model2Vec). If no hybrid setting beats BM25-only on the training domains,
    should Watson switch to BM25-only for every document type, including demo day?

## Technical Plan (Architecture)

### Where each part runs

The free retrieval sweep runs on the Mac, calling Watson's search code directly. Judged checks,
latency and memory are measured on the Pi through crb. A setting picked on the Mac must also pass a
timing and memory check on the Pi before it is used.

```text
                     Mac                                              Pi 4
 ┌──────────────────────────────────────────┐   ┌───────────────────────────────────────────────┐
 │ ~/crb-tune (train + validation packs)    │   │ ~/crb-tune (same copy, rsync)                 │
 │                                          │   │                                               │
 │ bench/sweep_retrieval.py                 │   │ bench/crb_adapter.py  (reads settings file,   │
 │   ingest each pack once per index hash   │   │   /health reports its fingerprint,            │
 │   store.search(...) per candidate        │   │   writes watson_trace.jsonl per answer)       │
 │   score: nDCG@10 + gold-in-context       │   │        ▲                                      │
 │   leave-one-domain-out over 4 train packs│   │        │ HTTP /ingest /retrieve /answer        │
 │   ──► sweep_results.csv, best settings   │   │ crb run --sample tune-*  (no-judge first)     │
 │                                          │   │        │                                      │
 │ settings/*.json  ───── scp ─────────────────►│ bench/tune_run.py: guards, budget stop,       │
 │                                          │   │   crb score, paired compare vs baseline       │
 │ bench/pi_check.py results ◄──── scp ─────────│ bench/pi_check.py: RAM free, swap, p90 timing │
 └──────────────────────────────────────────┘   └───────────────────────────────────────────────┘
```

### 1. One settings file

`docqa/settings.py` loads a JSON file (path from `WATSON_SETTINGS`, default
`docqa/settings_default.json`) once at startup. Its defaults reproduce today's behaviour exactly.
Groups:

*   **Index settings** (change the stored index): `embed_model`. Chunk size stays fixed (non-goal).
*   **Search settings** (query time): `search_mode` (`hybrid` or `bm25`), `prefetch_k`, `search_k`,
    `per_file`, `pool`, `vec_pool`, `rrf_k`, `bm25_weight`, `vec_weight`.
*   **Agent settings:** `model`, `reasoning_effort`, `max_rounds`, `wall_seconds`, `result_chars`,
    `page_images`.
*   **Prompt settings:** `prompt_variant`, the name of an answer-style block. Tool descriptions and
    tool rules are a separate fixed block, never part of a variant.

The **fingerprint** is the first 12 hex characters of the SHA-256 of the settings, written as
canonical JSON (sorted keys). The **index fingerprint** uses only the index settings. Watson logs
the fingerprint at startup, and the adapter's `/health` returns `version: "crb-1+<fingerprint>"`, so
crb records it in every `run.json`. Settings cannot be changed by an HTTP request.

### 2. Index consistency

*   The adapter stores each collection's database under `<data>/<collection>/<index fingerprint>/`,
    so trials with different embedders never overwrite each other.
*   If the stored database was built with a different embedder than the current settings, search
    fails with an error instead of quietly using keyword search only. This applies to tuning and to
    Watson at startup on the Pi.
*   Throwaway databases (CRAG web mode) are removed from the in-memory index cache when deleted.

### 3. Per-answer trace

For every `/answer`, the adapter appends one row to `watson_trace.jsonl` in its data folder:
fingerprint, collection, mode, a hash of the question text, model that answered, whether the
fallback model was used, tool steps, rounds, cost, error, `first_audio_ms`, and the labels of every
page or chunk the model saw. `bench/tune_run.py` joins these rows to crb's `answers.jsonl` by
collection and question text. A trial is invalid if the fallback model answered more than 10% of
its questions.

### 4. Behaviour fixes before tuning

These change Watson for every document set, so they go in before the baseline is re-measured:

*   **Filler first:** "Let me check." is spoken before the first model call, not after it asks for a
    tool. `first_audio_ms` then measures the moment the user hears something.
*   **One refusal rule:** the refusal sentence and the pattern that recognises it move into
    `docqa/settings.py` as constants used by both `docqa/harness.py` and the adapter. Failure
    replies ("Sorry, I could not get an answer just now.", "I could not work out an answer in
    time.") are reported to crb as "I don't know." and counted separately in the trace.

### 5. Free retrieval sweep (Mac)

`bench/sweep_retrieval.py` takes a grid file (`eval/tune/grid_retrieval.json`) and, for each index
setting, ingests the 5 ViDoRe tuning packs once with the same code the adapter uses. For each search
setting it runs every question and scores two numbers:

*   **nDCG@10** on the list `/retrieve` returns, scored with crb's own function
    (`crb.score.retrieval`), so the number matches what crb would report.
*   **Gold in context:** the share of questions where a gold page is among the chunks the model
    actually reads first (the prefetch list, with the agent's `prefetch_k` and `per_file`). This is
    the number that predicts answer accuracy.

Selection rule: a candidate replaces the current setting only if its gold-in-context share is higher
on at least 3 of the 4 training domains when each is scored on its own, its mean nDCG@10 is not
lower, and it is not worse on pharmaceuticals. Before any sweep, the script must reproduce the
baseline pharmaceuticals nDCG@10 of 49.4 (within 0.5) with default settings, or it stops.

Order: embedder first (index setting, outer loop), then search settings (inner loop). At most one
off-the-shelf reranker is tried, and only after it passes the Pi check (section 7).

### 6. Judged checks (Pi)

`bench/tune_run.py` runs one judged check:

1.  **Guards:** refuses to start unless `CRB_DATA` resolves to `~/crb-tune`, the sample name starts
    with `tune-`, the adapter's fingerprint matches the settings file being tested, and all three
    benchmark packs exist under `~/crb-data` (so the overlap check is real).
2.  **Answer:** `crb run --no-judge --sample tune-validation-small`, while reading `proxy.jsonl`.
    It stops the run if Watson's spend plus the projected judge cost would pass $1. The projection
    is the number of answers not already in the judge cache, times the average judge cost per
    answer from the baseline.
3.  **Judge:** `crb score`. Unchanged answers are judged from the cache for free. Spend is counted
    from money actually paid, not from cached costs.
4.  **Compare:** paired against the baseline run on the same question ids. A change is kept if
    whole-system accuracy gains at least the margin written in `eval/tune/plan.json` before the run
    (default: 3 more correct answers out of 30, and a paired bootstrap shows the gain is above zero
    in at least 80% of resamples), CRAG truthfulness does not drop by more than 1 answer in 60, and
    the tool probes pass.
5.  **Look limit:** `eval/tune/plan.json` lists the planned checks. The script refuses a check that
    is not listed, so validation is looked at no more than planned (2-3 times beyond the baseline
    rerun).

Planned judged changes, in order: complete SHOW (short spoken answer, full screen answer), page
images for chart and infographic pages, the "is the evidence enough?" refusal rule, and one model
swap to a vision-capable model at a fixed reasoning effort. If several cost less than $1 together,
they may share one check, but then they are kept or dropped together.

### 7. Pi check

`bench/pi_check.py` runs on the Pi with the candidate settings. It ingests one pack, runs 50 search
calls and a 10-question crb smoke run, and reports: RAM available during the run (must stay at or
above 1 GB with no swap use, read from `/proc/meminfo`), p90 search time, and p90 `first_audio_ms`
from the trace. Accuracy wins over latency, so latency is reported, not a blocker; memory is a
blocker.

### 8. Tool-choice probes

`eval/tool_probes/` holds a small fixed corpus (2 text documents, 1 spreadsheet) and about 25
questions, each listing the tools it must use and the tools it must not use (for example: a sum over
the spreadsheet must call `sql`; a question about the company in the documents must not call
`web`). `bench/tool_probes.py` runs them through `docqa.harness.answer` and checks the recorded
steps. No judge is needed. All probes must pass after any change to prompts or model.

### 9. Final runs

1.  Freeze the settings file on 2026-12-03 (git tag).
2.  One full `tune-validation` run (about $2, exempt from the $1 rule) to confirm the frozen
    settings against the baseline.
3.  One official benchmark run on 2026-12-04 with the frozen settings; 2026-12-05 is the buffer for
    `crb run --resume`.

## Alternatives Considered

### Alternative A: Automated search over every setting, judged by the LLM

*   **Pros**: Finds combinations of prompt, model and search settings a person would not try; needs
    no judgement about which changes are promising.
*   **Cons**: Each judged check of 30 questions costs about $0.40 and has error bars of about
    +/-16 points. With 8-10 candidates on the same 30 questions, the best one looks about 10 points
    better from luck alone, and repeated looks use up the validation set.
*   **Reason for Rejection**: Rejected by author: a $1-per-run budget buys about two judged checks,
    so automatic search is limited to retrieval, which is free.

### Alternative B: Tune retrieval first

*   **Pros**: Free to measure, large question count, and plain BM25 already beat Watson's hybrid
    search in run 1, so a gain is likely.
*   **Cons**: In the tuning baseline only 3 of 13 whole-system misses were retrieval misses; 10 were
    generation or integration misses.
*   **Reason for Rejection**: Rejected by author as the main lever: retrieval is still swept
    (section 5) because it is free, but judged effort goes first to answer completeness, page
    images and refusal behaviour, and the priority is whole-system accuracy.

### Alternative C: Search chunk sizes on the tuning data

*   **Pros**: Chunk size is a known lever in document search.
*   **Cons**: Tuning and benchmark packs store one page per file, so most pages fit in one chunk and
    chunk size barely changes anything there. Demo-day PDF, DOCX and XLSX files go through a
    different path (multi-page files, vision captions, tables).
*   **Reason for Rejection**: Rejected by author: a chunk size picked on one-page files would not
    carry over to unseen demo-day documents.

### Alternative D: A cheap judge model for every comparison

*   **Pros**: Cuts judge cost, the larger half of each run's spend, so more checks fit in $1.
*   **Cons**: Its verdicts may disagree with the official judges (gpt-5.2 for ViDoRe; gpt-3.5 plus
    llama-3.1-70b for CRAG), so a change it prefers may not help the official score.
*   **Reason for Rejection**: Rejected by author as the deciding judge. Allowed only for screening,
    after its agreement with the official judges is measured on about 60 cached verdicts.

### Alternative E: Answer CRAG false premises with "invalid question"

*   **Pros**: CRAG gives full credit for this phrase on false-premise questions, which score 0 in the
    baseline.
*   **Cons**: It teaches Watson a phrase tied to one benchmark; on demo day nobody expects it.
*   **Reason for Rejection**: Rejected by author: Watson should say it does not know when nothing in
    the documents answers the question.

### Alternative F: Run the whole sweep on the Pi through crb

*   **Pros**: One environment; latency and memory are measured on every trial.
*   **Cons**: Each trial needs an adapter restart and a re-ingest of 5 packs (about 2 minutes), so
    about 4 times fewer trials before 2026-12-03; crb also has no retrieval-only mode.
*   **Reason for Rejection**: Rejected by author in favour of a Mac sweep with a separate Pi check
    (section 7).

### Alternative G: Mac sweep plus crb confirmation of the top 3 on the Pi

*   **Pros**: Keeps most of the Mac's speed and checks each finalist on the real hardware.
*   **Cons**: Two measurement paths that must agree; about 30 minutes more Pi time.
*   **Reason for Rejection**: Rejected by author: one Pi check of the chosen setting (memory, p90
    search time, p90 first spoken word) is enough, since search runs the same code on both machines.

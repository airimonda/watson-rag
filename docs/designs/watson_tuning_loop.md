# Watson tuning loop

*   **Author:** Ailene Nunez
*   **Status:** Proposed. EGM review concluded 2026-11-30 with findings open: see
    `zoom_out_report.md`, `comprehension_report.md`, `critic_report.md`,
    `intermediate_zoom_out_report.md` and `implementation_readiness_report.md` (4 implementation
    Blockers not yet resolved).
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
    check." counts) is measured on the Pi. The design target is about 5 s; a change is blocked only
    if p90 goes above a hard cap of 10 s. Below the cap, accuracy wins.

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

*   None open. Resolved on 2026-11-30: BM25-only (vector weight 0) is a normal sweep candidate under
    the same selection rule as every other setting (Technical Plan section 5).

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

Planned judged changes are bundled into at most 3 looks at validation after the baseline rerun.
The changes in one look are kept or dropped together:

1.  **Look 1:** the best retrieval settings from the sweep + complete SHOW (short spoken answer,
    full screen answer).
2.  **Look 2:** page images for chart and infographic pages + the "is the evidence enough?" refusal
    rule, on top of whatever look 1 kept.
3.  **Look 3 (optional):** one model swap to a vision-capable model at a fixed reasoning effort, on
    top of the kept settings. Skipped if looks 1-2 already put every validation score above the
    benchmark medians, or if there is no time before 2026-12-03.

Each look must fit in $1 on `tune-validation-small`.

### 7. Pi check

`bench/pi_check.py` runs on the Pi with the candidate settings and the full demo process loaded: it
starts `docqa.server --voice` (Whisper, Piper, UI) with the same settings file next to the adapter,
then ingests one pack, runs 50 search calls and a 10-question crb smoke run, and reports: RAM
available during the run (must stay at or
above 1 GB with no swap use, read from `/proc/meminfo`), p90 search time, and p90 `first_audio_ms`
from the trace. Blockers: RAM below 1 GB, any swap use, or p90 first spoken word above 10 s.
Between 5 s and 10 s the latency is reported, and accuracy wins.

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
    search time, p90 first spoken word) is enough, since search runs the same code on both machines
    (with `model2vec` and `numpy` versions pinned, see Detailed Implementation item 12).

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Security & Privacy:** The OpenRouter key stays in `~/.config/crb/env` and Watson's existing
    env files; no new secret is added. The trace file stores a hash of the question text, not the
    text, and lives in the adapter's data folder, which is not committed.
*   **Performance & Latency:** Memory is a blocker: at least 1 GB RAM available and no swap use on
    the Pi with the candidate settings. Latency is measured at p90 for search time and first spoken
    word; a change is blocked only if p90 first spoken word goes above 10 s (target 5 s).
*   **Cost:** At most $1 per judged check, enforced by `bench/tune_run.py`. Exempt: one full
    `tune-validation` confirmation and one official benchmark run.
*   **Rollout & Rollback:** Defaults reproduce today's behaviour, so a missing settings file changes
    nothing. Each kept change is one commit that edits the settings file or one prompt file; rollback
    is `git revert`. The frozen configuration is tagged `tuned-2026-12-03`. Before the first run, the
Pi's `watson-pilot` service and any shell profile must drop `WATSON_LLM_MODEL`,
`WATSON_REASONING_EFFORT`, `WATSON_EMBED_MODEL`, `WATSON_SEARCH` and `CRB_PAGE_IMAGES`, because a
conflicting value stops Watson at startup.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Work order follows the Technical Plan: sections 1-4 and 8 first (preconditions, no tuning), then a
baseline rerun, then sections 5-7, then 9. Paths are relative to the watson-rag repo root.

### Target Files to Create/Modify

#### 1. `docqa/settings.py` (Create)

*   **Type / Scope**: Python module, loaded once at import.
*   **Proposed Changes**:
    *   `load(path=None) -> Settings`:
        *   reads `WATSON_SETTINGS` or `docqa/settings_default.json`;
        *   merges the file over built-in defaults;
        *   rejects unknown keys with an error naming the key.
    *   `Settings` is a frozen dataclass with these fields: `embed_model`, `search_mode`,
        `prefetch_k`, `search_k`, `per_file`, `pool`, `vec_pool`, `rrf_k`, `bm25_weight`,
        `vec_weight`, `model`, `fallback_model`, `reasoning_effort`, `max_rounds`, `wall_seconds`,
        `result_chars`, `page_images`, `prompt_variant`.
    *   `fingerprint(s)` and `index_fingerprint(s)`: first 12 hex characters of SHA-256 over
        canonical JSON (sorted keys, no whitespace); the index fingerprint covers `embed_model` only.
    *   Constants shared by Watson and the adapter:
        *   `REFUSAL_SENTENCE = "That is not in the documents."`;
        *   `REFUSAL_PATTERN`, the regex now at `bench/crb_adapter.py:57`;
        *   `FAILURE_SENTENCES`, the two failure replies at `docqa/harness.py:508-513`.
    *   Old environment variables (`WATSON_LLM_MODEL`, `WATSON_REASONING_EFFORT`,
        `WATSON_EMBED_MODEL`, `WATSON_SEARCH`, `CRB_PAGE_IMAGES`): if one is set and differs from the
        settings file, `load` raises an error that names both values.

#### 2. `docqa/settings_default.json` (Create)

*   **Type / Scope**: Configuration.
*   **Proposed Changes**: Today's values:

    | Setting | Value |
    |---|---|
    | `embed_model` | current default in `docqa/embed.py` |
    | `search_mode` | `hybrid` |
    | `prefetch_k` / `search_k` / `per_file` | 8 / 8 / 3 |
    | `pool` / `vec_pool` / `rrf_k` | 50 / 20 / 60 |
    | `bm25_weight` / `vec_weight` | 1.0 / 1.0 |
    | `model` | `minimax/minimax-m3.1-flash` |
    | `fallback_model` | `anthropic/claude-haiku-5.5` |
    | `reasoning_effort` | current default in `docqa/llm.py` |
    | `max_rounds` / `wall_seconds` / `result_chars` | 4 / 30 / 6000 |
    | `page_images` | false |
    | `prompt_variant` | `default` |

#### 3. `docqa/prompts/answer_style_default.txt` (Create)

*   **Type / Scope**: Prompt text.
*   **Proposed Changes**: The output-format and answer-style part of `SYSTEM` in
    `docqa/harness.py`, moved word for word, including "Keep SHOW short". Tool rules stay in
    `docqa/harness.py`.

#### 4. `docqa/prompts/answer_style_complete_show.txt` (Create)

*   **Type / Scope**: Prompt text, judged change 1.
*   **Proposed Changes**: Same as default, except SAY stays one or two sentences and SHOW must give
    the complete answer: every item of a list and every part of a multi-part question, with
    citations. Replaces "Keep SHOW short".

#### 5. `docqa/prompts/answer_style_evidence_check.txt` (Create)

*   **Type / Scope**: Prompt text, judged change 3.
*   **Proposed Changes**: Built on whichever of the two variants above is kept. Adds:
    *   before answering, check that the excerpts state the fact asked for;
    *   if they do not, reply with the refusal sentence;
    *   never fill a gap from general knowledge;
    *   if the question's premise contradicts the excerpts, say so and give what the excerpts state.

#### 6. `docqa/harness.py` (Modify)

*   **Type / Scope**: Agent loop.
*   **Proposed Changes**:
    *   `MAX_ROUNDS`, `PREFETCH_K`, `WALL_SECONDS`, `RESULT_CHARS` and the `search_docs` k come from
        `settings`.
    *   `SYSTEM` = fixed tool-rules block + the file named by `prompt_variant`.
    *   Filler first: emit "Let me check." and set `timings["first_audio_ms"]` before the first
        model call, once per answer; remove the later emit at lines 489-492.
    *   Refusal and failure sentences come from `docqa/settings.py`.
    *   The `done` event adds:
        *   `settings_fingerprint`;
        *   `models_used`, the model that answered each round;
        *   `fallback_used`;
        *   `seen_labels`, every label the model saw.

#### 7. `docqa/store.py` (Modify)

*   **Type / Scope**: Search.
*   **Proposed Changes**:
    *   `search()` takes its defaults from `settings`.
    *   New `bm25_weight` and `vec_weight` multiply each list's RRF contribution.
    *   `search_mode == "bm25"` or `vec_weight == 0` skips the vector lookup.
    *   `meta_mismatch` (line 125) raises `IndexMismatch` instead of warning and switching to
        keyword search, unless `search_mode` is `bm25`.
    *   New `forget(db_path)` removes one database from the `_index` cache; it is called when a
        throwaway database is deleted.

#### 8. `docqa/embed.py` (Modify)

*   **Type / Scope**: Embedder loading.
*   **Proposed Changes**: The model id comes from `settings.embed_model`; the
    `WATSON_EMBED_MODEL` check moves to `docqa/settings.py`.

#### 9. `docqa/llm.py` (Modify)

*   **Type / Scope**: LLM client.
*   **Proposed Changes**: `DEFAULT_MODEL`, `FALLBACK_MODEL` and reasoning effort come from
    `settings`; each call returns which model answered so the harness can fill `models_used`.

#### 10. `docqa/ingest.py` (Modify)

*   **Type / Scope**: Ingest.
*   **Proposed Changes**: Writes `index_fingerprint` and `embed_model` into the database meta table
    so `meta_mismatch` can compare exactly.

#### 11. `docqa/server.py` (Modify)

*   **Type / Scope**: Demo server.
*   **Proposed Changes**: Logs the settings fingerprint at startup and fails at startup on an index
    mismatch, so the demo uses the same settings and guards as the benchmark.

#### 12. `docqa/requirements.txt` (Modify)

*   **Type / Scope**: Dependencies.
*   **Proposed Changes**: Pin exact versions of `model2vec` and `numpy` (the versions installed on
    the Pi today), so the Mac sweep and the Pi compute the same search results.

#### 13. `bench/crb_adapter.py` (Modify)

*   **Type / Scope**: Benchmark adapter.
*   **Proposed Changes**:
    *   `/health` returns `version: "crb-1+<fingerprint>"`.
    *   Collection databases go under `<data>/<collection>/<index fingerprint>/`.
    *   `REFUSAL` (line 57) is replaced by `settings.REFUSAL_PATTERN`.
    *   Answers that are a failure sentence are sent as "I don't know." and marked `failure: true`
        in the trace.
    *   `CRB_PAGE_IMAGES` is replaced by `settings.page_images`.
    *   After each `/answer`, it appends one row to `<data>/watson_trace.jsonl`, with the fields in
        Technical Plan section 3 taken from the harness `done` event.
    *   It calls `store.forget` when a CRAG throwaway database is deleted.

#### 14. `bench/build_tune_packs.py` (Modify)

*   **Type / Scope**: Tuning data build.
*   **Proposed Changes**: `benchmark_overlap` exits with an error if any of the three benchmark
    `questions.jsonl` files is missing, instead of skipping it.

#### 15. `bench/sweep_retrieval.py` (Create)

*   **Type / Scope**: Command-line tool, runs on the Mac.
*   **Proposed Changes**:
    *   Usage: `python bench/sweep_retrieval.py --data ~/crb-tune --grid
        eval/tune/grid_retrieval.json --out eval/tune/sweeps/<date>.csv`.
    *   For each distinct index fingerprint in the grid, it ingests the 5 ViDoRe packs with the
        adapter's ingest function into `~/crb-tune-index/<pack>/<index fingerprint>/`.
    *   For each search setting it scores, per pack:
        *   nDCG@10 with `crb.score.retrieval` on the `/retrieve` list (k 10, per_file 1);
        *   gold-in-context on the prefetch list (`prefetch_k`, `per_file`).
    *   Self-check first: default settings must give pharmaceuticals nDCG@10 = 49.4 +/- 0.5, else
        it exits with an error.
    *   It prints the candidates that pass the selection rule in Technical Plan section 5, best
        gold-in-context first.
    *   It writes the winning settings to `eval/tune/candidates/<name>.json`.

#### 16. `eval/tune/grid_retrieval.json` (Create)

*   **Type / Scope**: Sweep grid.
*   **Proposed Changes**:

    | Setting | Values |
    |---|---|
    | `embed_model` | current default, plus 2 larger Model2Vec models that keep 1 GB free on the Pi |
    | `vec_weight` (with `bm25_weight` 1.0) | 0, 0.5, 1.0, 1.5 |
    | `rrf_k` | 20, 60 |
    | `pool` | 50, 100 |
    | `vec_pool` | 20, 50 |
    | `prefetch_k` | 6, 8, 12 |
    | `per_file` | 2, 3 |

    Search settings are swept one at a time around the current best, not as a full grid. That
    keeps the count under about 30 per embedder.

#### 17. `bench/tune_run.py` (Create)

*   **Type / Scope**: Command-line tool, runs on the Pi.
*   **Proposed Changes**:
    *   Usage: `python bench/tune_run.py --check <name> --settings <file>`. The check name must
        appear in `eval/tune/plan.json`.
    *   Guards, the answer step with its budget stop, the judge step, the paired comparison and the
        look limit work exactly as in Technical Plan section 6.
    *   Restarts the adapter with `WATSON_SETTINGS=<file>` and waits until `/health` shows the
        expected fingerprint.
    *   Writes `eval/tune/results/<check>.json` with:
        *   fingerprint and git commit;
        *   spend (Watson, judges, total);
        *   per-axis scores;
        *   paired result against the baseline;
        *   decision (keep or drop);
        *   share of answers from the fallback model.

#### 18. `eval/tune/plan.json` (Create)

*   **Type / Scope**: Check plan.
*   **Proposed Changes**:
    *   Ordered list of planned checks: `baseline-rerun`, `look-1` (retrieval-best +
        complete-show), `look-2` (page-images + evidence-check), `look-3` (model-swap, optional),
        `confirm-full`. No other check names are accepted.
    *   Each check lists its sample, margin, the baseline check it compares against, and a spend
        limit.
    *   The spend limit is $1, except `confirm-full`, which is marked `exempt: true`.

#### 19. `bench/pi_check.py` (Create)

*   **Type / Scope**: Command-line tool, runs on the Pi.
*   **Proposed Changes**:
    *   With the given settings, it:
        *   stops the `watson-pilot` user service, then starts `docqa.server --data data --port 8301
            --voice` with `WATSON_SETTINGS=<file>` so speech-to-text, text-to-speech and the UI
            are loaded; it restarts the service when done;
        *   ingests `vidore_v3_pharmaceuticals`;
        *   runs 50 `store.search` calls;
        *   runs a 10-question crb smoke run on `tune-validation-small`;
        *   reads `/proc/meminfo` every second.
    *   It prints the lowest `MemAvailable`, swap used, p90 search ms and p90 `first_audio_ms`.
    *   It exits non-zero if `MemAvailable` drops below 1 GB, any swap is used, or p90
        `first_audio_ms` is above 10,000.

#### 20. `eval/tool_probes/corpus/` (Create)

*   **Type / Scope**: Test data.
*   **Proposed Changes**: Three small files written for this purpose:
    *   a made-up company policy, `policy.md`;
    *   a made-up product guide, `guide.md`;
    *   a sales table, `sales.csv`, about 40 rows.

#### 21. `eval/tool_probes/probes.jsonl` (Create)

*   **Type / Scope**: Test data.
*   **Proposed Changes**: About 25 rows `{question, must_use: [...], must_not_use: [...]}`:
    *   sums, counts and rankings over `sales.csv` must use `sql`;
    *   facts about the made-up company must not use `web`;
    *   general-knowledge questions may use `web`;
    *   questions answered in the first excerpts must use no tool;
    *   not-in-documents questions must end with the refusal sentence.

#### 22. `bench/tool_probes.py` (Create)

*   **Type / Scope**: Command-line tool, runs on the Mac or the Pi.
*   **Proposed Changes**:
    *   Ingests the probe corpus once.
    *   Runs each probe through `docqa.harness.answer` with the given settings.
    *   Checks each probe's rules against the tools named in `done["steps"]` and against the
        refusal sentence.
    *   Prints a pass/fail table and exits non-zero on any failure.
    *   Costs only Watson's own LLM calls, about $0.05.

#### 23. `eval/tune/README.md` (Modify)

*   **Type / Scope**: Documentation.
*   **Proposed Changes**:
    *   Adds the tuning workflow, in order:
        1.  Sweep on the Mac.
        2.  Pi check.
        3.  Tool probes.
        4.  `tune_run.py` checks from `plan.json`.
        5.  Freeze.
        6.  Confirmation run.
        7.  Official run.
    *   Adds the rules for keeping a change.

#### 24. `tests/test_settings.py` (Create)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   Defaults equal today's constants.
    *   An unknown key is rejected.
    *   The fingerprint does not change with key order.
    *   The index fingerprint changes only with `embed_model`.
    *   A conflicting environment variable raises an error.

#### 25. `tests/test_docqa_store.py` (Modify)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   `vec_weight` 0 gives the same results as BM25-only.
    *   Weights change the fusion order as expected on a 3-document fixture.
    *   An embedder mismatch raises `IndexMismatch`.
    *   `forget` empties the cache entry.

#### 26. `tests/test_docqa_harness.py` (Modify)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   The filler is the first event, before any model call.
    *   Failure sentences come from settings.
    *   The `done` event carries `settings_fingerprint`, `models_used`, `fallback_used` and
        `seen_labels`.

#### 27. `tests/test_tune_guards.py` (Create)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   `tune_run.py` refuses to start when:
        *   `CRB_DATA` is not `~/crb-tune`;
        *   the sample name has no `tune-` prefix;
        *   the check is not in the plan;
        *   the fingerprint does not match;
        *   a benchmark pack is missing.
    *   The budget projection stops a fake run when spend would pass $1.
    *   The paired comparison keeps a +3/30 change and drops a +1/30 change.

### Verification Plan

*   **Compilation/Build**: `python -m compileall docqa bench`.
*   **Unit Tests**: `pytest -q tests` on the Mac and on the Pi (`~/docqa-bench/venv`).
*   **Static Analysis & Linting**: `ruff check docqa bench` if installed; otherwise none.
*   **Behaviour unchanged with defaults**:
    *   The `bench/sweep_retrieval.py` self-check reproduces pharmaceuticals nDCG@10 49.4 +/- 0.5.
    *   A `baseline-rerun` check on `tune-validation-small` lands within the noise of the 2026-11-29
        baseline (whole-system 56.7, CRAG 28.3).
*   **E2E/Integration**:
    *   `bench/tool_probes.py`: all probes pass.
    *   `bench/pi_check.py` passes for the final settings.
    *   `confirm-full` on `tune-validation` beats the baseline on whole-system accuracy.
    *   Then one official benchmark run.

--------------------------------------------------------------------------------

*Drafted with EGM*

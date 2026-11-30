# Stage 5: Initial Zoom Out Review

*   **Target:** `docs/designs/watson_tuning_loop.md` (lines 1-670)
*   **Standard:** `zoom-out-standard.md`
*   **Date:** 2026-11-30

The reviewer read the full design and the 15 context files, and searched the repo for code the
design could reuse.

**Result: no blockers.** The design has enough context and goes after the root problem: it tunes on
separate data, spends the paid checks on answer quality (10 of 13 misses), and keeps retrieval
search free. The main risk is scope against the deadline. The plan has 27 file items and about 3
working days before the 2026-12-03 freeze. A settings refactor across 7 modules comes before the
change most likely to help, the complete-SHOW prompt, and several items repeat code that already
exists or settings the plan never changes.

Spot-checked in the main session: `store.py:125-133` and `store.py:144-148` already record and
compare the embedder; `eval/questions.jsonl` already has 8 table, 5 web, 5 not-in-docs and 12
single-document questions.

## Major findings

### M1. Too much infrastructure before the first look (lines 342-343, items 1-27)

Everything in Technical Plan sections 1-4 and 8 must land before the baseline rerun, and every
judged look waits on it. The two changes most likely to help need almost none of it:

*   Complete SHOW is a one-line prompt change (`harness.py:89`).
*   Mapping failure replies to "I don't know" is a few lines in `crb_adapter.py`.

**Proposal:** split the preconditions into two tiers, and set a cut-off date for tier 2 so it
cannot eat the tuning window.

*   **Tier 1, before any look:** overlap guard, `CRB_DATA` and `tune-` guard, hard fail on embedder
    mismatch, refusal and failure mapping, filler first.
*   **Tier 2, can follow:** the full settings dataclass, the trace, `plan.json` enforcement, the
    budget projection, the index-fingerprint folders.

### M2. More settings than the plan ever changes (lines 131-139, 355-358, 374-386)

The sweep and the looks change only these settings: `embed_model`, `vec_weight`, `rrf_k`, `pool`,
`vec_pool`, `prefetch_k`, `per_file`, `prompt_variant`, `page_images`, `model`, `reasoning_effort`.

Never changed: `search_k`, `max_rounds`, `wall_seconds`, `result_chars`, `bm25_weight`,
`search_mode`, `fallback_model`.

Two of these are redundant as well:

*   RRF order depends only on the ratio of the two weights, and the grid fixes `bm25_weight` at 1.0.
*   BM25-only is already `vec_weight` 0, so `search_mode == "bm25"` says the same thing twice.

**Proposal:** drop `search_mode` and `bm25_weight`; key the mismatch exception on `vec_weight == 0`;
keep the never-changed values as module constants. This shrinks items 1, 2, 6, 7, 24 and 25.

### M3. Index fingerprint and per-fingerprint folders repeat existing safeguards (lines 141-149, 359-360, 454-455, 474, 619)

*   `store.py` already writes `embed_model` and `embed_dim` into the meta table and compares both
    exactly in `meta_mismatch`. The index fingerprint covers `embed_model` only, so item 10 adds
    nothing. Turning the warning at `store.py:219-222` into an error is the only fix needed.
*   The per-fingerprint folders exist so that trials never overwrite each other. That cannot happen
    on the Pi: ingest always deletes and rebuilds the database (`ingest.py:905-907`), crb
    re-ingests at the start of every run, and crb runs one at a time. The Mac sweep already keys its
    own index.

**Proposal:** drop the index fingerprint and the per-fingerprint adapter folders; keep the hard fail.

### M4. The tool-choice probes rebuild an existing evaluation tool and corpus (lines 240-246, items 20-22)

`docqa/run_eval.py` already:

*   runs `harness.answer` question by question;
*   records the tools used from `done["steps"]`;
*   checks web-tool use and refusals on not-in-documents questions;
*   counts answers from the fallback model.

`eval/questions.jsonl` already holds a made-up-company corpus covering every probe type:

| Question type | Count | Covers which probes |
|---|---|---|
| `table` | 8 | `sql` probes |
| `web` | 5 | web probes |
| `not_in_docs` | 5 | refusal probes |
| `single_doc` | 12 | no-web and no-tool probes |

**Proposal:** add optional `must_use` and `must_not_use` fields to a subset of
`eval/questions.jsonl` (or a small new jsonl), plus a `--probes` mode in `run_eval.py`. This
replaces items 20 and 22. If the full corpus takes too long to ingest, the design should say so.

### M5. Look 1 ties a free, well-tested retrieval change to a noisy prompt check (lines 217-228)

Retrieval settings already pass their own free rule: leave-one-domain-out over the 4 training
domains, and not worse on all 364 pharma questions. Keeping or dropping them together with
complete SHOW, on 30 judged questions with about ±16-point error bars, causes two problems:

*   A prompt regression can throw away a well-supported retrieval gain.
*   A win cannot be traced to either change.

**Proposal:** once the sweep winner passes the free rule and the Pi check, make it the new baseline.
Look 1 then tests the prompt change alone on top of it. The 3-look budget stays the same.

## Nits

*   **N1. The trace repeats crb's proxy log (lines 157-162, 421-425, 479-480).**
    *   crb's `proxy.jsonl` already logs, per model call, the active question, the model that
        answered and the cost.
    *   The harness `done` event already has `timings["models"]`, and `state["labels"]` already
        collects seen labels.
    *   The fingerprint already lands in `run.json` through `/health`.
    *   Trim the trace to: steps, rounds, seen labels, `first_audio_ms`, error, failure flag.
*   **N2. `pi_check` repeats crb's Pi health sampler (lines 232-238, item 19).**
    *   crb already records `mem_avail_min_mb`, `swap_max_mb`, adapter memory and `/retrieve`
        p50/p90 during any run.
    *   Starting `docqa.server --voice` beside the smoke run and reading crb's health section
        replaces the custom memory poller and the 50-call search loop.
*   **N3. The budget stop could use a fixed reserve instead of a projection (lines 202-205).**
    *   Stop answering when Watson's spend passes $1 minus a fixed judge reserve taken from the
        baseline.
    *   crb's judge client counts only money actually paid.
*   **N4. The look limit is enforced in code (lines 213-215, item 18).**
    *   For one author and 3-4 checks, a fixed list in `eval/tune/README.md` plus per-check result
        files gives the same discipline with less code.
    *   Keep the code only if a hard stop is wanted.
*   **N5. The refusal constants are in the wrong module (lines 170-171, 361-364).**
    *   They are fixed behaviour, not tunable settings.
    *   `docqa/harness.py` already owns `FILLER` and the failure strings, so it is their natural
        home.
*   **N6. Reuse `bench/chunk_recall.py` (lines 183-185, item 15).**
    *   It already measures whether the answer chunk is in the top-k hits.
    *   The sweep should follow it or absorb it.
*   **N7. The setting lists appear 3 times (lines 131-139, 355-358, 374-386).**
    *   Keep only the groups in the Technical Plan.

## Checked and found sound

*   Mac sweep with one Pi check (Alternatives F and G).
*   Rejecting chunk-size search and automated judged search.
*   `crb run --no-judge` then `crb score`, using crb's judge cache.
*   Reusing `crb.score.retrieval` for nDCG.
*   Making `benchmark_overlap` fail on missing packs (`build_tune_packs.py:88`).
*   Filler first (`harness.py:489-492`).
*   `store.forget` for throwaway web databases.

# Stage 9: Implementation Readiness Test, round 1

*   **Target:** `docs/designs/watson_tuning_loop.md`, lines 340-670 (Detailed Implementation Plan)
*   **Reviewers:** implementation readiness and codebase details (both against
    `implementation-readiness-standard.md`), and style. All 3 completed.
*   **Date:** 2026-11-30
*   **Totals after merging duplicates:** 4 Blockers, 22 Major, 7 Nit.
*   **Verdict: NOT READY.** The plan leaves decisions to the implementer.

The reviewers verified these code facts:

*   `store.search` catches every exception from `vector_hits` (`store.py:305-309`).
*   The fall-back to keyword search happens in `vector_hits` (`store.py:219-222`).
*   `embed_pending` also calls `meta_mismatch` (`store.py:149`).
*   `t_basic` asserts the event order `say, show, show, done` (`test_docqa_harness.py:175`).
*   The harness tests run from a `TESTS` list, not pytest (`test_docqa_harness.py:547-553`).

**Answered in the main session (stage 8 F5, item 1-4):** OpenRouter lists `minimax/minimax-m3.1-flash`
with input modalities text, image and video. Page images therefore work on the current model, and
Look 2 does not depend on a model swap.

## Blockers

### codebase-details-1-1: The embedder hard fail is in the wrong place, gets swallowed, and breaks working paths

Lines 434-435, 628.

*   `meta_mismatch` only returns a reason string; the fall-back happens in `vector_hits`.
*   `embed_pending` also calls `meta_mismatch`, so raising there would crash ingest.
*   `search` catches every exception, so a new `IndexMismatch` would be swallowed and search would
    still quietly drop to keyword-only.
*   An empty CRAG database ("no vectors recorded") would fail.
*   When `embed.get()` returns None, search still falls back without a word.

**Fix:**

*   Define `IndexMismatch(RuntimeError)` and leave `meta_mismatch` and `embed_pending` as they are.
*   In `vector_hits`, raise only when all three hold: `vec_weight > 0`, the database has vectors, and
    the recorded model differs from the loaded one.
*   Add `except IndexMismatch: raise` before the general handler.
*   Raise when the embedder is None and `vec_weight > 0`.
*   Treat a database with no embed meta as BM25-only.
*   Test both cases: the error escapes `search`, and an empty database does not raise.

### implementation-readiness-1-1: The settings API is undefined, and the sweep cannot switch embedders in one process

Lines 349-367, 431, 442-443, 475, 495-499.

*   `settings` is used both as the module and as the loaded instance, and no caller is named.
*   Python fixes keyword defaults when a function is defined, so "defaults from settings" has no clear
    meaning.
*   `embed.get()` caches the first model for the whole process, so the sweep would build every index
    with that model.
*   Not defined: a `WATSON_SETTINGS` path that does not exist, how the default path is resolved, and
    type checks.

**Fix:**

*   Module exposes:
    *   `current: Settings`, set at import;
    *   `use(s)`, which calls `embed.reset()` when `embed_model` changes;
    *   `load(path)`.
*   Callers read `settings.current.<field>` at call time, and keyword defaults become `None`.
*   The default path is relative to the package.
*   A missing explicit path is an error.
*   Fields are type-checked.
*   The sweep calls `settings.use()` for each embedder.

### implementation-readiness-1-2: `bench/tune_run.py` (item 17) is a summary, yet it makes every keep/drop decision

Lines 524-540.

Not specified:

*   how the adapter is restarted, and on which port (default 8000; the baseline used 8001);
*   the exact crb command, and how the run folder is found;
*   what happens to a run the budget stop cuts short: crb marks a SIGINT'd run "interrupted" and does
    not score it;
*   where the judge cache is, and judge cost per model (CRAG uses 2 judges);
*   where actual spend is read from;
*   where per-question verdicts come from, how "Partially Correct" counts, and the bootstrap sample
    count and seed;
*   that more than 10% fallback answers makes the check invalid;
*   a guard against re-running a look;
*   Look 2's baseline, which is "whatever Look 1 kept".

**Fix:**

*   Specify these functions: `check_guards`, `start_adapter`, `run_crb`, `watch_budget`, `score`,
    `paired(n_boot=10000, seed=0)`, `decide -> keep|drop|invalid`.
*   Give the exact crb file and field for each input.
*   Refuse to run if the results file already exists.
*   Allow `"baseline": "kept-previous"`.

### codebase-details-1-2: The test plan breaks existing tests and would not run the harness tests

Lines 612-657.

*   **Tests that break and are not listed:**
    *   `t_basic` (event order changes with filler first);
    *   `t_reasoning_effort` (env override);
    *   `test_docqa_vectors.py` (sets `WATSON_SEARCH` and `WATSON_EMBED_MODEL`, and expects the
        fall-back);
    *   `test_docqa_server.py:49, 172` (filler order).
*   **Test runner:** pytest does not collect the async `t_*` tests, and pytest is not in the
    requirements.
*   **Wrong file:** item 25's mismatch test cannot go in `test_docqa_store.py`, which turns the
    embedder off. It belongs in `test_docqa_vectors.py`.
*   **Missing tests:** the adapter, the sweep selection rule, and byte-equality of the prompt.
*   **Defaults:** item 24 compares against constants that item 6 deletes, and the defaults live in two
    places.

**Fix:**

*   List every assertion that changes, and add `test_docqa_vectors.py`, `test_docqa_server.py` and
    a new `tests/test_crb_adapter.py`.
*   New harness tests are `t_*` functions added to `TESTS`.
*   Run each test file with `python tests/test_<name>.py`.
*   Name one source of truth for the defaults.

## Major

| ID | Lines | Problem | Fix |
|---|---|---|---|
| impl-1-3 | 388-418 | `SYSTEM` mixes style and tool rules (`harness.py:63-102`), so a "word for word" split cannot reproduce today's order. Items 4-5 give no prompt text. Item 4 conflicts with the long-answer rule. Item 5 depends on Look 1. "Judged change N" is wrong. | `SYSTEM = head + variant + tail`, with a byte-equality test. Write both variants out in full. Name files `answer_style_<variant>.txt`. Schedule item 5 after Look 1. Use look names. |
| impl-1-4 | 478, 513, 546-547 | No item builds Look 2: nothing selects chart pages, and the flag also turns on images in gold mode. The Look 3 model, its reasoning effort and the 2 embedders are unnamed. | Give the page-selection rule and its gold-mode behaviour. Name the Look 3 model, effort and price ceiling, and the 2 embedder ids. (Image support: answered, see above.) |
| impl-1-5 | 489-522 | The sweep has no grid schema, no search order, no winner formula and no pharma tolerance. It says `/retrieve` but calls `store.search`. It names no existing code to reuse. | Give the schema and the coordinate-descent loop. Winner = mean gold-in-context over the 4 training packs, with pharma checked once. Reuse `build_db`, `score_run`, `chunk_recall.py`. Give the CSV header. |
| impl-1-6 | 418-419, 565-567, 635 | The latency gate can never fire once the filler is spoken first. | Gate on p90 `first_say_ms`. |
| impl-1-7 | 365-367, 443 | Env-var conflict rules are undefined. `WATSON_LLM_FALLBACK` is missing. The old reads are not removed. `embed.py`'s local-folder lookup must survive. | Add a table per variable (parse rule, field, conflict rule). Add the fallback variable. List each read to remove. |
| impl-1-8 | 553-567 | `crb --smoke` runs 10 questions per axis per pack, not 10 in total. It judges unless `--no-judge`. Ingest is done twice. The health sampler is not reused. Units are undefined. | Use `crb run --smoke --no-judge` and read `metrics.health`. Define 1 GB = 1024 MiB and "swap above the starting value". |
| impl-1-9 | 542-551 | `plan.json` has no schema, no margin encoding, and no optional flag. `look-1` still bundles retrieval with the prompt. `confirm-full` is an uncounted look. | Give a literal example. Split retrieval from the prompt. Count `confirm-full` as a look, with a revert rule. |
| impl-1-10 | 569-596 | The probe schema cannot say "no tools" or "must refuse". "Ends with the refusal sentence" conflicts with SAY/SHOW. There is no CLI. One failure fails the run. `run_eval.py` already covers this. | Add `no_tools` and `expect_refusal`, with refusal checked on SAY. Re-run a failure once. Or add `run_eval.py --probes` instead of items 20-22. |
| impl-1-11 | 359-360 | The fingerprint hashes the prompt name, not the prompt text, so a stale checkout passes. `1` and `1.0` hash differently. | Hash the coerced settings plus a SHA-256 of the prompt text. Add the git short SHA to `/health`. Give the `json.dumps` call. |
| impl-1-12 | 342-343 | No phases, dependencies or gates. All 27 items block the first look. | Phases P1-P5, each with items, commands and pass criteria. Mark tier-2 items and a cut-off date. |
| impl-1-13 | 479-480 | The trace row cannot be built from `done` alone. It has no key names. A join on question text fails. | Give one literal row and the source of each field. Join on (pack, mode, qid), or on the qid in `proxy.jsonl`. |
| impl-1-14 | 528-531, 645 | The isolation guard lives only in `tune_run.py`. | The adapter refuses benchmark collections unless `WATSON_OFFICIAL_RUN=1`. Add a test. |
| impl-1-15 | 342-343, 457-461, 474 | Rollout steps are missing: env vars, orphaned databases, re-ingest after a new embedder, freeze tag, rsync. | Add a "Deployment steps" list with commands. |
| impl-1-16 | 658-665 | The baseline rerun is not "unchanged" (filler and failure mapping change). "Within noise" has no number. `confirm-full` has no pass rule. | Retitle it. Bands: whole-system ±17.6 around 56.7, CRAG ±21.2 around 28.3. The rerun becomes the baseline whatever it scores. `confirm-full` gets a threshold on the 70 unseen questions and a revert rule. |
| codebase-1-3 | 421-425, 448-449, 479-480 | Items 6, 9 and 13 rebuild data the code already has: `timings["models"]`, `state["labels"]`, the llm return model, and the qid and cost in `proxy.jsonl`. `run_eval.py` is missing from the file list. | Reuse those values. Make no change to llm return values. Add `run_eval.py` to the file list. |
| codebase-1-4 | 451-455 | Item 10 targets the wrong file: `store.embed_pending` writes the meta, not ingest. The stored name is a basename, so `minishlab/potion-base-8M` never equals `potion-base-8M`. | Drop item 10 and the index fingerprint. Compare with `embed.model_name(...)`. |
| codebase-1-5 | 476-477 | The failure-to-"I don't know" mapping names no code paths. The filler must keep `filler: True`. | Test the joined SAY against `FAILURE_SENTENCES` in both adapter branches. Keep the flag. Decide whether gold mode gets the filler. |
| codebase-1-6 | 457-461 | Server startup check is undefined: the server holds many collections and loads the embedder lazily. | Check every `data/*/docs.sqlite` at startup and again when one is selected. Define what the user sees on failure. |
| style-1-1 | 466-467 | No version pins are given. "Same search results" is overclaimed (FTS5 builds and ARM vs x86 float maths can differ). | Give literal pins. Say "same embedder and numeric code". The Pi check confirms pharma nDCG within 0.5. |
| style-1-2 | 602-609 | The README order runs probes and the Pi check once, which contradicts G7. | Order: sweep, Pi check, probes, baseline rerun, then per look: probes, `tune_run`, Pi check if images or model changed. Then freeze, confirm, official run. |
| style-1-3 | 355-358, 432-435, 626 | `search_mode` and `bm25_weight` are redundant. The settings list appears 3 times and the copies disagree. | Drop both settings. Keep one list. |

## Nits

*   **codebase-1-7:** Write the literal defaults: `minishlab/potion-base-8M` and `medium`.
*   **codebase-1-8:** `forget` must normalise the path the way `_index` does (macOS uses
    `/private/var`).
*   **codebase-1-9:** The adapter still reads `harness.PREFETCH_K` (`crb_adapter.py:173`).
*   **codebase-1-10:** The Pi virtualenv path is inconsistent (`~/docqa-bench/venv` vs
    `~/watson-rag/.venv`).
*   **codebase-1-11:** Say whether `eval/tune/sweeps`, `candidates` and `results` are committed.
*   **style-1-4:** "ruff if installed" is undecided, and "official run" is a workflow step, not a
    verification.
*   **style-1-5:** "As expected" has no expected order; the +3/30 fixture is ambiguous; drop
    "exactly".

## Inherited from earlier stages

Stage 9 confirms that the implementation plan carries these earlier findings:

*   **Stage 8:** F1 (tier split), F2 (hard fail), F3 (latency), F4 (look rules) and F5 (Look 2 and
    3 order).
*   **Stage 7:** egm-design-1-2, 1-4, 1-5, 1-6, 1-9, 1-10 and 1-11.
*   **Stage 5:** M1 to M5, plus N1 and N7.
*   **Comprehension:** finding #12.

## Confirmed correct

*   The default values for k, per_file, pool, vec_pool, rrf_k, MAX_ROUNDS, PREFETCH_K, WALL_SECONDS
    and RESULT_CHARS.
*   The `search_docs` k of 8, and the model ids.
*   The REFUSAL, failure-reply, filler and `meta_mismatch` line references.
*   The baseline numbers.
*   Item 14 (`benchmark_overlap`) is ready to implement as written.

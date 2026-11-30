# Stage 8: Intermediate Zoom Out Review

*   **Target:** `docs/designs/watson_tuning_loop.md`, full file. Not edited since stage 5; the author
    moved on without fixes.
*   **Inputs:** stage 5, 6 and 7 reports, `concepts_brief.md`, and code checks in `store.py`,
    `harness.py`, `llm.py` and `crb_adapter.py`.
*   **Date:** 2026-11-30

## Summary

Taken together, the three reports point to 4 changes in the design's shape. Everything else is
wording.

1.  The goal does not fit the time left or the brief's own feasibility notes.
2.  Two safety items are wrong as written: the hard fail on embedder mismatch, and the latency gate.
3.  The rules for using validation need one rewrite, not four patches.
4.  Looks 2 and 3 depend on whether the current model reads images, which the design never checks.

Most stage 6-7 fixes are cheap, and several replace work instead of adding it. Three really conflict
with stage 5's call to cut scope (C1-C3 below), and each has a cheaper path.

**Note from the main session:** F1 asks to narrow G1. The author decided on 2026-11-30 that the goal
is "above median in all the metrics", with whole-system HR and CS first if not all can be reached.
G1 already states that priority. Narrowing it further is the author's call, not a fix.

## Findings that change shape or scope

### F1. [Blocker] G1 and the critical path do not fit the 2026-12-03 freeze

Lines 15-16, 58-60, 217-228, 250-254, 342-343. Also stage 5 M1 and stage 7 egm-design-1-1.

*   All 27 items must land before the baseline rerun, and every look waits on that rerun. That
    leaves about 3 days for the infrastructure, the sweep, the Pi check and up to 3 Pi looks.
*   The brief itself says "above median on all seven" is unlikely:
    *   HR gold pages is −18.1 against frontier models reading page images.
    *   The CS retrieval median (70.9) comes from visual embedders too large for the Pi.
    *   The error bars are ±6-8 points.
*   The design dropped these risks.
*   **Fix:**
    *   Make success mean whole-system HR and CS above median, with CRAG staying above. The other
        four tests become stretch goals.
    *   Add a risk table that works as a decision table ("if X by date Y, cut Z"), with a hard
        cut-off for tier 2 work. This is documentation only.

### F2. [Blocker] The tier-1 hard fail breaks CRAG web-mode questions

Lines 150-152, 434-435, 460-461.

*   `crb_adapter.py:199-200` creates an empty database when a CRAG question has no pages, and
    `store.py:128-129` reports that database as a mismatch ("no vectors recorded").
*   CRAG is the one test already above median.
*   A new `embed_model` would also make every existing Pi store fail at startup, and the rollout has
    no re-ingest step.
*   **Fix:**
    *   Fail only when the database holds vectors from a different model.
    *   Treat a database with no vectors, or `vec_weight` 0, as BM25-only.
    *   Add a re-ingest step to the rollout.
    *   Drop `search_mode`.

### F3. [Major] Speaking the filler first makes the only latency blocker meaningless

Lines 78-80, 168-169, 236-238, 566-567.

*   Once "Let me check." is sent before the model call, `first_audio_ms` is close to 0, so the 10 s
    cap can never fire.
*   **Fix:** gate on p90 `first_say_ms`, the first non-filler sentence. `harness.py:405` already
    records it, so no new code is needed.

### F4. [Major] One protocol for using validation

Lines 61-65, 187-193, 206-228, 250-252.

The sweep checks pharma once per candidate. Look 1 bundles a free retrieval winner with a noisy
prompt change. The confirmation run is an uncounted 4th look with no revert rule. The keep rule
ignores gold-pages accuracy.

**Fix:** rewrite section 6 once.

*   Define "look".
*   Check pharma once, on the sweep winner only.
*   Adopt the retrieval winner without a judged look, after the free rule and the Pi check.
*   Count the confirmation run as a look. Score its 70 unseen questions separately, and give it a
    revert rule.
*   Rename "leave-one-domain-out" to "per-domain agreement".

### F5. [Major] Looks 2 and 3 may be in the wrong order

Lines 222-226, 397, 404.

*   **Page images may not reach the model.** The adapter says page images need "a vision-capable
    model" (`crb_adapter.py:28`). If the current model refuses images, the call falls to the
    fallback model (`llm.py:137`), and the trial becomes invalid.
    *   **Fix:** check with one cheap call whether `minimax-m3.1-flash` accepts images. If it does
        not, merge page images with the model swap, and Look 3 goes away.
*   **The evidence-check rule works against the priority.** It mainly helps CRAG, which is already
    above median. It risks gold-pages accuracy, where every refusal is wrong.
    *   **Fix:** drop it. Keep only the free mapping of failure replies to "I don't know".

### F6. [Major] Cut and reuse before building

Stage 5's points still hold:

*   Split the setup work into two tiers.
*   Drop `search_mode` and `bm25_weight`.
*   Drop the index fingerprint and its folders.
*   Reuse `run_eval.py` and `eval/questions.jsonl` for the tool probes.
*   Use crb's Pi health sampler instead of a new memory poller.

## Scope conflicts and the cheapest path

| Fix from stages 6-7 | Adds scope? | Conflicts with stage 5? | Cheapest path |
|---|---|---|---|
| C1. Fix the trace join | Yes | Yes (N1: trim the trace) | Take fallback share and cost from `proxy.jsonl`, keyed by question id. Keep a minimal trace only if the adapter can get the id. |
| C2. Real leave-one-domain-out | Yes | Yes | Rename the rule, set a minimum gain, check pharma once. |
| C3. Git commit and prompt hash in `/health` | Small | Mild | Fold the git short SHA and the resolved prompt text into the single fingerprint. |
| Adapter refuses benchmark packs without an official flag | No (replaces work) | No | Put the guard in the adapter. Drop the duplicate guards in `tune_run.py`. |
| Risk table | Docs only | No | Use it to record the tier-2 cut-off. |
| Flaky probes | Small | No | Re-run once on failure, inside `run_eval.py --probes`. |
| Look 3 price ceiling, caps on exempt runs | Small | No | Mostly moot if F5 merges Look 3. Keep one spend cap per exempt run. |
| Score the 70 unseen confirmation questions separately | Analysis only | No | Part of F4. |
| Gold-pages guard | Small | No | Mostly moot if the evidence check is dropped. |

## Wording fixes (do not block implementation)

*   **Stage 6 findings 1-14:** define crb, HR, CS, CRAG and ViDoRe, the tuning packs, SAY and SHOW,
    `proxy.jsonl`, the fallback model, the search settings and the three baselines, and explain
    "run once".
*   **Stage 7 Majors that are wording only:**
    *   style 1-1 and 1-3 to 1-7;
    *   structural 1-1, 1-3 and 1-4.
*   **All stage 7 Nits, plus stage 5 N5 and N7.**

## Priority order before implementation

1.  Re-scope G1 (the author's call; see the note above), and add a decision and risk table with a
    tier-2 cut-off.
2.  Fix the hard fail: fail only on vectors from another model, treat empty databases and
    `vec_weight` 0 as BM25-only, and add a re-ingest step.
3.  Check whether `minimax-m3.1-flash` accepts page images; merge Looks 2 and 3 if not; drop the
    evidence check.
4.  Gate latency on `first_say_ms`.
5.  Rewrite section 6 as one validation protocol.
6.  Apply the stage 5 cuts and reuse, take the cheap paths for C1-C3, and move the benchmark guard
    into the adapter.
7.  Wording and definitions, at the next edit.

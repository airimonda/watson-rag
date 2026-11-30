# Stage 7: Critic Review, round 1

*   **Target:** `docs/designs/watson_tuning_loop.md`, lines 1-339 (feature range)
*   **Reviewers:** design critic and structural (both against `feature-spec-standard.md`), and style.
    All 3 completed.
*   **Date:** 2026-11-30
*   **Totals after merging duplicates:** 1 Blocker, 21 Major, 22 Nit.

The main session spot-checked egm-design-1-5. An empty CRAG database is created at
`crb_adapter.py:199-200`, and `meta_mismatch` reports such a database as a mismatch
(`store.py:128-129`). So the planned hard fail would break those questions.

## Blocker

**egm-design-1-1: No Risks & Mitigations section.** The spec names no failure modes, and it drops
the brief's feasibility risks (gold-pages medians come from frontier models reading page images;
retrieval medians come from visual embedders too large for the Pi; ±6-8 point error bars). It has no
plan for these cases:

*   no look passes;
*   the confirmation run comes out worse than the baseline;
*   a budget stop cuts a look short;
*   the Pi is unavailable;
*   the sweep winner fails the Pi check;
*   Mac and Pi give different results;
*   the `~/crb-tune` copies on Mac and Pi drift apart;
*   the refactor changes default behaviour;
*   fallback answers make trials invalid;
*   there are only 3 days to the freeze.

Fix: add a risk, effect and mitigation table, and say what counts as success if the HR gold-pages
gap (−18.1) cannot be closed.

## Major

| ID | Lines | Problem | Fix |
|---|---|---|---|
| egm-structural-1-1 | 63-65, 118, 187-189 | The search selection rule is stated 3 ways ("each domain held out", "leave-one-domain-out", "3 of 4"). Nothing is fitted per domain. | State it once in section 5, with a metric and tolerance. |
| egm-design-1-2 | 63-65, 187-193 | Each grid candidate is checked "not worse on pharma", which looks at validation once per candidate. There is no minimum gain, and the greedy walk depends on grid order. | Use real leave-one-domain-out or rename it. Set a minimum gain. Check pharma once, for the winner, and count it as a look. |
| egm-structural-1-2 | 61-62, 213-217, 224-226, 251-252 | The look count does not add up. The confirmation run is a 4th look, and Look 3's "no time" has no cut-off date. | Define "look". List every use of validation and which ones count. |
| egm-design-1-11 | 251-252 | The confirmation run reuses the 30 small-sample questions, and there is no pass rule or fallback. | Score the 70 unseen questions separately. Give a pass threshold and a revert rule. |
| egm-structural-1-3 | 98-99, 134, 150-152 | The BM25-only decision points to section 5, which does not mention it. `search_mode` duplicates `vec_weight` 0, and the hard fail has no BM25 exception. | Move the decision into sections 5 and 2. Open Questions: "None". |
| egm-design-1-5 | 150-152, 331-336 | The hard fail breaks empty CRAG databases (no vectors, so a mismatch). A new `embed_model` breaks all Pi stores at startup, with no re-ingest step. | Treat a database with no vectors as BM25-only. Exempt `vec_weight` 0. Add re-ingest to rollout. |
| egm-structural-1-4 | 317 | Alternative G points to "Detailed Implementation item 12", outside the range and not a stable anchor. | State the version pinning in the Technical Plan. |
| egm-style-1-1 | 40-42, 262-265, 289 | $0.42 bought 120 judged answers plus 364 retrieval queries, not "30 questions". The ±16 error bar applies only to the 30-question axes (CRAG ±21). | Say what one check contains. Give error bars per axis. |
| egm-style-1-2 | 43-45 | "Nothing checks tool choice" is false (`run_eval.py`). "Quietly" overstates a one-time warning. | Narrow both claims. |
| egm-style-1-3 | 66, 117, 149, 161, 197, 217, 228, 306, 329 | Run, check, look and trial are used for the same thing; fingerprint and index hash too. It is unclear what the $1 applies to. | Define each term once. |
| egm-style-1-4 | 71 vs 235-236, 326 | RAM is called "free" in one place and "available" in others. | Use MemAvailable everywhere. |
| egm-style-1-5 | 184-185 | The claim that gold-in-context "predicts answer accuracy" is unmeasured. | Hedge it, or cite a measurement. |
| egm-style-1-6 | 211 | "Not drop more than 1 answer in 60" is ambiguous: a hallucination costs 2/60, a missing answer 1/60. | State it in truthfulness points. |
| egm-style-1-7 | 331-336 | "A missing settings file changes nothing" contradicts the env-var startup error, and a default file ships anyway. | Rephrase. |
| egm-design-1-3 | 78-80, 168-169, 236-238, 326-328 | With the filler spoken first, `first_audio_ms` is milliseconds, so the 10 s cap can never fire. Real answer time goes unchecked (baseline p90 32.6 s). | Gate on `first_say_ms` (first non-filler sentence) or crb first-token p90, or say latency is not gated. |
| egm-design-1-4 | 157-162 | The trace join will not match: crb `answers.jsonl` has no question text, the same qid is asked in gold and e2e mode, and web mode rewrites the question. | Join on pack, mode and a hash of the question as sent, or use the qid in `proxy.jsonl`. |
| egm-design-1-6 | 138-144, 199-201, 331-333 | The fingerprint does not prove the Pi runs the same code and prompt text. `WATSON_LLM_FALLBACK` is not covered. | Add git commit, dirty flag and prompt-text hash to `/health`, and compare them. |
| egm-design-1-7 | 208-212, 222-223 | The keep rule ignores gold-pages accuracy, the largest gap. The refusal rule hurts gold mode, where every refusal is wrong. | Add a gold-pages guard, or limit the refusal rule. |
| egm-design-1-8 | 66-68, 224-228 | A vision model may exceed $1 and get cut short. The exempt runs have no cap. The skip rule compares pharma and CRAG scores with HR and CS medians. | Set a price ceiling for Look 3. Cap the exempt runs. Define the skip rule against baseline gaps. |
| egm-design-1-9 | 43-44, 199-201 | Guards apply only inside `tune_run.py`. A plain `crb run` still runs the benchmark. | The adapter refuses benchmark packs unless an official-run flag is set. |
| egm-design-1-10 | 73-74, 240-246 | "All probes pass" will flake, because LLM tool choice varies about 4/60 between runs. Probe spend is not budgeted. | Re-run failures once, or allow 1 miss with no forbidden-tool use. Budget the probes. |

## Nits

*   **egm-design-1-12:** `proxy.jsonl` cost can be null. Treat it as unknown, not $0.
*   **egm-design-1-13:** There is no rule for when the sweep winner fails the Pi check.
*   **egm-design-1-14:** No alternative changes the sample mix (more ViDoRe end-to-end, fewer CRAG)
    to cut noise.
*   **egm-structural-1-5:** "Rejected by author" on every alternative; keep only the technical
    reason.
*   **egm-structural-1-6:** Alternative B is a change of priority, not a rejected option; rename it.
*   **egm-structural-1-7:** The Problem table's CRAG gap should read +34.4; units appear on only
    some rows.
*   **egm-structural-1-8:** "Where each part runs" has no number; section 6 has two lists that both
    start at 1.
*   **egm-structural-1-9:** The diagram leaves out OpenRouter, the judges and `settings.py`; where
    the probes run is not stated.
*   **egm-structural-1-10:** One sentence is broken by reflow, and one list item lost its indent.
*   **egm-structural-1-11:** The latency and memory rules appear 3 times; keep one copy.
*   **egm-style-1-8 to 1-18:**
    *   "no safe way" is vague;
    *   drop the "Proposed solution" lead-in;
    *   the `store.py` arguments are used inside the function, but no caller sets them;
    *   "larger than most improvements" is unsupported;
    *   G5 is too broad;
    *   the 5 s target drives no decision;
    *   "barely acts" needs a number;
    *   the sweep calls `store.search`, not `/retrieve`;
    *   "so the overlap check is real" should say what it guarantees;
    *   "10 points from luck" and "4x fewer trials" need a derivation;
    *   "the larger half" should say "about 60%".

## Confirmed against code

*   The baseline numbers match `results.json`.
*   `crb.score.retrieval` can be reused.
*   `proxy.jsonl` is written as calls happen.
*   The `store.search` and `PREFETCH_K` defaults are correct.
*   The filler is currently spoken only when the model asks for a tool.
*   The failure replies do not match the adapter's refusal regex.

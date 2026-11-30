# Stage 6: Comprehension Test

*   **Target:** `docs/designs/watson_tuning_loop.md` (feature range lines 1-339, detailed range
    lines 340-670)
*   **Reviewer:** fresh context, document only
*   **Date:** 2026-11-30

## What this proposes

The document sets up a controlled tuning loop for Watson so it can beat the published median on all
seven class-benchmark tests in a single official run by 2026-12-05, without ever tuning on the
benchmark itself. Every setting moves into one JSON settings file. A fingerprint of that file is
recorded in every result. Guards are added for budget ($1 per check), data isolation (tuning data
only, under `~/crb-tune`), index/embedder consistency, and tool choice (probe questions). On a Mac,
a free retrieval sweep is scored by nDCG@10 and "gold in context", using leave-one-domain-out across
4 training domains plus a held-out pharmaceuticals domain. On the Pi, at most three pre-planned,
LLM-judged "looks" at a small validation set test bundled changes: complete SHOW answers, page
images plus an evidence-check refusal prompt, and an optional model swap. A change is kept only if
it wins a paired comparison against a baseline by a margin set in advance. A Pi memory and latency
check gates every chosen setting. The settings are frozen on 2026-12-03, confirmed on the full
tuning validation set, and then the official benchmark is run once.

## How the existing system works, per this document

Watson is a voice-and-screen document Q&A agent on a Raspberry Pi 4. It answers from a cloud LLM
(via OpenRouter, with a fallback model), using a prefetch of search results plus the tools
`search_docs`, `sql` and `web`. Search is hybrid: BM25 plus Model2Vec vectors, fused by RRF. A
mismatched embedder currently drops search silently to keyword-only. Settings are spread across
constants in `docqa/*.py`, unused function arguments and environment variables. Watson is
benchmarked by an external tool called "crb", which talks to Watson over HTTP through
`bench/crb_adapter.py` and uses LLM judges to score answers. Its first official run scored below
median on 6 of 7 tests. Separate tuning packs already exist under `~/crb-tune`, built by
`bench/build_tune_packs.py`. In the tuning baseline, most misses came from generation, not retrieval.

(Some of this paraphrase is inferred rather than stated: what crb is, how the tuning packs are made
up, and that Watson has a voice output. Those inferences are the main findings below.)

## Findings

### Major

1.  **"crb" is never defined** (first use line 105; also 118-122, 143-144, 181-182, 199-207).
    *   crb runs the benchmark, scores it, judges answers, keeps a judge cache, and has `run`,
        `score`, `--sample`, `--no-judge` and `--resume`.
    *   The document never says what it is (a class-provided tool? third-party? in this repo?) and
        gives no link.
    *   So a reader cannot tell which behaviour crb fixes and which this design can change.
        Examples: the judge cache (205-206), `run.json`, `answers.jsonl` and `proxy.jsonl`, and the
        claim that "crb has no retrieval-only mode" (307).
2.  **The benchmark tests and data sets are not explained** (lines 15, 23-31, 84-85, 178, 290).
    *   "HR", "CS", "CRAG" and "ViDoRe" are never spelled out or described.
    *   "The class benchmark" (line 15) assumes the reader knows which class, and that it publishes
        medians.
    *   The CRAG truthfulness scale is not explained, so a median of -13.9 looks odd.
    *   The three test groups ("Finds the right pages", "Answers from the right pages", "Whole
        system") are not defined.
3.  **What the tuning data contains is assumed** (lines 46, 54, 61, 64, 112, 178, 202, 210-211, 251).
    *   `~/crb-tune`, its train and validation packs, the 5 ViDoRe tuning packs, the 4 training
        domains, pharmaceuticals, `tune-validation`, `tune-validation-small` and "the tuning
        baseline" are never described.
    *   It is never said that the tuning data includes CRAG questions.
    *   It is not explained why whole-system checks use 30 questions and CRAG checks use 60.
    *   It is not said how the packs were built, or how overlap with the benchmark is ruled out.
4.  **Watson's spoken and screen output is assumed** (lines 11-12, 78-79, 168-169, 220-221, 398).
    *   The Overview never says that Watson speaks its answers, shows them on a screen, and splits
        each reply into SAY (spoken) and SHOW (screen).
    *   G9, the filler, Look 1 and the prompt variants all depend on this.
5.  **`proxy.jsonl` is undefined, but the budget stop depends on it** (line 202).
    *   The document does not say what writes this file, what it holds, or whether it shows Watson's
        spend while a run is still going.

### Minor

6.  **"The overlap check" is mentioned (line 201) before it is explained** (line 486).
7.  **The "fallback model" appears without context** (lines 159, 162, 382).
    *   The document does not say when Watson switches to it.
    *   It does not say why more than 10% fallback answers makes a trial invalid.
8.  **Search settings are listed but not explained** (lines 134-135, 498-499, 511-519).
    *   `prefetch_k` vs `search_k`, `per_file`, and `pool` vs `vec_pool` are never explained.
    *   The idea of a "prefetch list" is never introduced. That makes "gold in context" hard to
        follow.
9.  **Three baselines are mixed up** (lines 46, 217, 271, 660-661).
    *   "Tuning baseline" is dated only at line 660.
    *   "Baseline rerun" is never defined.
    *   "Run 1" (line 271) is undefined, and it is unclear where its BM25 result came from.
10. **"Run once" conflicts with the earlier official run** (lines 20, 35-36, 62).
    *   It should say that "once" means one final scored run, and that the 2026-11-28 run was a
        baseline that is not used for tuning.
11. **"Demo day" and "the class" are never introduced** (lines 15, 87, 282, 299).
12. **"Judged change 1" and "judged change 3" do not match the look numbering** (lines 397, 404).
    *   There is no "judged change 2".
    *   Page images and the evidence check are both in Look 2.
13. **Some selection rules are vague** (lines 189, 223-224).
    *   "Not worse on pharmaceuticals" names no metric and no tolerance.
    *   It is not said how chart and infographic pages are identified.
    *   Look 3's "vision-capable model" implies the current model cannot read images, which
        conflicts with turning on page images in Look 2.

### Nits

14. **Project names are used without a short explanation:**
    *   "CRAG web mode" and "throwaway databases" (153, 481);
    *   `watson-pilot` (334, 558);
    *   `docqa`;
    *   "the adapter" (114).
15. **The two plans disagree on the index-mismatch exception** (lines 150-152 vs 434-435).
    *   Only the Detailed Plan has the `bm25` exception.

## Verdict

The design is coherent once the reader's guesses are confirmed: its parts connect, and the
paraphrase above could be written. The main gaps are self-containment gaps, not logic gaps: crb,
the benchmark tests and data sets, the tuning data, and Watson's spoken and screen output (findings
1-5). Each needs a short definition or link in the Overview or the Problem section.

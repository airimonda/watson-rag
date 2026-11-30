# Watson tuning loop

* **Author:** Ailene Nunez
* **Date:** 2026-11-30

## Overview

Raise Watson's answer accuracy before the final class benchmark run (deadline 2026-12-05), using
only the tuning data in `~/crb-tune`: ViDoRe V3 energy, finance_en, industrial and physics for
training, ViDoRe V3 pharmaceuticals as a held-out domain, and the CRAG validation split. The class
benchmark (`vidore_v3_hr`, `vidore_v3_computer_science`, `crag_task1`) stays frozen and is run once
at the end.

Constraints from the author:

* Anything in Watson may change. Pretrained models and libraries are allowed.
* At most $1 per tuning run, judge cost included.
* Accuracy comes first. Latency is secondary: about 5 s to the first spoken word, and the filler
  "Let me check." counts as that word.
* Watson must stay document-agnostic: demo day brings unseen documents.
* It must fit a Raspberry Pi 4 with 4 GB RAM.
* Tuning must not break how Watson chooses tools. A website-publishing tool comes later, in a
  separate design.

Baseline on `tune-validation-small` (run `20261129-160657`, cost $0.42 = $0.17 Watson + $0.25
judges): retrieval nDCG@10 49.4 (364 questions), answers from gold pages 73.3% (30), end to end
56.7% (30), CRAG truthfulness 28.3 (60; 60% accurate, 31.7% hallucinated, 8.3% missing), charts and
infographics 33% end to end, first screen text p50 17.4 s.

## Analysis

Six fresh-context reviewers (design, codebase details, zoom-out, comprehension, implementation
readiness, structural) read the concept and the code. Their findings, merged:

### 1. $1 buys about two judged checks, not a search

Judging costs more than Watson. On 30 questions the error bars are about +/-16 points, and identical
runs already differ by a few answers (`docqa/llm.py:24`). If eight candidates are compared on the
same 30 questions, the best one looks about 10 points better from luck alone. So:

* Search automatically only where it is free: retrieval, which needs no LLM call and can use all
  1,566 ViDoRe questions.
* Everything that needs the LLM (prompts, refusal rules, model choice, page images) becomes 3 to 6
  hand-picked changes, each checked once, paired on the same question ids, with the winning margin
  fixed before the run.
* Answer once with `crb run --no-judge`, judge later with `crb score`. Unchanged answers are judged
  free from cache, so only changed answers cost money.

### 2. Most errors are not retrieval errors

crb's own diagnosis of the 13 end-to-end misses: 3 retrieval, 5 generation, 5 integration. Cheaper
and larger wins are probably in the answer itself:

* 33% of end-to-end answers were "Partially Correct", which counts as wrong. The prompt rule "Keep
  SHOW short" (`docqa/harness.py:89`) likely produces incomplete answers. Short SAY with a complete
  SHOW is the first change to try.
* Charts and infographics: the benchmark path ingests text only and `CRB_PAGE_IMAGES` is off. Turning
  it on is a one-flag test if the model accepts images.
* CRAG: 31.7% hallucinated against 8.3% missing. Wrong answers score -1 and "I don't know" scores 0,
  so a stricter "is the evidence enough?" rule should help. Set and false-premise questions are the
  worst.
* Failure replies ("Sorry, I could not get an answer just now.", `docqa/harness.py:508`) do not match
  the adapter's refusal pattern, so they likely score as hallucinations instead of misses.

### 3. What crb measures is not exactly what Watson uses

* nDCG scores `/retrieve` (10 pages, one per file, question only). The answer path reads 8 chunks,
  up to 3 per file, plus the model's own searches. A gain at ranks 9-10 never reaches the model. A
  second free signal is needed: is a gold page actually in what the model read?
* The benchmark path feeds one pre-extracted page per file with vision off. Chunking, per-file
  limits, captions and file names in the search text behave differently on demo-day PDFs, DOCX and
  XLSX. Tuning chunking on crb data would not carry over.
* crb's "first token" is the first screen text after all of SAY. The filler is said only after the
  first model call asks for a tool (`docqa/harness.py:489-492`), so it waits for one full reasoning
  call, and answers that use no tool never say it. Saying the filler at once, before the first
  model call, is a cheap separate fix.

### 4. Guards that are missing today

* **Budget:** crb only logs cost; nothing stops a run. The tuning driver must project and stop
  before $1. Cached verdicts report their old cost again, so count money actually paid.
* **Frozen benchmark:** the overlap check silently passes if the benchmark data folder is missing,
  and `crb run` without `CRB_DATA=~/crb-tune` runs the benchmark itself. The overlap build must fail
  when a benchmark pack is missing, and the driver must refuse to run unless the data folder is
  `~/crb-tune` and the sample name starts with `tune-`.
* **Tool choice:** crb turns the web tool off and gold mode turns all tools off, so no crb axis
  checks tool choice. A fixed probe set (about 20-30 questions over a small local corpus with a
  spreadsheet) must check expected and forbidden tools from Watson's own step log. No judge needed.
  `docqa/run_eval.py` already covers web and not-in-documents cases. Tool descriptions and tool rules
  stay out of the tuned surface, so the publishing tool can be added later without re-tuning.
* **Silent changes:** an embedder mismatch quietly turns vector search off (`docqa/store.py:219`);
  trials overwrite each other's databases; a failing model silently falls back to claude-haiku-5.5.
  Each needs a hard failure or a per-question log row.
* **Pi memory:** the adapter peaked at 363 MB in the baseline, without speech, UI or vision ingest.
  A reranker must be timed on the Pi before it is allowed.

### 5. No single place for the settings

Settings are fixed constants (`PREFETCH_K`, `MAX_ROUNDS`, `WALL_SECONDS`, `RESULT_CHARS`, chunk size),
unused function arguments (`rrf_k`, pool sizes in `docqa/store.py`), and environment variables
(model, reasoning effort, embedder, `CRB_PAGE_IMAGES`). There is no BM25-versus-vector weight and no
reranker. One config file, read at startup, with defaults equal to today's behaviour, and its hash
reported by `/health` and stored with every result, makes runs repeatable.

## Goals vs. Non-Goals

* **In-Scope Goals:**
  * One config file for Watson's settings, with a hash in `/health` and in every result.
  * A per-question log: config hash, model actually used, tool steps, cost, errors,
    `first_audio_ms`.
  * Guards: budget stop at $1, frozen-benchmark checks, embedder-mismatch hard fail, database keyed by
    index settings.
  * A tool-choice probe set, run after every change that touches the prompt or model.
  * A free retrieval sweep on train (embedder, search pool sizes, RRF settings, prefetch k), scored
    on what the model actually reads, with nDCG@10 as a no-regression check. Leave-one-domain-out
    on the 4 train domains for document-agnostic evidence.
  * 3-6 judged changes: complete SHOW, page images for charts, refusal and evidence rule, at most one
    model swap.
  * One baseline rerun to measure noise, one full `tune-validation` confirmation, one official run.
* **Out-of-Scope Non-Goals:**
  * Chunking search (does not carry over from one-page crb files to demo-day documents).
  * Training a reranker; at most one off-the-shelf reranker, timed on the Pi first.
  * Tuning tool descriptions or tool rules.
  * Anything for the website-publishing tool (separate design).
  * A general tuning framework, Bayesian search or experiment database.
  * Optimising latency; it is a pass/fail check only.

## Alternatives Weighed

* **Automated search over every setting, judged by the LLM.** Rejected by reviewers: $1 and 30
  questions give too little signal, and repeated looks use up the validation set.
* **Optimise retrieval first.** Rejected as the first step: retrieval causes about a quarter of the
  misses; answer completeness and refusal behaviour cause more.
* **Tune chunking on crb data.** Rejected: crb pages are one file each, so chunking barely acts there
  and would not carry over to demo-day documents.
* **Cheap judge for every comparison.** Allowed only for screening, after checking it agrees with the
  official judges on about 60 cached verdicts.
* **Add "invalid question" for false premises (CRAG's expected phrase).** Open: fair protocol
  compliance or gaming? Needs the author's call.

## Key Decisions & Staging for Next Steps

Decided by the author:

* Budget is $1 per tuning run, judges included.
* Accuracy beats latency; "Let me check." counts as the first word.
* The website-publishing tool is a separate design; Watson must decide on its own when to call it.
* Publishing will happen without a confirmation step (risk noted for that design: private documents
  can become public).

Decided on 2026-11-30:

* **Target:** above the published median on every benchmark test (retrieval HR/CS, gold pages
  HR/CS, end to end HR/CS, CRAG truthfulness). Gaps from run 1: retrieval CS -14.4, HR -7.0; gold
  pages CS -11.0, HR -18.1; end to end CS -10.8, HR -9.5; CRAG already above (+34.4).
* **Win rule:** a minimum paired margin fixed before each check, on the same question ids;
  2-3 planned looks at validation in total.
* **Budget:** the full `tune-validation` confirmation (about $2) and the official run (about $2.7)
  sit outside the $1-per-run rule.
* **Pi limits:** at least 1 GB RAM free with no swap, measured on the full demo process; latency
  checked at p90.
* **Not-answerable questions:** Watson says "I don't know" when nothing in the files (or, for CRAG,
  the given pages) answers the question. No CRAG-specific "invalid question" phrase.

Feasibility risks of the target (reviewer stress test):

* Gold-pages medians come from 4 frontier systems reading page images. Closing 18 points on HR
  likely needs a stronger model and page images, which raises cost per run and latency.
* Retrieval medians come from 22 retrievers, mostly large visual embedders that cannot run on a
  Pi 4. Plain BM25 beat Watson's hybrid search in run 1 (CS 63 / HR 49), so fixing the hybrid is
  free, but CS 70.9 is far.
* The official sample's error bars are +/-6 to 8 points, so a real gain can still land below a
  median by chance.

* **Priority if all seven cannot be reached by 2026-12-05:** whole-system (end to end) HR and CS
  first, because that is what demo day sees. Retrieval and gold-pages work counts as far as it
  raises end-to-end accuracy. CRAG truthfulness must stay above its median.

Proposed order:

0. Preconditions: config file and hash, guards, per-question log, immediate filler, tool probes,
   baseline rerun.
1. Free retrieval sweep (embedder first, then pool sizes and prefetch k).
2. Judged changes: complete SHOW, then page images, then refusal and evidence rule, then one model
   swap.
3. Freeze about 2026-12-03, full `tune-validation` confirmation, official run 2026-12-04, buffer
   2026-12-05.

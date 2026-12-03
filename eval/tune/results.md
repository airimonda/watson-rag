# Tuning log

All runs: `crb run --sample tune-validation-small` on the Pi 4 (30 gold-pages, 30 end-to-end,
60 CRAG answer questions; retrieval on all 364 pharmaceuticals questions). Run folders are in
`~/crb-runs/202521746-tune/`. Paired numbers come from `bench/compare_runs.py BASE NEW`
(wins and losses are questions that changed verdict; P = share of 10,000 paired bootstrap
resamples with the new run ahead).

## Free retrieval sweep (Mac, 2026-11-30)

`bench/sweep_retrieval.py`, results in `eval/tune/sweeps/retrieval_20261130-1847.csv` and
`eval/tune/candidates/retrieval_winner.json`.

*   Winner: BM25 only (`WATSON_SEARCH=bm25`, `vec_weight` 0) with `prefetch_k` 12
    (`WATSON_PREFETCH_K=12`). Embedders (potion-base-8M, potion-base-32M, potion-retrieval-32M)
    lowered gold-in-context on these packs.
*   Pharmaceuticals (looked at twice: defaults and winner): nDCG@10 49.44 -> 58.35, gold in context
    0.827 -> 0.907. Better on all 4 training packs.
*   Adopted as the new baseline without a judged look (review finding M5).

## Judged runs

| Run | What changed | nDCG@10 | Gold pages | End to end | CRAG truth. | First token p50 / p90 | Spend (Watson + judges) |
|---|---|---|---|---|---|---|---|
| `20261129-160657` | old baseline (hybrid, k 8) | 49.4 | 73.3 | 56.7 | 28.3 | 17.4 / 32.6 s | $0.17 + $0.25 |
| `20261130-185126` (A) | BM25, k 12, filler first, failure replies -> "I don't know" | 58.4 | 60.0 | 63.3 | 28.3 | 4.1 / 9.5 s | $0.14 + $0.25 |
| `20261130-190741` (B) | A + complete SHOW (`WATSON_ANSWER_STYLE=complete_show`) | 58.4 | 50.0 | 53.3 | 40.0 | 4.0 / 9.5 s | $0.14 + $0.24 |

Paired, old baseline -> A: gold pages -13.3 (1 win, 5 losses, P 0.02), end to end +6.7 (4 / 2,
P 0.73), CRAG +0.0 (5 / 5). Run A had 5 judge calls fail with HTTP 429; those answers are left out.

Paired, A -> B (look 1, complete SHOW): gold pages -10.0 (2 / 5, P 0.09), end to end -10.0 (1 / 4,
P 0.05), CRAG +11.7 (8 / 2, P 0.94).

**Look 1 decision: drop complete SHOW.** Whole-system accuracy, the first priority, fell by 10 points
with 4 losses against 1 win. It raised CRAG truthfulness, which is already above the benchmark
median.

## Bug found: tool calls written as text when no tools are offered

The gold-pages drop from the old baseline to A could not come from the search change (gold mode is
handed the pages). Reading the changed answers showed that in gold mode, where Watson offers no
tools, minimax sometimes writes a tool call as plain text (`]<]minimax[>[<tool_call> ...`), and that
text became the answer. Share of gold-pages answers affected: 3/30 (old baseline), 2/30 (A), 4/30
(B), 12/200 (official run 2026-11-28). Every one is scored wrong.

Fix (harness): without tools, a system note says no tools are available; the reply is held until it
is checked, and a reply containing tool-call markup is discarded and asked again once. Measured in
run C: 0 of 30 gold-pages answers leaked markup (before: 2-4 of 30).

## Look 2: page images (run C, `20261130-193737`)

Settings: A + `CRB_PAGE_IMAGES=1` (top 2 page images in end to end, first 2 gold pages in gold mode;
minimax-m3.1-flash accepts images) + the markup fix. Adapter version `crb-1+default+bm25+k12+img`.

| Run | nDCG@10 | Gold pages | End to end | CRAG truth. | First token p50 / p90 | Spend |
|---|---|---|---|---|---|---|
| `20261130-193737` (C) | 58.4 | 63.3 | 63.3 | 43.3 | 4.5 / 9.9 s | $0.15 + $0.24 |

Paired, A -> C: gold pages +3.3 (1 / 0, P 0.64), end to end +0.0 (3 / 3, P 0.42), CRAG +15.0
(10 / 3, P 0.94). End to end by content type (correct / n), A -> C: Chart 5/9 -> 4/9,
Infographic 2/9 -> 3/9, Image 5/8 -> 6/8, Table 4/7 -> 4/7, Text 18/29 -> 18/29.

**Look 2 decision: drop page images, keep the markup fix.** Images gave no whole-system gain and no
clear gain on chart or infographic questions, and add about 0.4 s to the first token.

**Noise warning.** CRAG truthfulness rose 15 points from A to C although nothing on the CRAG path
changed (web mode has tools, so neither images nor the markup fix apply). With 30 and 60 questions,
swings of 10-15 points happen by chance. Looks on `tune-validation-small` can only detect large
effects; smaller ones need the full `tune-validation` set.

## Look 3: model swap to claude-haiku-5.5 (run D, `20261130-203042`)

Settings: kept configuration + `WATSON_LLM_MODEL=anthropic/claude-haiku-5.5`,
`WATSON_LLM_FALLBACK=minimax/minimax-m3.1-flash`, reasoning effort medium (unchanged). `proxy.jsonl`
shows every call went to haiku; no errors, no markup leaks.

| Run | nDCG@10 | Gold pages | End to end | CRAG truth. | First token p50 / p90 | Spend |
|---|---|---|---|---|---|---|
| `20261130-203042` (D) | 58.4 | 60.0 | 56.7 | 21.7 | 5.5 / 8.4 s | $0.15 + $0.22 |

Paired, C -> D: gold pages -3.3 (2 / 3, P 0.25), end to end -6.7 (1 / 3, P 0.09), CRAG -21.7
(4 / 11, P 0.02). Paired, A -> D: gold +0.0, end to end -6.7 (1 / 3), CRAG -6.7 (7 / 9).

**Look 3 decision: drop the model swap.** Haiku is worse on whole-system accuracy against both A and
C, and on CRAG against C; it matches the earlier held-out comparison noted in `docqa/llm.py`
(haiku 46/60 vs minimax 50/60).

All three planned looks are used. Spend on judged runs so far: about $2.00 (5 runs).

## Confirmation on the full tune-validation set (`20261130-205639`, tag `tuned-candidate-1`)

Kept configuration, 100 pharmaceuticals answer questions, 400 CRAG questions, 364 retrieval.
18 judge calls failed (HTTP 429 rate limits and HTTP 402: the OpenRouter account ran low on credit)
and are left out, so end to end has 86 scored answers. No markup leaks; 8 of 1,249 model calls went
to the fallback model.

| Axis | All (n) | The 30 / 60 small-sample questions | The 70 / 340 unseen questions |
|---|---|---|---|
| nDCG@10 | 58.4 (364) | | |
| Gold pages | 61.0 ± 7.7 (100) | 63.3 (30) | 60.0 (70) |
| End to end | 54.6 ± 9.2 (86) | 51.9 (27) | 55.9 (59) |
| CRAG truthfulness | 21.5 ± 7.0 (400) | 35.0 (60) | 19.1 (340) |

Speed: first token p50 4.5 s, p90 10.5 s. Spend $0.67 Watson + $0.86 judges.

**What the confirmation says.**

*   Retrieval gain is real: nDCG@10 49.4 -> 58.4 on all 364 questions.
*   Latency gain is real: first token p50 17.4 s -> 4.5 s.
*   The answer-accuracy gains seen on the small sample did not hold. End to end on the full set
    (54.6 ± 9.2) is level with the old small-sample baseline (56.7), and CRAG (21.5 ± 7.0) is
    level with the 2026-11-28 benchmark run (20.5). The higher small-sample numbers were mostly
    noise, as the CRAG swing in look 2 already suggested.
*   There is no full-set run of the old configuration, so the accuracy comparison above is against
    small-sample and benchmark numbers, not paired.

## Kept configuration after looks 1-3

`WATSON_SEARCH=bm25 WATSON_PREFETCH_K=12`, model minimax-m3.1-flash (fallback claude-haiku-5.5),
default answer style, no page images, plus the code fixes
(filler first, failure replies as "I don't know", strict index in the adapter, markup retry without
tools).

## Fix 1: chart reading at ingest (`20261130-235132`, branch `chart-vision`)

Kept configuration + `CRB_CHART_VISION=1` (adapter version `crb-1+default+bm25+k12+chart`): pages with a line of
3+ bare numbers, or a transcript under 250 characters, get their page image read by the vision model into a
(chart) chunk; gold mode adds that reading to its pages. Full tune-validation. Ingest: 442 pharmaceuticals pages
read, 0 errors, $0.34, 160 s (was 20 s). No judge failures this time (the base run had 18).

| Axis | Base `20261130-205639` | Chart run | Paired change (wins / losses, P new ahead) |
|---|---|---|---|
| nDCG@10 | 58.4 | 58.3 | |
| Gold pages | 61.0 | 56.0 | -5.0 (7 / 12, P 0.10) |
| End to end | 54.7 | 48.8 | -5.8 (6 / 11, P 0.09) |
| CRAG truthfulness | 21.5 | 23.2 | +1.8 (40 / 35, P 0.71) |

First token p50 4.2 s, p90 10.5 s. Spend $1.01 Watson + $0.92 judges.

By content type (paired questions, % correct base -> chart run):

| Group | Gold pages | End to end |
|---|---|---|
| Chart / infographic / image | 58 -> 61 (46) | 49 -> 58 (39) |
| Table | 83 -> 77 (15) | 86 -> 79 (14) |
| Text | 87 -> 83 (39) | 85 -> 77 (33) |

**Reading.** The gain lands where the fix aims: visual questions +9 end to end. The drop is on text and table
questions, and mostly on questions the fix cannot touch: in gold mode, text questions whose gold pages have no
chart reading fell 86 -> 81 (n 48) although their input differs only by one prompt line. Most losses are
full -> partial credit on long answers. This looks like run-to-run noise of the size seen in looks 1-3, but one
run cannot prove it. Decision pending.

**Fix 1 decision (2026-12-01, user): keep chart reading.** The gain is where the fix aims and demo-day PDFs need it;
the text/table drop is taken as noise. Kept configuration is now `WATSON_SEARCH=bm25 WATSON_PREFETCH_K=12` +
chart reading at ingest (`CRB_CHART_VISION=1`, the default), tag `tuned-candidate-2`. The new reference run for
later paired comparisons is `20261130-235132`.

## Fix 3: check each answer against its excerpts (offline replay, dropped)

`docqa/verify.py` asks the model whether the excerpts support the draft's main claim (SUPPORTED / PARTIAL /
UNSUPPORTED); a gated verdict would be sent as "I don't know." `bench/verify_replay.py` replays it on
`20261130-235132` using the judges' existing scores (no new judge calls). Excerpts are rebuilt by searching with the
question and the answer's own text (top 20), so passages Watson found with tool calls are included; a first
replay without the answer text refused correct answers whose evidence it had not rebuilt.

Pilot (15 per axis): minimax-m3.1-flash at reasoning effort low was the best checker (0 failures, p50 2.4 s);
reasoning off failed 8 of 45 and was slower; gemini-3.5-flash-lite refused correct pharma answers. A
300-token cap cut verdicts off (reasoning counts toward it): cap is 1200.

Full replay, minimax low ($0.18):

| Gate | Gold pages | End to end | CRAG truthfulness (343 checked) | Refused on CRAG (right / wrong) |
|---|---|---|---|---|
| UNSUPPORTED | 71.6 -> 71.6 | 68.2 -> 67.7 | 27.1 -> 28.9 | 67 (27 / 33) |
| UNSUPPORTED + PARTIAL | 71.6 -> 65.5 | 68.2 -> 53.1 | 27.1 -> 25.4 | 122 (59 / 53) |

(Scores are on the checked answers only; "I don't know" answers are left out.) Check latency p50 2.2 s, p90 3.9 s.

**Fix 3 decision: dropped.** The checker refuses almost as many right answers as wrong ones, so CRAG gains
about 1.6 points overall, while every answer waits 2.2 s more (first token p90 would go from 10.5 s to about
14 s, over the 10 s cap). The module and replay tool stay for a stronger checker later.

## Light benchmark check (`20261201-150148`, frozen packs, not used for tuning)

`tuned-candidate-2` on `samples/class-light.json` (made on the Pi: seed 11, 30 of 100 answer questions per ViDoRe
pack, 100 of 400 CRAG questions, all retrieval questions). Official judges. Cost $1.18 Watson (incl. $0.97 chart
reading at ingest) + $0.41 judges.

| Test | Official run 2026-11-28 (full sample) | Light run | Published median |
|---|---|---|---|
| nDCG@10 CS / HR | 56.5 / 46.3 | 64.5 / 50.1 | 70.9 / 53.3 |
| Gold pages CS / HR | 75 / 53 | 80.0 / 63.3 (± 14-16) | 86.0 / 71.1 |
| End to end CS / HR | 72 / 54 | 70.0 / 63.3 (± 16) | 82.8 / 63.5 |
| CRAG truthfulness | 20.5 | 28.0 (± 16.8) | -13.9 |

Above the median on 1 of 7 tests (CRAG, rank 1 of 9). HR end to end is level with the median.

**Latency: first token p50 9.2 s, p90 28.5 s**, against 4.2 / 10.5 s in the tuning runs. Calls per question did not
change (gold 1.0, e2e 1.6, CRAG 2.4), but each minimax call was about 3x slower (gold mode, one call per question:
p50 8.0 s against 2.5 s on 2026-11-30) and ingest vision calls 6x slower (p50 15.4 s against 2.4 s): the provider was
slow during this run. Ingest took 117 s (CS) and 556 s (HR).

## Retrieval round 2 (Mac, free): page aggregation, stop words, phrases (`bench/sweep_retrieval2.py`)

All 36 combinations of page score (best chunk / sum of best 2 / best 3), BM25 pool (50/100/200),
instruction-word stop words and adjacent-pair phrase matching, BM25 only, prefetch 12. Self-check: the current
setup reproduces pharmaceuticals nDCG@10 58.35. Result in `eval/tune/sweeps/retrieval2_20261201-1702.json`.

*   Nothing beats the current setup. Summing chunks: -5 to -10 nDCG on train (long pages win on volume).
    Phrases: -0.8, worse on 4/4 packs. Instruction stop words: +0.19 (below the 0.5 bar), pharma -0.4. Pool: no
    effect on nDCG. Free BM25 tuning is exhausted.

## LLM reranking, offline (`bench/rerank_offline.py`, no judges)

BM25 top 30 pages, 600 characters of each, minimax-m3.1-flash (reasoning low) returns the 10 best page numbers;
the rest keep BM25 order. 50 questions per train pack, 100 pharmaceuticals.

| Pack | BM25 | Reranked (minimax, 30 x 600) | gemini-3.5-flash-lite, reasoning off |
|---|---|---|---|
| energy | 13.50 | 27.51 | 22.51 |
| finance_en | 32.34 | 39.44 | 46.19 |
| industrial | 26.94 | 27.66 | 26.91 |
| physics | 15.39 | 19.01 | 19.04 |
| **pharmaceuticals (validation)** | **55.65** | **64.56** | **65.23** |
| train mean | 22.04 | 28.41 (4/4 better) | 28.66 (3/4 better) |

Cost per question: minimax about $0.0005, gemini about $0.0015. A smaller prompt (20 pages x 400 characters)
gained less (pharma +5.2). Latency: one request at a time (as crb sends them) p50 2.7 s, p90 6.8 s; 4-8 requests
in parallel queued at the provider (p50 7-16 s on 2026-12-01).

**Reading.** Reranking is the largest retrieval gain found so far (+6.4 train, +8.9 on the held-out pack). It
costs about 2.7 s per question, which in the answer path would push first token p90 past the 10 s cap.

## Pretrained retrieval and query rewrite, offline (branch retrieval-pretrained, 2026-12-01, no judges)

Same questions as the LLM rerank test (50 per train pack, 100 pharmaceuticals), nDCG@10. All three scripts reproduce
the BM25 reference (train mean 22.04, pharmaceuticals 55.65). Pretrained models are allowed in this project.

| Change | Train mean | Pharmaceuticals (validation) | Added latency per question | Details |
|---|---|---|---|---|
| BM25 (kept config) | 22.04 | 55.65 | - | |
| LLM rerank, minimax low (earlier) | 28.41 | **64.56** | ~2.7 s p50 (API) | section above |
| Cross-encoder bge-reranker-v2-m3, 30 pages x 1500 chars | **28.83** | 59.49 | 8.9 s p50 on Mac CPU (Pi ~3-5x slower) | `sweeps/rerank_ce_20261201-2031.md` |
| Cross-encoder ms-marco-MiniLM-L-6-v2, 1500 chars | 25.52 | 58.77 | ~0.8 s p50 (5-question smoke test) | same |
| BM25 + snowflake-arctic-embed-s, RRF weight 1 | 29.61 | 58.70 | 15 ms query; ingest ~11 chunks/s on CPU | `sweeps/embed_swap_20261201-1936.md` |
| BM25 + bge-base-en-v1.5, RRF weight 0.5 | 27.61 | 59.58 | 48 ms query; ingest ~2 chunks/s on CPU | same |
| Query rewrite (question + 3 minimax rewrites, fused) | 26.50 | 55.11 | 1.5 s p50 / 1.9 s p90 | `sweeps/rewrite_20261201-1826.md` |

*   The LLM reranker stays best on the held-out pack (+8.9). Every pretrained option gains 3-4 points there; train
    gains (+3.5 to +7.6) are larger than pharmaceuticals gains, so part of them may not generalize.
*   Dense fusion gains come from reordering pages BM25 already has: BM25 misses the gold page in its top 30 for only
    4 of 100 pharmaceuticals questions. Dense-only and fusion weight 2 lose on pharmaceuticals.
*   bge-reranker-v2-m3 is too slow for the Pi (~27-45 s per question estimated) and needs ~1 GB RAM.
*   Query rewrite helps train (4/4 packs) but not pharmaceuticals; it costs a second LLM call before prefetch.
*   Harness features built, default off: `WATSON_QUERY_REWRITE=1`, `WATSON_FORCE_SEARCH=off|weak|always` (answer
    quality unmeasured). Caveat: in crb packs one page = one file, so the `weak` rule (top 4 hits from 3+ files)
    fires on nearly every question there; it is meant for multi-page documents.
*   Candidate next combination (untested): BM25 + arctic-embed-s fusion as the first stage, then MiniLM or LLM rerank.

### Stacks: fusion first, then rerank (`bench/stack_offline.py`, `sweeps/stack_20261201-2234.md`)

BM25 + snowflake-arctic-embed-s (RRF weight 1), top 30 pages, then (A) minimax low picks 10 from 600-character
excerpts or (B) ms-marco-MiniLM-L-6-v2 on CPU over 1500 characters. Same questions as above.

| System | Train mean | Pharmaceuticals |
|---|---|---|
| BM25 | 22.04 | 55.65 |
| Fusion only | 29.62 | 58.70 |
| LLM rerank on BM25 (earlier) | 28.41 | 64.56 |
| **A: fusion + LLM rerank** | **34.24** | **67.65** |
| B: fusion + MiniLM | 28.70 | 59.39 |

*   A is best on both: +12.2 train and +12.0 pharmaceuticals over BM25, +3.1 pharmaceuticals over LLM rerank on BM25.
    Cost $0.127 for 300 questions (~$0.0004 each).
*   B adds nothing over fusion alone (train -0.9, pharmaceuticals +0.7) and costs ~0.9 s CPU per question: drop MiniLM.
*   The LLM latency in this run (p50 35 s) is not real: the timer ran while the event loop was blocked by the
    synchronous cross-encoder work of other questions. The earlier sequential measurement (p50 2.7 s, p90 6.8 s)
    still stands, so A has the same latency problem as LLM rerank on BM25.

## Stack A wired (`bench/stack_wired_check.py`, `sweeps/stack_wired_20261202-0026.md`, 2026-12-02)

Stack A (BM25 + snowflake-arctic-embed-s fusion, then LLM rerank of the top 30) is now in Watson's code:
`docqa/embed.py` (ONNX backend, query prefix), `docqa/store.py` (vector pool, optional file-level fusion),
`docqa/rerank.py` (`WATSON_RERANK=llm`, default off), the harness prefetch and the crb adapter's `/retrieve`.
The check calls `crb_adapter.do_retrieve` itself on the arctic indexes, same questions as `stack_offline.py`.

| System | Train mean | Pharmaceuticals | Offline (train / pharma) | Gap | Bar |
|---|---|---|---|---|---|
| BM25 | 22.04 | 55.65 | 22.04 / 55.65 | 0.00 | 0.1 |
| Fusion | 29.39 | 58.80 | 29.62 / 58.70 | 0.23 | 0.5 |
| Fusion + LLM rerank | 35.38 | 66.88 | 34.24 / 67.65 | 1.14 | 1.5 |

*   Pass. The rerank gap is LLM noise (train +1.1, pharmaceuticals -0.8); 300 calls, $0.165, 3 replies without
    usable numbers (search order kept).
*   Chunk-level fusion with one hit per file reproduces the offline page-level fusion within 0.5 (see the sweep file
    for both levels), so it is the default; `store.search(fuse="file")` / `CRB_FUSE=file` reproduce it to 0.1 per pack.
*   ONNX embedder vs sentence-transformers: minimum cosine 1.000000 on 100 real chunks. Mac CPU ingest 16.7
    chunks/s (Model2Vec: thousands/s); query 4 ms; 262 MB RSS.
*   Latency, concurrency 1, 30 pharmaceuticals questions: rerank call p50 1.58 s, p90 4.51 s, max 4.85 s. With the
    4 s default timeout 3 of 30 calls (10%) would fall back to the search order, so expect about 10% of the
    rerank gain to be lost; raise `WATSON_RERANK_TIMEOUT` if the demo network is slower or the answer can wait.
*   Voice path: the rerank delays the first spoken answer sentence by the call time (1.7-2.5 s on 5 questions; mean
    first_say 4.4 s -> 5.7 s); the filler is spoken before it.

## Stack A judged on the Pi (run 20261203-083248, crb main a4ba400, tune-validation)

Adapter `crb-1+default+hybrid+k12+arctic-s-int8-256+llm30+vecall+chart`: BM25 + arctic-embed-s int8 (256 tokens)
fusion over all vectors, LLM rerank of 30 (4 s timeout), prefetch 12, chart reading. CRAG per-question corpora keyword-only.
Base = tuned-candidate-2 run 20261130-235132.

| Axis | Base | Stack A | Note |
|---|---|---|---|
| nDCG@10 pharmaceuticals | 58.3 | **68.1** | +9.8, no judge involved |
| Gold pages % correct | 56.0 ± 8.5 | 61.0 ± 8.5 | +5.0 (11 wins / 6 losses, P 0.87) |
| End to end % correct | 47.0 ± 8.5 | 52.0 ± 8.5 | +5.0 (10 wins / 5 losses, P 0.88) |
| CRAG truthfulness | 23.2 ± 7.0 | 24.5 ± 7.0 | +1.2, within noise |
| First token p50 / p90 | 4.2 / 10.5 s | 6.1 / 13.9 s | p90 over the 10 s cap |
| System cost | $1.01 | $1.59 | |

*   Retrieval gain holds on the Pi (+9.8 nDCG). Pharmaceuticals ingest 1470 s; adapter RSS max 536 MB.
*   Judging: 154 gpt-5.2 judge calls first failed with HTTP 402 (no max_tokens, so OpenRouter reserved the full
    output per call against a ~$4 balance). Fully rejudged with crb 4babbc2 (PR #10 caps max_tokens): 946 judgments,
    judges $0.92 in total. The partial scores (75 / 72) were far too high.
*   Gold mode gets the gold pages, so stack A cannot change it; its +5.0 is judge/LLM noise. The end-to-end +5.0 is
    the same size, so it is not shown to be real. The only proven gain is retrieval (+9.8 nDCG).
*   Latency: the rerank call adds ~2 s to first token; p90 13.9 s breaks the 10 s cap. LLM wait is 85% of answer time.

## Stack B judged on the Pi (run 20261203-112356, crb 4babbc2, tune-validation)

Adapter `crb-1+default+hybrid+k12+arctic-s-int8-256+llm20x400ret+vecall+chart`: int8 arctic fusion everywhere; the
rerank (gemini-3.5-flash-lite, reasoning off, 20 x 400) only in /retrieve; answers and CRAG do not rerank.

| Axis | Kept config 20261130-235132 | Stack A 20261203-083248 | Stack B |
|---|---|---|---|
| nDCG@10 pharmaceuticals | 58.3 | 68.1 | 65.5 |
| Gold pages % correct | 56.0 | 61.0 | 69.0 |
| End to end % correct | 47.0 | 52.0 | 50.0 |
| CRAG truthfulness | 23.2 | 24.5 | 23.2 |
| First token p50 / p90 | 4.2 / 10.5 s | 6.1 / 13.9 s | 4.8 / 11.5 s |
| System cost | $1.01 | $1.59 | $1.46 |

*   Gold mode is handed the gold pages and none of these changes touch it, yet it moved 56 -> 61 -> 69 (B vs kept
    +13.0, 17 wins / 4 losses). That is the run-to-run noise of the answer model and judge: differences of 5-10
    points at n = 100 are not evidence. End to end (47 / 52 / 50) and CRAG show no real change.
*   Retrieval is the solid result: +7.2 nDCG over the kept config (the smaller rerank gives up 2.6 against stack A).
*   Latency: dropping the answer-path rerank brought first token back near the kept config, but p90 11.5 s is still
    over the 10 s cap (the kept config's 10.5 s already was). Calls per question match the kept config (e2e 2.01 vs
    1.98); per-call minimax time was higher in this run, so the remaining gap is provider speed.

## OFFICIAL run: stack B on the class sample (run 20261203-132305, crb 4babbc2, class-v1, 1333 questions)

Frozen test set: looked at once, not to be tuned on. Copy in ~/crb-runs/202521746/. The report no longer shows a
median, so medians below are computed from `results.json` -> `published` (all published rows; "comparable" = the
rows crb ranks as fitting a Pi 4 4 GB).

| Test | You | Median all published (n) | vs median | Rank comparable | Rank all |
|---|---|---|---|---|---|
| L1 retrieval CS nDCG@10 | 61.6 | 70.9 (21) | -9.3 | 7 of 9 | 20 of 22 |
| L1 retrieval HR nDCG@10 | 51.0 | 53.3 (21) | -2.3 | 3 of 9 | 16 of 22 |
| L2 gold CS % | 73.0 ± 6.2 | 86.0 (3) | -13.0 | 4 of 4 | 4 of 4 |
| L2 gold HR % | 60.0 ± 8.3 | 71.1 (3) | -11.1 | 4 of 4 | 4 of 4 |
| L3 e2e CS % | 72.0 ± 6.6 | 82.8 (8) | -10.8 | none comparable | 9 of 9 |
| L3 e2e HR % | 50.0 ± 8.3 | 63.5 (8) | -13.5 | none comparable | 9 of 9 |
| L4 CRAG truthfulness | 21.8 ± 6.9 | -14.0 (8) | +35.7 | 1 of 9 | 1 of 9 |

Above the all-published median on 1 of 7 (CRAG), as in the 2026-12-01 light run (tuned-candidate-2).
First token p50 4.3 s / p90 11.5 s; system $2.49, judges $1.48; ingest CS 1236 s, HR 1504 s; adapter RSS max 545 MB.

*   Retrieval did not transfer: on the same full retrieval sets, tuned-candidate-2 (BM25 only, light run
    20261201-150148) scored CS 64.5 / HR 50.1; stack B scores CS 61.6 (-2.9) / HR 51.0 (+0.9). The +7.2 nDCG on
    pharmaceuticals (tuning) does not show on the benchmark packs.
*   Gold and e2e sit 11-14 points under the medians; those are answer-model limits (gold pages are given in L2).

## Answer-side fixes 1-5, Mac replay (branch answer-fixes, 2026-12-03, tune-validation, no Pi)

Ideas came from reading the official run's judge notes (frozen test set: read for failure types only, nothing tuned
on it). There, 50 of 67 gold-page misses were "Partially Correct" (points left out) and several HR misses were
chart numbers. Each idea was tested on pharmaceuticals / CRAG split 0 with `bench/answer_replay.py`. That script
re-answers in-process through the adapter's own `answer_stream` with crb's own request builders and judges
(gpt-5.2; gpt-3.5 + llama-70b for CRAG). It compares against a **Mac replay of stack B** on the same questions
(`bench/replay_compare.py`); the Pi run differs too much from run to run to serve as the baseline. Index:
`~/crb-tune-index/arctic-s-int8-256-charts` (the chart db re-embedded with arctic-s-int8-256, same as stack B on the Pi).
Spend $2.22 in total (Watson + judges + chart re-reads).

**Noise floor:** the same config, Pi run vs Mac replay, flips 7 of 60 gold questions (3 up, 4 down).

| # | Variant (env) | Axis, n | Base -> variant | Wins / losses | P better | Latency p90 |
|---|---|---|---|---|---|---|
| 1 | `WATSON_ANSWER_STYLE=all_points` | gold 60 | 61.7 -> 56.7 | 2 / 5 | 0.09 | 8.2 -> 10.1 s |
| 2 | `WATSON_LLM_MODEL=google/gemini-3.7-flash` | gold 60 | 61.7 -> 60.0 | 6 / 7 | 0.34 | 8.2 -> 11.4 s |
| 3 | `WATSON_CHART_PROMPT=v2` (28 chart pages re-read) | gold 60 | 61.7 -> 55.0 | 3 / 7 | 0.07 | 8.2 -> 6.1 s |
| 4 | `WATSON_RERANK_SCOPE=all WATSON_PREFETCH_K=6` | e2e 60 | 53.3 -> 50.0 | 4 / 6 | 0.21 | 16.6 -> 14.9 s |
| 5 | `WATSON_CALC_CAUTION=1`, post-processing + aggregation | CRAG 62 | 14.5 -> 4.8 | 1 / 6 | 0.01 | 15.0 -> 14.7 s |
| 5 | `WATSON_CALC_CAUTION=1`, simple + comparison | CRAG 40 | 22.5 -> 30.0 | 4 / 1 | 0.78 | 11.6 -> 13.4 s |

*   **None kept.** No variant beats stack B outside the noise floor. Defaults are unchanged; all five stay opt-in.
*   1: asking for every point did not recover the missing points; it repeats look 1 (complete_show) at n = 60.
*   2: gemini-3.7-flash is level on accuracy, costs about 7x minimax per token, and doubles first-token p50 (4.2 -> 8.1 s).
*   3: **one real reading bug, confirmed and fixed in the reading.** On a stacked bar chart (FAERS, OSE 2018 p9)
    the v1 reading dropped the printed bar totals (782,098 for 2011) and wrote exact-looking invented segment
    values (Expedited 487,973). v2 keeps every printed total exactly and marks segment estimates `~490,000`.
    On gold answers it made no measurable difference: on the 17 questions with re-read chart pages the result
    was 0 wins / 2 losses, and both losses were about left-out points, not numbers. One pharma "miss"
    (pharma-313) is a wrong reference: the chart gives 3179 - 2008 = 1171; the reference says 1,109.
    Worth taking at the next re-ingest as a correctness fix (it costs nothing extra), but no score gain is claimed.
*   4: an answer-path rerank down to 6 excerpts did not help the end-to-end score.
*   5: the rule did not make the model refuse more (I don't know: 10 -> 10 on hard qtypes). Wrong answers stayed
    wrong; the drop on hard qtypes is mostly judge and run noise.
*   Replay note: parallel replays that shared crb's judge cache, with about $5 of account credit left, got HTTP 402
    on judge calls. Each replay now has its own judge cache, and the refill ran at concurrency 1.

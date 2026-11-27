# Equation questions (15, over the 20 held-out arXiv papers)

Questions about equations in real papers: "what is the formula for X" (6), "what does symbol Y stand for" (4),
"what is the exponent / condition / index in equation N" (5). Spoken wording, no LaTeX in the question.
`questions.jsonl` fields: `id, question, answer (LaTeX + a plain sentence), accept[], sources[{file, where}], type: "math", kind`.

## How it was built

1. `pick_pages.py --seed 7`: math-heavy pages found by `docqa.ingest.pdf_math_share`, shuffled with the seed, at most
   2 per paper; the first 22 are saved as images.
2. The questions and gold answers were written by hand from those page images (the 15 pages with a clear displayed
   equation), so the answers come from the page and not from Watson's own transcription.
3. Checked against the page by the person who wrote them, and by `check_gold.py` (a second model reads the page image):
   14 of 15 CORRECT; its one WRONG (m11) contradicts itself, the formula it quotes is the one in the answer.

The PDFs and the databases are not in git. `accept` strings are only the strict scorer (`docqa.run_eval`), which
trips over notation variants (`S_O` vs `S^O`); the judged score (`bench/judge.py`, by meaning) is the main one.

## Result (2026-11-27, one run each, minimax-m3.1-flash, 15 questions)

| | (a) current ingest, text only | (b) with math-page captions |
|---|---|---|
| judged correct (bench/judge.py) | 15 / 15 | 13 / 15 (1 partial, 1 wrong) |
| strict `accept` strings | 11 / 15 | 13 / 15 |
| answer cites the gold page | 13 / 15 | 11 / 15 |
| gold page in the top 8 of the question's own search | 6 / 15 | 6 / 15 (never through the math chunk) |
| answer cost, 15 questions | $0.026 | $0.022 |
| median total time per answer | 8.4 s | 9.1 s |

Ingest of the 20 papers (675 pages) on the Mac: text phase 10.5 s without math detection, 20.4 s with it (125 pages
flagged, 18.5%, rendered); vision phase 125 pages at concurrency 16 about 35 s. Captions cost $0.0023 per page,
so about $0.29 for the 125 pages. In this run the account ran out of credit (HTTP 402) after 84 captions; the 6 pages
holding the questions were captioned afterwards, so (b) has 90 of the 125 math pages captioned and the other 35 pages
have only their normal text.

Reading: on these papers the text layer already holds the formulas well enough for the model (SHOW comes back as valid LaTeX
in both), so the 15 questions do not separate (a) from (b); the 2-question differences in either direction are
single-run noise (the two (b) misses are the model not opening the right page, m09 and m12). The math chunk never reached
the top 8 of the question's own search; it is only found through the model's later searches. Equations whose text layer is
broken (scans, equations drawn as images, Word equations in a pdf) are where the caption should matter, and nothing here tests that.

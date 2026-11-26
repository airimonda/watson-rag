# Held-out retrieval questions (real papers, never tune on these)

60 spoken-style questions over 20 recent arXiv papers (4 each from cs.CL, q-bio, econ, physics,
stat), written by an LLM from random passages. Purpose: pick between search designs (keyword
vs embeddings vs fusion) on documents and questions we did not write the corpus for. It was
used once, for the fusion choice recorded in `RESULTS.md`/the plan page. **Never use it to tune
a parameter, a stop-word list, a prompt or a model afterwards**; if retrieval needs tuning, build
a new held-out set from fresh documents and keep this one as a regression check only.

## How it was built (`bench/make_heldout.py`)

1. Download the newest arXiv PDFs of five categories with the arXiv API (3 s between requests,
   PDFs under 9 MB), put them in one folder.
2. `python -m docqa.ingest <folder> --db <docs.sqlite> --no-vision` (text only).
3. `python bench/make_heldout.py --db <docs.sqlite> --out eval/heldout/questions.jsonl --seed 7`:
   random text chunks (seeded), skipping the first two chunks of every paper (front matter),
   reference lists, tables, chunks under 400 characters, and more than 4 per paper. For each, one
   LLM call (`google/gemini-3.5-flash-lite`) writes a question using different words than the
   passage, a short answer and 1 to 3 `accept` strings.
4. Mechanical checks, failures resampled: every `accept` string occurs verbatim in the chunk; the
   `accept` strings are distinctive (together in at most 3 chunks of the db, so "answer chunk in
   top 8" cannot be passed by a common word); the question shares no run of 3 content words with
   the passage or the paper title; it does not say "paper", "document", "passage", "et al" or name a researcher ("X's team").

## Fields

`id, question, answer, accept[], sources[{file, where}], chunk_id, type: "heldout"`.
`chunk_id` is only valid for the db built from the same PDFs (the PDFs and the db are not in git).
Score with `bench/fusion_compare.py` (answer chunk in top 8 = all `accept` strings in the top-8
text; right file in top 3).

## Result (used once, 2026-11-26)

Answer chunk in top 8 / right file in top 3, 60 questions: bm25 25 / 48, rrf 25 / 51, quota 25 / 48,
gated 25 / 51. The answer-chunk metric is a four-way tie; rrf was chosen on file-in-top-3 (and on
18/18 vs 8/18 on natural questions in an earlier check). Per-question wins/losses vs bm25 are
+5/-5 for rrf, so the variants find different chunks, but none finds more of them.

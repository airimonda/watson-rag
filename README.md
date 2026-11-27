# watson-rag

Watson Document QA.

A voice assistant for a Raspberry Pi 4B (4 GB) that answers questions about an unseen zip of
documents (pdf, scanned pdf, docx, pptx, xlsx, csv, md, txt, html, json, images), and uses the
web when the documents are not enough. Everything runs on the Pi except the language model
(OpenRouter). The full answer is shown on a screen; short answers are spoken in full, long ones
as a one-sentence gist.

Built for an AI 231 machine exercise. It started inside the ME3 full-duplex voice agent
(`airimonda/me3-full-duplex`) and was moved here because it does not use that code.

## How it works

1. **Ingest** (`docqa/ingest.py`): unzip, parse (MarkItDown for docx/pptx/html, PyMuPDF for pdf,
   python-calamine for xlsx, csv/md/txt/json directly), chunk to ~1,600 characters with
   `file › document title › heading` in front of every chunk, load spreadsheets as real SQL
   tables with a searchable card listing column values, index chunks in SQLite FTS5 and embed
   them with Model2Vec `potion-base-8M`. Images, figures and scanned pages are captioned by a
   cloud vision model. Everything goes into one file: `data/<collection>/docs.sqlite`.
2. **Search** (`docqa/store.py`): keyword (BM25, top 50) and meaning (vectors, top 20) merged
   by reciprocal rank fusion, at most 3 chunks per file, top 8.
3. **Answer** (`docqa/harness.py`, `docqa/llm.py`): our own agent loop. Pre-search with the
   question, then stream `minimax/minimax-m3.1-flash` (reasoning effort medium; fallback
   `anthropic/claude-haiku-5.5`) with three tools: `search_docs`, read-only `sql` and `web`.
   At most 4 model calls or 30 s. The reply has a SAY part (spoken) and a SHOW part (screen).
4. **Pilot** (`docqa/server.py`, `docqa/ui/pilot.html`, `docqa/speak.py`): a FastAPI page to
   ask typed questions, upload a zip, see citations and timings, and rate answers; Piper speaks
   on the Pi speaker.

The full explanation, measurements and decisions are in `docs/plan_docqa.html`
(also published as a private claude.ai artifact).

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -r docqa/requirements.txt
.venv/bin/python -m docqa.fetch_models                 # embedding model into models/
export OPENROUTER_API_KEY=...                          # or put it in ~/me3/.env
.venv/bin/python -m docqa.ingest my_docs.zip --db data/mydocs/docs.sqlite
.venv/bin/python -m docqa.ask --db data/mydocs/docs.sqlite "What was the budget for 2026?"
.venv/bin/python -m docqa.server --data data --port 8301   # pilot page on 127.0.0.1:8301
```

On the Pi the server runs as a systemd user service (`deploy/pi/watson-pilot.service`) bound
to 127.0.0.1; open it from a laptop through a tunnel:

```bash
ssh -N -L 8301:localhost:8301 <user>@<pi-address>   # then open http://localhost:8301
```

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `WATSON_LLM_MODEL` | `minimax/minimax-m3.1-flash` | answer model |
| `WATSON_LLM_FALLBACK` | `anthropic/claude-haiku-5.5` | used after 3 failures |
| `WATSON_REASONING_EFFORT` | `medium` | `off` sends reasoning-off |
| `WATSON_VISION_MODEL` | `google/gemini-3.5-flash-lite` | image captions |
| `WATSON_EMBED_MODEL` | `models/potion-base-8M` if present | embedding model |
| `WATSON_SEARCH` | hybrid | `bm25` = keyword only |
| `WATSON_PIPER_VOICE` | `~/docqa-bench/voices/en_US-lessac-medium.onnx` | Piper voice |

## Tests and evaluation

```bash
for t in store vectors ingest harness server; do python tests/test_docqa_$t.py; done
```

- `eval/` — test sets: a 25-file fictional company with 60 questions (`make_corpus.py`), a
  480-file per-type scale corpus (`scale/`), and a held-out set of 60 natural questions over
  20 real arXiv papers (`heldout/`, never used for tuning).
- `bench/` — measurement scripts: LLM judge, paraphrase and answer-chunk recall, latency
  breakdown, Pi speech benchmarks.
- `results/` — recorded measurements.

Current results (Nov 2026): 50/60 correct on the held-out papers (judged by meaning), first
spoken sentence after 3.8 s median, ~1 GB / 480 files ingested on the Pi in 10 minutes for
$0.37 of captions.

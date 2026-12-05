# watson-rag

**Watson** is a voice assistant that answers spoken questions about a zip of documents it has never
seen. It runs on a Raspberry Pi 4B (4 GB). It reads pdf (including scans), docx, pptx, xlsx, csv,
md, txt, html, json, images, old and OpenDocument Office formats, and nested zips. It answers out
loud and shows the full answer with sources on a screen. It uses the web only when the documents
are not enough, and it can write a filled-in copy of a spreadsheet.

Everything runs on the Pi except two cloud model calls through OpenRouter: the model that writes
the answer and the vision model that describes pictures.

Built for an AI 231 machine exercise. It started inside the ME3 full-duplex voice agent
(`airimonda/me3-full-duplex`) and moved here because it does not use that code.

## Architecture

```mermaid
flowchart LR
    Q["Question<br/>(voice or typed)"] --> H
    subgraph Pi["Raspberry Pi"]
        Z["zip upload"] --> I["Ingest<br/>parse · chunk · tables · embed"]
        I --> DB[("docs.sqlite<br/>chunks · FTS · vectors · SQL tables")]
        H["Agent loop"] -->|search_docs| DB
        H -->|sql| DB
        H -->|fill_sheet| X["filled .xlsx copy"]
        H -->|SAY| TTS["Piper"] --> SPK["speaker"]
        H -->|SHOW| SCR["screen"]
    end
    I <-->|pictures, diagrams, math| V["Vision model"]
    H <-->|stream + tool calls| L["Answer model"]
    H <-->|outside facts| W["Web search"]
```

Two paths:

1. **Loading a zip** (`docqa/ingest.py`). Every file is read into one SQLite file per collection:
   - Text is split at headings into ~1,600-character chunks that carry `file › title › heading`.
   - Chunks are indexed for keyword search (FTS5) and embedded with Model2Vec `potion-base-8M`.
   - Spreadsheets, CSVs, tables inside documents and repeated `Key: value` records become real SQL
     tables, each with a searchable "table card".
   - Workbooks saved without formula results are recalculated with LibreOffice first.
   - Scans, pictures, diagram pages and math pages are described by the vision model in a second
     phase. Questions can be asked while that runs.
2. **Answering** (`docqa/harness.py`). Watson's own agent loop:
   - The question is searched first (keyword + vector, fused by rank).
   - The cloud model gets the top 8 excerpts, the table list and today's date. Most answers need
     one call. Otherwise one round of tools: `search_docs`, read-only `sql`, `web`, `fill_sheet`, and
     `delegate_task` for jobs such as a website, which a background agent builds and publishes on GitHub Pages.
   - Limits: at most 4 calls or 30 s.
   - The reply streams in two parts. SAY is spoken by Piper sentence by sentence while the model
     is still writing. SHOW is markdown with citations for the screen.

Voice in: USB mic, Silero VAD, Whisper tiny.en. No wake word; barge-in with "Watson, ..." or "stop".

| Part | Choice |
|---|---|
| Answer model | `deepseek/deepseek-v4.1-flash`, reasoning medium; fallback `anthropic/claude-haiku-5.5` |
| Vision model | `google/gemini-3.5-flash-lite` |
| Search | SQLite FTS5 BM25 + `potion-base-8M` vectors, reciprocal rank fusion, top 8, max 3 per file |
| Speech | Silero VAD + whisper.cpp tiny.en in; Piper `en_US-joe-medium` out |
| Server | FastAPI, one page, server-sent events |

**Typical figures:**
- First spoken sentence about 3-4 s after the question.
- About $0.001 per answer.
- About 10 minutes and $0.37 to load ~1 GB / 480 files.

## Documentation

| Page | Covers |
|---|---|
| [docs/architecture.md](docs/architecture.md) | the whole system: parts, data model, both paths, design decisions, limits |
| [docs/ingest.md](docs/ingest.md) | every file type, chunks, tables, formulas and LibreOffice, records, vision prompts, equations |
| [docs/answering.md](docs/answering.md) | the agent loop, search, tools (incl. fill_sheet), prompt rules, streaming, model client |
| [docs/agent_jobs.md](docs/agent_jobs.md) | jobs handed to a background agent; websites published on GitHub Pages |
| [docs/voice.md](docs/voice.md) | microphone path, wake word, barge-in, echo, Whisper prompt, timings |
| [docs/screen.md](docs/screen.md) | the demo screen and how to use it |
| [docs/operations.md](docs/operations.md) | install, systemd service, settings, HTTP API, logs, troubleshooting |
| [docs/evaluation.md](docs/evaluation.md) | tests, question sets, results |

The earlier design notes and measurements are in `docs/plan_docqa.html`.

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -r docqa/requirements.txt
.venv/bin/python -m docqa.fetch_models                 # embedding model into models/
export OPENROUTER_API_KEY=...                          # or put it in ~/me3/.env
.venv/bin/python -m docqa.ingest my_docs.zip --db data/mydocs/docs.sqlite
.venv/bin/python -m docqa.ask --db data/mydocs/docs.sqlite "What was the budget for 2026?"
.venv/bin/python -m docqa.server --data data --port 8301   # the screen on 127.0.0.1:8301 (--voice for the mic)
```

For old Office and OpenDocument files and for workbooks with uncalculated formulas, install
LibreOffice (`libreoffice-calc-nogui libreoffice-writer-nogui libreoffice-impress-nogui` on
Debian). On the Pi the server runs as a systemd user service; see
[docs/operations.md](docs/operations.md).

## Tests

```bash
for t in store vectors ingest harness server voice spoken fill; do python tests/test_docqa_$t.py; done
```

Question sets and results are in [docs/evaluation.md](docs/evaluation.md).

On the ME4 demo zip (Pi, DeepSeek):
- 19/19 on the tuning set and 20/20 on a held-out set written independently.
- 26/26 on demo-day edge cases: fill-in, what-if, dates, contradictions between documents, small
  talk, follow-ups.
- 6/6 on planted instructions.

## Class RAG benchmark (crb)

`bench/crb_adapter.py` runs Watson as a system under test for the class benchmark
([airimonda/me4-rag-bench](https://github.com/airimonda/me4-rag-bench), contract in its
`docs/ADAPTER.md`). It uses Watson's own ingest, hybrid search and agent loop:

| crb call | What Watson does |
|---|---|
| `/ingest` | `docqa.ingest.run` over the pack's `<page_id>.md` files, no vision, into `data/crb/<collection>/docs.sqlite` |
| `/retrieve` | `docqa.store.search`, one chunk per page, returns page ids |
| `/answer` e2e | `harness.answer` on the collection (tools `search_docs`, `sql`) |
| `/answer` gold | `harness.answer` with the given pages as the excerpts, no tools, one model call |
| `/answer` web | the 5 HTML pages go into a throwaway db, then as e2e |

Benchmark-only choices: the `web` tool is off (crb forbids the internet), the answer sent is
the SHOW text without `[file p.N]` brackets (page ids go in `cited`), and "That is not in the
documents." is sent as "I don't know." (CRAG scores that as missing, not wrong).

On the Pi, in tmux:

```bash
cd ~/watson-rag && .venv/bin/python bench/crb_adapter.py --port 8000
# then, on the Pi:  crb check      from the laptop:  crb remote <user>@<pi> --smoke --student <id>
```

Model calls go through crb's token proxy (`CRB_LLM_BASE`, default `http://127.0.0.1:8790/v1`)
so cost is measured. `CRB_PAGE_IMAGES=1` also attaches the top 2 page images (needs a
vision-capable model). Model and reasoning effort follow `WATSON_LLM_MODEL` and
`WATSON_REASONING_EFFORT` as usual.

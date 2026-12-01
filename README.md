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
   cloud vision model. Pages with a lot of mathematics are rendered too and transcribed as
   LaTeX (see Equations below). Everything goes into one file: `data/<collection>/docs.sqlite`.
2. **Search** (`docqa/store.py`): keyword (BM25, top 50) and meaning (vectors, top 20) merged
   by reciprocal rank fusion, at most 3 chunks per file, top 8.
3. **Answer** (`docqa/harness.py`, `docqa/llm.py`): our own agent loop. Pre-search with the
   question, then stream `minimax/minimax-m3.1-flash` (reasoning effort medium; fallback
   `anthropic/claude-haiku-5.5`) with three tools: `search_docs`, read-only `sql` and `web`.
   At most 4 model calls or 30 s. The reply has a SAY part (spoken) and a SHOW part (screen).
4. **Server and screen** (`docqa/server.py`, `docqa/ui/display.html`, `docqa/speak.py`): a FastAPI
   server with one web page, the demo screen (see "Using the screen"). It shows every turn, typed
   or spoken, with sources; you can upload a zip and type a question from it. Piper speaks on the
   Pi speaker. Every turn is logged to `data/pilot_log.jsonl`.

The full explanation, measurements and decisions are in `docs/plan_docqa.html`
(also published as a private claude.ai artifact).

## Equations

- **PDF**: a page is math-heavy when at least 3% of its characters are set in a math font (CMMI,
  CMSY, CMEX, Latin Modern Math, newtx, STIX, Cambria Math, Symbol, ...) or are math symbols and
  Greek letters, and at least two lines are mostly math (`ingest.pdf_math_share`). Those pages
  (at most 30 per file, and `--max-images` still applies) go to the vision model with a MATH
  prompt: every displayed and important inline equation as LaTeX with its equation number, then
  what each symbol means. The result is a searchable chunk of kind `math` labelled `file p.N`,
  next to the page's normal text. The count and cost are in the progress events (`math_pages`,
  `math_cost_usd`).
- **docx / html**: equations are lifted out before MarkItDown reads the file and put back as
  `$...$` / `$$...$$` (`docqa/mathconv.py`): Word OMML and html MathML (or KaTeX annotations) are
  converted to LaTeX. md and txt pass through as written.
- **Answers**: SHOW writes formulas as LaTeX; the page typesets them with KaTeX, vendored in
  `docqa/ui/katex/` (no network). SAY never holds symbols: it speaks formulas in words, and
  `docqa/spoken.py` turns anything that slipped through (LaTeX, Unicode symbols, `x^2`, `a = b`)
  into words just before Piper reads it.

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -r docqa/requirements.txt
.venv/bin/python -m docqa.fetch_models                 # embedding model into models/
export OPENROUTER_API_KEY=...                          # or put it in ~/me3/.env
.venv/bin/python -m docqa.ingest my_docs.zip --db data/mydocs/docs.sqlite
.venv/bin/python -m docqa.ask --db data/mydocs/docs.sqlite "What was the budget for 2026?"
.venv/bin/python -m docqa.server --data data --port 8301   # the screen on 127.0.0.1:8301
```

On the Pi the server runs as a systemd user service (`deploy/pi/watson-pilot.service`) bound
to 127.0.0.1; open it from a laptop through a tunnel:

```bash
ssh -N -L 8301:localhost:8301 <user>@<pi-address>   # then open http://localhost:8301
```

## Spoken questions

`python -m docqa.server --voice` (the systemd unit passes it) adds a microphone front end in the same
process (`docqa/voice.py`): USB mic -> Silero VAD -> Whisper tiny.en (whisper.cpp) -> the normal answer
path. The page has a **Listening** switch and shows what state it is in (listening, hearing,
transcribing, ignored) and what it heard; a question asked by voice shows up as a normal turn.

- Say **"Watson, how heavy is the parcel?"**. Questions must start with the wake word (Whisper's
  spellings "What's on," / "What'sen" are accepted too). Up to 8 s after Watson finishes speaking a
  follow-up needs no wake word. Other speech is ignored (shown as "ignored: ...").
- **Barge-in**: while Watson answers or speaks, "Watson, <new question>" replaces the answer, and
  "Watson, stop", or just stop / wait / cancel / never mind / that's enough, silences it.
- Whisper gets a short prompt built from the selected collection (document titles and its frequent
  capitalised terms) so names come out right; each prompt character costs ~1.3 ms on a Pi 4B.
- No echo cancellation: Watson's own voice is ignored because it does not start with the wake word.
  PipeWire's WebRTC echo cancel is an option if the speaker is loud next to the mic (module
  `libpipewire-module-echo-cancel` with `monitor.mode = true`); it costs ~10% of a core and cut
  the mic level ten-fold in our test, so it is off.
- Test without a person: `POST /api/voice/wav` plays a WAV through the same path in real time;
  `python bench/voice_wav_test.py` runs the three clips in `tests/voice_wavs/` (question, follow-up,
  stop) and prints speech end -> transcript / first SAY / first audio. Every voice turn also logs
  Whisper ms, `audio_ctx`, the transcript and those timings in `pilot_log.jsonl`.
- Pi numbers (Nov 2026, demo collection): speech end -> transcript 1.3-1.6 s (0.6 s of that is the VAD
  hangover, Whisper 0.7-1.0 s); the rest is the answer path. The service idles at ~10% of one core.

## Using the screen

There is one page. Through the tunnel open `http://localhost:8301/` on the Mac and go full screen
with Cmd+Ctrl+F (`/display` still opens the same page, for old bookmarks). It follows every turn,
typed or spoken, from `/api/events`, and shows four screens: reading documents (while an ingest
runs), listening (idle: voice state, three example questions built from the collection's own
titles, counts), looking it up (the question, "Let me check.", live steps) and the answer (SAY in
big type, SHOW with KaTeX, sources with snippet / picture / SQL, steps, timings).

- **Upload documents:** drop a `.zip` anywhere on the window, or use the collection chip in the
  header, then "Upload documents...". A line under the header shows the upload; then the Reading
  screen takes over. One zip is read at a time. As soon as the text is searchable the new
  collection is selected, so you can ask while pictures are still being described.
- **Switch collection or microphone:** click the collection chip (header, left). The menu lists the
  collections (click one to switch) and turns the microphone on or off. Esc closes it.
- **Type a question** (when the microphone fails): press `/`, or the small "Type a question"
  button in the footer, type, Enter. Esc closes the box.
- **Stop:** press Esc while Watson works or speaks, or say "stop".

The audience view stays clean: the only things always visible are the chip's small arrow and the
footer button. The page needs no internet (Inter and JetBrains Mono are in `docqa/ui/fonts/`, KaTeX
in `docqa/ui/katex/`), reconnects by itself after a server restart and scales between 1280x720 and
1920x1080. To check every screen without the model, run `python bench/display_replay.py serve`
(the real server with scripted answers and a fake ingest) and
`node bench/display_shots.mjs --out DIR` (headless Chrome, one PNG per state, including the menu,
drag hint, upload and typed question).

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `WATSON_LLM_MODEL` | `minimax/minimax-m3.1-flash` | answer model |
| `WATSON_LLM_FALLBACK` | `anthropic/claude-haiku-5.5` | used after 3 failures |
| `WATSON_REASONING_EFFORT` | `medium` | `off` sends reasoning-off |
| `WATSON_QUERY_REWRITE` | off | `1` = before the prefetch, one short low-effort call (3 s limit, silent fallback) writes up to 3 alternative search queries; the prefetch searches the question plus the rewrites. The filler is spoken first. Read once at import |
| `WATSON_FORCE_SEARCH` | `off` | `always` = round 1 must call a tool (`tool_choice: required`); `weak` = only when the prefetch looks unreliable (top 4 hits from 3+ files, or with rewrites on, fewer than 2 of them shared with the question-only search); see `harness.prefetch_unreliable`. Read once at import |
| `WATSON_VISION_MODEL` | `google/gemini-3.5-flash-lite` | image captions |
| `WATSON_EMBED_MODEL` | `models/potion-base-8M` if present | embedding model: a local folder or Hugging Face id. A folder with `onnx/model.onnx` + `tokenizer.json` (or the id `Snowflake/snowflake-arctic-embed-s`) uses the ONNX Runtime backend (no torch; CLS pooling, query prefix `Represent this sentence for searching relevant passages: `, passages without one); anything else is Model2Vec. Get it with `python -m docqa.fetch_models --model Snowflake/snowflake-arctic-embed-s`. A database only searches with the model that embedded it (`meta`), so switching models means re-embedding (`bench/reembed_index.py` for a copy, or re-ingest) |
| `WATSON_EMBED_THREADS` | min(4, cores) | threads of the ONNX embedder (idle threads do not spin) |
| `WATSON_VEC_POOL` | `20` | how many chunks the vector side contributes to the rank fusion; a number or `all` (every chunk, how the offline stack test ranks them; needed to reproduce its numbers, costs one matrix product over all vectors per query) |
| `WATSON_RERANK` | `off` | `llm` = the prefetch (and the adapter's `/retrieve`) searches `WATSON_RERANK_CANDS` results, one low-effort LLM call reads a 600-character excerpt of each and picks the 10 best, the top `WATSON_PREFETCH_K` go in the prompt. The filler is spoken first; only the prefetch is reranked, not `search_docs` calls. On a timeout or a bad reply the search order is kept. Read once at import; see `docqa/rerank.py` |
| `WATSON_RERANK_CANDS` | `30` | results the rerank model sees |
| `WATSON_RERANK_TIMEOUT` | `4` | seconds before the rerank call is given up and the search order is kept |
| `WATSON_SEARCH` | hybrid | `bm25` = keyword only |
| `WATSON_PIPER_VOICE` | `~/docqa-bench/voices/en_US-joe-medium.onnx` | Piper voice (low male, chosen to sound unlike the user) |
| `WATSON_WHISPER_MODEL` | `~/docqa-bench/models/ggml-tiny.en-q5_1.bin` | Whisper model (`--voice`) |
| `WATSON_VAD_MODEL` | `~/docqa-dev/models/silero_vad.onnx` | Silero VAD model (`--voice`) |
| `WATSON_WHISPER_THREADS` | `4` | Whisper threads |

## Tests and evaluation

```bash
for t in store vectors ingest harness server voice spoken; do python tests/test_docqa_$t.py; done
```

- `eval/` — test sets: a 25-file fictional company with 60 questions (`make_corpus.py`), a
  480-file per-type scale corpus (`scale/`), and a held-out set of 60 natural questions over
  20 real arXiv papers (`heldout/`, never used for tuning), and 15 questions about equations on
  those papers (`math/`).
- `bench/` — measurement scripts: LLM judge, paraphrase and answer-chunk recall, latency
  breakdown, Pi speech benchmarks.
- `results/` — recorded measurements.

Current results (Nov 2026): 50/60 correct on the held-out papers (judged by meaning), first
spoken sentence after 3.8 s median, ~1 GB / 480 files ingested on the Pi in 10 minutes for
$0.37 of captions.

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
`WATSON_REASONING_EFFORT` as usual. The retrieval stack (ONNX arctic-embed embeddings,
`WATSON_VEC_POOL=all`, `WATSON_RERANK=llm`; Settings table) applies to `/retrieve` and the answer prefetch; the
adapter version string in `/health` and `run.json` names the embedding model and the rerank. `CRB_FUSE=file`
fuses per whole page instead of per chunk. The database must be embedded with the model the adapter loads.

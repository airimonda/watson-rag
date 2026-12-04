# Watson architecture

Watson is a spoken question-answering assistant for an unseen zip of documents. It runs on a
Raspberry Pi 4B (4 GB). Everything happens on the Pi except two cloud model calls through
OpenRouter: the answer model and the vision model that describes pictures. This page explains how
the parts fit together and why they are built the way they are. The detail pages are:

- [ingest.md](ingest.md): how each file type is read, chunked, turned into tables and described
- [answering.md](answering.md): the agent loop, its tools, the prompt rules and the spoken reply
- [voice.md](voice.md): microphone, voice activity detection, Whisper and barge-in
- [screen.md](screen.md): the demo screen
- [operations.md](operations.md): running it on the Pi, settings, HTTP API, logs, troubleshooting
- [evaluation.md](evaluation.md): tests, question sets and measured results

## Constraints that shaped the design

| Constraint | Consequence |
|---|---|
| Documents are unseen until demo day; any mix of pdf, scans, Office files, sheets, images, html, json, nested zips, up to ~1 GB | Every mechanism is general. Nothing is tuned to a particular file; each fix is checked on a held-out set. |
| Raspberry Pi 4B, 4 GB RAM, 4 ARM cores, no GPU | Search, tables, speech in and speech out all run locally and small (SQLite, a 256-dimension static embedding model, Whisper tiny.en, Piper). Large models run in the cloud. |
| Spoken answers must start quickly | The answer streams; the first sentence is spoken while the model is still writing. Most questions need one model call. |
| Exact numbers from spreadsheets | Sheets become real SQL tables and the model must compute with SQL, never by reading excerpts. |
| A machine exercise: no pretrained local LLM | Only the cloud models are large. Local models are a 7.6 MB embedding model, Silero VAD, Whisper tiny.en and a Piper voice. |

## The big picture

```mermaid
flowchart LR
    subgraph Pi["Raspberry Pi 4B"]
        direction LR
        MIC["USB mic"] --> VAD["Silero VAD"] --> ASR["Whisper tiny.en"] --> VC["VoiceController<br/>voice.py"]
        VC -->|question / stop| PILOT
        SCREEN["Demo screen<br/>ui/display.html"] -->|typed question, zip upload| PILOT
        PILOT["FastAPI server<br/>server.py"] -->|events (SSE)| SCREEN
        PILOT --> HARNESS["Agent loop<br/>harness.py"]
        HARNESS --> SEARCH["Hybrid search<br/>store.py"]
        HARNESS --> SQL["Read-only SQL"]
        HARNESS --> FILL["fill_sheet<br/>fill.py"]
        SEARCH --> DB[("docs.sqlite<br/>one per collection")]
        SQL --> DB
        HARNESS -->|SAY sentences| SPEAK["Piper TTS<br/>speak.py"] --> SPK["Speaker"]
        PILOT -->|zip| INGEST["Ingest subprocess<br/>ingest.py"] --> DB
        INGEST --> LO["LibreOffice<br/>convert + recalc"]
    end
    HARNESS <-->|stream, tools| LLM["Answer model<br/>OpenRouter"]
    HARNESS <-->|web plugin| WEB["Web search<br/>OpenRouter"]
    INGEST <-->|pictures, diagrams, math pages| VIS["Vision model<br/>OpenRouter"]
```

There are two paths through the system.

1. **Loading documents (ingest).** A zip is uploaded on the screen. The server starts
   `python -m docqa.ingest` as a separate process. The process unpacks the zip, reads every file and
   writes one self-contained collection folder with a single SQLite file. Text is searchable within
   seconds. Pictures are described by the vision model in a second phase while questions are
   already being answered.
2. **Answering a question.** A question arrives by voice or typed. The agent loop searches the
   collection, puts the best excerpts and the list of tables in the prompt, and streams the cloud
   model's reply. The model may call tools: more searches, SQL, the web, or fill_sheet. The reply
   has two parts. SAY is spoken by Piper sentence by sentence. SHOW is markdown for the screen,
   with citations.

## Modules

| Module | Role |
|---|---|
| `docqa/server.py` | FastAPI app: the screen, `/api/ask` (one turn, server-sent events), `/api/events` (every turn for the screen), uploads, collections, voice switch, media. Holds the turn state, history per session and the speaker. |
| `docqa/ingest.py` | Unzip, parse, chunk, load tables, queue pictures, embed. Phase A (text and tables), phase B (vision). Runs as a subprocess. |
| `docqa/vision.py` | Cloud vision calls with three prompts: caption, math (LaTeX), diagram (boxes and links). |
| `docqa/mathconv.py` | Word OMML and html MathML to LaTeX before MarkItDown reads the file. |
| `docqa/store.py` | SQLite schema, hybrid search (BM25 + vectors, reciprocal rank fusion), read-only SQL with three safety layers. |
| `docqa/embed.py` | Model2Vec `potion-base-8M` embedder (static, CPU, 256 dimensions). |
| `docqa/harness.py` | The agent loop: prompt, tools, streaming parser, leak guard, time and round limits. |
| `docqa/fill.py` | The fill_sheet tool: writes values into a copy of a loaded workbook. |
| `docqa/llm.py`, `docqa/openrouter.py` | OpenRouter client: streaming, tool calls, retries, fallback model, cost. |
| `docqa/speak.py`, `docqa/spoken.py` | Piper speech in two threads (synthesis and playback); formulas and symbols turned into words. |
| `docqa/voice.py` | Microphone front end: Silero VAD segmenter, Whisper (whisper.cpp), wake-word-free decisions, barge-in. |
| `docqa/ui/` | The single demo page, fonts, KaTeX and marked.js, vendored so the page works offline. |

## A collection on disk

Each uploaded zip becomes one folder under `data/`, named `<zip name>-<date>-<time>`:

```
data/me4-20261204-185846/
├── docs.sqlite        everything searchable: files, chunks, FTS index, vectors, tables, images, progress
├── media/             pictures and rendered pages sent to the vision model (shown as sources)
│   └── exports/       filled-in workbook copies written by fill_sheet (download links)
├── originals/         the uploaded workbooks, kept for fill_sheet
└── ingest.log(.err)   progress lines and errors of the ingest process
```

One file holds the whole index, so a collection can be copied, selected or deleted as a unit, and
search needs no separate server.

## Data model (`docs.sqlite`)

| Table | Holds |
|---|---|
| `files` | One row per file in the zip (nested zips as `a.zip/b.txt`): extension, size, status (`ingested`, `skipped`, `error`, `unpacked`), reason, chunk and image counts. The model can query it ("how many PDFs?"). |
| `chunks` | Searchable text pieces of ~1,600 characters. Each starts with `file › document title › heading` so a chunk makes sense on its own. `kind`: `text`, `table`, `schema` (a table card), `caption`, `math`, `diagram`. |
| `chunks_fts` | SQLite FTS5 index over chunk text (porter stemming, unicode61). |
| `vectors` | One unit-length float16 embedding per chunk. |
| `tables` + one SQL table per sheet | Each spreadsheet sheet, CSV, document table or set of repeated records becomes a real table named `t_<file>_<sheet>`, with typed columns. `tables` lists them for the prompt. |
| `images` | Pictures and rendered pages: status, cost, the caption chunk, duplicates by SHA-1, kind (`caption`, `math`, `diagram`). |
| `meta`, `progress` | Embedding model name and dimension; the latest ingest progress event. |

## Loading documents

The ingest process works in two phases so questions can start early.

- **Phase A (local, fast).** Unpack the zip (nested zips up to 5 levels, junk files skipped). For
  each file: convert old or OpenDocument formats with LibreOffice; recalculate workbooks whose
  formulas were saved without results; read the text (PyMuPDF, MarkItDown, python-calamine, or
  directly); split it at headings into chunks; load every table into SQL with a "table card"
  chunk that describes it; queue pictures, scanned pages, math pages and diagram pages for vision;
  embed chunks in batches. Every file is committed on its own, so one broken file never stops
  the run.
- **Phase B (cloud, parallel).** Up to 16 vision requests at a time. Each result becomes a
  searchable chunk next to the page's own text. Phase B can run for minutes on a large zip; the
  collection is already selectable and answerable.

Measured on the Pi: a 480-file, ~1 GB scale corpus loads in about 10 minutes for $0.37 of
vision calls. The ME4 zip (6 files) loads in about 35 s, of which 8 s is recalculating one
workbook. Details: [ingest.md](ingest.md).

## Answering a question

```mermaid
sequenceDiagram
    participant U as User (voice or screen)
    participant S as server.py
    participant H as harness.py
    participant D as docs.sqlite
    participant M as Answer model
    participant P as Piper
    U->>S: question
    S->>H: answer(question, history)
    H->>D: hybrid search with the question (top 8)
    H->>M: system prompt + TODAY + table list + excerpts + history + question
    alt excerpts are enough
        M-->>H: SAY ... SHOW ... (streamed)
    else needs tools
        M-->>H: tool calls (one round, in parallel)
        H-->>P: "Let me check."
        H->>D: search_docs / sql / fill_sheet
        H->>M: tool results
        M-->>H: SAY ... SHOW ... (streamed)
    end
    H-->>P: each SAY sentence as soon as it is complete
    H-->>S: SHOW deltas, steps, done (citations, timings, cost)
    S-->>U: screen updates (SSE)
```

Key points (details in [answering.md](answering.md)):

- **Pre-search.** The question itself is searched before the first model call and the top 8
  excerpts go into the prompt, so most answers need a single model call.
- **Tools.** `search_docs` (2-3 keyword queries), `sql` (one read-only SELECT over the loaded
  tables and the file list), `web` (a separate model call with OpenRouter's web plugin, only for
  outside facts), `fill_sheet` (writes a filled copy of a workbook and returns a download link).
- **Limits.** At most 4 model calls and 30 s; the last call has tools switched off (except fill_sheet,
  which gets one extra round so a requested sheet is still written) and must
  answer with what it has.
- **Two-part reply.** `ReplyParser` splits the stream into SAY sentences and SHOW markdown. A
  short answer is spoken in full; a long one is spoken as a one-sentence gist plus "Details are on
  the screen." `LeakGuard` keeps tool-call markup that a model writes as plain text off the
  speaker and the screen.
- **Answer model.** `deepseek/deepseek-v4.1-flash`, reasoning effort medium, with
  `anthropic/claude-haiku-5.5` as a fallback on another provider. Answers cost about $0.001 each.

## Speaking and listening

- **Out.** Each complete SAY sentence goes to `Speaker.say()`. One thread synthesises with Piper,
  another plays, so sentence 2 is synthesised while sentence 1 plays. `spoken.py` turns any
  leftover symbols or LaTeX into words first. A stop or a new question bumps a generation counter
  and everything older is dropped.
- **In.** The microphone stream is cut into utterances by Silero VAD, transcribed by Whisper
  tiny.en with a short prompt built from the collection's own names, and classified by
  `voice.decide()` into ask, stop, wake or ignore. There is no wake word by default. Speech heard
  while Watson talks counts as his own echo unless it starts with "Watson" or is a stop word.
  Details: [voice.md](voice.md).

## Why it is built this way

| Decision | Reason |
|---|---|
| Own agent loop instead of a framework | Full control over streaming, the first spoken sentence, time limits and what is logged. |
| Spreadsheets as SQL tables, not text | Counting, summing and ranking over thousands of rows from excerpts is unreliable; SQL is exact and fast. Table cards make the tables findable by search. |
| Recalculate workbooks with LibreOffice | Workbooks written by scripts store formulas without results. Without recalculation every summary, lookup and status column reads as empty. LibreOffice handles every Excel function; a hand-written evaluator would not. |
| Hybrid search (BM25 + vectors) fused by rank | Keywords catch names, codes and numbers; vectors catch paraphrases. Rank fusion needs no score calibration. |
| Static embedding model | `potion-base-8M` runs on the Pi CPU with no neural network at query time (a lookup and an average per chunk), so even a 1 GB zip is embedded during phase A. |
| One SQLite file per collection | No database server; read-only connections for answers; a collection is a folder. |
| Vision only where text extraction fails | Scans, pictures, math-heavy pages and diagram pages. Ordinary pages use their text layer for free. |
| fill_sheet edits the workbook XML | Loading and saving with openpyxl drops charts. Editing only the touched cells keeps everything else byte for byte; the copy recalculates itself when opened. |
| No wake word | Whisper tiny.en often misheard "Watson, ..." said in one breath, so questions were lost. Echo rules and a 3-word minimum keep false triggers down. |

## Known limits

- Without internet (OpenRouter), Watson cannot answer: search and SQL are local, but writing the
  answer is not.
- Counting things mentioned in running text (not in a table) relies on the top search results
  and can undercount.
- Whisper tiny.en understands English only. Typed questions in other languages work.
- Without a wake word, speech from people near the Pi counts: a "Stop." in the room cancels the
  answer, and a full sentence becomes a question. Switch Listening off for typed demos and tests, or set
  `WATSON_WAKE_WORD=on` in a noisy room.
- A collection uploaded without the screen open is not selected automatically; the screen selects
  it, or `POST /api/dbs/select`.
- Changes to a workbook happen in a downloadable copy. The loaded collection keeps the original
  values.

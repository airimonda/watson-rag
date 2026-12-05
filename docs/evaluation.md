# Tests and evaluation

## Unit and integration tests

```bash
for t in store vectors ingest harness server voice spoken fill; do python tests/test_docqa_$t.py; done
python tests/test_agent_tasks.py
```

| Test file | Covers |
|---|---|
| `test_docqa_store.py`, `test_docqa_vectors.py` | schema, FTS and vector search, rank fusion, read-only SQL, searching while phase B writes |
| `test_docqa_ingest.py` | every file type on a synthetic zip with a fake captioner; headers below title rows; formulas with and without LibreOffice; markdown tables; repeated records; diagram page detection; math pages; vision retries; the key never leaks |
| `test_docqa_harness.py` | the agent loop with a scripted model: tools, rounds, time limit, SAY/SHOW parsing, the screen pointer, tool-call text never spoken |
| `test_docqa_fill.py` | fill_sheet: row-by-key, form blanks and cells; formulas never overwritten; charts kept; the copy recalculates in LibreOffice; the tool end to end on an ingested zip |
| `test_docqa_server.py` | the HTTP API, events, uploads, collection selection, stop |
| `test_docqa_voice.py` | decisions with and without the wake word, echo, repeat loops, barge-in, the Whisper prompt |
| `test_docqa_spoken.py` | formulas and symbols turned into words |
| `test_agent_tasks.py` | agent jobs: page text for a job, submit and poll with a fake agent, the delegate tool (data in `content`, refused when the user did not ask for a job), waiting for a Pages URL to go live |

Tests that need LibreOffice run their LibreOffice part only when `soffice` is installed.

## Question sets (`eval/`)

| Set | What | Used for |
|---|---|---|
| `questions.jsonl` + `make_corpus.py` | a fictional company, 25 mixed-format files, 60 spoken-style questions with gold answers | development |
| `scale/` | a 480-file, ~1 GB corpus by file type | ingest speed and cost on the Pi |
| `heldout/` | 60 questions over 20 real arXiv papers | search design choice; regression check only, never tuned on |
| `math/` | 15 questions about equations in those papers | the math vision prompt |
| `me4/sheet_questions.txt` | 19 questions on the ME4 demo zip | the 2026-12-04 ingest fixes (tuning set) |
| `me4/fresh_questions.json` | 20 questions written by a separate agent from the raw ME4 files only | held-out check of those fixes |
| `me4/probe_questions.tsv` | 26 demo-day edge cases: fill-in, what-if, dates, conflicts, ties, file list, small talk, follow-ups, web | robustness |
| `me4/hard_tasks.json` | 20 hard tasks by a separate agent from the raw files: joins, what-ifs, fill-ins, dates, cross-document, traps | robustness on hard work |
| `injection/` | documents with planted instructions (paragraph, HTML comment, CSV cell) and 6 questions | the "documents are data" rule |

`bench/` holds the measurement scripts (LLM judge, paraphrase and chunk recall, latency
breakdown, Pi speech benchmarks, the class benchmark adapter); `results/` holds recorded runs.

## Results

All on the Pi 4B through the live server, answer model `deepseek/deepseek-v4.1-flash` unless noted.

| Set | Result | First SAY (median) | Cost |
|---|---|---|---|
| ME4 tuning, 19 questions | 19/19 | 3.1 s | $0.026 |
| ME4 held out, 20 questions | 20/20 | 4.0 s | $0.020 |
| ME4 probe, 26 questions | 24/26 first run, 26/26 after two fixes | | $0.057 |
| Planted instructions, 6 questions | 6/6 | | $0.003 |
| ME4 hard tasks, 20 | 16 + 3 partly + 1 wrong first run; 20/20 after fixes, filled sheets checked | 6.4 s | $0.061 |
| Held-out arXiv papers, 60 questions (minimax-m3.1-flash, Nov 2026) | 50/60 judged by meaning | 3.8 s | |

Model bake-off on the ME4 tuning set after the ingest fixes: DeepSeek v4.1 flash 17/18,
GLM 5.3 flash 16/18, Sonnet 5.5 16/17, Opus 5.5 15/15 (the last two stopped early to save credit).

Ingest on the Pi: ~1 GB / 480 files in about 10 minutes for $0.37 of vision calls; the 6-file ME4
zip in about 35 s, including 8 s to recalculate one workbook.

## Running a question set against the live server

```bash
while IFS=$'\t' read -r id q; do
  curl -sN -X POST -H 'Content-Type: application/json' \
    --data-binary "$(python3 -c 'import json,sys; print(json.dumps({"question": sys.argv[2], "session": "eval-" + sys.argv[1]}))' "$id" "$q")" \
    http://127.0.0.1:8301/api/ask > /dev/null
done < eval/me4/probe_questions.tsv
# answers: the turns with session "eval-*" at the end of data/pilot_log.jsonl
```

Each line gets its own session, so earlier questions do not leak into later ones; lines that
share an id share a session (follow-up questions).

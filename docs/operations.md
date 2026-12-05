# Running Watson

## Requirements

- Raspberry Pi 4B (4 GB) on Raspberry Pi OS / Debian 13, a USB microphone and a speaker.
- Python 3.13 with `docqa/requirements.txt`.
- The embedding model in `models/` (`python -m docqa.fetch_models`), the Silero VAD model, a
  whisper.cpp tiny.en model and a Piper voice (paths under [Settings](#settings)).
- LibreOffice Calc, Writer and Impress, for old and OpenDocument formats and for recalculating
  workbooks. Without them those files are skipped and formulas fall back to same-row arithmetic:

  ```bash
  sudo apt install -y libreoffice-calc-nogui libreoffice-writer-nogui libreoffice-impress-nogui
  ```

  `libreoffice-core` alone is not enough: conversion then fails with "source file could not be
  loaded".
- An OpenRouter key in `OPENROUTER_API_KEY`, or in `~/.hermes/.env` or `~/me3/.env`. Credit for
  the demo: about $0.40 to load a 1 GB zip, about $0.001 per question.

## Start

```bash
python -m venv .venv && .venv/bin/pip install -r docqa/requirements.txt
.venv/bin/python -m docqa.fetch_models
.venv/bin/python -m docqa.server --data data --port 8301 --voice      # add --no-speak for silent tests
```

On the Pi it runs as the systemd user service `watson-pilot` (`deploy/pi/watson-pilot.service`),
bound to 127.0.0.1, started at boot when lingering is on:

```bash
cp deploy/pi/watson-pilot.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now watson-pilot
journalctl --user -u watson-pilot -f            # logs
```

Settings go in drop-in files, for example
`~/.config/systemd/user/watson-pilot.service.d/llm.conf`:

```ini
[Service]
Environment=WATSON_LLM_MODEL=deepseek/deepseek-v4.1-flash
```

Then `systemctl --user daemon-reload && systemctl --user restart watson-pilot`.

Open the screen from a laptop through an SSH tunnel:

```bash
ssh -N -L 8301:localhost:8301 <user>@<pi-address>      # then open http://localhost:8301
```

## Deploying a change

The service runs from a plain copy of the repository on the Pi. To deploy, copy the changed files
from `docqa/` into that copy (keep a `<file>.bak-<reason>` of each file you replace), then restart
the service. A collection keeps whatever the ingest of its day produced: after an ingest change,
upload the zip again.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `WATSON_LLM_MODEL` | `deepseek/deepseek-v4.1-flash` | answer model |
| `WATSON_LLM_FALLBACK` | `anthropic/claude-haiku-5.5` | used after 3 failures of the answer model |
| `WATSON_REASONING_EFFORT` | `medium` | `off` sends reasoning-off |
| `WATSON_VISION_MODEL` | `google/gemini-3.5-flash-lite` | picture, math and diagram descriptions |
| `WATSON_EMBED_MODEL` | `models/potion-base-8M` if present | embedding model |
| `WATSON_SEARCH` | hybrid | `bm25` = keyword only |
| `WATSON_WAKE_WORD` | `off` | `on` requires "Watson, ..." |
| `WATSON_AGENT`, `WATSON_PAGES_REPO`, `WATSON_PAGES_URL`, ... | off | agent jobs and GitHub Pages publishing: see [agent_jobs.md](agent_jobs.md) |
| `WATSON_PIPER_VOICE` | `~/docqa-bench/voices/en_US-joe-medium.onnx` | Piper voice |
| `WATSON_WHISPER_MODEL` | `~/docqa-bench/models/ggml-tiny.en-q5_1.bin` | Whisper model (`--voice`) |
| `WATSON_VAD_MODEL` | `~/docqa-dev/models/silero_vad.onnx` | Silero VAD model (`--voice`) |
| `WATSON_WHISPER_THREADS` | `4` | Whisper threads |

## HTTP API

| Method and path | Does |
|---|---|
| `GET /` | the demo screen (`/display` serves the same page) |
| `GET /api/dbs` | collections (subfolders of `--data` holding `docs.sqlite`) and the selected one |
| `POST /api/dbs/select` `{name}` | select a collection |
| `POST /api/ingest` | multipart zip upload; starts `python -m docqa.ingest` (one at a time) |
| `GET /api/ingest/progress` | latest progress and phase; a per-type table once finished |
| `POST /api/ask` `{question, session}` | one answer as server-sent events: `turn`, `say`, `step`, `show`, `done`, `speaking`, `stopped`, `final` |
| `POST /api/stop` | cancel the running answer and silence the speaker |
| `GET /api/events[?replay=1]` | one stream of every turn (typed or spoken) and the voice state |
| `GET`/`POST /api/voice` | listening state / `{on}` switch (only with `--voice`) |
| `POST /api/voice/wav` | test: a WAV body played through the microphone path |
| `GET /api/media/<collection>/<file>` | a picture, or `exports/<name>` for a filled workbook |
| `GET /api/chunk/<id>`, `GET /api/cite?label=` | a chunk's text, file, location and picture |
| `GET /api/display/stats` | counts and example questions for the screen |

Ask from a shell (the answer streams as events; the turn is also logged):

```bash
curl -sN -X POST -H 'Content-Type: application/json' \
  -d '{"question": "How many branches are open 24/7?", "session": "test"}' \
  http://127.0.0.1:8301/api/ask
```

## Logs

| File | Holds |
|---|---|
| `data/pilot_log.jsonl` | every turn: question, session, SAY, SHOW, citations, steps, timings, cost, model |
| `data/voice_log.jsonl` | every voice decision: transcript, ask / stop / ignore and why, Whisper timings |
| `data/<collection>/ingest.log`, `.err` | the ingest process's progress lines and errors |

## Troubleshooting

| Symptom | Check |
|---|---|
| An answer stops by itself, or an odd question appears | The microphone heard the room (no wake word): see `data/voice_log.jsonl`. Switch Listening off while testing by API or typing. |
| Watson hears nothing | The Listening switch in the collection menu; `GET /api/voice`; the screen's "ignored: ..." line shows what Whisper heard and why it was dropped. |
| "Sorry, I could not get an answer just now." | OpenRouter: internet, key, credit. `error` in the turn's log line has the message. |
| An uploaded zip is not used | The screen selects a new collection; without the screen, `POST /api/dbs/select`. |
| Summary sheet columns are empty | LibreOffice missing or failing: the table card has no "computed at load time" note. Run `soffice --headless --convert-to xlsx <file>` by hand. |
| `.doc` / `.xls` / `.odt` files skipped | Same: LibreOffice Calc / Writer / Impress are needed. |
| Tool-call text on screen | Should not happen (`LeakGuard`); `timings.tool_text_rounds` counts caught leaks. Report the turn from `pilot_log.jsonl`. |
| fill_sheet says the original was not kept | The collection was loaded before fill-in support: upload the zip again. |

Do not stop the service with `pkill -f <pattern>` inside an `ssh` command that itself contains the
pattern: it kills the SSH shell too. Use `systemctl --user restart watson-pilot`.

"""Watson: one process, one page (the demo screen), for the document assistant.

    python -m docqa.server --data data --port 8301 [--no-speak] [--voice] [--host 127.0.0.1]

Runs on the Pi (it also speaks the answers there); the Mac only runs the browser.
  GET  /                       the page: the demo screen (docqa/ui/display.html); /display serves the same page
  GET  /api/dbs                collections = subfolders of --data holding docs.sqlite
  POST /api/dbs/select         {name}
  POST /api/ingest             multipart zip upload -> `python -m docqa.ingest` subprocess (one at a time)
  POST /api/ingest/url         {url}: GitHub repo/folder/file, Google Drive file/folder/Doc, or any download
                               (docqa/fetch.py) -> a zip -> the same ingest; phase "downloading" first
  GET  /api/ingest/progress    latest progress + phase; per-type table once finished
  POST /api/ask                {question, session} -> Server-Sent Events: turn, say, step, show, done,
                               speaking (start/end of each spoken sentence), stopped, final
  POST /api/stop               cancel the running answer and silence the speaker
  GET  /api/events             one global Server-Sent stream: voice state, and every turn (typed or spoken) as
                               {"type":"turn_event","turn_id","ev"} plus {"type":"voice_turn"} for spoken ones;
                               ?replay=1 first replays the running (or just finished) turn
  GET  /fonts/<file>           Inter and JetBrains Mono (vendored, the screen works offline)
  GET  /api/display/stats      small counts for the demo screen: files by type, passages, examples
  GET/POST /api/voice          listening state / {on} switch (only with --voice)
  POST /api/voice/wav          test mode: raw WAV body played through the microphone path in real time
  GET  /api/media/<collection>/<file>   image from that collection's media folder
  GET  /api/chunk/<id>         chunk text + file + loc + image;  GET /api/cite?label=  same, by citation label
  GET  /api/tasks              background agent jobs (running and finished)
  GET  /api/tasks/<id>/<file>  a file a finished job made (its webpage), served for the screen
Background jobs (WATSON_AGENT=1, docqa/agent_tasks.py): the harness's delegate_task tool starts a Hermes run;
when it ends the screen gets {"type":"task"} on /api/events and Watson says it is ready.
Every answered turn is appended to <data>/pilot_log.jsonl.

Spoken questions (--voice) live in docqa/voice.py; they call Pilot.ask_voice().  Every turn's events are
mirrored to /api/events, so the demo screen shows typed and spoken turns alike.
"""
import argparse
import asyncio
import collections
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from docqa import agent_tasks, fetch, harness, llm, store, type_report
from docqa.speak import Speaker

log = logging.getLogger("docqa.server")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # holds the docqa package
UI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
HISTORY_TURNS = 4
MAX_QUESTION = 2000
SPEECH_DRAIN_S = 120
VOICE_SESSION = "voice"
HISTORY_EVENTS = 4000                           # events kept per turn, for /api/events?replay=1
REPLAY_FRESH_S = 60                             # a finished turn is replayed to a new subscriber for this long


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def spawn_ingest(zip_path, db_path, log_path):
    """Start `python -m docqa.ingest`.  Its progress lines go to log_path, its errors to <log_path>.err."""
    out = open(log_path, "wb")
    err = open(log_path + ".err", "wb")
    try:
        return subprocess.Popen([sys.executable, "-m", "docqa.ingest", zip_path, "--db", db_path],
                                cwd=ROOT, stdout=out, stderr=err, stdin=subprocess.DEVNULL)
    finally:
        out.close()
        err.close()


class Turn:
    """One question: its event queue (for the SSE stream), its task, and what gets logged."""

    def __init__(self, question, session, db_name):
        self.id = uuid.uuid4().hex[:12]
        self.question, self.session, self.db_name = question, session, db_name
        self.events = asyncio.Queue()
        self.task = None
        self.t0 = time.monotonic()
        self.first_audio_ms = None
        self.record = {}
        self.voice = None                         # set for turns asked by voice: what the microphone side measured
        self.mirror = None                        # Pilot.publish: every event also goes to the /api/events streams
        self.history = []                         # the events so far, for a screen that connects mid-turn

    def ms(self):
        return round((time.monotonic() - self.t0) * 1000)

    def emit(self, ev):
        self.events.put_nowait(ev)
        if len(self.history) < HISTORY_EVENTS:
            self.history.append(ev)
        if self.mirror is not None:
            self.mirror({"type": "turn_event", "turn_id": self.id, "ev": ev})


class Pilot:
    def __init__(self, data_dir, speak=True, speaker=None):
        self.data = os.path.abspath(data_dir)
        os.makedirs(self.data, exist_ok=True)
        self.log_path = os.path.join(self.data, "pilot_log.jsonl")
        self.turn = None                          # the current (or last) Turn
        self.turns = collections.OrderedDict()    # turn_id -> logged record
        self.sessions = collections.OrderedDict()  # session id -> [{"question", "say"}]
        self.selected = None
        self.ingest = None
        self.loop = None
        self.voice = None                         # docqa.voice.VoiceController, with --voice
        self.subscribers = set()                  # GET /api/events queues
        self.last_done = None                     # monotonic time the last turn finished (speech included)
        self.speaker = speaker or Speaker(enabled=speak)
        self.agent = agent_tasks.Tasks() if os.environ.get("WATSON_AGENT", "").strip().lower() in (
            "1", "true", "yes", "on") else None
        self.announce = []                        # spoken lines for finished jobs, said when Watson is idle
        self.speaker.on_event = self._speaker_event
        self.select_default()

    # ---------------------------------------------------------- collections

    def db_path(self, name):
        return os.path.join(self.data, name, "docs.sqlite")

    def valid_name(self, name):
        return bool(name) and NAME_RE.match(name) is not None and os.path.isfile(self.db_path(name))

    def collections(self):
        out = []
        for name in sorted(os.listdir(self.data)):
            if not NAME_RE.match(name) or not os.path.isfile(self.db_path(name)):
                continue
            path = self.db_path(name)
            st = os.stat(path)
            row = {"name": name, "label": collection_label(name), "files": 0, "chunks": 0, "created": getattr(st, "st_birthtime", st.st_mtime),
                   "ingesting": bool(self.ingest and self.ingest.name == name and self.ingest.running())}
            try:
                conn = store.connect_ro(path)
                try:
                    row["files"] = conn.execute("SELECT COUNT(*) FROM files WHERE status != 'unpacked'").fetchone()[0]
                    row["chunks"] = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
                finally:
                    conn.close()
            except Exception as e:                  # a db that is still being created
                row["error"] = str(e)
            out.append(row)
        return out

    def select_default(self):
        if self.selected and self.valid_name(self.selected):
            return
        rows = self.collections()
        self.selected = max(rows, key=lambda r: r["created"])["name"] if rows else None

    # ---------------------------------------------------------- speech

    def _speaker_event(self, ev):
        """Called from the speaker's playback thread."""
        loop, turn = self.loop, self.turn
        if loop is None or turn is None:
            return
        loop.call_soon_threadsafe(self._on_speaking, turn, ev)

    def _on_speaking(self, turn, ev):
        if ev["state"] == "start" and turn.first_audio_ms is None:
            turn.first_audio_ms = turn.ms()
        turn.emit({"type": "speaking", "state": ev["state"], "text": ev.get("text", "")})

    # ---------------------------------------------------------- background jobs

    async def watch_tasks(self, every_s=2.0):
        """Runs for the server's life (with an agent): finished jobs are published, shown and announced."""
        while True:
            await asyncio.sleep(every_s)
            try:
                for job in self.agent.poll():
                    asyncio.create_task(self._task_done(job))
                if self.announce and not self.active():
                    self.speaker.say(self.announce.pop(0))
            except Exception:
                log.exception("task watcher")

    async def _task_done(self, job):
        tid = job["id"]
        main = self.agent.main_file(tid)
        local = "/api/tasks/%s/%s" % (tid, main) if main else None
        self.publish({"type": "task", "state": job["status"], "id": tid, "request": job["request"],
                      "result": job["result"], "files": job["files"], "local_url": local, "url": None,
                      "seconds": job["seconds"]})
        if job["status"] != "done":
            self.announce.append("The background job did not work out. You can ask me to try again.")
            return
        url = await asyncio.to_thread(self.agent.publish, tid)
        if url:
            self.publish({"type": "task", "state": "published", "id": tid, "request": job["request"],
                          "result": job["result"], "files": job["files"], "local_url": local, "url": url})
        self.announce.append("The job you asked for is ready. It is on the screen%s." % (
            ", with a web link" if url else ""))

    # ---------------------------------------------------------- global events

    def publish(self, ev):
        """To every /api/events stream.  Call on the event loop."""
        for q in list(self.subscribers):
            if q.qsize() < 1000:
                q.put_nowait(ev)

    def active(self):
        """Watson is answering or speaking."""
        return (self.turn is not None and self.turn.task is not None and not self.turn.task.done()) or self.speaker.busy

    async def ask_voice(self, question, voice_info):
        """A question heard by the microphone.  The turn's events reach /api/events like any other turn's
        (Turn.emit); the voice_turn marker goes out first, before the turn's task has run."""
        turn = await self.ask(question, VOICE_SESSION, voice=voice_info)
        self.publish({"type": "voice_turn", "turn_id": turn.id, "question": question})
        return turn

    def replay_events(self):
        """The running turn (or one that finished a moment ago) as /api/events messages, oldest first."""
        turn = self.turn
        if turn is None:
            return []
        running = turn.task is not None and not turn.task.done()
        if not running and (self.last_done is None or time.monotonic() - self.last_done > REPLAY_FRESH_S):
            return []
        return [{"type": "turn_event", "turn_id": turn.id, "ev": ev, "replay": True} for ev in list(turn.history)]

    # ---------------------------------------------------------- ask

    async def ask(self, question, session="default", voice=None):
        """Start answering; returns the Turn whose .events queue yields the SSE events, ending with 'final'."""
        self.loop = asyncio.get_running_loop()
        await self.stop()                                          # a new question silences the old one
        db_name = self.selected
        turn = Turn(question, session, db_name)
        turn.voice = voice
        history = list(self.sessions.get(session, []))[-HISTORY_TURNS:]
        turn.mirror = self.publish
        self.turn = turn
        turn.task = asyncio.create_task(self._run(turn, history))
        return turn

    async def stop(self):
        turn = self.turn
        stopped = False
        if turn is not None and turn.task is not None and not turn.task.done():
            turn.task.cancel()
            try:
                await turn.task
            except asyncio.CancelledError:
                pass
            stopped = True
        self.speaker.stop()
        return stopped

    async def _run(self, turn, history):
        status, done, error = "ok", None, None
        steps = []

        def on_event(ev):
            if ev["type"] == "say":
                self.speaker.say(ev["text"])
            if ev["type"] == "step":
                steps.append(ev)
            turn.emit(ev)

        turn.emit({"type": "turn", "turn_id": turn.id, "question": turn.question, "db": turn.db_name,
                   "speaking": self.speaker.enabled, "voice": turn.voice is not None})
        try:
            done = await harness.answer(self.db_path(turn.db_name), turn.question, history=history, on_event=on_event,
                                        **({"agent": self.agent} if self.agent is not None else {}))
            deadline = time.monotonic() + SPEECH_DRAIN_S
            while self.speaker.busy and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            status = "stopped"
            self.speaker.stop()
            turn.emit({"type": "stopped"})
        except Exception as e:                                     # never leave the stream hanging
            status, error = "error", "%s: %s" % (type(e).__name__, e)
            log.exception("answer failed")
            turn.emit({"type": "error", "message": error})
            self.speaker.stop()
        finally:
            timings = dict((done or {}).get("timings") or {})
            timings["first_audio_queued_ms"] = timings.pop("first_audio_ms", None)   # when the text was ready
            timings["first_audio_ms"] = turn.first_audio_ms         # when the speaker really began (None: silent)
            timings["wall_ms"] = turn.ms()
            voice = None
            if turn.voice:                                          # speech end -> answer, as the person lives it
                voice = {k: v for k, v in turn.voice.items() if k != "speech_end_t"}
                lag = (turn.t0 - turn.voice["speech_end_t"]) * 1000
                voice["speech_end_to_turn_ms"] = round(lag)
                for src, dst in (("first_say_ms", "speech_end_to_first_say_ms"), ("first_audio_ms", "speech_end_to_first_audio_ms")):
                    timings[dst] = round(lag + timings[src]) if timings.get(src) is not None else None
                timings["whisper_ms"] = turn.voice["whisper_ms"]
                timings["speech_end_to_transcript_ms"] = turn.voice["speech_end_to_transcript_ms"]
            rec = {
                "kind": "turn", "t": now_iso(), "turn_id": turn.id, "session": turn.session, "db": turn.db_name,
                "model": llm.default_model(), "question": turn.question, "status": status, "error": error,
                "say": (done or {}).get("say", ""), "show": (done or {}).get("show", ""),
                "steps": (done or {}).get("steps") or steps, "timings": timings,
                "cost_usd": (done or {}).get("cost_usd", 0.0), "citations": (done or {}).get("citations", []),
                "used_web": (done or {}).get("used_web", False), "rounds": (done or {}).get("rounds", 0),
            }
            if done and status == "ok" and not done.get("error"):
                hist = self.sessions.setdefault(turn.session, [])
                hist.append({"question": turn.question, "say": done["say"]})
                del hist[:-HISTORY_TURNS]
                while len(self.sessions) > 50:
                    self.sessions.popitem(last=False)
            if voice:
                rec["voice"] = voice
            self.turns[turn.id] = rec
            while len(self.turns) > 300:
                self.turns.popitem(last=False)
            self.append_log(rec)
            self.last_done = time.monotonic()
            turn.emit({"type": "final", "turn_id": turn.id, "status": status, "timings": timings,
                       "cost_usd": rec["cost_usd"]})

    def append_log(self, rec):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------- ingest

    def _new_folder(self, stem):
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")[:60] or "upload"
        name = "%s-%s" % (stem, time.strftime("%Y%m%d-%H%M%S"))
        folder = os.path.join(self.data, name)
        os.makedirs(folder, exist_ok=False)
        return name, folder

    def start_ingest_url(self, url):
        if self.ingest is not None and self.ingest.running():
            raise HTTPException(409, "an ingest is already running")
        try:
            info = fetch.describe(url)
        except fetch.FetchError as e:
            raise HTTPException(400, str(e))
        name, folder = self._new_folder(os.path.splitext(info["name"])[0])
        job = IngestJob(name, folder, os.path.join(folder, "source.zip"), spawn_ingest)
        job.start_from_url(url, self.db_path(name))
        self.ingest = job
        return job

    def start_ingest(self, upload):
        if self.ingest is not None and self.ingest.running():
            raise HTTPException(409, "an ingest is already running")
        filename = os.path.basename(upload.filename or "upload.zip")
        stem, ext = os.path.splitext(filename)
        if ext.lower() != ".zip":
            raise HTTPException(400, "upload a .zip file")
        name, folder = self._new_folder(stem)
        zip_path = os.path.join(folder, "source.zip")
        with open(zip_path, "wb") as f:                            # copied in chunks, never held in memory
            shutil.copyfileobj(upload.file, f, 1 << 20)
        job = IngestJob(name, folder, zip_path, spawn_ingest)
        job.start(self.db_path(name))
        self.ingest = job
        return job


class IngestJob:
    def __init__(self, name, folder, zip_path, spawn):
        self.name, self.folder, self.zip_path = name, folder, zip_path
        self.spawn = spawn
        self.log_path = os.path.join(folder, "ingest.jsonl")
        self.db = None
        self.proc = None
        self.t0 = time.time()
        self.types = None
        self.error = None
        self.phase_a_s = None                     # seconds until text and tables were done (seen by polling)
        self.fetching = None                      # download thread, for POST /api/ingest/url
        self.fetched = {"done": 0, "total": 0}    # bytes downloaded / expected (0: unknown)
        self.fetch_error = None
        self.source = None                        # fetch summary: source kind, bytes, files

    def start(self, db_path):
        self.db = db_path
        self.proc = self.spawn(self.zip_path, db_path, self.log_path)

    def start_from_url(self, url, db_path):
        """Download in a thread, then start the ingest as for an upload."""
        self.db = db_path

        def progress(done, total):
            self.fetched = {"done": done, "total": total}

        def work():
            try:
                self.source = fetch.fetch(url, self.zip_path, progress)
                self.proc = self.spawn(self.zip_path, db_path, self.log_path)
            except Exception as e:                    # FetchError or network trouble: shown as the ingest error
                self.fetch_error = str(e) if isinstance(e, fetch.FetchError) else "%s: %s" % (type(e).__name__, e)
                log.warning("fetch failed: %s", self.fetch_error)
                shutil.rmtree(self.folder, ignore_errors=True)

        self.fetching = threading.Thread(target=work, name="fetch", daemon=True)
        self.fetching.start()

    def running(self):
        if self.fetching is not None and self.fetching.is_alive():
            return True
        return self.proc is not None and self.proc.poll() is None

    def last_progress(self):
        """Newest progress: the db's progress row, else the last JSON line of the log."""
        if os.path.exists(self.db):
            try:
                p = store.get_progress(self.db)
                if p:
                    return p
            except Exception:
                pass
        try:
            with open(self.log_path, encoding="utf-8", errors="replace") as f:
                lines = [ln for ln in f.read().splitlines() if ln.startswith("{")]
            return json.loads(lines[-1]) if lines else {}
        except (OSError, ValueError):
            return {}

    def status(self):
        if self.fetching is not None and self.fetching.is_alive():
            return {"name": self.name, "running": True, "phase": "downloading", "progress": dict(self.fetched),
                    "elapsed_s": round(time.time() - self.t0, 1)}
        if self.fetch_error:
            return {"name": self.name, "running": False, "phase": "error", "progress": {},
                    "error": "Could not get the files: " + self.fetch_error}
        p = self.last_progress()
        running = self.running()
        out = {"name": self.name, "running": running, "progress": p, "phase": p.get("phase") or "starting",
               "elapsed_s": round(time.time() - self.t0, 1) if running else p.get("elapsed_s")}
        if self.phase_a_s is None and p.get("phase") in ("B", "done"):
            self.phase_a_s = round(time.time() - self.t0, 1)
        if self.phase_a_s is not None:
            out["phase_a_s"] = self.phase_a_s
        if not running:
            rc = self.proc.returncode if self.proc is not None else None
            if rc == 0 and p.get("phase") == "done":
                out["phase"] = "done"
                if self.types is None:
                    self.types = self.type_table()
                    try:
                        os.unlink(self.zip_path)               # keep the disk free; the db has everything
                    except OSError:
                        pass
                out["types"] = self.types
            else:
                out["phase"] = "error"
                out["error"] = self.error_text()
        return out

    def error_text(self):
        try:
            with open(self.log_path + ".err", encoding="utf-8", errors="replace") as f:
                return f.read()[-1500:].strip() or "ingest exited with code %s" % self.proc.returncode
        except OSError:
            return "ingest exited with code %s" % (self.proc.returncode if self.proc else "?")

    def type_table(self):
        """Per-type rows from docqa.type_report (no gold questions here, so the type is the file extension)."""
        try:
            header, rows, _ = type_report.build_rows(self.db, self.log_path, [], None)
        except Exception as e:
            log.warning("type report failed: %s", e)
            return {"header": [], "rows": [], "error": str(e)}
        header, rows = header[:-1], [r[:-1] for r in rows]          # drop recall@k: there are no questions
        for r in rows:
            m = re.match(r"other\((.*)\)$", r[0])
            r[0] = m.group(1) if m else r[0].strip("*")
        return {"header": header, "rows": rows}


# ---------------------------------------------------------------- the demo screen's numbers

TYPE_GROUPS = [("pdf", "PDF", ("pdf",)), ("word", "Word", ("docx", "doc", "odt", "rtf")),
               ("slides", "PowerPoint", ("pptx", "ppt", "odp")),
               ("sheets", "Spreadsheets", ("xlsx", "xls", "xlsm", "csv", "tsv", "ods")),
               ("text", "Text and web", ("txt", "md", "html", "htm", "json", "xml", "yaml", "yml", "log")),
               ("images", "Images", ("png", "jpg", "jpeg", "gif", "webp", "bmp", "tif", "tiff"))]
DOC_EXTS = {e for k, _, exts in TYPE_GROUPS if k in ("pdf", "word", "slides", "text") for e in exts}
SHEET_EXTS = set(dict((k, e) for k, _, e in TYPE_GROUPS)["sheets"])
STAMP_RE = re.compile(r"-\d{8}-\d{6}$")
NOT_A_TITLE = re.compile(r"^(p\.\d+|slides? \d+|sheet\b.*|table|rows?\b.*|\(.*)$", re.I)


def collection_label(name):
    """demo_day-20261127-101500 -> 'demo day' (what the screen calls a collection)."""
    return re.sub(r"[_\s]+", " ", STAMP_RE.sub("", name or "")).strip() or (name or "")


def subject_of(name, label_line):
    """What a file is about: its document title when the chunk prefix has one, else its readable file name."""
    parts = (label_line or "").split(" \u203a ")[1:]
    for p in parts:
        p = p.strip()
        if p and len(p) <= 60 and not NOT_A_TITLE.match(p):
            return re.sub(r"^(A|An|The|Our|Your|My) ", lambda m: m.group(1).lower() + " ", p)   # reads mid-sentence
    stem = os.path.splitext(os.path.basename(name))[0]
    return re.sub(r"[\s_-]+", " ", stem).strip()[:48]


def example_questions(docs, sheets):
    """Three generic questions built from what is in the collection (never fixed to one company)."""
    docs = sorted(docs)
    sheets = sorted(sheets)
    picks = []
    if docs:
        picks.append("what is %s about?" % docs[len(docs) // 5])
    if sheets:
        picks.append("what does the %s spreadsheet show?" % sheets[0])
    if len(docs) > 1:
        picks.append("summarize %s." % docs[(3 * len(docs)) // 5 if len(docs) > 2 else 1])
    generic = ["what documents do you have?", "what are the main points?", "summarize everything in two sentences."]
    for g in generic:
        if len(picks) >= 3:
            break
        picks.append(g)
    return picks[:3]


def display_stats(pilot, name, examples=True):
    """Counts for the demo screen, read-only, from one collection's db (also while it is still being built).
    examples=False skips the document titles (the screen asks for counts every second while reading)."""
    out = {"collection": name, "label": collection_label(name), "source": STAMP_RE.sub("", name) + ".zip", "files": 0, "skipped": 0, "passages": 0,
           "images_described": 0, "spreadsheets": 0, "types": [], "examples": [], "zip_bytes": None}
    folder = os.path.join(pilot.data, name)
    try:
        out["zip_bytes"] = os.path.getsize(os.path.join(folder, "source.zip"))
    except OSError:
        pass
    try:
        conn = store.connect_ro(pilot.db_path(name))
    except Exception:
        return out
    try:
        first = ("(SELECT substr(c.text, 1, instr(c.text || char(10), char(10)) - 1) FROM chunks c "
                 "WHERE c.id = (SELECT MIN(id) FROM chunks WHERE file_id = f.id))") if examples else "NULL"
        files = conn.execute("SELECT f.name, f.ext, f.status, %s FROM files f WHERE f.status != 'unpacked'" % first).fetchall()
        out["passages"] = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        out["images_described"] = conn.execute("SELECT COUNT(*) FROM images WHERE status = 'done'").fetchone()[0]
        sheet_files = {r[0] for r in conn.execute("SELECT file FROM tables")}
    except Exception as e:                          # a db that is still being created
        log.debug("display stats: %s", e)
        return out
    finally:
        conn.close()
    counts = {k: 0 for k, _, _ in TYPE_GROUPS}
    other = 0
    docs, sheets = [], []
    for fname, ext, status, first in files:
        ext = (ext or "").lower().lstrip(".")
        out["files"] += 1
        if status in ("skipped", "error"):
            out["skipped"] += 1
        group = next((k for k, _, exts in TYPE_GROUPS if ext in exts), None)
        if group:
            counts[group] += 1
        else:
            other += 1
        if status == "ingested":
            if ext in SHEET_EXTS:
                sheets.append(subject_of(fname, ""))
            elif ext in DOC_EXTS:
                docs.append(subject_of(fname, first))
    out["spreadsheets"] = len(sheet_files)             # files loaded as SQL tables (every sheet of one file counts once)
    out["types"] = [{"key": k, "label": lab, "n": counts[k]} for k, lab, _ in TYPE_GROUPS]
    if other:
        out["types"].append({"key": "other", "label": "Other", "n": other})
    if examples:
        out["examples"] = example_questions(list(dict.fromkeys(docs)), list(dict.fromkeys(sheets)))
    return out


# ---------------------------------------------------------------- the app

def create_app(data_dir="data", speak=True, speaker=None, voice=None):
    """voice: None, or a function pilot -> VoiceController (docqa.voice.build for the real microphone)."""
    pilot = Pilot(data_dir, speak=speak, speaker=speaker)
    if voice is not None:
        pilot.voice = voice(pilot)

    @asynccontextmanager
    async def lifespan(app):
        pilot.loop = asyncio.get_running_loop()
        if pilot.voice is not None:
            pilot.voice.start(pilot.loop)
        watcher = asyncio.create_task(pilot.watch_tasks()) if pilot.agent is not None else None
        yield
        if watcher is not None:
            watcher.cancel()
        if pilot.voice is not None:
            pilot.voice.close()
        await pilot.stop()
        await llm.close_default()

    app = FastAPI(title="Watson", lifespan=lifespan)
    app.state.pilot = pilot

    def read_page(name, media_type):
        return FileResponse(os.path.join(UI_DIR, name), media_type=media_type,
                            headers={"Cache-Control": "no-store"})

    @app.get("/")
    def index():
        """The one page: the demo screen, full screen on the audience's display.  Its few operator controls
        (collection menu, upload, typed question) stay out of the way until needed."""
        return read_page("display.html", "text/html")

    @app.get("/display", include_in_schema=False)
    def display():
        """The old address of the same page, so bookmarks keep working."""
        return read_page("display.html", "text/html")

    @app.get("/fonts/{name}")
    def font_file(name: str):
        """Inter and JetBrains Mono (latin, variable), vendored in docqa/ui/fonts so the screen works offline."""
        root = os.path.realpath(os.path.join(UI_DIR, "fonts"))
        full = os.path.realpath(os.path.join(root, name))
        if not full.startswith(root + os.sep) or not full.endswith(".woff2") or not os.path.isfile(full):
            raise HTTPException(404, "no such file")
        return FileResponse(full, media_type="font/woff2", headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/marked.min.js")
    def marked_js():
        return read_page("marked.min.js", "text/javascript")

    @app.get("/katex/{path:path}")
    def katex_file(path: str):
        """KaTeX (css, js, auto-render, woff2 fonts), vendored in docqa/ui/katex so the page works offline."""
        root = os.path.realpath(os.path.join(UI_DIR, "katex"))
        full = os.path.realpath(os.path.join(root, path))
        if not full.startswith(root + os.sep) or not os.path.isfile(full):
            raise HTTPException(404, "no such file")
        kind = {".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2"}.get(os.path.splitext(full)[1])
        if kind is None:
            raise HTTPException(404, "no such file")
        return FileResponse(full, media_type=kind, headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/dbs")
    def list_dbs():
        pilot.select_default()
        return {"selected": pilot.selected, "collections": pilot.collections(), "speaking": pilot.speaker.enabled,
                "voice": pilot.voice is not None}

    @app.post("/api/dbs/select")
    async def select_db(body: dict):
        name = body.get("name")
        if not pilot.valid_name(name):
            raise HTTPException(404, "no such collection")
        pilot.selected = name
        return {"selected": name}

    @app.post("/api/ingest")
    def ingest(file: UploadFile = File(...)):
        job = pilot.start_ingest(file)
        return {"name": job.name}

    @app.post("/api/ingest/url")
    def ingest_url(body: dict):
        job = pilot.start_ingest_url(str(body.get("url") or ""))
        return {"name": job.name}

    @app.get("/api/ingest/progress")
    def ingest_progress():
        if pilot.ingest is None:
            return {"running": False, "phase": "idle"}
        return pilot.ingest.status()

    @app.post("/api/ask")
    async def ask(body: dict):
        question = str(body.get("question") or "").strip()
        if not question:
            raise HTTPException(400, "empty question")
        if len(question) > MAX_QUESTION:
            raise HTTPException(400, "question too long")
        pilot.select_default()
        if not pilot.selected:
            raise HTTPException(409, "no collection yet: upload a zip first")
        turn = await pilot.ask(question, str(body.get("session") or "default"))

        async def stream():
            try:
                while True:
                    ev = await turn.events.get()
                    yield "data: %s\n\n" % json.dumps(ev, ensure_ascii=False)
                    if ev["type"] == "final":
                        return
            finally:                                              # the browser went away mid-answer
                if turn.task is not None and not turn.task.done():
                    turn.task.cancel()
                    pilot.speaker.stop()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/api/tasks")
    def tasks_list():
        if pilot.agent is None:
            return {"enabled": False, "running": [], "finished": []}
        return dict(pilot.agent.status(), enabled=True)

    @app.get("/api/tasks/{tid}/{name}")
    def task_file(tid: str, name: str):
        rec = pilot.agent.finished.get(tid) if pilot.agent is not None else None
        if rec is None or name not in rec["files"]:
            raise HTTPException(404, "no such file")
        return FileResponse(os.path.join(rec["dir"], name))

    @app.post("/api/stop")
    async def stop():
        return {"stopped": await pilot.stop()}

    @app.get("/api/display/stats")
    def display_stats_route(collection: str = None, examples: int = 1):
        collection = collection or pilot.selected
        if not pilot.valid_name(collection):
            raise HTTPException(404, "no such collection")
        return display_stats(pilot, collection, examples=bool(examples))

    @app.get("/api/events")
    async def events(request: Request, replay: int = 0):
        q = asyncio.Queue()
        pilot.subscribers.add(q)
        if pilot.voice is not None:
            q.put_nowait(pilot.voice.snapshot())
        if replay:                                                # a screen that (re)connects mid-turn catches up
            for ev in pilot.replay_events():
                q.put_nowait(ev)

        async def stream():
            try:
                while True:
                    try:
                        ev = await asyncio.wait_for(q.get(), 15)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    yield "data: %s\n\n" % json.dumps(ev, ensure_ascii=False)
            finally:
                pilot.subscribers.discard(q)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    def need_voice():
        if pilot.voice is None:
            raise HTTPException(404, "voice is not enabled (start the server with --voice)")
        return pilot.voice

    @app.get("/api/voice")
    def voice_state():
        return need_voice().snapshot()

    @app.post("/api/voice")
    def voice_switch(body: dict):
        v = need_voice()
        v.set_on(bool(body.get("on")))
        return v.snapshot()

    @app.post("/api/voice/wav")
    async def voice_wav(request: Request):
        """Test mode: the request body is a WAV file; it is played through the VAD in real time."""
        v = need_voice()
        data = await request.body()
        if len(data) > 20 << 20:
            raise HTTPException(413, "WAV too large")
        try:
            seconds = v.feed_wav(data)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        return {"seconds": round(seconds, 2)}

    def collection_dir(name):
        if not NAME_RE.match(name or "") or not os.path.isdir(os.path.join(pilot.data, name)):
            raise HTTPException(404, "no such collection")
        return os.path.join(pilot.data, name)

    @app.get("/api/media/{collection}/{file:path}")
    def media(collection: str, file: str):
        media_dir = os.path.realpath(os.path.join(collection_dir(collection), "media"))
        path = os.path.realpath(os.path.join(media_dir, file))
        if os.path.commonpath([media_dir, path]) != media_dir or not os.path.isfile(path):
            raise HTTPException(404, "not found")
        return FileResponse(path, headers={"Cache-Control": "max-age=3600"})

    def chunk_json(row, collection):
        cid, file, loc, kind, text, image = row
        url = None
        if image:
            url = "/api/media/%s/%s" % (collection, image[len("media/"):] if image.startswith("media/") else image)
        return {"id": cid, "file": file, "loc": loc, "kind": kind, "text": text, "image": url}

    SELECT_CHUNK = ("SELECT c.id, f.name, c.loc, c.kind, c.text, c.image_path FROM chunks c "
                    "JOIN files f ON f.id = c.file_id ")

    def ro(collection):
        collection = collection or pilot.selected
        collection_dir(collection)
        return collection, store.connect_ro(pilot.db_path(collection))

    @app.get("/api/chunk/{chunk_id}")
    def chunk(chunk_id: int, collection: str = None):
        collection, conn = ro(collection)
        try:
            row = conn.execute(SELECT_CHUNK + "WHERE c.id = ?", (chunk_id,)).fetchone()
        finally:
            conn.close()
        if row is None:
            raise HTTPException(404, "no such chunk")
        return chunk_json(tuple(row), collection)

    @app.get("/api/cite")
    def cite(label: str, collection: str = None):
        """Chunks behind a citation label such as "report.pdf p.3" (file name, then the chunk's loc)."""
        collection, conn = ro(collection)
        try:
            files = [r[0] for r in conn.execute("SELECT name FROM files")]
            out = []
            for name in sorted(files, key=len, reverse=True):      # longest name wins
                if label == name or label.startswith(name + " "):
                    loc = label[len(name):].strip()
                    rows = conn.execute(SELECT_CHUNK + "WHERE f.name = ? AND c.loc = ? ORDER BY c.id LIMIT 3",
                                        (name, loc)).fetchall()
                    out = [chunk_json(tuple(r), collection) for r in rows]
                    break
        finally:
            conn.close()
        return {"label": label, "chunks": out}

    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description="Watson web server")
    ap.add_argument("--data", default="data", help="folder of collections (subfolders holding docs.sqlite)")
    ap.add_argument("--port", type=int, default=8301)
    ap.add_argument("--host", default="127.0.0.1", help="localhost only (there is no login); the Mac reaches it through an SSH tunnel. 0.0.0.0 opens it to the network")
    ap.add_argument("--no-speak", action="store_true", help="do not speak answers on this machine")
    ap.add_argument("--voice", action="store_true",
                    help="spoken questions: microphone, voice activity detection, Whisper (see docqa/voice.py)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import uvicorn
    voice = None
    if a.voice:
        from docqa import voice as voice_mod
        voice = voice_mod.build
    # open event streams (the screen) must not hold a restart up: cut them 3 s after SIGTERM
    uvicorn.run(create_app(a.data, speak=not a.no_speak, voice=voice), host=a.host, port=a.port, log_level="warning",
                timeout_graceful_shutdown=3)


if __name__ == "__main__":
    main()

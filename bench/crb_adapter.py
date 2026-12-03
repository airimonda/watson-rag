#!/usr/bin/env python3
"""Watson as a system under test for the class RAG benchmark (crb, airimonda/me4-rag-bench).

Implements the crb adapter contract (me4-rag-bench docs/ADAPTER.md) on top of Watson's own
ingest, hybrid search and agent loop. Nothing here is tuned to the benchmark questions.

    cd ~/watson-rag && .venv/bin/python bench/crb_adapter.py --port 8000

    GET  /health    {"ok": true, "name": "watson-rag", "version": ...}
    POST /ingest    docqa.ingest.run over the pack's <page_id>.md files; chart-like pages also get
                    their .png read by the vision model -> data/crb/<collection>/docs.sqlite
    POST /retrieve  docqa.store.search (BM25 + embeddings, RRF), one chunk per page -> page ids;
                    with WATSON_RERANK=llm the top 30 pages are reordered by one LLM call (docqa/rerank.py)
    POST /answer    e2e:  harness.answer on the collection db (tools: search_docs, sql)
                    gold: harness.answer with the given pages as the excerpts, no tools
                    web:  the 5 HTML pages are ingested into a throwaway db, then e2e on it

Benchmark-only choices (each one keeps the run comparable, none changes how Watson thinks):
  * the web tool is off: crb forbids the internet in every mode;
  * the answer sent is Watson's SHOW text with the [file p.N] citation brackets removed
    (the cited page ids go in "cited" instead);
  * Watson's refusal "That is not in the documents." is sent as "I don't know.", the phrase
    CRAG scores as a missing answer (0) instead of a wrong one (-1).

Environment
    CRB_LLM_BASE          default http://127.0.0.1:8790/v1 (crb's token proxy, counts cost);
                          set to https://openrouter.ai/api/v1 to bypass it
    CRB_WATSON_DATA       where the collection dbs go, default data/crb
    CRB_PAGE_IMAGES=1     also attach the top 2 page images (needs a vision-capable model)
    CRB_FUSE=file         /retrieve fuses BM25 and embeddings per whole page (file) instead of per chunk; same
                          numbers as the offline tuning scripts (default chunk is within 0.5 of them)
    CRB_CHART_VISION=0    turn off the ingest-time chart reading (default on): chart-like pages
                          (lines of bare numbers) and near-empty pages get their .png read by the
                          vision model into a (chart) chunk; gold mode adds that reading to its page
    WATSON_LLM_MODEL, WATSON_REASONING_EFFORT, OPENROUTER_API_KEY as for Watson itself
    WATSON_EMBED_MODEL, WATSON_VEC_POOL, WATSON_RERANK, WATSON_RERANK_CANDS, WATSON_RERANK_TIMEOUT: retrieval
                          stack (README Settings); the version string reports the embedding model and the rerank
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docqa import embed, harness, ingest, rerank, store, vision  # noqa: E402
from docqa import llm as llm_mod  # noqa: E402

NAME = "watson-rag"
CHART_VISION = os.environ.get("CRB_CHART_VISION", "1") not in ("", "0", "false")
# /retrieve fuses BM25 and embeddings per "chunk" (default) or per whole "file" (= page), see store.search(fuse=)
FUSE = os.environ.get("CRB_FUSE", "chunk")
if FUSE not in ("chunk", "file"):
    raise ValueError("CRB_FUSE=%r is not one of chunk, file" % FUSE)
# crb stores this in run.json, so every run records which answer style and search settings ran
# format: crb-1+<answer style>+<search>+k<prefetch>+<embedding model>+<rerank: off or llm<candidates>>
#         [+vecall: vector list over every chunk][+filefuse][+img][+chart]
VERSION = "crb-1+%s+%s+k%d+%s+%s%s" % (harness.ANSWER_STYLE, (os.environ.get("WATSON_SEARCH") or "hybrid").lower(),
                                       harness.PREFETCH_K, embed.model_name(embed.resolve()),
                                       ("llm%dx%d%s" % (rerank.CANDS, rerank.EXCERPT_CHARS, "" if rerank.IN_ANSWERS else "ret"))
                                       if rerank.ENABLED else "off",
                                       ("+vecall" if store.default_vec_pool() is None else "")
                                       + ("+filefuse" if FUSE == "file" else "")
                                       + ("+img" if os.environ.get("CRB_PAGE_IMAGES", "") not in ("", "0", "false") else "")
                                       + ("+chart" if CHART_VISION else "")
                                       + ("+webvec" if os.environ.get("CRB_WEB_EMBED", "") not in ("", "0", "false") else ""))
DATA = Path(os.environ.get("CRB_WATSON_DATA", ROOT / "data" / "crb")).expanduser()
PAGE_IMAGES = os.environ.get("CRB_PAGE_IMAGES", "") not in ("", "0", "false")
# CRAG (web mode) builds a fresh db per question; embedding it on the Pi took 30-120 s per question
# (2026-12-02 run), so by default those small corpora are keyword-only. CRB_WEB_EMBED=1 embeds them.
WEB_EMBED = os.environ.get("CRB_WEB_EMBED", "") not in ("", "0", "false")
TOOLS = [t for t in harness.TOOLS if t["function"]["name"] != "web"]   # no internet in crb
REFUSAL = re.compile(r"\bnot in the (documents|pages|sources)\b", re.I)
IDK = "I don't know."
# The class benchmark is a frozen test set: Watson is tuned on ~/crb-tune only. These packs are
# refused unless the run is the official one (WATSON_OFFICIAL_RUN=1), so a plain `crb run` with
# the wrong CRB_DATA cannot score or leak the benchmark by accident.
BENCHMARK_PACKS = frozenset({"vidore_v3_hr", "vidore_v3_computer_science", "crag_task1"})
OFFICIAL_RUN = os.environ.get("WATSON_OFFICIAL_RUN", "") == "1"
store.STRICT = True   # a benchmark run must never score keyword-only search by accident


def check_allowed(collection: str) -> None:
    if collection in BENCHMARK_PACKS and not OFFICIAL_RUN:
        raise PermissionError(
            f"'{collection}' is a frozen benchmark pack; set WATSON_OFFICIAL_RUN=1 only for the official run "
            "(tuning runs use CRB_DATA=~/crb-tune)")


def is_non_answer(say: str) -> bool:
    """Watson's refusal or one of its failure replies: sent to crb as "I don't know." (scored 0,
    not as a wrong answer)."""
    text = (say or "").strip()
    return bool(REFUSAL.search(text)) or text in harness.FAILURE_SENTENCES
ANSWER_TIMEOUT = 110          # crb gives up at 120 s


def use_proxy(base: str) -> None:
    """Send every Watson model call through `base` (an OpenAI-compatible /v1 root)."""
    llm_mod.URL = base.rstrip("/") + "/chat/completions"
    vision.URL = llm_mod.URL   # ingest-time chart reading is counted too


# ------------------------------------------------------------------ one event loop for Watson

class Loop:
    """Watson is async and keeps one HTTP client per loop: run it all on one background loop."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="watson-loop").start()

    def submit(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop)


LOOP = Loop()
LOCK = threading.Lock()   # one ingest or answer at a time (crb is sequential anyway)


# ------------------------------------------------------------------ helpers

def db_of(collection: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", collection) or "collection"
    return DATA / safe / "docs.sqlite"


def page_id(file_name: str) -> str:
    """'Book__p24.md' -> 'Book__p24'; a citation label 'Book__p24.md Intro' -> 'Book__p24'."""
    m = re.match(r"(.+?)\.(md|html?)\b", file_name)
    return m.group(1) if m else file_name.split(" ")[0]


def build_db(src_files: list[Path], db: Path, vision: bool = False, embed: bool = True) -> dict:
    """Run Watson's ingest over exactly these files (linked into a temp folder).

    With vision, chart-like pages whose .md has a .png beside it get a (chart) chunk: the links
    point at the pack's real files, so ingest finds the page image next to the original."""
    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=db.parent, prefix=".src_"))
    try:
        for f in src_files:
            os.symlink(f.resolve(), tmp / f.name)
        with open(os.devnull, "w") as quiet:
            return ingest.run(str(tmp), str(db), vision=vision, out=quiet, embed=embed)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class CiteFilter:
    """Drops [file.md p.3]-style citation brackets from streamed text; keeps other brackets."""
    CITE = re.compile(r"\.(md|html?|pdf|docx|pptx|xlsx|csv)\b|\bp\.\s?\d", re.I)

    def __init__(self) -> None:
        self.held = ""

    def feed(self, text: str) -> str:
        out = []
        for ch in text:
            if self.held:
                self.held += ch
                if ch == "]":
                    if not self.CITE.search(self.held):
                        out.append(self.held)
                    self.held = ""
                elif len(self.held) > 200:      # not a citation: let it through
                    out.append(self.held)
                    self.held = ""
            elif ch == "[":
                self.held = ch
            else:
                out.append(ch)
        return "".join(out)

    def flush(self) -> str:
        rest, self.held = self.held, ""
        return rest


# ------------------------------------------------------------------ the four calls

def do_ingest(collection: str, directory: Path) -> int:
    check_allowed(collection)
    pages = sorted(Path(directory).glob("*.md"))
    if not pages:
        raise ValueError(f"no .md pages found in {directory}")
    with LOCK:
        build_db(pages, db_of(collection), vision=CHART_VISION)
    return len(pages)


def chart_readings(collection: str, page_ids: list) -> dict:
    """page id -> Watson's ingest-time chart reading of that page, for the pages that have one."""
    db = db_of(collection)
    if not (CHART_VISION and collection and db.exists()):
        return {}
    want = {f"{p}.md" for p in page_ids if p}
    conn = store.connect_ro(str(db))
    try:
        rows = conn.execute("SELECT f.name, c.text FROM chunks c JOIN files f ON f.id=c.file_id "
                            "WHERE c.kind='chart'").fetchall()
    finally:
        conn.close()
    return {page_id(name): text for name, text in rows if name in want}


def do_retrieve(collection: str, question: str, k: int) -> list[str]:
    check_allowed(collection)
    db = db_of(collection)
    if not db.exists():
        raise LookupError(f"collection '{collection}' is not ingested yet: call /ingest first")
    if not rerank.ENABLED:
        hits = store.search(str(db), [question], k=k, per_file=1, fuse=FUSE)
        return list(dict.fromkeys(page_id(h["file"]) for h in hits))[:k]
    hits = store.search(str(db), [question], k=max(k, rerank.CANDS), per_file=1, fuse=FUSE)
    texts = page_texts(db, [h["file"] for h in hits])
    hits = LOOP.submit(rerank.rerank(rerank.client(llm_mod.default_llm()), question, hits,
                                     excerpt=lambda h: texts.get(h["file"], h["text"]))).result(timeout=ANSWER_TIMEOUT)
    return list(dict.fromkeys(page_id(h["file"]) for h in hits))[:k]


def page_texts(db, files: list) -> dict:
    """file name -> the whole page: its chunks in order, joined (what the rerank model reads, cut to 600 characters)."""
    conn = store.connect_ro(str(db))
    try:
        marks = ",".join("?" * len(files))
        out: dict = {}
        for name, text in conn.execute("SELECT f.name, c.text FROM chunks c JOIN files f ON f.id=c.file_id "
                                       f"WHERE f.name IN ({marks}) ORDER BY c.id", files):
            out[name] = (out[name] + " " if name in out else "") + " ".join(text.split())
        return out
    finally:
        conn.close()


def answer_stream(req: dict, out: "queue.Queue"):
    """Run one answer; puts ("delta", text) items, then ("done", cited) or ("error", msg)."""
    question = (req.get("question") or "").strip()
    if not question:
        raise ValueError("missing 'question'")
    mode = req.get("mode", "e2e")
    check_allowed(req.get("collection", ""))
    tmp = None
    kwargs: dict = {"tools": TOOLS}
    if mode == "e2e":
        db = db_of(req.get("collection", ""))
        if not db.exists():
            raise LookupError(f"collection '{req.get('collection')}' is not ingested yet: call /ingest first")
        db = str(db)
        if PAGE_IMAGES:
            hits = LOOP.submit(harness.prefetch(db, [question], question, llm_mod.default_llm())).result(timeout=ANSWER_TIMEOUT)  # reranks only with WATSON_RERANK_SCOPE=all
            kwargs["hits"] = hits
            kwargs["images"] = page_images(req.get("collection_dir"), hits)
    elif mode == "gold":
        db = None
        ctx = req.get("context") or []
        kwargs["tools"] = []
        charts = chart_readings(req.get("collection", ""), [c.get("page_id") for c in ctx])
        hits = []
        for c in ctx:
            hits.append({"chunk_id": len(hits), "file": f"{c.get('page_id')}.md", "loc": "", "kind": "text",
                         "text": c.get("markdown") or "", "score": 1.0, "image_path": None})
            if c.get("page_id") in charts:    # Watson's own reading of this page's charts
                hits.append({"chunk_id": len(hits), "file": f"{c.get('page_id')}.md", "loc": "", "kind": "chart",
                             "text": charts[c["page_id"]], "score": 1.0, "image_path": None})
        kwargs["hits"] = hits
        kwargs["images"] = ([(f"{c.get('page_id')}.md", c["image_path"]) for c in ctx[:2]
                             if c.get("image_path") and os.path.exists(c["image_path"])]
                            if PAGE_IMAGES else [])
    elif mode == "web":
        tmp = Path(tempfile.mkdtemp(dir=DATA, prefix=".web_")) if DATA.exists() else Path(tempfile.mkdtemp())
        files = []
        for i, pg in enumerate(req.get("pages") or []):
            p = Path(pg.get("path", ""))
            if p.exists():
                link = tmp / "src" / f"{i}_{re.sub(r'[^A-Za-z0-9._-]', '_', (pg.get('page_name') or 'page'))[:60]}.html"
                link.parent.mkdir(exist_ok=True)
                shutil.copyfile(p, link)
                files.append(link)
        db = str(tmp / "docs.sqlite")
        if files:
            build_db(files, Path(db), embed=WEB_EMBED)
        else:
            store.open_db(db).close()
        if req.get("query_time"):
            question = f"(Asked at {req['query_time']}.) {question}"
        kwargs["use_rerank"] = False  # CRAG: ~5 web pages per question, reordering them is not worth a call
    else:
        raise ValueError(f"unknown mode '{mode}' (use e2e, gold or web)")

    state = {"say": [], "show_started": False, "refused": False}
    cites = CiteFilter()

    def on_event(ev):
        if ev["type"] == "say" and not ev.get("filler"):
            state["say"].append(ev["text"])
        elif ev["type"] == "show":
            if not state["show_started"]:
                state["show_started"] = True
                if is_non_answer(" ".join(state["say"])):
                    state["refused"] = True
                    out.put(("delta", IDK))
            if not state["refused"]:
                text = cites.feed(ev["delta"])
                if text:
                    out.put(("delta", text))

    try:
        fut = LOOP.submit(harness.answer(db, question, on_event=on_event, **kwargs))
        done = fut.result(timeout=ANSWER_TIMEOUT)
        if not state["refused"]:
            rest = cites.flush()
            if rest:
                out.put(("delta", rest))
        if not state["show_started"]:          # no SHOW at all: send the spoken answer
            say = done.get("say") or ""
            out.put(("delta", IDK if is_non_answer(say) else say))
        cited = [] if mode == "web" else list(dict.fromkeys(
            page_id(c) for c in done.get("citations") or [] if not c.startswith("http")))
        if mode == "gold" and not cited:
            cited = [c.get("page_id") for c in req.get("context") or [] if c.get("page_id")]
        out.put(("done", cited))
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def page_images(directory, hits) -> list:
    """Top-2 page PNGs for e2e (only when CRB_PAGE_IMAGES=1 and crb sent the pack folder)."""
    if not directory:
        return []
    picks = []
    for h in hits:
        png = Path(directory) / f"{page_id(h['file'])}.png"
        if png.exists() and all(str(png) != p for _, p in picks):
            picks.append((h["file"], str(png)))
        if len(picks) >= 2:
            break
    return picks


# ------------------------------------------------------------------ HTTP server

INGESTED_DIRS: dict[str, str] = {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        obj = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        if not isinstance(obj, dict):
            raise ValueError("request body must be a JSON object")
        return obj

    def do_GET(self):
        if self.path.split("?")[0] == "/health":
            self._json({"ok": True, "name": NAME, "version": VERSION})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            req = self._body()
            if path == "/ingest":
                for key in ("collection", "dir"):
                    if key not in req:
                        raise ValueError(f"missing '{key}'")
                n = do_ingest(req["collection"], Path(req["dir"]))
                INGESTED_DIRS[req["collection"]] = req["dir"]
                self._json({"ok": True, "pages": n})
            elif path == "/retrieve":
                for key in ("collection", "question"):
                    if key not in req:
                        raise ValueError(f"missing '{key}'")
                self._json({"pages": do_retrieve(req["collection"], req["question"], int(req.get("k", 10)))})
            elif path == "/answer":
                req.setdefault("collection_dir", INGESTED_DIRS.get(req.get("collection", "")))
                self._answer(req)
            else:
                self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, LookupError, PermissionError) as e:
            self._safe_error(400, str(e))
        except Exception as e:
            print(f"error on {path}: {e!r}", file=sys.stderr)
            self._safe_error(500, f"{type(e).__name__}: {e}")

    def _safe_error(self, status: int, msg: str) -> None:
        try:
            self._json({"error": msg}, status)
        except OSError:
            pass

    def _answer(self, req: dict) -> None:
        q: queue.Queue = queue.Queue()
        errors: list = []

        def work():
            try:
                with LOCK:
                    answer_stream(req, q)
            except Exception as e:  # noqa: BLE001 - reported to the harness below
                errors.append(e)
                q.put(("error", f"{type(e).__name__}: {e}"))

        threading.Thread(target=work, daemon=True).start()
        first = q.get()
        if first[0] == "error":                  # failed before any text: a clean HTTP error
            e = errors[0] if errors else None
            self._safe_error(400 if isinstance(e, (ValueError, LookupError, PermissionError)) else 502, first[1])
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def send(obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n")
            self.wfile.flush()

        item = first
        while True:
            kind, value = item
            if kind == "delta":
                send({"delta": value})
            elif kind == "done":
                send({"done": True, "cited": value})
                return
            else:                                 # error after some text: end the answer there
                print(f"answer failed mid-stream: {value}", file=sys.stderr)
                send({"done": True, "cited": []})
                return
            item = q.get()


def main() -> None:
    ap = argparse.ArgumentParser(description="Watson adapter for the class RAG benchmark (crb)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    use_proxy(os.environ.get("CRB_LLM_BASE", "http://127.0.0.1:8790/v1"))
    DATA.mkdir(parents=True, exist_ok=True)
    try:
        srv = ThreadingHTTPServer((a.host, a.port), Handler)
    except OSError as e:
        sys.exit(f"Cannot start on port {a.port}: {e.strerror}. Is another adapter running? Try --port {a.port + 1}.")
    print(f"{NAME} adapter on http://{a.host}:{a.port}  (model calls via {llm_mod.URL}; Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()

"""Background agent jobs: Watson hands work it cannot do itself to Hermes Agent.

Watson answers questions in a few seconds.  Some requests are jobs instead ("build a webpage on
chapter 6", "make a quiz from this report", "write a script that plots these numbers").  The
harness's delegate_task tool calls submit(); this module

  1. makes a task folder  <TASKS_DIR>/taskNN  and writes into it the request (prompt.txt) and the
     document text the job needs (source.md, taken from Watson's own index: the agent never sees
     the collection itself),
  2. runs one Hermes one-shot in that folder under bubblewrap: the whole filesystem read-only
     except the task folder and Hermes's own state; ~/.ssh is hidden,
  3. when the run ends, reads the RESULT: line and the files it made, and (optionally) copies an
     HTML deliverable into a GitHub Pages clone and pushes it.  git and the deploy key run here,
     outside the sandbox: the agent never sees them.

Ported from ME3 (tasks.py / tasks_mcp.py, Nov 2026).  Pure stdlib; the server polls poll().

Env
  WATSON_TASKS_DIR       task folders (default ~/sandbox)
  WATSON_HERMES          hermes binary (default: PATH, then ~/hermes-agent/.venv/bin/hermes)
  WATSON_AGENT_MODEL     model for the agent (default z-ai/glm-5.3-flash, via OpenRouter)
  WATSON_AGENT_TOOLSETS  Hermes toolsets (default file,terminal,code_execution; MCP servers come
                         from ~/.hermes/config.yaml)
  WATSON_TASK_BUDGET     wall-clock seconds per job (default 900)
  WATSON_TASK_MAX_TURNS  tool rounds per job (default 40)
  WATSON_MAX_TASKS       jobs at once (default 2)
  WATSON_PAGES_REPO, WATSON_PAGES_URL   publish HTML deliverables to GitHub Pages (both needed)
"""
from __future__ import annotations

import html as html_mod
import os
import re
import shutil
import subprocess
import sys
import time

TASKS_DIR = os.path.expanduser(os.environ.get("WATSON_TASKS_DIR", "~/sandbox"))
MODEL = os.environ.get("WATSON_AGENT_MODEL", "z-ai/glm-5.3-flash")
TOOLSETS = os.environ.get("WATSON_AGENT_TOOLSETS", "file,terminal,code_execution")
BUDGET_S = int(os.environ.get("WATSON_TASK_BUDGET", "900"))
MAX_TURNS = int(os.environ.get("WATSON_TASK_MAX_TURNS", "40"))
MAX_TASKS = int(os.environ.get("WATSON_MAX_TASKS", "2"))
PAGES_REPO = os.path.expanduser(os.environ.get("WATSON_PAGES_REPO", "").strip())
PAGES_URL = os.environ.get("WATSON_PAGES_URL", "").strip().rstrip("/")
SOURCE_CHARS = 240_000     # about 60k tokens of document text at most
OWN_FILES = ("prompt.txt", "run.log", "source.md")
INDEX_MARK = "<!-- tasks -->"

PROMPT = """You are a background worker for Watson, a document assistant. Do this job:

{request}

RULES
- Work only in the current folder. Never create, change or delete files anywhere else.
- {source_rule}
- A webpage: one self-contained index.html (inline CSS and JS, no external requests, no CDN), clean and \
readable, with headings, short paragraphs, and the key formulas, figures and tables the source has. \
Write formulas as readable HTML (sub/sup) or plain text, not LaTeX.
- A webpage is published on the public web. Use only what the job needs; leave out people's email \
addresses and phone numbers unless the job asks for them. Never put keys, passwords or file paths in it.
- When source.md starts with "Data found by Watson", use those numbers exactly as given.
- Keep it simple and working. Check your file once before you finish.
- Finish with one line that starts with RESULT: and says in one sentence what you made.
"""
SOURCE_RULE = ("The document text for this job is in source.md (from the user's own documents, with "
               "[file p.N] page markers). Base the content on it, keep its facts exact, and do not invent "
               "facts that are not in it. Its first and last pages may hold the end of the section before or "
               "the start of the next one: leave out anything that is not part of the job's topic.")
NO_SOURCE_RULE = "No document text came with this job; use general knowledge and the web tools you have."


class Tasks:
    def __init__(self, tasks_dir=TASKS_DIR, runner=None):
        self.dir = tasks_dir
        self.running = {}      # id -> {"proc", "dir", "request", "t0"}
        self.finished = {}     # id -> record (see _finish)
        self.runner = runner or subprocess.Popen   # tests pass a fake

    # ------------------------------------------------------------------ submit

    def submit(self, request, source_text=""):
        """Start a job.  Returns its record ({"id", "request", ...}) or raises RuntimeError."""
        request = (request or "").strip()
        if not request:
            raise RuntimeError("empty request")
        if len(self.running) >= MAX_TASKS:
            raise RuntimeError("%d jobs are already running; try again when one finishes" % len(self.running))
        hermes = find_hermes()
        if not hermes:
            raise RuntimeError("the agent (hermes) is not installed on this machine")
        os.makedirs(self.dir, exist_ok=True)
        nums = [int(d[4:]) for d in os.listdir(self.dir) if d.startswith("task") and d[4:].isdigit()]
        tid = "task%02d" % (max(nums) + 1 if nums else 1)
        tdir = os.path.join(self.dir, tid)
        os.makedirs(tdir)
        if source_text:
            with open(os.path.join(tdir, "source.md"), "w") as f:
                f.write(source_text[:SOURCE_CHARS])
        prompt_path = os.path.join(tdir, "prompt.txt")
        with open(prompt_path, "w") as f:
            f.write(PROMPT.format(request=request, source_rule=SOURCE_RULE if source_text else NO_SOURCE_RULE))
        cmd = [hermes, "chat", "--oneshot", "--query-file", prompt_path, "--in", tdir,
               "--max-turns", str(MAX_TURNS), "--run-budget", str(BUDGET_S), "--ignore-rules",
               "--provider", "openrouter", "-m", MODEL, "-t", TOOLSETS]
        env = dict(os.environ)
        key = openrouter_key()
        if key:
            env["OPENROUTER_API_KEY"] = key
        logf = open(os.path.join(tdir, "run.log"), "w")
        proc = self.runner(sandboxed(cmd, tdir), stdout=logf, stderr=subprocess.STDOUT, cwd=tdir, env=env,
                           start_new_session=True)
        logf.close()
        rec = {"id": tid, "request": request, "dir": tdir, "t0": time.time(), "proc": proc,
               "source_chars": min(len(source_text), SOURCE_CHARS)}
        self.running[tid] = rec
        return public(rec)

    # ------------------------------------------------------------------ poll

    def poll(self):
        """Move ended jobs to .finished.  Returns their records (each once)."""
        ended = []
        for tid, rec in list(self.running.items()):
            rc = rec["proc"].poll()
            if rc is None:
                if time.time() - rec["t0"] > BUDGET_S + 120:   # hermes ignored its own budget
                    rec["proc"].kill()
                continue
            del self.running[tid]
            ended.append(self._finish(rec, rc))
        return ended

    def _finish(self, rec, rc):
        tail = read_tail(os.path.join(rec["dir"], "run.log"))
        results = re.findall(r"RESULT:\s*(.+)", tail)
        files = sorted(f for f in os.listdir(rec["dir"])
                       if f not in OWN_FILES and os.path.isfile(os.path.join(rec["dir"], f)))
        ok = rc == 0 and bool(files or results)
        out = dict(rec, status="done" if ok else "failed", rc=rc, files=files,
                   result=(results[-1].strip() if results else last_line(tail))[:300],
                   seconds=round(time.time() - rec["t0"]), url=None)
        out.pop("proc", None)
        self.finished[rec["id"]] = out
        return public(out)

    def status(self):
        now = time.time()
        return {"running": [dict(public(r), seconds=round(now - r["t0"])) for r in self.running.values()],
                "finished": [public(r) for r in list(self.finished.values())[-10:]]}

    def main_file(self, tid):
        rec = self.finished.get(tid)
        if not rec or not rec["files"]:
            return None
        pages = [f for f in rec["files"] if f.lower().endswith((".html", ".htm"))]
        return "index.html" if "index.html" in pages else (pages or rec["files"])[0]

    # ------------------------------------------------------------------ publish

    def publish(self, tid):
        """Copy a finished job's files into the GitHub Pages clone and push.  Returns the URL or None."""
        rec = self.finished.get(tid)
        main = self.main_file(tid)
        if not (PAGES_REPO and PAGES_URL and rec and rec["status"] == "done" and main
                and main.lower().endswith((".html", ".htm"))):
            return None
        git = ["git", "-C", PAGES_REPO]
        try:   # the Pages repo may have moved on (pushes from elsewhere): start from the remote's main
            subprocess.run(git + ["pull", "-q", "--rebase", "origin", "main"], capture_output=True, timeout=90)
        except subprocess.TimeoutExpired:
            pass
        slug = time.strftime("%m%d-%H%M") + "-watson-" + tid
        dest = os.path.join(PAGES_REPO, slug)
        os.makedirs(dest, exist_ok=True)
        for name in rec["files"]:
            shutil.copy2(os.path.join(rec["dir"], name), os.path.join(dest, name))
        url = "%s/%s/%s" % (PAGES_URL, slug, "" if main == "index.html" else main)
        index = os.path.join(PAGES_REPO, "index.html")
        try:
            page = open(index).read()
            if INDEX_MARK in page:
                item = '<li><a href="%s/">%s</a> (%s)</li>' % (
                    slug, html_mod.escape(short(rec["request"], 80)), time.strftime("%b %d, %H:%M"))
                with open(index, "w") as f:
                    f.write(page.replace(INDEX_MARK, INDEX_MARK + "\n" + item, 1))
        except OSError:
            pass
        try:
            subprocess.run(git + ["add", "-A"], capture_output=True, timeout=60)
            c = subprocess.run(git + ["commit", "-q", "-m", "%s: %s" % (slug, short(rec["request"], 60))],
                               capture_output=True, text=True, timeout=60)
            p = subprocess.run(git + ["push", "-q", "origin", "HEAD:main"], capture_output=True, text=True, timeout=90)
        except subprocess.TimeoutExpired:
            return None
        if c.returncode or p.returncode:
            print("[agent_tasks] publish %s failed: %s" % (tid, (c.stderr + p.stderr).strip()[:300]),
                  file=sys.stderr, flush=True)
            return None
        rec["url"] = url
        return url


def wait_live(url, timeout_s=180, every_s=5, get=None):
    """Wait until a just-pushed GitHub Pages URL answers 200 (a build takes about 30-60 s).  True when live."""
    import urllib.request
    get = get or (lambda u: urllib.request.urlopen(urllib.request.Request(u, method="HEAD"), timeout=10).status)
    t0 = time.time()
    while True:
        try:
            if get(url) == 200:
                return True
        except Exception:          # 404 until the build is done, or a network hiccup
            pass
        if time.time() - t0 + every_s > timeout_s:
            return False
        time.sleep(every_s)


# ---------------------------------------------------------------------- helpers

def public(rec):
    return {k: v for k, v in rec.items() if k not in ("proc", "dir", "t0")}


def find_hermes():
    for cand in (os.environ.get("WATSON_HERMES"), shutil.which("hermes"),
                 os.path.expanduser("~/hermes-agent/.venv/bin/hermes"), os.path.expanduser("~/.local/bin/hermes")):
        if cand and os.path.exists(cand):
            return cand
    return None


def openrouter_key():
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    for path in ("~/.hermes/.env", "~/me3/.env"):
        path = os.path.expanduser(path)
        if os.path.exists(path):
            for line in open(path):
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.strip().split("=", 1)[1].strip('"')
    return None


def sandboxed(cmd, tdir):
    """bubblewrap (Linux): everything read-only except the task folder and Hermes's own state;
    ~/.ssh hidden (the GitHub deploy key lives there).  No bwrap (the Mac): run as is."""
    if not shutil.which("bwrap"):
        return cmd
    home = os.path.expanduser("~")
    args = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--unshare-pid", "--die-with-parent"]
    for d in (tdir, os.path.join(home, ".hermes"), os.path.join(home, ".cache")):
        os.makedirs(d, exist_ok=True)
        args += ["--bind", d, d]
    if os.path.isdir(os.path.join(home, ".ssh")):
        args += ["--tmpfs", os.path.join(home, ".ssh")]
    return args + ["--chdir", tdir, "--"] + cmd


def read_tail(path, nbytes=6000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - nbytes))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def last_line(text):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def short(s, n):
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "…"


# ---------------------------------------------------------------------- document text for a job

PAGE = re.compile(r"^p\.(\d+)$")
PAGE_MARGIN = 1     # extra pages passed on each side of the asked range


def _chunks(db, file=None):
    """(file name, page, kind, text) for every chunk with a page location; file: part of the name."""
    import sqlite3
    con = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
    try:
        rows = con.execute(
            "SELECT f.name, c.loc, c.kind, c.text FROM chunks c JOIN files f ON f.id = c.file_id "
            "WHERE c.loc LIKE 'p.%' AND (? IS NULL OR f.name LIKE ?) ORDER BY f.name, c.id",
            (file, "%%%s%%" % file if file else None)).fetchall()
    finally:
        con.close()
    return [(name, int(PAGE.match(loc).group(1)), kind, text) for name, loc, kind, text in rows if PAGE.match(loc or "")]


def _format(picked):
    picked = sorted(picked, key=lambda p: (p[0], p[1], p[2] != "text"))
    out = []
    for name, page, kind, text in picked:
        body = text.split("\n", 1)[1] if text.count("\n") and " > " in text.split("\n", 1)[0] else text
        tag = "" if kind == "text" else " (%s)" % kind
        out.append("[%s p.%d]%s\n%s" % (name, page, tag, body.strip()))
    return "\n\n".join(out)


def source_text(db, file=None, pages=None, query=None, limit_chunks=40):
    """The document text a job needs, as markdown with [file p.N] markers.

    pages "193-237" (or "193") with an optional file name part: every chunk on those pages (plus
    PAGE_MARGIN on each side), in page order (text, tables, math transcriptions, picture captions).
    Otherwise query: the top limit_chunks search hits, widened to the whole pages they sit on.
    db is a path to docs.sqlite.
    """
    from docqa import store
    if pages:
        m = re.match(r"\s*p?\.?\s*(\d+)\s*(?:[-–to]+\s*p?\.?\s*(\d+))?\s*$", str(pages))
        if not m:
            raise ValueError("pages must look like 193-237")
        lo = int(m.group(1))
        hi = int(m.group(2) or lo)
        if hi < lo:
            lo, hi = hi, lo
        hi = min(hi, lo + 79)                      # 80 pages at most
        lo, hi = max(1, lo - PAGE_MARGIN), hi + PAGE_MARGIN   # the model's range is often one page off
        picked = [c for c in _chunks(db, file) if lo <= c[1] <= hi]
        if not picked:
            raise ValueError("no text found on pages %d-%d%s" % (lo, hi, " of %s" % file if file else ""))
        names = {c[0] for c in picked}
        if len(names) > 1 and not file:
            raise ValueError("pages %d-%d exist in several files (%s); name the file" % (
                lo, hi, ", ".join(sorted(names)[:4])))
        return _format(picked)
    if query:
        hits = store.search(db, [query], limit_chunks, per_file=limit_chunks)
        wanted, loose = set(), []
        for h in hits:
            m = PAGE.match(h.get("loc") or "")
            if m:
                wanted.add((h["file"], int(m.group(1))))
            else:                                   # slides, sheets, sections: the hit itself
                loose.append("[%s %s] (%s)\n%s" % (h["file"], h.get("loc") or "", h["kind"], h["text"]))
        paged = _format([c for c in _chunks(db) if (c[0], c[1]) in wanted]) if wanted else ""
        return "\n\n".join(x for x in [paged] + loose if x)
    return ""

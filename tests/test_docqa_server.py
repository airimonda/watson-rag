"""docqa.server (Watson Pilot): endpoints with a fake harness, a fake speaker and a fake ingest subprocess.
No network, no audio.  Run: ./venv/bin/python tests/test_docqa_server.py"""
import asyncio
import io
import json
import os
import sys
import tempfile
import threading
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fastapi.testclient import TestClient

from docqa import embed, harness, server, store

embed.set_embedder(None)  # no model load in these tests
from docqa.speak import Speaker


# ---------------------------------------------------------------- helpers

def make_collection(data, name="demo", with_image=True):
    folder = os.path.join(data, name)
    os.makedirs(os.path.join(folder, "media"), exist_ok=True)
    conn = store.open_db(os.path.join(folder, "docs.sqlite"))
    conn.execute("INSERT INTO files(id, name, ext, status, n_chunks) VALUES (1, 'fleet report.pdf', '.pdf', 'ingested', 2)")
    conn.execute("INSERT INTO files(id, name, ext, status) VALUES (2, 'a.zip', '.zip', 'unpacked')")
    store.add_chunk(conn, 1, "p.3", "", "text", "fleet report.pdf\nThe fleet has 18 reefer trucks.")
    store.add_chunk(conn, 1, "p.4", "", "caption", "fleet report.pdf (image)\nBar chart",
                    "media/chart.png" if with_image else None)
    conn.commit()
    conn.close()
    with open(os.path.join(folder, "media", "chart.png"), "wb") as f:
        f.write(b"\x89PNG fake")
    with open(os.path.join(data, "secret.txt"), "w") as f:
        f.write("top secret")
    return folder


def fake_answer(script=None, calls=None):
    """A stand-in for harness.answer: plays events from `script` (list of events), then 'done'."""
    async def answer(db, question, history=None, on_event=None, llm=None):
        if calls is not None:
            calls.append({"db": db, "question": question, "history": history})
        events = script or [
            {"type": "say", "text": "Let me check.", "filler": True},
            {"type": "step", "tool": "search_docs", "args": {"queries": ["fleet"]}, "ms": 12},
            {"type": "say", "text": "Eighteen trucks."},
            {"type": "show", "delta": "18 trucks "},
            {"type": "show", "delta": "[fleet report.pdf p.3]"},
        ]
        for ev in events:
            await asyncio.sleep(0.01)
            on_event(ev)
        done = {"type": "done", "say": "Eighteen trucks.", "show": "18 trucks [fleet report.pdf p.3]",
                "citations": ["fleet report.pdf p.3"], "rounds": 2, "used_web": False,
                "timings": {"first_say_ms": 40, "first_audio_ms": 40, "total_ms": 90, "rounds_ms": [30, 40]},
                "cost_usd": 0.0012, "web_cost_usd": 0.0, "steps": [e for e in events if e["type"] == "step"],
                "error": None}
        on_event(done)
        return done
    return answer


async def hang_answer(db, question, history=None, on_event=None, llm=None):
    on_event({"type": "say", "text": "Working on it."})
    await asyncio.sleep(60)


def parse_sse(text):
    return [json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:")]


def fake_speaker(played):
    """A Speaker whose synth/play are instant fakes; play takes 50 ms."""
    def play(rate, pcm):
        played.append(pcm.decode())
        time.sleep(0.05)
    return Speaker(enabled=True, synth=lambda text: (22050, text.encode()), play=play)


def read_log(data):
    with open(os.path.join(data, "pilot_log.jsonl")) as f:
        return [json.loads(line) for line in f]


class Env:
    def __init__(self, speak=False, speaker=None, voice=None):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = self.tmp.name
        make_collection(self.data)
        self.app = server.create_app(self.data, speak=speak, speaker=speaker, voice=voice)
        self.pilot = self.app.state.pilot

    def __enter__(self):
        self.client = TestClient(self.app).__enter__()
        return self

    def __exit__(self, *exc):
        self.client.__exit__(*exc)
        self.tmp.cleanup()


# ---------------------------------------------------------------- tests

def test_page_and_marked_served():
    with Env() as e:
        r = e.client.get("/")
        assert r.status_code == 200 and "<title>Watson</title>" in r.text and "Watson Pilot" not in r.text
        assert 'src="/marked.min.js"' in r.text
        import re
        external = re.findall(r'(?:src|href)="(https?://[^"]+)"', r.text)
        assert not external, external
        m = e.client.get("/marked.min.js")
        assert m.status_code == 200 and "marked" in m.text[:200]


def test_katex_served_locally():
    import re
    with Env() as e:
        page = e.client.get("/").text
        for want in ('href="/katex/katex.min.css"', 'src="/katex/katex.min.js"', 'src="/katex/auto-render.min.js"'):
            assert want in page, want
        # everything the page loads comes from this server (it must work without internet)
        assert not re.findall(r'(?:src|href)="(?:https?:)?//', page)
        js = e.client.get("/katex/katex.min.js")
        assert js.status_code == 200 and "javascript" in js.headers["content-type"] and "katex" in js.text[:3000].lower()
        ar = e.client.get("/katex/auto-render.min.js")
        assert ar.status_code == 200 and "renderMathInElement" in ar.text
        css = e.client.get("/katex/katex.min.css")
        assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
        assert not re.findall(r"url\(\s*['\"]?(?:https?:)?//", css.text)       # no remote fonts
        fonts = re.findall(r"url\((fonts/[^)]+)\)", css.text)
        assert fonts and all(f.endswith(".woff2") for f in fonts)
        for f in fonts:                                                       # every font the css names exists
            r = e.client.get("/katex/" + f)
            assert r.status_code == 200 and r.headers["content-type"] == "font/woff2" and len(r.content) > 1000, f
        # only files inside docqa/ui/katex are served
        for bad in ("/katex/../display.html", "/katex/%2e%2e/display.html", "/katex/fonts/../../server.py", "/katex/nothing.js",
                    "/katex/LICENSE"):
            assert e.client.get(bad).status_code == 404, bad
        # the page keeps formulas away from marked and hands them to KaTeX
        assert "renderMathInElement" in page and "protectMath" in page


def test_dbs_list_and_select():
    with Env() as e:
        os.makedirs(os.path.join(e.data, "empty"))                # no docs.sqlite: not a collection
        d = e.client.get("/api/dbs").json()
        assert [c["name"] for c in d["collections"]] == ["demo"], d
        c = d["collections"][0]
        assert c["files"] == 1 and c["chunks"] == 2 and c["created"] > 0      # the unpacked zip is not a file
        assert c["label"] == "demo" and d["selected"] == "demo" and d["speaking"] is False
        assert e.client.post("/api/dbs/select", json={"name": "demo"}).json() == {"selected": "demo"}
        assert e.client.post("/api/dbs/select", json={"name": "../x"}).status_code == 404
        assert e.client.post("/api/dbs/select", json={"name": "nope"}).status_code == 404


def test_ask_sse_event_order_and_log():
    orig = harness.answer
    harness.answer = fake_answer()
    try:
        with Env() as e:
            r = e.client.post("/api/ask", json={"question": "How many trucks?", "session": "s1"})
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
            evs = parse_sse(r.text)
            kinds = [x["type"] for x in evs]
            assert kinds == ["turn", "say", "step", "say", "show", "show", "done", "final"], kinds
            assert evs[0]["turn_id"] and evs[1]["filler"] is True
            final = evs[-1]
            assert final["status"] == "ok" and final["timings"]["first_audio_ms"] is None    # --no-speak
            assert final["timings"]["total_ms"] == 90 and final["timings"]["first_audio_queued_ms"] == 40
            log = read_log(e.data)
            assert len(log) == 1 and log[0]["kind"] == "turn" and log[0]["question"] == "How many trucks?"
            assert log[0]["say"] == "Eighteen trucks." and log[0]["steps"][0]["tool"] == "search_docs"
            assert log[0]["db"] == "demo" and log[0]["model"] and log[0]["cost_usd"] == 0.0012
            assert e.client.post("/api/ask", json={"question": "  "}).status_code == 400
    finally:
        harness.answer = orig


def test_history_keeps_last_four_per_session():
    calls = []
    orig = harness.answer
    harness.answer = fake_answer(calls=calls)
    try:
        with Env() as e:
            for i in range(6):
                e.client.post("/api/ask", json={"question": "q%d" % i, "session": "a"})
            e.client.post("/api/ask", json={"question": "other", "session": "b"})
            assert calls[0]["history"] == [] and calls[5]["history"][0]["question"] == "q1"
            assert [h["question"] for h in calls[5]["history"]] == ["q1", "q2", "q3", "q4"]
            assert calls[6]["history"] == []
            assert calls[0]["db"].endswith(os.path.join("demo", "docs.sqlite"))
    finally:
        harness.answer = orig


def test_speaking_events_and_first_audio():
    played = []
    orig = harness.answer
    harness.answer = fake_answer()
    try:
        with Env(speaker=fake_speaker(played)) as e:
            r = e.client.post("/api/ask", json={"question": "go"})
            evs = parse_sse(r.text)
            kinds = [x["type"] + ":" + x.get("state", "") for x in evs]
            assert played == ["Let me check.", "Eighteen trucks."], played          # every sentence, in order
            assert kinds.count("speaking:start") == 2 and kinds.count("speaking:end") == 2, kinds
            assert kinds[-1] == "final:" and kinds.index("speaking:end") < len(kinds) - 1
            fa = evs[-1]["timings"]["first_audio_ms"]
            assert fa is not None and 0 < fa < 5000
            assert e.client.get("/api/dbs").json()["speaking"] is True
    finally:
        harness.answer = orig


def test_stop_cancels_answer_and_speech():
    played = []
    orig = harness.answer
    harness.answer = hang_answer
    result = {}
    try:
        with Env(speaker=fake_speaker(played)) as e:
            def ask():
                result["r"] = e.client.post("/api/ask", json={"question": "slow one"})
            th = threading.Thread(target=ask)
            th.start()
            for _ in range(200):                                   # wait until the answer is running
                if e.pilot.turn is not None and e.pilot.turn.task is not None:
                    break
                time.sleep(0.01)
            time.sleep(0.2)
            assert not e.pilot.turn.task.done()
            assert e.client.post("/api/stop").json() == {"stopped": True}
            th.join(10)
            assert not th.is_alive()
            evs = parse_sse(result["r"].text)
            kinds = [x["type"] for x in evs]
            assert "stopped" in kinds and kinds[-1] == "final" and evs[-1]["status"] == "stopped", kinds
            assert e.pilot.turn.task.done() and not e.pilot.speaker.busy
            assert e.client.post("/api/stop").json() == {"stopped": False}          # nothing left to stop
            log = read_log(e.data)
            assert log[-1]["status"] == "stopped"
    finally:
        harness.answer = orig


def test_new_question_cancels_previous():
    orig = harness.answer
    harness.answer = hang_answer
    result = {}
    try:
        with Env() as e:
            th = threading.Thread(target=lambda: result.update(r=e.client.post("/api/ask", json={"question": "one"})))
            th.start()
            for _ in range(200):
                if e.pilot.turn is not None and e.pilot.turn.task is not None:
                    break
                time.sleep(0.01)
            time.sleep(0.1)
            harness.answer = fake_answer()
            r2 = e.client.post("/api/ask", json={"question": "two"})
            th.join(10)
            assert not th.is_alive()
            assert parse_sse(result["r"].text)[-1]["status"] == "stopped"
            assert parse_sse(r2.text)[-1]["status"] == "ok"
    finally:
        harness.answer = orig


def test_media_serves_and_rejects_traversal():
    with Env() as e:
        r = e.client.get("/api/media/demo/chart.png")
        assert r.status_code == 200 and r.content.startswith(b"\x89PNG")
        for bad in ("../docs.sqlite", "..%2Fdocs.sqlite", "%2e%2e/docs.sqlite", "../../secret.txt",
                    "..%2F..%2Fsecret.txt", "/etc/passwd", "%2Fetc%2Fpasswd", "nope.png", ""):
            r = e.client.get("/api/media/demo/" + bad)
            assert r.status_code in (404, 405) and b"secret" not in r.content, (bad, r.status_code)
        for bad in ("..", ".", "%2e%2e", "nope", ".hidden"):
            assert e.client.get("/api/media/%s/chart.png" % bad).status_code == 404, bad
        os.symlink(os.path.join(e.data, "secret.txt"), os.path.join(e.data, "demo", "media", "link.txt"))
        assert e.client.get("/api/media/demo/link.txt").status_code == 404          # symlink out of the folder


def test_chunk_and_cite():
    with Env() as e:
        c = e.client.get("/api/chunk/2").json()
        assert c["file"] == "fleet report.pdf" and c["loc"] == "p.4" and c["image"] == "/api/media/demo/chart.png"
        assert e.client.get(c["image"]).status_code == 200
        assert e.client.get("/api/chunk/999").status_code == 404
        d = e.client.get("/api/cite", params={"label": "fleet report.pdf p.3"}).json()
        assert len(d["chunks"]) == 1 and "18 reefer trucks" in d["chunks"][0]["text"] and d["chunks"][0]["image"] is None
        assert e.client.get("/api/cite", params={"label": "nothing.pdf p.1"}).json()["chunks"] == []
        assert e.client.get("/api/chunk/1", params={"collection": "../x"}).status_code == 404


class FakeProc:
    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode


def test_ingest_starts_subprocess_and_progress_parses():
    spawned = []
    procs = []

    def fake_spawn(zip_path, db_path, log_path):
        assert zipfile.is_zipfile(zip_path), "upload must be on disk before the subprocess starts"
        spawned.append((zip_path, db_path, log_path))
        conn = store.open_db(db_path)
        conn.execute("INSERT INTO files(id, name, ext, bytes, status, n_chunks, n_images) VALUES (1,'a.txt','.txt',100,'ingested',2,0)")
        conn.execute("INSERT INTO files(id, name, ext, bytes, status, n_chunks) VALUES (2,'b.pdf','.pdf',2000,'skipped',0)")
        conn.commit()
        lines = [dict(phase="A", files_done=1, files_total=2, chunks=2, images_pending=1, images_done=0,
                      images_skipped=0, images_failed=0, cost_usd=0.0, elapsed_s=1.0, file="a.txt"),
                 dict(phase="A", files_done=2, files_total=2, chunks=2, images_pending=1, images_done=0,
                      images_skipped=0, images_failed=0, cost_usd=0.0, elapsed_s=3.0, file="b.pdf")]
        with open(log_path, "w") as f:
            for ln in lines:
                f.write(json.dumps(ln) + "\n")
        store.set_progress(conn, lines[-1])
        conn.close()
        p = FakeProc()
        procs.append(p)
        return p

    orig = server.spawn_ingest
    server.spawn_ingest = fake_spawn
    try:
        with Env() as e:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("a.txt", "hello")
            body = buf.getvalue()
            assert e.client.get("/api/ingest/progress").json()["phase"] == "idle"
            assert e.client.post("/api/ingest", files={"file": ("notes.txt", b"x")}).status_code == 400
            r = e.client.post("/api/ingest", files={"file": ("My Docs.zip", body, "application/zip")})
            assert r.status_code == 200, r.text
            name = r.json()["name"]
            assert name.startswith("My_Docs-") and len(spawned) == 1
            assert spawned[0][1] == os.path.join(e.data, name, "docs.sqlite")
            # only one at a time
            assert e.client.post("/api/ingest", files={"file": ("x.zip", body)}).status_code == 409 and len(spawned) == 1
            st = e.client.get("/api/ingest/progress").json()
            assert st["running"] is True and st["phase"] == "A" and st["name"] == name
            assert st["progress"]["files_done"] == 2 and "types" not in st
            # the new collection is listed and can be asked about while the job still runs
            d = e.client.get("/api/dbs").json()
            new = [c for c in d["collections"] if c["name"] == name][0]
            assert new["ingesting"] is True and new["files"] == 2
            # finish: the subprocess prints "done" and exits 0
            conn = store.open_db(spawned[0][1])
            done = dict(phase="done", files_done=2, files_total=2, chunks=2, images_pending=0, images_done=0,
                        images_skipped=0, images_failed=0, cost_usd=0.0, elapsed_s=4.0)
            store.set_progress(conn, done)
            conn.close()
            with open(spawned[0][2], "a") as f:
                f.write(json.dumps(done) + "\n")
            procs[0].returncode = 0
            st = e.client.get("/api/ingest/progress").json()
            assert st["running"] is False and st["phase"] == "done", st
            hdr, rows = st["types"]["header"], st["types"]["rows"]
            assert hdr[:5] == ["type", "files", "ok", "skipped", "error"] and "recall@8" not in hdr
            by = {r[0]: r for r in rows}
            assert sorted(by) == [".pdf", ".txt", "all"] and rows[-1][0] == "all", rows
            assert by[".txt"][1:5] == ["1", "1", "0", "0"] and by[".pdf"][1:5] == ["1", "0", "1", "0"]
            assert not os.path.exists(os.path.join(e.data, name, "source.zip"))       # upload removed when done
            # a second ingest may start now
            assert e.client.post("/api/ingest", files={"file": ("x.zip", body)}).status_code in (200, 409)
    finally:
        server.spawn_ingest = orig


def test_ingest_failure_reports_error():
    def fake_spawn(zip_path, db_path, log_path):
        with open(log_path + ".err", "w") as f:
            f.write("Traceback...\nBadZipFile: not a zip")
        open(log_path, "w").close()
        p = FakeProc()
        p.returncode = 1
        return p

    orig = server.spawn_ingest
    server.spawn_ingest = fake_spawn
    try:
        with Env() as e:
            e.client.post("/api/ingest", files={"file": ("bad.zip", b"not a zip")})
            st = e.client.get("/api/ingest/progress").json()
            assert st["phase"] == "error" and "BadZipFile" in st["error"], st
    finally:
        server.spawn_ingest = orig


# ---------------------------------------------------------------- the demo screen (/display)

def subscribe(e):
    """A fake /api/events subscriber: a queue on the server's loop that collects every published message."""
    box = {}

    async def sub():
        box["q"] = asyncio.Queue()
        e.pilot.subscribers.add(box["q"])
    asyncio.run_coroutine_threadsafe(sub(), e.pilot.loop).result(5)
    return box["q"]


def drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def test_display_page_is_the_only_page():
    import re
    with Env() as e:
        r = e.client.get("/")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/html") and "Watson" in r.text
        page = r.text
        # the old address still works and gives the same page; the pilot page is gone
        old = e.client.get("/display")
        assert old.status_code == 200 and old.text == page
        assert not os.path.exists(os.path.join(server.UI_DIR, "pilot.html"))
        assert e.client.get("/pilot.html").status_code == 404
        assert e.client.post("/api/rate", json={"turn_id": "x", "rating": "up"}).status_code in (404, 405)   # no ratings
        # everything it loads comes from this server (a demo room may have no internet)
        assert not re.findall(r'(?:src|href)="(?:https?:)?//', page)
        assert not re.findall(r"url\(\s*['\"]?(?:https?:)?//", page) and "fonts.googleapis" not in page
        for want in ('src="/marked.min.js"', 'src="/katex/katex.min.js"', 'src="/katex/auto-render.min.js"', 'href="/katex/katex.min.css"',
                     "protectMath", "renderMathInElement", "/api/events", "/api/ingest/progress", "/api/display/stats", "/api/cite",
                     "/api/ingest", "/api/ingest/url", "/api/dbs/select", "/api/voice", "/api/ask", "/api/stop", "prefers-reduced-motion"):
            assert want in page, want
        # the markup (scripts left out) holds exactly the operator controls and nothing else to press
        markup = re.sub(r"<script\b.*?</script>", "", page, flags=re.S)
        assert re.findall(r"<button\b[^>]*\bid=\"(\w+)\"", markup) == ["coll", "typebtn", "jobclose"]   # collection menu, Type a question, close the agent result
        assert len(re.findall(r"<button\b", markup)) == 3
        assert len(re.findall(r"<input\b", markup)) == 2                                    # the file picker and the ask line
        assert 'type="file"' in markup and 'accept=".zip' in markup and 'id="askin"' in markup and "Ask Watson" in markup
        assert "<textarea" not in markup and "<select" not in markup and "<form" not in markup
        assert 'aria-haspopup="menu"' in markup and 'id="menu"' in markup
        assert "Drop a .zip to read it" in markup and "Already reading another zip" in page
        fonts = re.findall(r"url\((/fonts/[^)]+)\)", page)
        assert len(fonts) == 2, fonts
        for f in fonts:
            rr = e.client.get(f)
            assert rr.status_code == 200 and rr.headers["content-type"] == "font/woff2" and rr.content[:4] == b"wOF2", f
        for bad in ("/fonts/nothing.woff2", "/fonts/..%2Fdisplay.html", "/fonts/%2e%2e/display.html", "/fonts/inter-latin-var.txt", "/fonts/"):
            assert e.client.get(bad).status_code in (404, 405), bad


def test_events_carry_typed_turn_events():
    orig = harness.answer
    harness.answer = fake_answer()
    try:
        with Env() as e:
            q = subscribe(e)
            r = e.client.post("/api/ask", json={"question": "How many trucks?", "session": "s1"})
            own = parse_sse(r.text)                                   # /api/ask keeps its own stream, unchanged
            assert [x["type"] for x in own] == ["turn", "say", "step", "say", "show", "show", "done", "final"]
            time.sleep(0.1)
            evs = drain(q)
            assert all(x["type"] == "turn_event" for x in evs), [x["type"] for x in evs]    # typed: no voice_turn marker
            assert [x["ev"] for x in evs] == own                      # the same events, in the same order
            assert len({x["turn_id"] for x in evs}) == 1 and evs[0]["turn_id"] == own[0]["turn_id"]
            first = evs[0]["ev"]
            assert first["question"] == "How many trucks?" and first["voice"] is False and first["db"] == "demo"
    finally:
        harness.answer = orig


def test_events_carry_speaking_stopped_and_error():
    played = []
    orig = harness.answer
    try:
        harness.answer = fake_answer()
        with Env(speaker=fake_speaker(played)) as e:                  # speaking start/end of every sentence
            q = subscribe(e)
            e.client.post("/api/ask", json={"question": "q"})
            time.sleep(0.1)
            kinds = [(x["ev"]["type"], x["ev"].get("state")) for x in drain(q)]
            assert ("speaking", "start") in kinds and ("speaking", "end") in kinds and kinds[-1][0] == "final", kinds
        harness.answer = hang_answer                                  # stopped
        with Env() as e:
            q = subscribe(e)

            def go():
                e.client.post("/api/ask", json={"question": "slow one"})
            t = threading.Thread(target=go)
            t.start()
            for _ in range(100):
                if e.pilot.turn is not None and e.pilot.turn.history[-1:] and e.pilot.turn.history[-1]["type"] == "say":
                    break
                time.sleep(0.02)
            assert e.client.post("/api/stop").json() == {"stopped": True}
            t.join(5)
            kinds = [x["ev"]["type"] for x in drain(q)]
            assert kinds == ["turn", "say", "stopped", "final"], kinds
        async def boom(db, question, history=None, on_event=None, llm=None):
            raise RuntimeError("model down")
        harness.answer = boom                                         # error
        with Env() as e:
            q = subscribe(e)
            e.client.post("/api/ask", json={"question": "q"})
            time.sleep(0.1)
            evs = [x["ev"] for x in drain(q)]
            assert [x["type"] for x in evs] == ["turn", "error", "final"] and "model down" in evs[1]["message"]
            assert evs[2]["status"] == "error"
    finally:
        harness.answer = orig


def test_replay_gives_a_screen_that_joins_late_the_current_turn():
    orig = harness.answer
    harness.answer = fake_answer()
    try:
        with Env() as e:
            assert e.pilot.replay_events() == []                     # nothing asked yet
            e.client.post("/api/ask", json={"question": "How many trucks?"})
            rep = e.pilot.replay_events()
            assert [x["ev"]["type"] for x in rep] == ["turn", "say", "step", "say", "show", "show", "done", "final"]
            assert all(x["type"] == "turn_event" and x["replay"] is True for x in rep)
            e.pilot.last_done = time.monotonic() - server.REPLAY_FRESH_S - 1          # long finished: not replayed
            assert e.pilot.replay_events() == []
    finally:
        harness.answer = orig
    harness.answer = hang_answer                                     # still running: replayed whatever its age
    try:
        with Env() as e:
            t = threading.Thread(target=lambda: e.client.post("/api/ask", json={"question": "slow"}))
            t.start()
            for _ in range(100):
                if e.pilot.turn is not None and len(e.pilot.turn.history) >= 2:
                    break
                time.sleep(0.02)
            rep = e.pilot.replay_events()
            assert [x["ev"]["type"] for x in rep][:2] == ["turn", "say"]
            e.client.post("/api/stop")
            t.join(5)
    finally:
        harness.answer = orig


def test_display_stats_for_the_screen():
    with Env() as e:
        folder = os.path.join(e.data, "demo")
        conn = store.open_db(os.path.join(folder, "docs.sqlite"))
        rows = [(3, "ops 2025.xlsx", "xlsx", "ingested"), (4, "survey.csv", "csv", "ingested"), (5, "notes.md", "md", "ingested"),
                (6, "broken.docx", "docx", "error"), (7, "big.pdf", "pdf", "skipped"), (8, "photo.jpg", "jpg", "ingested"),
                (9, "weird.xyz", "xyz", "ingested")]
        for r in rows:
            conn.execute("INSERT INTO files(id, name, ext, status) VALUES (?,?,?,?)", r)
        store.add_chunk(conn, 3, "sheet Sales", "", "schema", "ops 2025.xlsx \u203a table\nTable t_ops_2025")
        store.add_chunk(conn, 5, "Intro", "", "text", "notes.md \u203a Quarterly notes \u203a Intro\nHello")
        conn.execute("INSERT INTO tables(name, file, sheet, columns_json, n_rows) VALUES ('t_ops_2025','ops 2025.xlsx','Sales','[]',48)")
        conn.execute("INSERT INTO tables(name, file, sheet, columns_json, n_rows) VALUES ('t_ops_2025_b','ops 2025.xlsx','Roster','[]',5)")
        conn.execute("INSERT INTO images(file_id, loc, path, status) VALUES (8, '', 'media/chart.png', 'done')")
        conn.execute("INSERT INTO images(file_id, loc, path, status) VALUES (8, '', 'media/chart.png', 'error')")
        conn.commit()
        conn.close()
        st = e.client.get("/api/display/stats").json()
        assert st["collection"] == "demo" and st["label"] == "demo" and st["source"] == "demo.zip"
        assert st["files"] == 8 and st["skipped"] == 2                  # the unpacked zip is not a file; skipped + error
        assert st["passages"] == 4 and st["images_described"] == 1
        assert st["spreadsheets"] == 1                                    # two sheets of one file
        by = {t["key"]: t["n"] for t in st["types"]}
        assert by == {"pdf": 2, "word": 1, "slides": 0, "sheets": 2, "text": 1, "images": 1, "other": 1}, by
        ex = st["examples"]                                               # built from this collection, three, generic
        assert len(ex) == 3 and any("Quarterly notes" in x or "fleet report" in x for x in ex), ex
        assert any("ops 2025" in x and "spreadsheet" in x for x in ex), ex
        assert e.client.get("/api/display/stats", params={"collection": "demo", "examples": 0}).json()["examples"] == []
        assert e.client.get("/api/display/stats", params={"collection": "../x"}).status_code == 404
        assert e.client.get("/api/display/stats", params={"collection": "nope"}).status_code == 404
    with tempfile.TemporaryDirectory() as tmp:                           # an empty collection still gives generic questions
        os.makedirs(os.path.join(tmp, "blank"))
        store.open_db(os.path.join(tmp, "blank", "docs.sqlite")).close()
        p = server.Pilot(tmp, speak=False)
        st = server.display_stats(p, "blank")
        assert st["files"] == 0 and len(st["examples"]) == 3 and all("Watson" not in x for x in st["examples"])
    assert server.collection_label("demo_day-20261127-101500") == "demo day"
    assert server.collection_label("plain") == "plain"


def test_ingest_status_remembers_when_text_and_tables_finished():
    with tempfile.TemporaryDirectory() as tmp:
        db = os.path.join(tmp, "docs.sqlite")
        conn = store.open_db(db)
        job = server.IngestJob("x", tmp, os.path.join(tmp, "source.zip"), None)
        job.db, job.proc = db, FakeProc()
        store.set_progress(conn, {"phase": "A", "files_done": 1, "files_total": 2})
        assert "phase_a_s" not in job.status()
        job.t0 -= 5
        store.set_progress(conn, {"phase": "B", "files_done": 2, "files_total": 2})
        a = job.status()["phase_a_s"]
        assert 5 <= a < 8
        time.sleep(0.05)
        assert job.status()["phase_a_s"] == a                             # fixed once seen
        conn.close()


TESTS = [test_page_and_marked_served, test_katex_served_locally, test_dbs_list_and_select, test_ask_sse_event_order_and_log,
         test_history_keeps_last_four_per_session, test_speaking_events_and_first_audio,
         test_stop_cancels_answer_and_speech, test_new_question_cancels_previous,
         test_media_serves_and_rejects_traversal, test_chunk_and_cite,
         test_ingest_starts_subprocess_and_progress_parses, test_ingest_failure_reports_error,
         test_display_page_is_the_only_page, test_events_carry_typed_turn_events, test_events_carry_speaking_stopped_and_error,
         test_replay_gives_a_screen_that_joins_late_the_current_turn, test_display_stats_for_the_screen,
         test_ingest_status_remembers_when_text_and_tables_finished]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok", t.__name__)
    print("all %d passed" % len(TESTS))

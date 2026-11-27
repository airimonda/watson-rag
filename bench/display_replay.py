"""Check the Watson screen (/) through all its states without the model, the microphone or the speaker.

    python bench/display_replay.py serve [--port 8311] [--data DIR]    the real Watson server on a made-up collection
    python bench/display_replay.py ask "how much was sold in 2025?" [--port 8311]    type a question, print its events

`serve` is the real docqa.server app (so /api/events, /api/ask, /api/cite and the page are the production code)
with four stand-ins, none of which exist in production:
  - harness.answer is a script: the words in the question pick a scenario (below), no network, no LLM;
  - the speaker is a fake that "plays" each sentence for 1.2 s, so the Speaking pill shows;
  - the ingest subprocess is a fake that never finishes, so a real zip can be uploaded from the page (menu or drop)
    and the page's upload line and "already reading" message can be seen without reading anything;
  - a fake microphone controller, plus /__replay/* routes that exist only in this script:
        /__replay/voice?state=off|listening|hearing|transcribing     the voice state, as the real controller publishes it
        /__replay/voice_turn?q=...                                    a question "heard" by voice
        /__replay/ingest?phase=A|B|done|error|none&done=N&caps=N      a fake zip being read (progress rows in a real db)

Scenarios (the question picks one): "sales" the design's answer (SQL + table), "stall" thinks until stopped,
"davao" a web lookup, "math" formulas, "long" a long SHOW, "fail" a server error, "chart" a picture as source,
anything else a short plain answer.  bench/display_shots.mjs drives this with headless Chrome.
"""
import argparse
import asyncio
import json
import os
import struct
import sys
import tempfile
import time
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from docqa import embed, harness, server, store           # noqa: E402
from docqa.speak import Speaker                            # noqa: E402

SALES_SHOW = """## Total sales by hub, 2025

| Hub | Sales (PHP million) | Share |
|---|---:|---:|
| Iloilo City | 354.7 | 42% |
| Cebu City | 276.6 | 33% |
| Subic | 177.1 | 21% |
| Davao City | 34.2 | 4% |
| **Total** | **842.6** | 100% |

[operations_2025.xlsx sheet Sales]"""

MATH_SHOW = """## Fuel use per trip

The fuel model in [fleet_performance_report.pdf p.1] gives, for a trip of distance $d$ km at load $m$ tonnes,

$$F = d\\left(a + b\\,m^{2}\\right) + \\sum_{i=1}^{n} c_i\\,t_i$$

where $a$ is the empty-truck rate, $b$ the load factor and $c_i$ the cost of stop $i$. For $d = 120$ and $m = 8$ this gives about $F = 61.4$ litres."""


def long_show():
    rows = "\n".join("| Hub %d | %d.%d | %d%% |" % (i, 100 + i * 7, i % 10, (i * 3) % 100) for i in range(1, 31))
    return "## Every hub, 2025\n\n| Hub | Sales (PHP million) | Share |\n|---|---:|---:|\n" + rows + "\n\n[operations_2025.xlsx sheet Sales]"


def scenario(question):
    """(events with delays in seconds, citations, used_web).  The last event before done may hang (stall)."""
    q = question.lower()
    f = lambda: (0.15, {"type": "say", "text": "Let me check.", "filler": True})
    search = lambda qs, ms: (0.25, {"type": "step", "tool": "search_docs", "args": {"queries": qs}, "ms": ms})
    if "stall" in q:
        return [f(), search(["Davao warehouse budget", "board approval Davao"], 18), (None, None)], [], False
    if "davao" in q:
        ev = [f(), search(["Davao warehouse budget", "board approval Davao"], 18),
              (0.9, {"type": "step", "tool": "web", "args": {"query": "Davao City region Philippines"}, "ms": 2100}),
              (1.5, {"type": "say", "text": "The Davao warehouse was approved at PHP 48 million, and Davao City is in the Davao Region, from the web."}),
              (0.2, {"type": "show", "delta": "Approved: **PHP 48 million** [board_minutes_2025Q4.docx]\n\nRegion: Davao Region (Region XI), from https://en.wikipedia.org/wiki/Davao_City"})]
        return ev, ["board_minutes_2025Q4.docx", "https://en.wikipedia.org/wiki/Davao_City"], True
    if "sales" in q:
        ev = [f(), search(["total sales 2025 hub"], 14),
              (0.2, {"type": "step", "tool": "sql", "args": {"query": "SELECT hub, SUM(sales) FROM t_operations_2025_sales GROUP BY hub"}, "ms": 9}),
              (0.3, {"type": "say", "text": "Iloilo City sold the most in 2025, PHP 354.7 million of the PHP 842.6 million total."}),
              (0.1, {"type": "say", "text": "Details are on the screen."})]
        ev += [(0.03, {"type": "show", "delta": SALES_SHOW[i:i + 40]}) for i in range(0, len(SALES_SHOW), 40)]
        return ev, ["operations_2025.xlsx sheet Sales"], False
    if "math" in q:
        ev = [f(), search(["fuel model"], 11),
              (0.3, {"type": "say", "text": "Fuel use is the distance times the empty rate plus the load factor times the load squared, plus the cost of each stop."}),
              (0.1, {"type": "show", "delta": MATH_SHOW})]
        return ev, ["fleet_performance_report.pdf p.1"], False
    if "long" in q:
        return [f(), search(["sales by hub"], 16),
                (0.3, {"type": "say", "text": "There are thirty hubs. Details are on the screen."}),
                (0.1, {"type": "show", "delta": long_show()})], ["operations_2025.xlsx sheet Sales"], False
    if "chart" in q:
        return [f(), search(["incident chart"], 21),
                (0.3, {"type": "say", "text": "Incidents peaked in March at 14."}),
                (0.1, {"type": "show", "delta": "Incidents peaked in March at **14** [fleet_performance_report.pdf p.4]."})], \
            ["fleet_performance_report.pdf p.4"], False
    if "fail" in q:
        return [(0.2, {"type": "step", "tool": "search_docs", "args": {"queries": ["anything"]}, "ms": 12}), ("raise", None)], [], False
    return [(0.2, {"type": "say", "text": "The fleet has 18 reefer trucks."}),
            (0.1, {"type": "show", "delta": "The fleet has **18** reefer trucks [fleet_inventory.json]."})], ["fleet_inventory.json"], False


async def fake_answer(db, question, history=None, on_event=None, llm=None):
    events, cites, used_web = scenario(question)
    steps, say, show, t0 = [], [], "", time.monotonic()
    first = None
    for delay, ev in events:
        if delay == "raise":
            raise RuntimeError("scripted failure")
        if delay is None:
            await asyncio.sleep(3600)
        await asyncio.sleep(delay)
        if ev["type"] == "step":
            steps.append(ev)
        elif ev["type"] == "say" and not ev.get("filler"):
            say.append(ev["text"])
            first = first if first is not None else round((time.monotonic() - t0) * 1000)
        elif ev["type"] == "show":
            show += ev["delta"]
        on_event(ev)
    done = {"type": "done", "say": " ".join(say), "show": show or " ".join(say), "citations": cites, "rounds": 2,
            "used_web": used_web, "steps": steps, "error": None, "cost_usd": 0.0, "web_cost_usd": 0.0,
            "timings": {"first_say_ms": 2400 if first else None, "first_audio_ms": 2400, "total_ms": 3600, "rounds_ms": []}}
    on_event(done)
    return done


def fake_speaker():
    def play(rate, pcm):
        time.sleep(1.2)
    return Speaker(enabled=True, synth=lambda text: (22050, text.encode()), play=play)


class FakeVoice:
    """Stands in for docqa.voice.VoiceController: only what the server and /display look at."""

    def __init__(self, pilot):
        self.pilot, self.state, self.text, self.on, self.error, self.loop = pilot, "listening", "", True, None, None

    def snapshot(self):
        return {"type": "voice", "state": self.state, "text": self.text, "on": self.on, "error": self.error}

    def start(self, loop):
        self.loop = loop

    def close(self):
        pass

    def set_on(self, on):
        self.on, self.state = on, "listening" if on else "off"
        self.pilot.publish(self.snapshot())


def png(width=420, height=240):
    """A small bar-chart PNG, made by hand (no image library)."""
    rows = []
    heights = [60, 90, 150, 110, 80, 130, 70]
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            bar = x // 56 - 0
            inside = 20 <= x < 20 + 7 * 56 and (x - 20) % 56 < 40 and y > height - 24 - heights[(x - 20) // 56 % 7]
            row += bytes((122, 162, 255)) if inside and y < height - 24 else bytes((20, 24, 33))
        rows.append(bytes(row))
    raw = zlib.compress(b"".join(rows))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


DEMO_FILES = [  # name, ext, title (shown in the chunk prefix), text
    ("annual_report_2025.pdf", "pdf", "Annual Report 2025", "Revenue 2025 was PHP 842.6 million."),
    ("budget_2026_final.pdf", "pdf", "2026 Budget, final", "The approved budget for 2026 is PHP 910 million."),
    ("fleet_performance_report.pdf", "pdf", "Fleet Performance Review 2025", "Incidents peaked in March at 14."),
    ("safety_audit_2025.pdf", "pdf", "Safety audit 2025", "No lost-time injuries were recorded."),
    ("vendor_summary.pdf", "pdf", "Vendor contracts summary", "Twelve vendor contracts are active."),
    ("board_minutes_2025Q4.docx", "docx", "Board of Directors minutes", "The board approved the Davao warehouse at PHP 48 million."),
    ("budget_2026_draft.docx", "docx", "2026 Budget, draft", "Superseded draft."),
    ("ceo_letter.docx", "docx", "A letter to all staff", "Dear colleagues."),
    ("town_hall_q3_2025.pptx", "pptx", "Q3 2025 Town Hall", "Highlights of the third quarter."),
    ("operations_2025.xlsx", "xlsx", "", "Sheet Sales."),
    ("customer_survey_2025.csv", "csv", "", "Survey rows."),
    ("incident_log_2024.csv", "csv", "", "Incident rows."),
    ("handbook.md", "md", "Employee Handbook", "Founded in 2009."),
    ("press_release_davao_hub.html", "html", "Press release: Davao hub", "A new hub opens."),
    ("fleet_inventory.json", "json", "", "18 reefer trucks."),
    ("notes_2024.txt", "txt", "2024 summary", "Revenue 2024."),
    ("notes_ops.txt", "txt", "Operations notes", "Weekly notes."),
    ("faq.txt", "txt", "Customer FAQ", "Common questions."),
    ("route_map.png", "png", "", ""), ("truck_front.jpg", "jpg", "", ""), ("depot.jpg", "jpg", "", ""),
    ("org_chart.png", "png", "", ""), ("warehouse.jpg", "jpg", "", ""),
    ("pay_scale.pdf", "pdf", "Pay scale", "Grades and bands."),
    ("lease_terms.docx", "docx", "Lease terms", "Lease for the Subic hub."),
    ("archive_2024.zip", "zip", "", ""),
]


def build_demo(folder):
    os.makedirs(os.path.join(folder, "media"), exist_ok=True)
    conn = store.open_db(os.path.join(folder, "docs.sqlite"))
    img_done = 0
    for i, (name, ext, title, text) in enumerate(DEMO_FILES, 1):
        status = "unpacked" if ext == "zip" else "ingested"
        conn.execute("INSERT INTO files(id, name, ext, status) VALUES (?,?,?,?)", (i, name, ext, status))
        if ext in ("pdf", "docx", "pptx", "md", "html", "json", "txt"):
            loc = "p.1" if ext == "pdf" else ""
            label = " › ".join(x for x in (name, title) if x)
            store.add_chunk(conn, i, loc or "intro", "", "text", label + "\n" + text)
        elif ext in ("xlsx", "csv"):
            store.add_chunk(conn, i, "sheet Sales", "", "schema", name + " › table\nTable t_%s (from %s)" % (name.split(".")[0], name))
            store.add_chunk(conn, i, "sheet Sales", "", "table", name + " › sheet Sales\nhub | sales\nIloilo City | 354.7")
            conn.execute("INSERT INTO tables(name, file, sheet, columns_json, n_rows) VALUES (?,?,?,?,?)",
                         ("t_" + name.split(".")[0], name, "Sales", "[]", 48))
        elif ext in ("png", "jpg"):
            conn.execute("INSERT INTO images(file_id, loc, path, status) VALUES (?,?,?,?)", (i, "", "media/chart.png", "done"))
            img_done += 1
    # the chart on page 4 of the performance report: a captioned picture
    store.add_chunk(conn, 3, "p.4", "", "caption", "fleet_performance_report.pdf › p.4 (image)\nBar chart of incidents per month, peaking in March.", "media/chart.png")
    for _ in range(4):
        conn.execute("INSERT INTO images(file_id, loc, path, status) VALUES (3, 'p.4', 'media/chart.png', 'done')")
    conn.commit()
    conn.close()
    with open(os.path.join(folder, "media", "chart.png"), "wb") as f:
        f.write(png())


class FakeProc:
    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode


FAKE_TYPES = [("pdf", 80), ("docx", 40), ("pptx", 40), ("xlsx", 80), ("txt", 160), ("png", 80)]


def create_app(data):
    embed.set_embedder(None)
    harness.answer = fake_answer
    build = os.path.join(data, "demo_day-20261127-090000")
    if not os.path.isdir(build):
        build_demo(build)
    server.spawn_ingest = lambda zip_path, db_path, log_path: FakeProc()      # an upload starts no real ingest
    app = server.create_app(data, speaker=fake_speaker(), voice=FakeVoice)
    pilot = app.state.pilot
    ctl = {"job": None}

    @app.get("/__replay/voice")
    def replay_voice(state: str):
        v = pilot.voice
        v.on, v.state = state != "off", state
        pilot.publish(v.snapshot())
        return v.snapshot()

    @app.get("/__replay/voice_turn")
    async def replay_voice_turn(q: str):
        info = {"whisper_ms": 410, "audio_ctx": 400, "audio_s": 3.1, "hangover_ms": 600, "speech_end_to_transcript_ms": 900,
                "text": "Watson, " + q, "speech_end_t": time.monotonic() - 0.9, "followup": False}
        turn = await pilot.ask_voice(q, info)
        return {"turn_id": turn.id}

    @app.get("/__replay/ingest")
    def replay_ingest(phase: str, done: int = 0, caps: int = 0, total: int = 480, cap_total: int = 463):
        if phase == "none":
            pilot.ingest = None
            return {"ok": True}
        name = "reading_set-20261127-100000"
        folder = os.path.join(data, name)
        if ctl["job"] is None:
            os.makedirs(folder, exist_ok=True)
            conn = store.open_db(os.path.join(folder, "docs.sqlite"))
            n = 0
            for ext, count in FAKE_TYPES:
                for _ in range(count):
                    n += 1
                    conn.execute("INSERT INTO files(id, name, ext, status) VALUES (?,?,?,?)", (n, "f%d.%s" % (n, ext), ext, "ingested"))
            conn.commit()
            conn.close()
            with open(os.path.join(folder, "source.zip"), "wb") as f:
                f.truncate(742_000_000)
            job = server.IngestJob(name, folder, os.path.join(folder, "source.zip"), None)
            job.db, job.proc = os.path.join(folder, "docs.sqlite"), FakeProc()
            job.t0 = time.time() - 450
            ctl["job"] = job
        job = ctl["job"]
        pilot.ingest = job
        if phase == "B":
            job.phase_a_s = 428.0
        if phase in ("done", "error"):
            job.proc.returncode = 0 if phase == "done" else 1
        else:
            job.proc.returncode = None
        p = {"phase": phase, "files_done": done if phase == "A" else total, "files_total": total, "chunks": 12707,
             "images_pending": max(0, cap_total - caps) if phase != "unpack" else 0, "images_done": caps,
             "images_failed": 0, "images_skipped": 0, "cost_usd": 0.24, "elapsed_s": 450.0}
        conn = store.open_db(job.db)
        store.set_progress(conn, p)
        conn.close()
        return {"ok": True, "progress": p}

    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("serve", help="run the replay server")
    sv.add_argument("--port", type=int, default=8311)
    sv.add_argument("--data", default=None, help="a folder to use (default: a fresh temporary one)")
    sk = sub.add_parser("ask")
    sk.add_argument("question")
    sk.add_argument("--port", type=int, default=8311)
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        import uvicorn
        data = a.data or tempfile.mkdtemp(prefix="display_replay_")
        print("serving %s on http://127.0.0.1:%d/ (data %s)" % ("replay", a.port, data), flush=True)
        uvicorn.run(create_app(data), host="127.0.0.1", port=a.port, log_level="warning", timeout_graceful_shutdown=3)
    else:
        import urllib.request
        req = urllib.request.Request("http://127.0.0.1:%d/api/ask" % a.port, data=json.dumps({"question": a.question}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            for line in r:
                if line.startswith(b"data:"):
                    print(line[5:].decode().strip())


if __name__ == "__main__":
    main()

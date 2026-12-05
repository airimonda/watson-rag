"""docqa.harness (the agent loop) and docqa.llm (the OpenRouter client), with a fake model and a
mock HTTP transport: no network.
Run: ./venv/bin/python tests/test_docqa_harness.py"""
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
import httpx

from docqa import embed, harness, llm, run_eval, store

embed.set_embedder(None)  # no model load in these tests
from docqa.harness import ReplyParser, show_is_long


# ---------------------------------------------------------------- helpers

def make_db(tmp, with_images=False):
    """A tiny db: one text chunk, one table chunk, optionally a caption + a pending page image."""
    path = os.path.join(tmp, "docs.sqlite")
    conn = store.open_db(path)
    for fid, name in enumerate(["fleet.json", "budget.pdf", "chart.png", "scan.pdf"], 1):
        conn.execute("INSERT INTO files(id, name, status) VALUES (?,?, 'ingested')", (fid, name))
    store.add_chunk(conn, 1, "summary", "", "text", "fleet.json > summary\nThe fleet has 18 reefer trucks.")
    store.add_chunk(conn, 2, "p.1", "", "table", "budget.pdf\n| item | amount |\n| marketing | 2.9 |")
    conn.execute("INSERT INTO tables(name, file, sheet, columns_json, n_rows) VALUES (?,?,?,?,?)",
                 ("t_budget", "budget.pdf", "", json.dumps([{"name": "item", "type": "TEXT"}]), 1))
    if with_images:
        os.makedirs(os.path.join(tmp, "media"))
        for name in ("cap.png", "page.png"):
            write_png(os.path.join(tmp, "media", name))
        store.add_chunk(conn, 3, "", "", "caption", "chart.png\nBar chart of shipments by month", "media/cap.png")
        store.add_chunk(conn, 4, "p.1", "", "text", "scan.pdf\npallet supply contract text")
        conn.execute("INSERT INTO images(file_id, loc, path, status) VALUES (4, 'p.2', 'media/page.png', 'pending')")
    conn.commit()
    conn.close()
    return path


def write_png(path):
    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    raw = zlib.compress(b"\x00\xff\x00\x00")
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", raw) + chunk(b"IEND", b""))


def call(name, **args):
    return {"id": "", "name": name, "arguments": json.dumps(args)}


class FakeLLM:
    """Plays back scripted rounds.  A round is a list of strings (streamed as text, in order) and
    tool-call dicts.  Records every stream() call as (messages, tool_choice)."""

    def __init__(self, rounds, web_text="Davao is on Mindanao. https://example.org/davao", web_delay=0.0, pause=0.0):
        self.rounds = list(rounds)
        self.calls = []
        self.tools_seen = []      # tool names offered in each call
        self.web_text, self.web_delay, self.pause = web_text, web_delay, pause
        self.closed = 0

    async def stream(self, messages, tools=None, tool_choice=None, max_tokens=1200):
        self.calls.append((json.loads(json.dumps(messages)), tool_choice))
        self.tools_seen.append([t["function"]["name"] for t in tools or []])
        script = self.rounds.pop(0) if self.rounds else ["SAY: done.\nSHOW:\ndone"]
        text, calls = [], []
        try:
            for part in script:
                if isinstance(part, dict):
                    calls.append(part)
                elif part is HANG:
                    await asyncio.sleep(3600)
                else:
                    text.append(part)
                    yield {"type": "text", "delta": part}
                    if self.pause:
                        await asyncio.sleep(self.pause)
            yield {"type": "done", "text": "".join(text), "tool_calls": calls, "cost": 0.001,
                   "model": "fake", "first_token_s": 0.0}
        finally:
            self.closed += 1

    async def complete(self, messages, plugins=None, max_tokens=700):
        self.web_plugins = plugins
        await asyncio.sleep(self.web_delay)
        return {"text": self.web_text, "cost": 0.007, "urls": ["https://example.org/davao"], "model": "fake"}


HANG = object()


async def run(db, question, fake, **kw):
    events = []
    done = await harness.answer(db, question, llm=fake, on_event=events.append, **kw)
    return events, done


def kinds(events):
    return [e["type"] for e in events]


# ---------------------------------------------------------------- the reply parser

def parse(pieces):
    p = ReplyParser()
    out = []
    for piece in pieces:
        out += p.feed(piece)
    out += p.finish()
    return out, p


def test_parser_labeled_and_split_everywhere():
    text = "SAY: Net income was PHP 61.4 million. Details are on the screen.\nSHOW:\n## Result\n61.4 [a.pdf p.1]"
    whole, p1 = parse([text])
    # short SHOW: the screen pointer is dropped, the short answer is spoken in full
    assert [x for x in whole if x[0] == "say"] == [("say", "Net income was PHP 61.4 million.")]
    assert p1.show == "## Result\n61.4 [a.pdf p.1]", repr(p1.show)
    for step in (1, 2, 3, 7):  # the same answer however the tokens happen to be cut
        pieces = [text[i:i + step] for i in range(0, len(text), step)]
        got, p = parse(pieces)
        assert p.say == "Net income was PHP 61.4 million.", (step, p.say)
        assert p.show == p1.show, (step, p.show)
        assert [x for x in got if x[0] == "say"] == [x for x in whole if x[0] == "say"]


def test_screen_pointer_only_for_long_show():
    long_show = "| Hub | Sales |\n|---|---|\n| Cebu | 276.6 |\n| Davao | 34.2 |"
    got, p = parse(["SAY: Cebu sold the most. Details are on the screen.\nSHOW:\n" + long_show])
    assert [x[1] for x in got if x[0] == "say"] == ["Cebu sold the most.", "Details are on the screen."]
    assert p.say == "Cebu sold the most. Details are on the screen."
    got, p = parse(["SAY: It weighs 18.6 kg. Details are on the screen.\nSHOW:\nThe label shows **18.6 kg**. [shipping_label.png]"])
    assert p.say == "It weighs 18.6 kg.", p.say
    assert show_is_long("One. Two. Three sentences here.") and not show_is_long("Short answer. [a.pdf p.1]")


def test_parser_emits_sentence_as_soon_as_it_ends():
    p = ReplyParser()
    assert p.feed("SAY: First sentence is here. Sec") == [("say", "First sentence is here.")]
    assert p.feed("ond one") == []
    assert p.feed(" ends.\nSHOW:\nbody") == [("say", "Second one ends."), ("show", "body")]
    assert p.feed(" more") == [("show", " more")]
    assert p.finish() == []


def test_parser_without_labels_and_variants():
    got, p = parse(["The answer is 18 trucks. It comes from ", "the fleet file.\nMore detail here."])
    assert p.say == "The answer is 18 trucks.", p.say
    assert p.show == "It comes from the fleet file.\nMore detail here.", repr(p.show)
    got, p = parse(["**SAY:** Eighteen trucks.\n**SHOW:**\nTable"])
    assert p.say == "Eighteen trucks." and p.show == "Table", (p.say, p.show)
    got, p = parse(["SAY: Only a spoken line"])  # no SHOW, no final full stop
    assert p.say == "Only a spoken line" and p.show == ""
    got, p = parse(["Short"])  # shorter than the label-detection window
    assert p.say == "Short"
    got, p = parse(["The answer.\nSHOW: details"])  # unlabeled SAY but labeled SHOW
    assert p.say == "The answer." and p.show == "details"


# ---------------------------------------------------------------- the loop

async def t_basic(tmp):
    db = make_db(tmp)
    fake = FakeLLM([["SAY: The fleet has 18 reefer trucks. ", "Details are on the screen.\n", "SHOW:\n",
                     "18 reefer trucks [fleet.json summary]\n", "See https://example.org/x."]])
    events, done = await run(db, "How many reefer trucks?", fake, history=[{"question": "hi", "say": "hello"}])
    assert kinds(events) == ["say", "show", "show", "done"], kinds(events)
    assert [e["text"] for e in events if e["type"] == "say"] == ["The fleet has 18 reefer trucks."]
    assert "".join(e["delta"] for e in events if e["type"] == "show") == done["show"]
    assert done["say"].startswith("The fleet has 18") and done["rounds"] == 1 and not done["used_web"]
    assert done["citations"] == ["fleet.json summary", "https://example.org/x"], done["citations"]
    assert done["cost_usd"] == 0.001 and done["timings"]["first_say_ms"] >= 0
    messages, choice = fake.calls[0]
    system = messages[0]["content"]
    assert "[fleet.json summary]" in system and "t_budget" in system, "excerpts and the table registry go in the prompt"
    assert messages[1:3] == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "SAY: hello"}]
    assert messages[-1] == {"role": "user", "content": "How many reefer trucks?"} and choice == "auto"


async def t_say_streams_before_show_finishes(tmp):
    db = make_db(tmp)
    fake = FakeLLM([["SAY: Eighteen. ", "SHOW:\n", "a", "b", "c"]], pause=0.05)
    stamps = []
    t0 = time.monotonic()
    await harness.answer(db, "q", llm=fake, on_event=lambda e: stamps.append((e["type"], time.monotonic() - t0)))
    say_at = [t for k, t in stamps if k == "say"][0]
    done_at = [t for k, t in stamps if k == "done"][0]
    assert done_at - say_at > 0.1, "the spoken sentence must go out while SHOW is still streaming"


async def t_tools_parallel_and_filler_once(tmp):
    db = make_db(tmp)
    started = []

    def slow_search(db_, args):
        started.append("search")
        time.sleep(0.3)
        return "found it", []

    def slow_sql(db_, args):
        started.append("sql")
        time.sleep(0.3)
        return "18"

    real = harness.run_search, harness.run_sql
    harness.run_search, harness.run_sql = slow_search, slow_sql
    try:
        fake = FakeLLM([
            [call("search_docs", queries=["a"]), call("sql", query="select 1"), call("web", query="where is davao")],
            [call("search_docs", queries=["b"])],   # a second tool round: "Let me check." must not repeat
            ["SAY: Davao is on Mindanao, from the web.\nSHOW:\nSee https://example.org/davao"],
        ], web_delay=0.3)
        t0 = time.monotonic()
        events, done = await run(db, "q", fake)
        elapsed = time.monotonic() - t0
    finally:
        harness.run_search, harness.run_sql = real
    assert elapsed < 0.3 * 2 + 0.5, "round one's three 0.3 s calls must overlap (took %.2f s)" % elapsed
    assert sorted(started[:2]) == ["search", "sql"]
    assert done["rounds"] == 3 and done["used_web"] and done["web_cost_usd"] == 0.007
    fillers = [e for e in events if e["type"] == "say" and e.get("filler")]
    assert len(fillers) == 1 and fillers[0]["text"] == "Let me check.", fillers
    assert kinds(events).index("say") == 0, "the filler goes out before any tool step"
    steps = [e for e in events if e["type"] == "step"]
    assert sorted(s["tool"] for s in steps) == ["search_docs", "search_docs", "sql", "web"]
    assert fake.web_plugins == [{"id": "web", "max_results": 5}]
    # round two saw the assistant's tool calls followed by one tool message per call, results intact
    msgs = fake.calls[1][0]
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert [m["content"] for m in tool_msgs][:2] == ["found it", "18"] and "Mindanao" in tool_msgs[2]["content"]
    assert [m["tool_call_id"] for m in tool_msgs] == [c["id"] for c in msgs[-4]["tool_calls"]]
    assert done["say"] == "Davao is on Mindanao, from the web."


async def t_round_cap(tmp):
    db = make_db(tmp)
    # a model that never stops asking for tools: the last call has tools switched off
    fake = FakeLLM([[call("search_docs", queries=["x"])]] * 3 + [["SAY: Best I have.\nSHOW:\nx"]])
    events, done = await run(db, "q", fake)
    assert done["rounds"] == harness.MAX_ROUNDS == 4 and len(fake.calls) == 4
    # the last call may still write a sheet the user asked for: fill_sheet is the only tool left
    assert [c[1] for c in fake.calls] == ["auto", "auto", "auto", "auto"], [c[1] for c in fake.calls]
    assert fake.tools_seen[-1] == ["fill_sheet"] and "search_docs" in fake.tools_seen[0], fake.tools_seen
    assert done["say"] == "Best I have." and sum(1 for e in events if e.get("filler")) == 1
    # and a model that ignores that and still calls a tool: we give a plain fallback, not a hang
    fake = FakeLLM([[call("search_docs", queries=["x"])]] * 9)
    events, done = await run(db, "q", fake)
    assert done["rounds"] == 4 and done["say"] and done["error"] is None, done


async def t_fill_sheet_in_last_round(tmp):
    """A sheet asked for is still written when the rounds run out: one fill_sheet round, then an answer without tools."""
    db = make_db(tmp)
    fill_call = call("fill_sheet", file="x.xlsx", sheet="S", cells={"A1": 1})
    fake = FakeLLM([[call("sql", query="SELECT 1")]] * 3 + [[fill_call], ["SAY: Filled.\nSHOW:\nlink"]])
    events, done = await run(db, "fill in the sheet", fake)
    assert done["rounds"] == 5 and len(fake.calls) == 5, (done["rounds"], len(fake.calls))
    assert [c[1] for c in fake.calls][-2:] == ["auto", "none"] and fake.tools_seen[3] == ["fill_sheet"]
    assert [st["tool"] for st in done["steps"]] == ["sql", "sql", "sql", "fill_sheet"], done["steps"]
    assert done["say"] == "Filled."
    # only one extra round: a model that asks for fill_sheet again gets no more tools
    fake = FakeLLM([[call("sql", query="SELECT 1")]] * 3 + [[fill_call]] * 5)
    events, done = await run(db, "fill in the sheet", fake)
    assert done["rounds"] == 5 and done["say"], done


async def t_fill_calls_run_one_at_a_time(tmp):
    """fill_sheet calls of one round run one after another, so each builds on the copy the last one wrote."""
    import threading
    import time as _time
    db = make_db(tmp)
    seen, lock = {"now": 0, "most": 0}, threading.Lock()

    def slow_fill(db, args, fills):
        with lock:
            seen["now"] += 1
            seen["most"] = max(seen["most"], seen["now"])
        _time.sleep(0.05)
        with lock:
            seen["now"] -= 1
        return "wrote 1 cell"

    real = harness.fill.fill_sheet
    harness.fill.fill_sheet = slow_fill
    try:
        calls = [call("fill_sheet", file="x.xlsx", sheet="S", cells={"A%d" % i: i}) for i in range(1, 5)]
        fake = FakeLLM([calls, ["SAY: Filled.\nSHOW:\nlink"]])
        events, done = await run(db, "fill in the sheet", fake)
    finally:
        harness.fill.fill_sheet = real
    assert seen["most"] == 1, seen
    assert [st["tool"] for st in done["steps"]] == ["fill_sheet"] * 4 and done["say"] == "Filled.", done["steps"]


async def t_tool_call_text_is_never_spoken(tmp):
    """A model that writes its tool call as text (DeepSeek's DSML) gets asked again; the markup never
    reaches SAY or SHOW, also when it arrives split across deltas.  A plain '<' in an answer passes."""
    db = make_db(tmp)
    leak = ["<", "｜DSML｜ calls>\n<｜DSML｜ invoke name=\"sql\">", "SELECT 1</｜DSML｜ invoke>"]
    fake = FakeLLM([leak, ["SAY: Alaska 500ml is out of stock.\nSHOW:\nAlaska 500ml"]])
    events, done = await run(db, "Which item is out of stock?", fake)
    text = json.dumps(events, ensure_ascii=False)
    assert "DSML" not in text and "invoke" not in text, text
    assert done["say"] == "Alaska 500ml is out of stock." and done["rounds"] == 2, done
    assert done["timings"]["tool_text_rounds"] == 1
    assert "tool call as plain text" in fake.calls[1][0][-1]["content"]
    # leaking on the last round: a short fallback, still no markup
    fake = FakeLLM([[call("search_docs", queries=["x"])]] * 3 + [["SAY: <tool_call>{\"name\": \"sql\"}</tool_call>"]])
    events, done = await run(db, "q", fake)
    assert "tool_call" not in json.dumps(events) and done["say"] == "I could not work out an answer in time.", done
    # an ordinary "<" is not markup
    fake = FakeLLM([["SAY: Fewer than 5 items have stock < 3.\nSHOW:\n", "stock < 3: 4 items"]])
    events, done = await run(db, "q", fake)
    assert done["say"] == "Fewer than 5 items have stock < 3." and done["show"] == "stock < 3: 4 items", done


async def t_reasoning_effort(tmp):
    saved = os.environ.get("WATSON_REASONING_EFFORT")
    try:
        # reasoning effort: "medium" by default, WATSON_REASONING_EFFORT overrides, "off" switches it off
        os.environ.pop("WATSON_REASONING_EFFORT", None)
        assert llm.LLM(key="k")._payload("m", [], True)["reasoning"] == {"effort": "medium"}
        os.environ["WATSON_REASONING_EFFORT"] = "low"
        assert llm.LLM(key="k")._payload("m", [], True)["reasoning"] == {"effort": "low"}
        os.environ["WATSON_REASONING_EFFORT"] = "off"
        assert llm.LLM(key="k")._payload("m", [], True)["reasoning"] == {"enabled": False}
    finally:
        if saved is None:
            os.environ.pop("WATSON_REASONING_EFFORT", None)
        else:
            os.environ["WATSON_REASONING_EFFORT"] = saved


async def t_wall_clock_cap(tmp):
    db = make_db(tmp)
    real = harness.WALL_SECONDS
    harness.WALL_SECONDS = 0.2

    def slow(db_, args):
        time.sleep(0.3)
        return "late", []

    real_search = harness.run_search
    harness.run_search = slow
    try:
        fake = FakeLLM([[call("search_docs", queries=["x"])], ["SAY: With what I have.\nSHOW:\nx"]])
        events, done = await run(db, "q", fake)
    finally:
        harness.WALL_SECONDS = real
        harness.run_search = real_search
    # past the time cap the model must answer now: only fill_sheet (a sheet the user asked for) stays callable
    assert [c[1] for c in fake.calls] == ["auto", "auto"] and fake.tools_seen[1] == ["fill_sheet"], fake.tools_seen
    assert fake.calls[1][0][-1]["role"] == "system" and done["say"] == "With what I have."


async def t_tool_timeout_and_errors(tmp):
    db = make_db(tmp)
    real_limit, real_search = dict(harness.TOOL_TIMEOUT), harness.run_search
    harness.TOOL_TIMEOUT["search_docs"] = 0.1

    def hang(db_, args):
        time.sleep(0.5)
        return "never", []

    harness.run_search = hang
    try:
        fake = FakeLLM([
            [call("search_docs", queries=["x"]), {"id": "z", "name": "sql", "arguments": "{not json"},
             call("sql", query="DELETE FROM chunks"), call("nope")],
            ["SAY: Could not check.\nSHOW:\nx"],
        ])
        events, done = await run(db, "q", fake)
    finally:
        harness.TOOL_TIMEOUT.update(real_limit)
        harness.run_search = real_search
    results = [m["content"] for m in fake.calls[1][0] if m["role"] == "tool"]
    assert "timed out" in results[0] and "bad arguments" in results[1], results
    assert "SQL error" in results[2] and "unknown tool" in results[3], results
    assert done["say"] == "Could not check."


async def t_result_truncated(tmp):
    db = make_db(tmp)
    real = harness.run_sql
    harness.run_sql = lambda db_, args: "x" * 20000
    try:
        fake = FakeLLM([[call("sql", query="select 1")], ["SAY: ok.\nSHOW:\nx"]])
        await run(db, "q", fake)
    finally:
        harness.run_sql = real
    content = [m["content"] for m in fake.calls[1][0] if m["role"] == "tool"][0]
    assert harness.RESULT_CHARS <= len(content) < harness.RESULT_CHARS + 100, len(content)


async def t_cancel_mid_stream(tmp):
    db = make_db(tmp)
    fake = FakeLLM([["SAY: Starting now. ", "More", HANG]])
    seen = asyncio.Event()
    events = []

    def on_event(e):
        events.append(e)
        if e["type"] == "say":
            seen.set()

    task = asyncio.create_task(harness.answer(db, "q", llm=fake, on_event=on_event))
    await asyncio.wait_for(seen.wait(), 2)
    task.cancel()
    try:
        await task
        raise AssertionError("cancel did not propagate")
    except asyncio.CancelledError:
        pass
    assert fake.closed == 1, "the model stream must be closed when the answer is cancelled"
    assert "done" not in kinds(events)


async def t_cancel_during_tools(tmp):
    db = make_db(tmp)
    fake = FakeLLM([[call("web", query="x")]], web_delay=3600)
    cancelled = []
    real = fake.complete

    async def complete(*a, **kw):
        try:
            return await real(*a, **kw)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    fake.complete = complete
    task = asyncio.create_task(harness.answer(db, "q", llm=fake))
    await asyncio.sleep(0.2)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    assert cancelled == [True], "the running tool call must be cancelled with the answer"


async def t_llm_error_gives_spoken_fallback(tmp):
    db = make_db(tmp)

    class Broken(FakeLLM):
        async def stream(self, *a, **kw):
            raise llm.LLMError("HTTP 500")
            yield  # pragma: no cover

    events, done = await run(db, "q", Broken([]))
    assert done["error"] == "HTTP 500" and "Sorry" in done["say"] and kinds(events)[-1] == "done"


async def t_images(tmp):
    db = make_db(tmp, with_images=True)
    # a caption hit brings its picture (and a pending page of a hit's file brings that one)
    fake = FakeLLM([["SAY: Fine.\nSHOW:\nx"]])
    await run(db, "bar chart shipments by month pallet supply contract", fake)
    content = fake.calls[0][0][-1]["content"]
    assert isinstance(content, list) and content[0] == {"type": "text", "text": "bar chart shipments by month pallet supply contract"}
    parts = [p for p in content if p["type"] == "image_url"]
    assert len(parts) == 2 and all(p["image_url"]["url"].startswith("data:image/png;base64,") for p in parts), content
    labels = [p["text"] for p in content if p["type"] == "text"][1:]
    assert any("chart.png" in t for t in labels) and any("scan.pdf p.2" in t for t in labels), labels
    # nothing to attach: the user message stays a plain string
    fake = FakeLLM([["SAY: Fine.\nSHOW:\nx"]])
    await run(db, "reefer trucks", fake)
    assert fake.calls[0][0][-1]["content"] == "reefer trucks"
    # no pictures at all in a db without any
    fake = FakeLLM([["SAY: Fine.\nSHOW:\nx"]])
    await run(make_db(tempfile.mkdtemp()), "reefer trucks", fake)
    assert isinstance(fake.calls[0][0][-1]["content"], str)


async def t_history_keeps_last_four(tmp):
    db = make_db(tmp)
    hist = [{"question": "q%d" % i, "say": "a%d" % i} for i in range(6)]
    fake = FakeLLM([["SAY: ok.\nSHOW:\nx"]])
    await run(db, "now", fake, history=hist)
    users = [m["content"] for m in fake.calls[0][0] if m["role"] == "user"]
    assert users == ["q2", "q3", "q4", "q5", "now"], users


# ---------------------------------------------------------------- the model client

def sse(*chunks):
    return ("".join("data: %s\n\n" % json.dumps(c) for c in chunks) + "data: [DONE]\n\n").encode()


def delta(**d):
    return {"choices": [{"delta": d}]}


async def t_llm_stream_parses_text_and_tool_calls():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        body = sse(
            delta(content="SAY: Hi"), {"choices": []},
            delta(tool_calls=[{"index": 0, "id": "c1", "function": {"name": "search_docs", "arguments": '{"queries"'}}]),
            delta(tool_calls=[{"index": 0, "function": {"arguments": ': ["a"]}'}}, {"index": 1, "id": "c2", "function": {"name": "sql", "arguments": "{}"}}]),
            {"choices": [], "usage": {"cost": 0.0012}},
        )
        return httpx.Response(200, content=b": OPENROUTER PROCESSING\n\n" + body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    m = llm.LLM(model="a/b", client=client, key="sk-secret")
    items = [i async for i in m.stream([{"role": "user", "content": "x"}], tools=harness.TOOLS)]
    assert items[0] == {"type": "text", "delta": "SAY: Hi"}
    done = items[-1]
    assert done["type"] == "done" and done["text"] == "SAY: Hi" and done["cost"] == 0.0012
    assert done["tool_calls"] == [{"id": "c1", "name": "search_docs", "arguments": '{"queries": ["a"]}'},
                                  {"id": "c2", "name": "sql", "arguments": "{}"}]
    p = seen[0]
    assert p["stream"] and p["temperature"] == 0 and p["reasoning"] == {"effort": "medium"} and p["model"] == "a/b"
    assert p["tool_choice"] == "auto" and p["usage"] == {"include": True}
    await client.aclose()


async def t_llm_retries_reasoning_relay_and_fallback():
    attempts = []

    def handler(req):
        body = json.loads(req.content)
        attempts.append((body["model"], "reasoning" in body))
        n = len(attempts)
        if n == 1:
            return httpx.Response(400, text='{"error":{"message":"reasoning is not supported by this model"}}')
        if n == 2:
            return httpx.Response(400, text='{"error":{"message":"Request path cannot be relayed"}}')
        if body["model"] == "a/primary":
            return httpx.Response(503, text="sk-secret overloaded")
        return httpx.Response(200, content=sse(delta(content="from fallback"), {"choices": [], "usage": {"cost": 0.5}}))

    async def no_sleep(_):
        pass

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    m = llm.LLM(model="a/primary", fallback="b/fallback", client=client, key="sk-secret", sleep=no_sleep)
    items = [i async for i in m.stream([{"role": "user", "content": "x"}])]
    assert items[-1]["text"] == "from fallback" and items[-1]["model"] == "b/fallback"
    assert attempts[0] == ("a/primary", True) and attempts[1] == ("a/primary", False), attempts
    assert [a[0] for a in attempts] == ["a/primary"] * 3 + ["b/fallback"], attempts
    # everything failing: an LLMError that does not leak the key
    client2 = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503, text="sk-secret down")))
    m2 = llm.LLM(model="a/primary", fallback="b/fallback", client=client2, key="sk-secret", sleep=no_sleep)
    try:
        [i async for i in m2.stream([{"role": "user", "content": "x"}])]
        raise AssertionError("should have raised")
    except llm.LLMError as e:
        assert "sk-secret" not in str(e) and "503" in str(e), str(e)
    await client.aclose()
    await client2.aclose()


async def t_llm_complete_web_plugin():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        msg = {"content": "Davao is on Mindanao.", "annotations": [
            {"type": "url_citation", "url_citation": {"url": "https://a.org/1"}},
            {"type": "url_citation", "url_citation": {"url": "https://a.org/1"}},
            {"type": "url_citation", "url_citation": {"url": "https://b.org/2"}}]}
        return httpx.Response(200, json={"choices": [{"message": msg}], "usage": {"cost": 0.0071}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    m = llm.LLM(model="a/b", client=client, key="k")
    res = await m.complete([{"role": "user", "content": "x"}], plugins=[{"id": "web", "max_results": 5}])
    assert res["text"] == "Davao is on Mindanao." and res["urls"] == ["https://a.org/1", "https://b.org/2"] and res["cost"] == 0.0071
    assert seen[0]["plugins"] == [{"id": "web", "max_results": 5}] and "stream" not in seen[0]
    await client.aclose()


# ---------------------------------------------------------------- the scorer

def test_scoring_rules():
    sc = run_eval.score
    q = {"type": "single_doc", "accept": ["4850000", "PHP"]}
    assert sc(q, "It is PHP 4,850,000.", "", False)[0] and not sc(q, "It is 4,850,001.", "PHP", False)[0]
    web = {"type": "web", "accept": ["Panay"]}
    assert sc(web, "Panay, from the web.", "", True)[0] and not sc(web, "Panay.", "", False)[0]
    nid = {"type": "not_in_docs", "accept": ["not in the documents"], "absent_terms": ["ticker", "2027"]}
    assert sc(nid, "That is not in the documents.", "I looked for a ticker symbol.", False)[0]
    assert sc(nid, "I couldn't find a ticker symbol. Details are on the screen.", "", False)[0]
    assert not sc(nid, "The ticker is STL.", "", False)[0]          # answered instead of refusing
    assert not sc(nid, "Not in the documents. The 2027 target is PHP 5 million.", "", False)[0]  # refusal then a guess


# ---------------------------------------------------------------- runner

def with_tmp(fn):
    def runner():
        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(fn(tmp))
    runner.__name__ = fn.__name__
    return runner


def without_tmp(fn):
    def runner():
        asyncio.run(fn())
    runner.__name__ = fn.__name__
    return runner


TESTS = [test_scoring_rules, test_parser_labeled_and_split_everywhere, test_parser_emits_sentence_as_soon_as_it_ends,
         test_parser_without_labels_and_variants, test_screen_pointer_only_for_long_show]
TESTS += [with_tmp(f) for f in (t_basic, t_say_streams_before_show_finishes, t_tools_parallel_and_filler_once,
                                t_round_cap, t_fill_sheet_in_last_round, t_fill_calls_run_one_at_a_time, t_tool_call_text_is_never_spoken, t_reasoning_effort, t_wall_clock_cap, t_tool_timeout_and_errors, t_result_truncated,
                                t_cancel_mid_stream, t_cancel_during_tools, t_llm_error_gives_spoken_fallback,
                                t_images, t_history_keeps_last_four)]
TESTS += [without_tmp(f) for f in (t_llm_stream_parses_text_and_tool_calls,
                                   t_llm_retries_reasoning_relay_and_fallback, t_llm_complete_web_plugin)]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok", t.__name__)
    print("all %d passed" % len(TESTS))

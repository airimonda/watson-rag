"""docqa.rerank (LLM rerank of search results) and its use in the harness prefetch, with a fake model:
no network.  Run: ./.venv/bin/python tests/test_rerank.py"""
import asyncio
import contextlib
import inspect
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from docqa import harness, llm, rerank, store  # noqa: E402
from test_docqa_harness import FakeLLM, RewriteLLM, flags, make_db, run  # noqa: E402  (also disables the embedder)


class RankLLM(FakeLLM):
    """FakeLLM whose complete() answers the rerank prompt with a scripted reply and records the calls."""

    def __init__(self, rounds, reply="2, 1", delay=0.0, error=None, cost=0.0004, **kw):
        super().__init__(rounds, **kw)
        self.reply, self.delay, self.error, self.cost = reply, delay, error, cost
        self.rerank_calls = []
        self.events = []

    async def complete(self, messages, plugins=None, max_tokens=700, effort=None):
        if messages[0]["content"] != rerank.PROMPT:
            return await super().complete(messages, plugins, max_tokens, effort)
        self.rerank_calls.append((messages, max_tokens, effort))
        self.events.append("rerank")
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        reply = self.reply(messages[1]["content"]) if callable(self.reply) else self.reply
        return {"text": reply, "cost": self.cost, "urls": [], "model": "fake"}


CANDS = [{"file": "f%d" % i, "text": "text of candidate %d" % i} for i in range(1, 6)]


def names(items):
    return [c["file"] for c in items]


def test_ordering_picks_first_rest_keep_order():
    stats = {}
    out = asyncio.run(rerank.rerank(RankLLM([], reply="4, 2"), "q", CANDS, stats=stats))
    assert names(out) == ["f4", "f2", "f1", "f3", "f5"], names(out)
    assert stats == {"cost": 0.0004, "picked": 2, "error": None}
    # repeats, out-of-range numbers and prose are ignored; keep limits the picks
    out = asyncio.run(rerank.rerank(RankLLM([], reply="Best: [3], 3, 9, 0, 5, 1"), "q", CANDS, keep=2))
    assert names(out) == ["f3", "f5", "f1", "f2", "f4"], names(out)
    assert rerank.parse_picks("1,2,3,4,5,6,7,8,9,10,11,12", 20) == list(range(10))   # the prompt asks for 10


def test_call_shape_and_excerpt():
    cands = [{"file": "a", "text": "x  y\n\nz " * 300}, {"file": "b", "text": "short"}]
    fake = RankLLM([], reply="1")
    asyncio.run(rerank.rerank(fake, "What is x?", cands))
    (messages, max_tokens, effort), = fake.rerank_calls
    assert max_tokens == 1200 and effort == ""   # reasoning off by default (WATSON_RERANK_EFFORT=off)
    assert messages[0] == {"role": "system", "content": rerank.PROMPT}
    body = messages[1]["content"]
    assert body.startswith("QUESTION: What is x?\n\nPAGES:\n[1] x y z x y z")
    first, second = body.split("PAGES:\n")[1].split("\n")
    assert len(first) == len("[1] ") + rerank.EXCERPT_CHARS and second == "[2] short"
    # a custom excerpt function (the adapter reads whole pages)
    fake = RankLLM([], reply="2")
    asyncio.run(rerank.rerank(fake, "q", cands, excerpt=lambda c: "page " + c["file"]))
    assert "[1] page a\n[2] page b" in fake.rerank_calls[0][0][1]["content"]


def test_input_not_changed_and_short_lists_skip_the_call():
    before = list(CANDS)
    out = asyncio.run(rerank.rerank(RankLLM([], reply="3, 1"), "q", CANDS))
    assert CANDS == before and out is not CANDS
    fake = RankLLM([])
    assert asyncio.run(rerank.rerank(fake, "q", CANDS[:1])) == CANDS[:1] and fake.rerank_calls == []
    assert asyncio.run(rerank.rerank(fake, "q", [])) == [] and fake.rerank_calls == []


def test_failures_return_the_input_order():
    none = "reply had no usable numbers"
    for kw, why in (({"delay": 5.0}, "timeout"), ({"error": llm.LLMError("boom")}, "LLMError"),
                    ({"error": ValueError("odd")}, "ValueError"), ({"reply": "I cannot rank these."}, none),
                    ({"reply": "  "}, none), ({"reply": "11, 99, 0"}, none)):
        stats = {}
        t0 = time.monotonic()
        out = asyncio.run(rerank.rerank(RankLLM([], **kw), "q", CANDS, timeout=0.2, stats=stats))
        assert time.monotonic() - t0 < 1.0, kw
        assert names(out) == names(CANDS), (kw, names(out))
        assert stats["error"] == why and stats["picked"] == 0, (kw, stats)


def child(code, **env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("WATSON_")}
    env.update(env_extra)
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)


def test_defaults_are_off_and_nothing_extra_happens():
    assert rerank.ENABLED is False and rerank.CANDS == 20 and rerank.TIMEOUT == 4.0 and rerank.MODE == "off"
    assert rerank.SCOPE == "retrieve" and rerank.IN_ANSWERS is False and rerank.EXCERPT_CHARS == 400
    assert rerank.effort() == "" and rerank.MODEL == "google/gemini-3.5-flash-lite"
    assert store.default_vec_pool() == 20
    assert inspect.signature(store.search).parameters["vec_pool"].default == store.ENV_POOL
    with tempfile.TemporaryDirectory() as tmp:
        db = make_db(tmp)
        fake = RankLLM([["SAY: Eighteen.\nSHOW:\n18"]])
        events, done = asyncio.run(run(db, "How many reefer trucks?", fake))
        assert fake.rerank_calls == [] and len(fake.calls) == 1
        assert "rerank_ms" not in done["timings"] and "rerank_cost" not in done["timings"]
        assert done["cost_usd"] == 0.001
    assert child("from docqa import rerank; print(rerank.ENABLED, rerank.CANDS)").stdout.split() == ["False", "20"]
    out = child("from docqa import rerank; print(rerank.ENABLED, rerank.CANDS, rerank.TIMEOUT)",
                WATSON_RERANK="llm", WATSON_RERANK_CANDS="12", WATSON_RERANK_TIMEOUT="2.5").stdout.split()
    assert out == ["True", "12", "2.5"], out
    assert child("import docqa.rerank", WATSON_RERANK="maybe").returncode != 0
    # the vector pool: default 20, env number or "all"
    code = "from docqa import store; print(store.default_vec_pool())"
    assert child(code).stdout.split() == ["20"]
    assert child(code, WATSON_VEC_POOL="all").stdout.split() == ["None"]
    assert child(code, WATSON_VEC_POOL="35").stdout.split() == ["35"]


def rank_db(tmp):
    """Five chunks that all match 'budget'; BM25 puts a.pdf first (its text repeats the word)."""
    path = os.path.join(tmp, "docs.sqlite")
    conn = store.open_db(path)
    for fid, name in enumerate(["a.pdf", "b.pdf", "c.pdf", "d.pdf", "e.pdf"], 1):
        conn.execute("INSERT INTO files(id, name, status) VALUES (?,?, 'ingested')", (fid, name))
        store.add_chunk(conn, fid, "p.1", "", "text", "%s budget budget" % name if name != "e.pdf" else "e.pdf budget")
    conn.commit()
    conn.close()
    return path


def with_rerank(**kw):
    @contextlib.contextmanager
    def cm():
        saved = {k: getattr(rerank, k) for k in kw}
        for k, v in kw.items():
            setattr(rerank, k, v)
        try:
            yield
        finally:
            for k, v in saved.items():
                setattr(rerank, k, v)
    return cm()


async def t_harness_prefetch_reranks_and_reports():
    with tempfile.TemporaryDirectory() as tmp:
        db = rank_db(tmp)
        plain = RankLLM([["SAY: x.\nSHOW:\nx"]])
        await run(db, "budget", plain)
        assert plain.calls[0][0][0]["content"].index("[a.pdf p.1]") < plain.calls[0][0][0]["content"].index("[e.pdf p.1]")
        fake = RankLLM([["SAY: x.\nSHOW:\nx"]], reply="5, 3")

        def on_event(e):
            fake.events.append("filler" if e.get("filler") else e["type"])

        with with_rerank(ENABLED=True, IN_ANSWERS=True, MODEL=""), flags(PREFETCH_K=2):
            done = await harness.answer(db, "budget", llm=fake, on_event=on_event)
        prompt = fake.calls[0][0][0]["content"]
        assert "[e.pdf p.1]" in prompt and "[c.pdf p.1]" in prompt and "[a.pdf p.1]" not in prompt
        assert prompt.index("[e.pdf p.1]") < prompt.index("[c.pdf p.1]"), "picked order"
        assert fake.events[:2] == ["filler", "rerank"], fake.events   # the filler is spoken before the rerank call
        (messages, max_tokens, effort), = fake.rerank_calls
        assert "[1] a.pdf budget budget" in messages[1]["content"] and effort == ""
        t = done["timings"]
        assert t["rerank_cost"] == 0.0004 and t["rerank_ms"] >= 0 and "rerank_error" not in t
        assert done["cost_usd"] == round(0.001 + 0.0004, 6)


async def t_harness_rerank_failure_keeps_search_order():
    with tempfile.TemporaryDirectory() as tmp:
        db = rank_db(tmp)
        base = RankLLM([["SAY: x.\nSHOW:\nx"]])
        await run(db, "budget", base)
        fake = RankLLM([["SAY: x.\nSHOW:\nx"]], delay=5.0)
        with with_rerank(ENABLED=True, IN_ANSWERS=True, MODEL="", TIMEOUT=0.2):
            t0 = time.monotonic()
            events, done = await run(db, "budget", fake)
        assert time.monotonic() - t0 < 1.5
        assert done["error"] is None and done["timings"]["rerank_error"] == "timeout"
        assert fake.calls[0][0][0]["content"] == base.calls[0][0][0]["content"]


async def t_harness_rerank_composes_with_query_rewrite():
    with tempfile.TemporaryDirectory() as tmp:
        db = rank_db(tmp)
        order = []

        class Both(RankLLM, RewriteLLM):
            async def complete(self, messages, plugins=None, max_tokens=700, effort=None):
                if messages[0]["content"] == harness.REWRITE_PROMPT:
                    order.append("rewrite")
                    return await RewriteLLM.complete(self, messages, plugins, max_tokens, effort)
                order.append("other")
                return await RankLLM.complete(self, messages, plugins, max_tokens, effort)

        fake = Both([["SAY: x.\nSHOW:\nx"]], rewrite_text="e.pdf spending",
                    reply=lambda listing: str([l for l in listing.splitlines() if "e.pdf" in l][0].split("]")[0][1:]))
        with with_rerank(ENABLED=True, IN_ANSWERS=True, MODEL=""), flags(QUERY_REWRITE=True, PREFETCH_K=1):
            events, done = await run(db, "How big is the budget?", fake)
        assert order == ["rewrite", "other"] and len(fake.rewrite_calls) == 1 and len(fake.rerank_calls) == 1
        assert sum(1 for e in events if e.get("filler")) == 1
        assert "[e.pdf p.1]" in fake.calls[0][0][0]["content"] and "[a.pdf p.1]" not in fake.calls[0][0][0]["content"]
        assert done["cost_usd"] == round(0.001 + 0.0003 + 0.0004, 6)
        # the rerank question is the user's question, not a rewrite
        assert fake.rerank_calls[0][0][1]["content"].startswith("QUESTION: How big is the budget?")


async def t_given_hits_skip_the_rerank():
    with tempfile.TemporaryDirectory() as tmp:
        db = rank_db(tmp)
        hits = store.search(db, ["budget"], 3)
        fake = RankLLM([["SAY: x.\nSHOW:\nx"]])
        with with_rerank(ENABLED=True, IN_ANSWERS=True, MODEL=""):
            events, done = await run(db, "budget", fake, hits=hits)
        assert fake.rerank_calls == [] and "rerank_ms" not in done["timings"]


async def t_retrieve_scope_and_crag_skip_answers():
    """WATSON_RERANK=llm with the default scope (retrieve) and use_rerank=False (CRAG) make no rerank call."""
    with tempfile.TemporaryDirectory() as tmp:
        db = rank_db(tmp)
        fake = RankLLM([["SAY: x.\nSHOW:\nx"]], reply="5, 3")
        with with_rerank(ENABLED=True, IN_ANSWERS=False, MODEL=""):
            events, done = await run(db, "budget", fake)
        assert fake.rerank_calls == [] and "rerank_ms" not in done["timings"]
        fake = RankLLM([["SAY: x.\nSHOW:\nx"]], reply="5, 3")
        with with_rerank(ENABLED=True, IN_ANSWERS=True, MODEL=""):
            done = await harness.answer(db, "budget", llm=fake, use_rerank=False)
        assert fake.rerank_calls == [] and "rerank_ms" not in done["timings"]


def test_harness_cases():
    for t in (t_harness_prefetch_reranks_and_reports, t_harness_rerank_failure_keeps_search_order,
              t_harness_rerank_composes_with_query_rewrite, t_given_hits_skip_the_rerank,
              t_retrieve_scope_and_crag_skip_answers):
        asyncio.run(t())
        print("ok", t.__name__)


TESTS = [test_ordering_picks_first_rest_keep_order, test_call_shape_and_excerpt,
         test_input_not_changed_and_short_lists_skip_the_call, test_failures_return_the_input_order,
         test_defaults_are_off_and_nothing_extra_happens, test_harness_cases]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok", t.__name__)
    print("all %d passed" % len(TESTS))

"""Watson's agent loop: answer one question from the document store plus the web.

answer() does, in order:
  1. pre-retrieve: search the store with the question itself and put the top excerpts (and,
     when captions are missing or the hit is a captioned image, up to 2 pictures) in the prompt
     (opt-in WATSON_QUERY_REWRITE=1 adds up to 3 LLM rewrites of the question to that search;
     opt-in WATSON_RERANK=llm lets one LLM call reorder the 30 best results first, see docqa/rerank.py);
  2. stream the model; it may call three tools: search_docs, sql, web;
  3. run each round of tool calls in parallel, feed the results back, repeat (4 rounds, 30 s);
     (opt-in WATSON_FORCE_SEARCH=weak|always makes round 1 call a tool instead of answering);
  4. the reply is plain text "SAY: ...\nSHOW: ..." that is parsed while it streams: every SAY
     sentence goes out as soon as it ends, everything after SHOW: goes out as it arrives.

Events go to on_event(event) as dicts:
  {"type":"say","text"}  {"type":"show","delta"}  {"type":"step","tool","args","ms"}  {"type":"done",...}
Cancelling the task at any await is safe: HTTP streams are closed and tool tasks are cancelled.
"""
import asyncio
import base64
import inspect
import json
import mimetypes
import os
import re
import time

from docqa import llm as llm_mod
from docqa import rerank, store

MAX_ROUNDS = 4            # model calls in one answer; the last one has the tools switched off
PREFETCH_K = int(os.environ.get("WATSON_PREFETCH_K", "8"))  # chunks found with the question itself, put in the first prompt
# Opt-in features, read once at import like PREFETCH_K; both default off (no extra call, same prompts).
#   WATSON_QUERY_REWRITE=1   one short LLM call before the prefetch writes up to 3 alternative queries
#   WATSON_FORCE_SEARCH=off|weak|always   round 1 must call a tool (always, or only when the prefetch looks weak)
#   WATSON_RERANK=llm   the prefetch searches WATSON_RERANK_CANDS (30) chunks, one LLM call picks the best, the top PREFETCH_K go in the prompt
QUERY_REWRITE = os.environ.get("WATSON_QUERY_REWRITE", "").strip().lower() in ("1", "true", "yes", "on")
REWRITE_TIMEOUT = 3.0     # seconds; after this the question is searched as it is
FORCE_SEARCH = (os.environ.get("WATSON_FORCE_SEARCH", "off").strip().lower() or "off")
if FORCE_SEARCH not in ("off", "weak", "always"):
    raise ValueError("WATSON_FORCE_SEARCH=%r is not one of off, weak, always" % FORCE_SEARCH)
WALL_SECONDS = 30         # after this the next model call must answer with what it has
TOOL_TIMEOUT = {"search_docs": 2.0, "sql": 2.0, "web": 15.0}
RESULT_CHARS = 6000       # about 1,500 tokens per tool result
HISTORY_TURNS = 4
MAX_IMAGES = 2
IMAGE_HITS = 4            # only the top few hits may bring a picture along
FILLER = "Let me check."
REFUSAL_SENTENCE = "That is not in the documents."
FAILURE_SENTENCES = ("Sorry, I could not get an answer just now.", "I could not work out an answer in time.")
NO_TOOLS_NOTE = ("No tools are available for this question: do not call or write any tool calls. Answer only from "
                 "the excerpts above, in the SAY / SHOW format.")
# Tool calls some models (minimax) write as plain text when no tools are offered.
TOOL_MARKUP = re.compile(r"\]<\]minimax\[>\[|</?tool_call>|</?invoke\b|<parameter name=", re.I)

# How long SHOW may be. WATSON_ANSWER_STYLE picks one (read once at import; the default keeps
# today's behaviour). "complete_show" keeps SAY short but makes SHOW give every part of the answer.
ANSWER_STYLES = {
    "default": "- Keep SHOW short: the answer, the evidence that supports it, and nothing else.",
    "complete_show": (
        "- SHOW gives the complete answer: every item of a list, every part of a multi-part question and every "
        "figure asked for, each with its citation. Keep SAY short, never SHOW: do not leave out a part of the "
        "answer to save space, and add nothing the question did not ask for."),
    # "all_points": aimed at why / how / which-factors questions, where answers lost marks for covering only
    # some of the points the pages make. Keeps SHOW lean otherwise (complete_show made answers longer and lost).
    "all_points": (
        "- Keep SHOW short, but complete: when the question asks why, how, which factors, what effects or what "
        "differences, name every distinct point the excerpts give for it (one short bullet each, with its "
        "citation), not only the main one. When it asks for figures, give every figure asked for (each year, "
        "group or country named in the question). Add nothing the question did not ask for."),
}
ANSWER_STYLE = os.environ.get("WATSON_ANSWER_STYLE", "default").strip() or "default"
if ANSWER_STYLE not in ANSWER_STYLES:
    raise ValueError("WATSON_ANSWER_STYLE=%r is not one of %s" % (ANSWER_STYLE, ", ".join(ANSWER_STYLES)))
# WATSON_CALC_CAUTION=1 adds one rule: answers that must count, add, average or rank many values are refused
# unless the excerpts give every value (CRAG post-processing and aggregation questions were mostly wrong).
CALC_CAUTION = os.environ.get("WATSON_CALC_CAUTION", "").strip().lower() in ("1", "true", "yes", "on")
CALC_CAUTION_RULE = (
    "- If the answer needs you to count, add up, average, rank or compute over several values, do it only when "
    "the excerpts or tool results show every value you need. If any value is missing, uncertain or from an "
    "unclear date, reply with SAY: \"I don't know.\" instead of estimating.\n")

TOOLS = [
    {"type": "function", "function": {
        "name": "search_docs",
        "description": (
            "Keyword search over the user's documents (text, tables, image captions). Use it when the "
            "excerpts already in the prompt do not hold the answer. Give 2-3 different short "
            "keyword-style queries (names, numbers, key nouns; not full sentences)."),
        "parameters": {"type": "object", "properties": {
            "queries": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3}},
            "required": ["queries"]}}},
    {"type": "function", "function": {
        "name": "sql",
        "description": (
            "Run one read-only SQLite SELECT over the loaded spreadsheet/CSV tables listed in the "
            "prompt. Use it for any question that counts, sums, ranks, filters or looks up rows in a "
            "table: let SQL do the arithmetic. Only the listed tables and columns exist."),
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "web",
        "description": (
            "Search the web and get a short factual summary with source URLs. Use only for facts that "
            "are not in the documents (general knowledge, geography, current facts), including the "
            "general-knowledge half of a question that also needs a document fact."),
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]

SYSTEM = """You are Watson, a voice assistant that answers questions about the user's own documents. \
Your answer is spoken aloud and also shown on a screen.

OUTPUT FORMAT (plain text, exactly this shape):
SAY: <what you say aloud, with no tables, lists, URLs, file names or citations. If any fact came from the web, \
say "from the web". \
If the whole answer fits in one or two short sentences, SAY is that complete answer and you do NOT mention the screen. \
Only if the answer is long (a list, a table, several figures, a comparison or a summary) does SAY give the gist in one \
sentence and end with "Details are on the screen.">
Citations alone never count as "more": a short answer with its citation is still a short answer.
SAY never contains symbols, LaTeX or operators such as = + ^ /: speak every formula in words ("E equals m c squared", \
"the sum over i of x i", "a over b", "x to the n").
SHOW:
<markdown for the screen: the full answer, a small table if it helps, a citation like [annual_report_2025.pdf p.3] \
right after each fact taken from a document, and web sources as URLs. Write every formula in LaTeX between $...$ \
(inline) or $$...$$ (a display equation), copied from the sources, e.g. $E = mc^2$.>

RULES
- Answer from the documents first. Every document fact needs a citation, copied exactly from the \
bracketed labels on the excerpts, e.g. [handbook.md Probation and leave].
- Use the web tool only for general knowledge about the outside world (places, public facts), either because the \
documents do not cover it or because the question combines it with a document fact (for example: find the city in \
the documents, then look up its province on the web). Facts from the web must be labelled as web facts.
- Never use the web to look up the user's own company, people, prices, contacts or plans: if those are not in the \
documents, they are not available. Then reply with SAY: "That is not in the documents." and a one-line SHOW saying \
what you looked for. Never guess or fill in from outside knowledge.
@@ANSWER_STYLE@@
- Copy numbers exactly as written in the sources. Quote units. Do not round.
- When documents conflict (for example a draft and a final version), use the final or newest one and say which.
- For anything about rows of a table (counts, totals, highest, lowest, a person's row) use the sql tool instead of \
reading excerpts; table excerpts may show only some of the rows.
- For questions that need two facts from different documents, search for each one, then compute.
- Be quick; every extra round costs seconds. Most of the time the excerpts above are enough: answer without any tool. Otherwise make ONE round of tool calls, putting every call you need into that round together (for example two or three search_docs queries, or search_docs plus web). Start a second round only when the first results clearly point to a follow-up lookup you could not have asked for earlier. If one round of searching does not show the answer, it is not in the documents: say so instead of searching again.
- If a tool call is needed, call it straight away and write no text before it. After the results come back, write \
the final reply in the format above.
- Excerpts marked (math) are LaTeX transcriptions of a page's equations, with equation numbers and what each symbol \
stands for. Take formulas, equation numbers and symbol meanings from them; do not rewrite or re-derive a formula.
- Excerpts marked (chart) are a reading of a page's charts and tables, with each value matched to its bar, year \
or series. The same page's text excerpt may list those numbers as loose runs in the wrong order: take chart values \
from the (chart) excerpt, never by pairing loose numbers with labels yourself.
- Pictures (charts, scans, diagrams, labels) may be attached to the question; read values from them carefully and \
cite the file in SHOW.
""".replace("@@ANSWER_STYLE@@", ANSWER_STYLES[ANSWER_STYLE]) + (CALC_CAUTION_RULE if CALC_CAUTION else "")


# ---------------------------------------------------------------- reply parser

SCREEN_POINTER = re.compile(r"\b(details|more)\b.*\bon (the )?screen\b", re.I)
_CITATION = re.compile(r"\[[^\]]*\]")


def show_is_long(show):
    """True when the screen text says clearly more than one or two sentences.

    The user's rule: a short answer (1-2 sentences) is spoken in full and needs no
    pointer to the screen; only long answers (tables, lists, several sentences) do.
    Citations and markdown marks don't count toward length.
    """
    lines = [l.strip() for l in show.splitlines() if l.strip()]
    if sum(1 for l in lines if l.startswith("|")) >= 3:            # a table: header, rule, a row
        return True
    if sum(1 for l in lines if re.match(r"([-*+]|\d+[.)])\s", l)) >= 3:  # a list
        return True
    text = _CITATION.sub("", " ".join(l for l in lines if not l.startswith("|")))
    text = re.sub(r"https?://\S+|[#*_`>]", "", text)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 3]
    return len(sentences) > 2 or len(text) > 320


class ReplyParser:
    """Splits the streamed "SAY: ...\\nSHOW: ..." text into say sentences and show deltas.

    feed(delta) and finish() return a list of ("say", sentence) / ("show", text) tuples.
    If the model leaves the labels out, the first sentence is the SAY and the rest is SHOW.
    """
    LABEL = re.compile(r"^[\s*_#>`]*SAY\s*:\s*[*_`]*\s*", re.I)
    SHOW = re.compile(r"[*_#`]*\bSHOW\s*:[*_`]*[ \t]*", re.I)
    SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*\s")

    def __init__(self):
        self.state = "start"      # start -> say -> show
        self.first_only = False   # no SAY: label seen, so only one sentence counts as SAY
        self.buf = ""
        self.say_parts, self.show_parts = [], []
        self._show_started = False
        self.held_pointer = None  # "Details are on the screen." waits until SHOW is known

    def feed(self, delta):
        self.buf += delta
        return self._advance(final=False)

    def finish(self):
        out = self._advance(final=True)
        # The "look at the screen" sentence was held back; say it only if SHOW is long.
        if self.held_pointer and show_is_long(self.show):
            self.say_parts.append(self.held_pointer)
            out.append(("say", self.held_pointer))
        self.held_pointer = None
        return out

    @property
    def say(self):
        return " ".join(self.say_parts)

    @property
    def show(self):
        return "".join(self.show_parts)

    def _advance(self, final):
        out = []
        if self.state == "start":
            stripped = self.buf.lstrip()
            if not final and len(stripped) < 12:
                return out  # too early to tell whether a label is coming
            m = self.LABEL.match(self.buf)
            if m:
                self.buf = self.buf[m.end():]
            else:
                self.first_only = True
            self.state = "say"
        if self.state == "say":
            while True:
                m = self.SHOW.search(self.buf)
                if m:  # the SAY part ends here
                    self._say(self.buf[:m.start()], out)
                    self.buf = self.buf[m.end():]
                    self.state = "show"
                    break
                m = self.SENTENCE_END.search(self.buf)
                if m:
                    self._say(self.buf[:m.end()], out)
                    self.buf = self.buf[m.end():]
                    if self.first_only:  # unlabeled reply: everything after sentence one is SHOW
                        self.state = "show"
                        break
                    continue
                if final and self.buf.strip():
                    self._say(self.buf, out)
                    self.buf = ""
                    if self.first_only:
                        self.state = "show"
                break
        if self.state == "show" and self.buf:
            text = self.buf
            self.buf = ""
            if not self._show_started:
                text = text.lstrip()
            if text:
                self._show_started = True
                self.show_parts.append(text)
                out.append(("show", text))
        return out

    def _say(self, text, out):
        """Record text as SAY, one sentence per event (several may arrive together before SHOW:)."""
        text = re.sub(r"[*`]+", "", text)
        while True:
            m = self.SENTENCE_END.search(text)
            sentence, text = (text[:m.end()], text[m.end():]) if m else (text, "")
            sentence = sentence.strip()
            if sentence and SCREEN_POINTER.search(sentence):
                self.held_pointer = sentence  # decided in finish()
            elif sentence:
                self.say_parts.append(sentence)
                out.append(("say", sentence))
            if not text:
                break


# ---------------------------------------------------------------- prompt pieces

def label_of(hit):
    return "%s %s" % (hit["file"], hit["loc"]) if hit.get("loc") else hit["file"]


def format_hits(hits):
    return "\n\n".join("[%s] (%s)\n%s" % (label_of(h), h["kind"], h["text"]) for h in hits)


def table_registry(db):
    """One line per loaded table: name, source file, columns, row count (for writing SQL)."""
    try:
        conn = store.connect_ro(db)
        try:
            rows = conn.execute("SELECT name, file, sheet, columns_json, n_rows FROM tables ORDER BY name").fetchall()
        finally:
            conn.close()
    except Exception:
        return "(no tables)"
    lines = []
    for name, file, sheet, cols, n in rows:
        cols = ", ".join("%s %s" % (c["name"], c["type"]) for c in json.loads(cols or "[]"))
        src = file + (" sheet %s" % sheet if sheet else "")
        lines.append("%s  (from %s, %d rows): %s" % (name, src, n or 0, cols))
    return "\n".join(lines) or "(no tables)"


def pick_images(db, hits):
    """Up to 2 (label, path) pictures worth showing the model.

    A top hit that is an image caption brings its picture (to read exact values); a top hit
    from a file whose pictures are still waiting to be captioned brings those pages instead.
    """
    picks = []

    def add(label, path):
        if path and os.path.exists(path) and all(path != p for _, p in picks):
            picks.append((label, path))

    pending = {}
    conn = None
    try:
        for h in hits[:IMAGE_HITS]:
            if len(picks) >= MAX_IMAGES:
                break
            if h["kind"] == "caption":
                add(label_of(h), h.get("image_path"))
                continue
            if conn is None:
                conn = store.connect_ro(db)
                base = os.path.dirname(store.db_path_of(conn))
            if h["file"] not in pending:
                pending[h["file"]] = conn.execute(
                    "SELECT i.loc, i.path FROM images i JOIN files f ON f.id = i.file_id "
                    "WHERE f.name = ? AND i.status = 'pending' AND i.path IS NOT NULL ORDER BY i.id",
                    (h["file"],)).fetchall()
            for loc, path in pending[h["file"]]:
                add("%s %s" % (h["file"], loc) if loc else h["file"], os.path.join(base, path))
    except Exception:
        pass  # pictures are a bonus; never fail the answer over them
    finally:
        if conn is not None:
            conn.close()
    return picks[:MAX_IMAGES]


def image_part(path):
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        url = "data:%s;base64,%s" % (mime, base64.b64encode(f.read()).decode())
    return {"type": "image_url", "image_url": {"url": url}}


def build_messages(db, question, history, hits, images):
    registry = table_registry(db)
    system = (
        SYSTEM
        + "\nTABLES for the sql tool (SQLite; use these exact names):\n" + registry
        + "\n\nEXCERPTS from the documents that best match the question (cite them by their label):\n"
        + (format_hits(hits) if hits else "(nothing matched)")
    )
    messages = [{"role": "system", "content": system}]
    for turn in (history or [])[-HISTORY_TURNS:]:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": "SAY: " + turn["say"]})
    if images:
        content = [{"type": "text", "text": question}]
        for label, path in images:
            content.append({"type": "text", "text": "Attached picture from [%s]:" % label})
            content.append(image_part(path))
    else:
        content = question
    messages.append({"role": "user", "content": content})
    return messages


# ---------------------------------------------------------------- tools

def clip(text):
    return text if len(text) <= RESULT_CHARS else text[:RESULT_CHARS] + "\n...[cut: result too long, ask for less]"


def run_search(db, args):
    queries = args.get("queries") or args.get("query") or []
    if isinstance(queries, str):
        queries = [queries]
    hits = store.search(db, [str(q) for q in queries][:3], k=8)
    return (format_hits(hits) if hits else "No matches. Try other keywords."), hits


def run_sql(db, args):
    res = store.sql(db, str(args.get("query", "")))
    if "error" in res:
        return "SQL error: %s. Check table and column names in the prompt." % res["error"]
    lines = [" | ".join(res["columns"])] + [" | ".join("" if v is None else str(v) for v in r) for r in res["rows"]]
    if res["truncated"]:
        lines.append("...more rows exist; narrow the query or aggregate in SQL")
    if not res["rows"]:
        lines.append("(no rows)")
    return "\n".join(lines)


WEB_SYSTEM = (
    "Answer the question using the web search results. Reply with a short factual summary of at most "
    "4 sentences, naming each source URL next to the fact it supports. If the results do not answer it, say so."
)


async def run_web(llm, args):
    query = str(args.get("query", ""))
    res = await llm.complete(
        [{"role": "system", "content": WEB_SYSTEM}, {"role": "user", "content": query}],
        plugins=[{"id": "web", "max_results": 5}],
    )
    text = res["text"]
    extra = [u for u in res["urls"] if u not in text]
    if extra:
        text += "\nSources: " + ", ".join(extra[:5])
    return text, res["cost"]


# ---------------------------------------------------------------- query rewrite and forced search

REWRITE_PROMPT = """You help a keyword search engine find a passage in a document. Given a question, write 3 alternative \
search queries. Use different wording from the question: the technical terms, synonyms and names the document \
itself would likely use. Keyword style (no full sentences). Output the 3 queries, one per line, and nothing else."""


def parse_rewrites(text, n=3):
    """The model's reply as up to n distinct query lines (bullets and numbering removed)."""
    out = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip().strip('"').strip()
        if line and line not in out:
            out.append(line)
    return out[:n]


async def rewrite_query(llm, question, timeout=None):
    """Up to 3 alternative search queries for the question, as (list, cost_usd).

    One short call (reasoning effort low). On a timeout, an error or an empty reply the list is empty,
    so the caller searches with the question alone.
    """
    try:
        res = await asyncio.wait_for(
            llm.complete([{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": question}],
                         max_tokens=300, effort="low"),
            REWRITE_TIMEOUT if timeout is None else timeout)
        return parse_rewrites(res["text"]), float(res.get("cost") or 0.0)
    except Exception:  # includes TimeoutError and LLMError: the rewrite is a bonus, never fail the answer over it
        return [], 0.0


def prefetch_unreliable(hits, original_hits=None, top=4):
    """True when the prefetched excerpts look too weak to answer from, so round 1 should search again.

    hits:          the prefetch (best first) the model will see.
    original_hits: when query rewriting is on, what the question alone would have found; else None.
    The prefetch is weak when
      - nothing matched, or
      - its top `top` hits come from 3 or more distinct files (the match is scattered, often a
        different paper than the one asked about), or
      - original_hits is given and fewer than 2 of the top `top` hits are also in the top `top` of
        original_hits (the rewrites pulled in other chunks than the question itself would).
    """
    head = hits[:top]
    if not head:
        return True
    if len({h["file"] for h in head}) >= 3:
        return True
    if original_hits is not None:
        seen = {h["chunk_id"] for h in original_hits[:top]}
        if sum(1 for h in head if h["chunk_id"] in seen) < 2:
            return True
    return False


async def prefetch(db, queries, question, llm, stats=None, use_rerank=None):
    """The excerpts for the first prompt: the PREFETCH_K best search results for the queries.

    With the rerank in answers (WATSON_RERANK=llm and WATSON_RERANK_SCOPE=all) the search returns
    WATSON_RERANK_CANDS results instead, one LLM call reorders them (see docqa/rerank.py) and the
    first PREFETCH_K are kept. use_rerank=False skips it regardless (the crb adapter's CRAG web mode).
    `stats` (a dict) is filled with the rerank's cost and error, as rerank.rerank does.
    """
    if not (rerank.IN_ANSWERS if use_rerank is None else use_rerank):
        return await asyncio.to_thread(store.search, db, queries, PREFETCH_K)
    cands = await asyncio.to_thread(store.search, db, queries, max(rerank.CANDS, PREFETCH_K))
    cands = await rerank.rerank(rerank.client(llm), question, cands, stats=stats)
    return cands[:PREFETCH_K]


# ---------------------------------------------------------------- the loop

async def _emit(on_event, event):
    if on_event is None:
        return
    r = on_event(event)
    if inspect.isawaitable(r):
        await r


async def answer(db, question, history=None, on_event=None, llm=None, hits=None, images=None, tools=None,
                 use_rerank=None):
    """Answer one question.  Returns the "done" event dict (it is also sent to on_event).

    history: earlier turns as [{"question": str, "say": str}], newest last.
    hits:    excerpts to use instead of the pre-search (same dicts as store.search returns);
             the benchmark adapter uses it to hand over fixed pages.
    images:  [(label, path)] pictures to attach instead of the ones pick_images would choose.
    tools:   the tool list to offer (default TOOLS); [] means no tools, one model call.
    """
    tools = TOOLS if tools is None else list(tools)
    llm = llm or llm_mod.default_llm()
    t0 = time.monotonic()

    def ms():
        return round((time.monotonic() - t0) * 1000)

    timings = {"rounds_ms": []}
    state = {"cost": 0.0, "web_cost": 0.0, "used_web": False, "steps": [], "labels": set(), "error": None}
    parser = ReplyParser()
    filler_sent = False

    async def push(items):
        for kind, value in items:
            if kind == "say":
                timings.setdefault("first_say_ms", ms())
                timings.setdefault("first_audio_ms", ms())
                await _emit(on_event, {"type": "say", "text": value})
            else:
                await _emit(on_event, {"type": "show", "delta": value})

    async def say_filler():
        nonlocal filler_sent
        if not filler_sent:
            filler_sent = True
            timings.setdefault("first_audio_ms", ms())
            await _emit(on_event, {"type": "say", "text": FILLER, "filler": True})

    # 1. pre-retrieve (a few ms of SQLite, off the event loop)
    original_hits = None
    if hits is None:
        queries = [question]
        if QUERY_REWRITE:
            if tools:  # the rewrite call takes a second or so: let the user hear the filler first
                await say_filler()
            t_rw = time.monotonic()
            rewrites, rw_cost = await rewrite_query(llm, question)
            state["cost"] += rw_cost
            timings["rewrite_ms"], timings["rewrites"] = round((time.monotonic() - t_rw) * 1000), rewrites
            queries += rewrites
            if rewrites and FORCE_SEARCH == "weak":
                original_hits = await asyncio.to_thread(store.search, db, [question], PREFETCH_K)
        reranking = rerank.IN_ANSWERS if use_rerank is None else use_rerank
        if reranking and tools:  # the rerank call takes a second or more: let the user hear the filler first
            await say_filler()
        rr = {}
        t_rr = time.monotonic()
        hits = await prefetch(db, queries, question, llm, rr, use_rerank=reranking)
        if reranking:
            state["cost"] += rr["cost"]
            timings["rerank_ms"], timings["rerank_cost"] = round((time.monotonic() - t_rr) * 1000), rr["cost"]
            if rr["error"]:
                timings["rerank_error"] = rr["error"]
    if images is None:
        images = await asyncio.to_thread(pick_images, db, hits)
    state["labels"].update(label_of(h) for h in hits)
    timings["retrieve_ms"] = ms()
    messages = await asyncio.to_thread(build_messages, db, question, history, hits, images)
    timings["images"] = len(images)

    async def call_tool(call):
        """Run one tool call with its timeout; always returns the text to give back to the model."""
        name = call["name"]
        t1 = time.monotonic()
        try:
            args = json.loads(call["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as e:
            args, result = {}, "error: bad arguments (%s)" % e
        else:
            limit = max(0.1, min(TOOL_TIMEOUT.get(name, 5.0), WALL_SECONDS - (time.monotonic() - t0)))
            try:
                if name == "search_docs":
                    result, found = await asyncio.wait_for(asyncio.to_thread(run_search, db, args), limit)
                    state["labels"].update(label_of(h) for h in found)
                elif name == "sql":
                    result = await asyncio.wait_for(asyncio.to_thread(run_sql, db, args), limit)
                elif name == "web":
                    state["used_web"] = True
                    result, cost = await asyncio.wait_for(run_web(llm, args), limit)
                    state["cost"] += cost
                    state["web_cost"] += cost
                else:
                    result = "error: unknown tool %r; use search_docs, sql or web" % name
            except asyncio.TimeoutError:
                result = "error: %s timed out; answer with what you have" % name
            except llm_mod.LLMError as e:
                result = "error: web search failed (%s)" % e
            except Exception as e:  # a broken tool must not kill the answer
                result = "error: %s failed: %s" % (name, e)
        step = {"type": "step", "tool": name, "args": args, "ms": round((time.monotonic() - t1) * 1000)}
        state["steps"].append(step)
        await _emit(on_event, step)
        return clip(result)

    # 2-3. model rounds
    rounds = 0
    round_limit = MAX_ROUNDS if tools else 1
    timings["max_rounds"], timings["prefetch_k"] = round_limit, PREFETCH_K
    timings["first_token_rounds_ms"], timings["models"] = [], []
    if tools:  # speak the filler at once, so the user hears something before the first model call
        await say_filler()
    else:      # the RULES mention tools; without this note some models write tool calls as text
        messages.append({"role": "system", "content": NO_TOOLS_NOTE})
    force_round_one = bool(tools) and (FORCE_SEARCH == "always" or (
        FORCE_SEARCH == "weak" and prefetch_unreliable(hits, original_hits)))
    if FORCE_SEARCH != "off":
        timings["forced"] = force_round_one
    retried_markup = False
    try:
        while True:
            rounds += 1
            final = rounds >= round_limit or time.monotonic() - t0 > WALL_SECONDS
            if final and rounds > 1 and tools:
                messages.append({"role": "system", "content": "Answer now with what you have, in the SAY / SHOW format. Do not call tools."})
            t_round = time.monotonic()
            done = None
            held = []   # without tools the reply is held back until it is checked for tool-call markup
            forcing = force_round_one and rounds == 1 and not final  # the model may still write a guess before its call:
            # that text is held back (and dropped when a tool is called) so a guess is never spoken ahead of the search
            async with llm_mod.aclosing(llm.stream(messages, tools=tools or None,
                                                tool_choice=None if not tools else (
                                                    "none" if final else "required" if forcing else "auto"))) as gen:
                async for item in gen:
                    if item["type"] == "text":
                        if "first_token_ms" not in timings:
                            timings["first_token_ms"] = ms()
                        if tools and not forcing:
                            await push(parser.feed(item["delta"]))
                        else:
                            held.append(item["delta"])
                    else:
                        done = item
            state["cost"] += done.get("cost") or 0.0
            timings["rounds_ms"].append(round((time.monotonic() - t_round) * 1000))
            if done.get("first_token_s") is not None:  # model wait (send -> first token) of this round
                timings["first_token_rounds_ms"].append(round(done["first_token_s"] * 1000))
            timings["models"].append(done.get("model"))
            if not tools:
                if TOOL_MARKUP.search("".join(held)) and not retried_markup:
                    retried_markup = True   # one retry: the model wrote a tool call as text
                    timings["markup_retries"] = 1
                    messages.append({"role": "system", "content": NO_TOOLS_NOTE + " Your last reply was a tool "
                                     "call written as text; it was discarded. Reply only in the SAY / SHOW format."})
                    rounds -= 1
                    continue
                for delta in held:
                    await push(parser.feed(TOOL_MARKUP.sub("", delta)))
            elif forcing and not done["tool_calls"]:   # the model did not search after all: its text is the answer
                for delta in held:
                    await push(parser.feed(delta))
            await push(parser.finish() if not (done["tool_calls"] and not final) else [])
            calls = done["tool_calls"]
            if not calls or final:
                break
            # the model wants tools: run the whole round in parallel
            messages.append({
                "role": "assistant",
                "content": None if forcing else (done["text"] or None),
                "tool_calls": [{"id": c["id"] or "call_%d_%d" % (rounds, i), "type": "function",
                                "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                               for i, c in enumerate(calls)],
            })
            results = await asyncio.gather(*(call_tool(c) for c in calls))
            for i, (c, r) in enumerate(zip(calls, results)):
                messages.append({"role": "tool", "tool_call_id": c["id"] or "call_%d_%d" % (rounds, i), "content": r})
            if not parser.say_parts:  # nothing was spoken before the tool call: drop any stray text
                parser = ReplyParser()
    except llm_mod.LLMError as e:
        state["error"] = str(e)
        if not parser.say_parts:
            await push([("say", FAILURE_SENTENCES[0])])
            parser.say_parts.append(FAILURE_SENTENCES[0])
    # 4. wrap up
    if not parser.say_parts:  # e.g. the model kept asking for tools after they were switched off
        await push([("say", FAILURE_SENTENCES[1])])
        parser.say_parts.append(FAILURE_SENTENCES[1])
    say, show = parser.say, parser.show
    if say and not show:  # the model gave no SHOW part: the screen shows the spoken answer
        show = say
        await _emit(on_event, {"type": "show", "delta": show})
    cites = [m for m in dict.fromkeys(re.findall(r"\[([^\[\]]+)\]", show)) if m in state["labels"]]
    cites += [u.rstrip(".,;)") for u in dict.fromkeys(re.findall(r"https?://[^\s)\]>]+", show))]
    timings["total_ms"] = ms()
    done_event = {
        "type": "done", "say": say, "show": show, "citations": cites, "rounds": rounds,
        "used_web": state["used_web"], "timings": timings, "cost_usd": round(state["cost"], 6),
        "web_cost_usd": round(state["web_cost"], 6), "steps": state["steps"], "error": state["error"],
    }
    await _emit(on_event, done_event)
    return done_event

"""LLM rerank of search results: one short call reads an excerpt of each candidate and picks the best.

Opt-in with WATSON_RERANK=llm (read once at import; default off, so no extra call is made).
  WATSON_RERANK_CANDS     how many search results the model sees (default 30)
  WATSON_RERANK_TIMEOUT   seconds the call may take before the search order is kept as it is (default 4)

The model gets the question and a numbered list of 600-character excerpts and replies with the numbers
of the 10 best, best first. Those candidates move to the front; the rest keep their search order. A
timeout, an error or a reply without usable numbers returns the candidates unchanged: the rerank is a
bonus and never fails an answer.

Why: bench/stack_offline.py (BM25 + arctic-embed fusion, then this rerank) scored nDCG@10 34.24 on the
training packs and 67.65 on pharmaceuticals, against 29.62 / 58.70 for the fusion alone.
"""
import asyncio
import os
import re

MODES = ("off", "llm")
MODE = (os.environ.get("WATSON_RERANK", "off").strip().lower() or "off")
if MODE not in MODES:
    raise ValueError("WATSON_RERANK=%r is not one of %s" % (MODE, ", ".join(MODES)))
ENABLED = MODE == "llm"
# Where the rerank runs. "retrieve" (default): only the benchmark's page retrieval (crb /retrieve);
# spoken answers search without it, because the extra call pushed first-token p90 to 13.9 s on the
# Pi (run 20261203-083248, cap 10 s). "all": also the answer prefetch (never for CRAG web pages).
SCOPE = (os.environ.get("WATSON_RERANK_SCOPE", "retrieve").strip().lower() or "retrieve")
if SCOPE not in ("retrieve", "all"):
    raise ValueError("WATSON_RERANK_SCOPE=%r is not one of retrieve, all" % SCOPE)
IN_ANSWERS = ENABLED and SCOPE == "all"
CANDS = int(os.environ.get("WATSON_RERANK_CANDS", "20"))
TIMEOUT = float(os.environ.get("WATSON_RERANK_TIMEOUT", "4"))
EXCERPT_CHARS = int(os.environ.get("WATSON_RERANK_CHARS", "400"))
# Own model with reasoning off: minimax-m3.1-flash cannot switch reasoning off and spent ~166 output
# tokens (1.7 s p50) per rerank on thinking; the reply itself is ~30 tokens. gemini-3.5-flash-lite
# with reasoning off scored as well offline (pharmaceuticals 65.23 vs 64.56).
MODEL = os.environ.get("WATSON_RERANK_MODEL", "google/gemini-3.5-flash-lite").strip()
EFFORT = os.environ.get("WATSON_RERANK_EFFORT", "off").strip().lower()
MAX_TOKENS = 1200
PICKS = 10   # the prompt asks for 10
_client = None


def client(default):
    """The LLM client for rerank calls: one for MODEL (created once), or `default` when MODEL is empty."""
    global _client
    if not MODEL:
        return default
    if _client is None:
        from docqa import llm as llm_mod
        _client = llm_mod.LLM(model=MODEL, fallback=None)
    return _client


def effort():
    """reasoning effort for the rerank call: "" (reasoning off) for off/none, else the level."""
    return "" if EFFORT in ("off", "none", "false", "") else EFFORT

PROMPT = """You rank document pages for a question. Each page is shown as [number] followed by an excerpt.
Pick the pages most likely to contain the answer or the evidence needed for it. Prefer pages whose content \
matches what the question asks about (the entity, the period, the measure), not pages that only share words.
Reply with the numbers of the 10 best pages, best first, separated by commas, and nothing else."""


def excerpt_of(text, chars=EXCERPT_CHARS):
    """The first `chars` characters of the text with whitespace collapsed to single spaces."""
    return " ".join((text or "").split())[:chars]


def user_message(question, excerpts):
    listing = "\n".join("[%d] %s" % (i + 1, t) for i, t in enumerate(excerpts))
    return "QUESTION: %s\n\nPAGES:\n%s" % (question, listing)


def parse_picks(text, n_candidates, keep=PICKS):
    """Zero-based candidate indexes named in the reply, in order, without repeats or out-of-range numbers."""
    order = []
    for m in re.findall(r"\d+", text or ""):
        i = int(m) - 1
        if 0 <= i < n_candidates and i not in order:
            order.append(i)
    return order[:keep]


async def rerank(llm, question, candidates, keep=PICKS, excerpt=None, timeout=None, stats=None):
    """The candidates with the model's picks first (best first), the others after them in their given order.

    candidates: search results, best first (dicts with at least "text"; any list works with `excerpt`).
    keep:       how many picks to take from the reply (at most 10, what the prompt asks for).
    excerpt:    function(candidate) -> text to show the model; default the candidate's "text".
                The first WATSON_RERANK_CHARS (400) characters are used.
    Callers pass client(their_llm) so the call goes to WATSON_RERANK_MODEL.
    timeout:    seconds for the call (default WATSON_RERANK_TIMEOUT, 4).
    stats:      optional dict; filled with cost (USD), picked (how many were moved) and error (None or a
                short reason: "timeout", "reply had no usable numbers" or the exception type).
    The input list is not changed. On any failure the same candidates come back in the same order.
    """
    stats = stats if stats is not None else {}
    stats.update({"cost": 0.0, "picked": 0, "error": None})
    candidates = list(candidates)
    if len(candidates) < 2:
        return candidates
    texts = [excerpt_of((excerpt or (lambda c: c.get("text")))(c)) for c in candidates]
    try:
        res = await asyncio.wait_for(
            llm.complete([{"role": "system", "content": PROMPT},
                          {"role": "user", "content": user_message(question, texts)}],
                         max_tokens=MAX_TOKENS, effort=effort()),
            TIMEOUT if timeout is None else timeout)
    except asyncio.TimeoutError:
        stats["error"] = "timeout"
        return candidates
    except Exception as e:  # LLMError, network, a broken fake: the rerank is a bonus
        stats["error"] = type(e).__name__
        return candidates
    stats["cost"] = float(res.get("cost") or 0.0)
    picks = parse_picks(res.get("text"), len(candidates), min(keep, PICKS))
    if not picks:
        stats["error"] = "reply had no usable numbers"
        return candidates
    stats["picked"] = len(picks)
    chosen = set(picks)
    return [candidates[i] for i in picks] + [c for i, c in enumerate(candidates) if i not in chosen]

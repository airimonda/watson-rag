"""Check a drafted answer against the excerpts it was written from, before it is sent.

A wrong answer costs more than no answer (CRAG scores wrong -1, "I don't know" 0, right +1), and
most of Watson's wrong answers are confident ones. One short extra model call reads the question,
the excerpts and the draft, and gives a verdict:

    SUPPORTED    the main claim is stated in the excerpts (or follows by simple arithmetic)
    PARTIAL      what it says is supported, but it is incomplete or adds unsupported extras
    UNSUPPORTED  the main claim is missing from or contradicted by the excerpts, rests on a
                 premise they contradict, or gives a count, list or current value they do not
                 show to be complete or current

The caller decides which verdicts become a refusal (GATE). Any failure of the check itself lets
the draft through: the checker must never be the reason an answer is lost.
"""
import re
import time

from docqa import llm as llm_mod

PROMPT = """You check an answer that was written from document excerpts. Decide whether the excerpts \
support the answer's main claim, the part that actually answers the question.

Reply with exactly one word on the first line, SUPPORTED, PARTIAL or UNSUPPORTED, then one short line saying why.
- SUPPORTED: the main claim is stated in the excerpts, or follows from figures stated there by simple arithmetic.
- PARTIAL: what the answer says is supported, but it leaves part of the question out or adds extras the \
excerpts do not support.
- UNSUPPORTED: any of these:
  * the main claim is not in the excerpts, or the excerpts contradict it;
  * the question rests on a premise the excerpts contradict or never support, and the answer goes along with it;
  * the answer gives a count, total or "all of" list, but the excerpts do not show the full set;
  * the answer gives a current value (price, score, age, rank, "latest") that the excerpts do not show for \
the time the question was asked;
  * the answer relies on outside knowledge instead of the excerpts.
Judge only against the excerpts. Do not use what you know about the world."""

VERDICT = re.compile(r"\b(SUPPORTED|PARTIAL|UNSUPPORTED)\b")
MAX_EXCERPT_CHARS = 24000   # the draft was written from these; keep the check cheap
EFFORT = "low"
MAX_TOKENS = 1200          # reasoning tokens count here too: a small cap cuts the verdict off


def parse(text):
    """'UNSUPPORTED\\nreason' -> ("UNSUPPORTED", "reason"); anything unreadable -> (None, text)."""
    first, _, rest = (text or "").strip().partition("\n")
    m = VERDICT.search(first.upper())
    return (m.group(1) if m else None), (rest.strip() or first.strip())


async def check(question, answer, excerpts, llm=None, model=None):
    """Returns {"verdict": SUPPORTED|PARTIAL|UNSUPPORTED|None, "why", "ms", "cost", "error"}."""
    t = time.monotonic()
    client = llm or (llm_mod.LLM(model=model, fallback=None) if model else llm_mod.default_llm())
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": "QUESTION:\n%s\n\nEXCERPTS:\n%s\n\nANSWER TO CHECK:\n%s"
         % (question, (excerpts or "(none)")[:MAX_EXCERPT_CHARS], answer)},
    ]
    try:
        res = await client.complete(messages, max_tokens=MAX_TOKENS, effort=EFFORT)
    except Exception as e:  # the check failing must never cost the answer
        return {"verdict": None, "why": "", "ms": round((time.monotonic() - t) * 1000), "cost": 0.0,
                "error": str(e)[:200]}
    verdict, why = parse(res["text"])
    return {"verdict": verdict, "why": why[:300], "ms": round((time.monotonic() - t) * 1000),
            "cost": res.get("cost", 0.0), "error": None}

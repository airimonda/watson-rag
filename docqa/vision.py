"""Caption images with a cloud multimodal model through OpenRouter.

caption_many() takes a list of (image_id, file_path) and calls back as each one finishes,
so the caller can store the caption straight away.  This file knows nothing about SQLite.
"""
import asyncio
import base64
import mimetypes
import os
import random

import httpx

from docqa.openrouter import URL, api_key, retryable

DEFAULT_MODEL = "google/gemini-3.5-flash-lite"
MAX_TRIES = 6

PROMPT = (
    "Describe this image so that someone who cannot see it can answer questions about it.\n"
    "1. First line: a one-line description of what the image is.\n"
    "2. Then all visible text, copied verbatim (OCR), keeping labels next to their values.\n"
    "3. If it is a chart: give the chart title and the data as a markdown table, with units "
    "and axis labels. Read every value you can; if a value is only approximate, say so.\n"
    "4. If it is a diagram, org chart or flow: list the entities and their connections as "
    "bullet lines such as '- A -> B'.\n"
    "Do not speculate or add anything that is not visible."
)


MATH_PROMPT = (
    "This page comes from a document with mathematics. Transcribe its equations so that someone who "
    "cannot see the page can answer questions about them.\n"
    "1. Every displayed equation and every important inline equation, in reading order, as LaTeX: "
    "displayed ones as $$...$$ on their own line, inline ones as $...$. Keep the equation number, "
    "for example $$E = mc^2 \\quad (3)$$, and say which section or sentence introduces it when the page does.\n"
    "2. Then one line per symbol whose meaning the page defines (\"where x is ...\"), as '- $x$: meaning'.\n"
    "3. If the page also has a chart, figure or table that matters, add a short description of it "
    "(a table as a markdown table).\n"
    "Copy each formula exactly as printed: do not solve, simplify, rename symbols or add steps. "
    "Skip the running text, the references and anything that is not mathematics or a definition of it."
)
CHART_PROMPT = (
    "This is a page from a document. Its text was already extracted, but the numbers in its charts, "
    "graphs, infographics and tables lost their order, so nobody can tell which value belongs to which "
    "bar, year or series. Read the page itself and write down what it shows.\n"
    "1. First line: the page title, then one line saying what each chart or figure shows.\n"
    "2. Every chart as a markdown table: one row per category (year, group, region ...), one column per "
    "series, with units in the header. Match each value label to the bar, point, slice or cell it sits "
    "on by its position; never assign values in the order the labels happen to appear. If a value has "
    "no label, estimate it from the axis and mark it with ~. Keep the legend names exactly.\n"
    "3. Every table on the page as a markdown table, all rows.\n"
    "4. Then the remaining text (headings, bullets, callouts, footnotes, sources), copied verbatim.\n"
    "Do not interpret, summarize trends or add anything that is not visible."
)
# v2 (opt-in, WATSON_CHART_PROMPT=v2): an audit of wrong chart answers found readings that dropped the
# printed bar totals of a stacked chart and filled the unlabelled segments with exact-looking invented
# numbers (FAERS: 782,098 printed as the 2011 total, reading gave "Expedited 487,973"). v2 says which
# numbers may be exact and how an estimate must look.
CHART_PROMPT_V2 = CHART_PROMPT.replace(
    "3. Every table on the page",
    "   Printed numbers are the only exact values: copy every printed number exactly, digit for digit. "
    "A number printed above or on top of a stacked bar is usually that bar's total: put it in a 'Total "
    "(printed)' column, never into one segment. A value that is not printed must be an estimate read from "
    "the axis, written with ~ and rounded to two significant figures (~490,000, not 487,973). If no value "
    "is printed and the axis cannot be read, leave the cell empty.\n"
    "3. Every table on the page")
MAX_TOKENS = {"caption": 600, "math": 1500, "chart": 1500}
PROMPTS = {"caption": PROMPT, "math": MATH_PROMPT,
           "chart": CHART_PROMPT_V2 if os.environ.get("WATSON_CHART_PROMPT", "").strip().lower() == "v2"
           else CHART_PROMPT}


def default_model():
    return os.environ.get("WATSON_VISION_MODEL") or DEFAULT_MODEL


async def caption_one(client, sem, path, model, key, sleep=asyncio.sleep, kind="caption"):
    """Caption one image file (kind "math": transcribe its equations).
    Returns (text, cost_usd); raises RuntimeError after MAX_TRIES."""
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        data_url = "data:%s;base64,%s" % (mime, base64.b64encode(f.read()).decode())
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": MAX_TOKENS[kind],
        "usage": {"include": True},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPTS[kind]},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }],
    }
    headers = {"Authorization": "Bearer " + key, "X-Title": "Watson"}
    last = "no attempt made"
    for attempt in range(MAX_TRIES):
        if attempt:
            await sleep(min(30, 2 ** attempt) * (0.5 + random.random()))
        try:
            async with sem:
                resp = await client.post(URL, json=payload, headers=headers)
        except httpx.TransportError as e:
            last = "network error: %s" % type(e).__name__
            continue
        if resp.status_code == 200:
            body = resp.json()
            try:
                text = (body["choices"][0]["message"]["content"] or "").strip()
            except (KeyError, IndexError, TypeError):
                text = ""
            if text:
                cost = float((body.get("usage") or {}).get("cost") or 0)
                return text, cost
            last = "empty answer"
            continue
        body_text = resp.text[:200].replace(key, "***") if key else resp.text[:200]
        last = "HTTP %d: %s" % (resp.status_code, body_text)
        if not retryable(resp.status_code, resp.text):
            break
    raise RuntimeError(last)


async def caption_many(items, on_done, model=None, concurrency=16, client=None, sleep=asyncio.sleep):
    """Caption every (image_id, path[, kind]) in items, at most `concurrency` requests at once.

    on_done(image_id, text, cost, error) is called as each finishes (text is None on failure).
    `client` can be passed in (tests use a mock transport).
    """
    model = model or default_model()
    key = api_key() or ("" if client else None)
    if key is None:
        raise RuntimeError("no OPENROUTER_API_KEY in the environment, ~/.hermes/.env or ~/me3/.env")
    sem = asyncio.Semaphore(concurrency)
    own = client is None
    if own:
        client = httpx.AsyncClient(timeout=120, limits=httpx.Limits(max_connections=concurrency))

    async def work(image_id, path, kind="caption"):
        try:
            text, cost = await caption_one(client, sem, path, model, key, sleep, kind)
            on_done(image_id, text, cost, None)
        except Exception as e:  # one bad image must not stop the rest
            on_done(image_id, None, 0.0, str(e))

    try:
        await asyncio.gather(*(work(*item) for item in items))
    finally:
        if own:
            await client.aclose()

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

URL = "https://openrouter.ai/api/v1/chat/completions"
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


def default_model():
    return os.environ.get("WATSON_VISION_MODEL") or DEFAULT_MODEL


def api_key():
    """Key from the environment, else from ~/.hermes/.env or ~/me3/.env.  Never printed."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key.strip()
    for path in ("~/.hermes/.env", "~/me3/.env"):
        try:
            with open(os.path.expanduser(path), encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("export "):
                        line = line[7:]
                    if line.startswith("OPENROUTER_API_KEY="):
                        value = line.split("=", 1)[1].strip().strip("'\"")
                        if value:
                            return value
        except OSError:
            continue
    return None


def _retryable(resp):
    if resp.status_code == 429 or resp.status_code >= 500:
        return True
    # OpenRouter sometimes fails a request with 400 "cannot be relayed"; trying again works.
    return resp.status_code == 400 and "cannot be relayed" in resp.text


async def caption_one(client, sem, path, model, key, sleep=asyncio.sleep):
    """Caption one image file.  Returns (text, cost_usd); raises RuntimeError after MAX_TRIES."""
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        data_url = "data:%s;base64,%s" % (mime, base64.b64encode(f.read()).decode())
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 600,
        "usage": {"include": True},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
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
        if not _retryable(resp):
            break
    raise RuntimeError(last)


async def caption_many(items, on_done, model=None, concurrency=16, client=None, sleep=asyncio.sleep):
    """Caption every (image_id, path) in items, at most `concurrency` requests at once.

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

    async def work(image_id, path):
        try:
            text, cost = await caption_one(client, sem, path, model, key, sleep)
            on_done(image_id, text, cost, None)
        except Exception as e:  # one bad image must not stop the rest
            on_done(image_id, None, 0.0, str(e))

    try:
        await asyncio.gather(*(work(i, p) for i, p in items))
    finally:
        if own:
            await client.aclose()

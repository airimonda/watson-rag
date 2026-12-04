"""A small OpenRouter chat client: streaming with tool calls, and a plain one-shot call.

One shared httpx.AsyncClient keeps the TLS connection open between calls (a new handshake
costs ~100-200 ms).  stream() yields text deltas as they arrive and one final "done" item that
carries the finished text, the accumulated tool calls and the cost.  Failures that happen
before anything was yielded are retried, then the fallback model is tried.

Anything with the same two methods (stream, complete) can stand in for this class; the
harness tests use a fake.
"""
import asyncio
import contextlib
import json
import os
import random

import httpx

from docqa.openrouter import URL, api_key, retryable

# 2026-12-04 bake-off on the ME4 zip after the ingest fixes (18 questions): deepseek-v4.1-flash 17,
# glm-5.3-flash 16, sonnet-5.5 16/17, opus-5.5 15/15, minimax-m3.1-flash 14 before the fixes. DeepSeek
# then scored 19/19, 20/20 held out and 26/26 on the probe set, first SAY ~3-4 s, ~$0.001 a question.
# (It sometimes writes a tool call as text; harness.LeakGuard keeps that off the speaker.)
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
# Fallback = a different provider, so a DeepSeek outage on demo day is covered.
# claude-haiku-5.5 under the chosen setup (effort medium, 4 rounds) scored 46/60 judged on
# the held-out papers vs minimax 50/60 (run-to-run noise is ~4), first SAY 4.4 s median.
FALLBACK_MODEL = os.environ.get("WATSON_LLM_FALLBACK", "anthropic/claude-haiku-5.5")
DEFAULT_REASONING_EFFORT = "medium"
TRIES_PER_MODEL = 3


class LLMError(RuntimeError):
    """The model could not be reached or kept failing.  Never contains the API key."""


def default_model():
    return os.environ.get("WATSON_LLM_MODEL") or DEFAULT_MODEL


def reasoning_effort():
    """How hard the model may think, sent as reasoning.effort.  WATSON_REASONING_EFFORT overrides
    the default ("medium"); "off" asks for reasoning to be switched off (returns None).

    Why not "off": minimax-m3.1-flash and gemini flash-lite refuse it ("reasoning is mandatory").
    The client then used to drop the field, and the model reasoned without a limit: on the forced
    final answer it often spent all of max_tokens thinking and returned nothing, so every capped
    question paid three failed tries (~25 s) before the fallback model answered.
    """
    value = (os.environ.get("WATSON_REASONING_EFFORT") or DEFAULT_REASONING_EFFORT).strip().lower()
    return None if value in ("off", "none", "false") else value



class LLM:
    def __init__(self, model=None, fallback=FALLBACK_MODEL, client=None, key=None, sleep=asyncio.sleep):
        self.models = [model or default_model()]
        if fallback and fallback != self.models[0]:
            self.models.append(fallback)
        self._key = key
        self._client = client
        self._loop = None
        self._sleep = sleep
        self._no_reasoning_flag = set()  # models that rejected the "reasoning" field

    # ------------------------------------------------------------ plumbing

    def _http(self):
        """The shared client, created on first use inside the running event loop."""
        loop = asyncio.get_running_loop()
        if self._client is None or (self._loop is not loop and self._loop is not None):
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(30, connect=10),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=120),
            )
        self._loop = loop
        return self._client

    async def aclose(self):
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _headers(self):
        if self._key is None:
            self._key = api_key()
        if not self._key:
            raise LLMError("no OPENROUTER_API_KEY in the environment, ~/.hermes/.env or ~/me3/.env")
        return {"Authorization": "Bearer " + self._key, "X-Title": "Watson"}

    def _scrub(self, text):
        return text.replace(self._key, "***") if self._key else text

    def _payload(self, model, messages, stream, tools=None, tool_choice=None, plugins=None, max_tokens=1200):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "usage": {"include": True},
        }
        if model not in self._no_reasoning_flag:
            payload["reasoning"] = {"effort": reasoning_effort()} if reasoning_effort() else {"enabled": False}
        if stream:
            payload["stream"] = True
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"
        if plugins:
            payload["plugins"] = plugins
        return payload

    async def _backoff(self, attempt):
        await self._sleep(0.3 * (2 ** attempt) * (0.5 + random.random()))

    # ------------------------------------------------------------ streaming call

    # 4000: reasoning tokens count too, and a filled-in sheet of 40 rows needs ~1,500 of its own;
    # at 1200 such answers were cut off mid-table.  Short answers stop early and cost nothing extra.
    async def stream(self, messages, tools=None, tool_choice=None, max_tokens=4000):
        """Yield {"type":"text","delta":str} items, then one {"type":"done", ...}.

        done carries: text, tool_calls [{id, name, arguments}], cost (USD), model, first_token_s.
        Cancelling the task closes the HTTP stream.
        """
        last = "no attempt made"
        for model in self.models:
            for attempt in range(TRIES_PER_MODEL):
                if attempt:
                    await self._backoff(attempt)
                started = False
                try:
                    payload = self._payload(model, messages, True, tools, tool_choice, max_tokens=max_tokens)
                    async for item in self._stream_once(payload):
                        started = True
                        yield item
                    return
                except _Retry as e:
                    last = str(e)
                    if e.drop_reasoning:
                        self._no_reasoning_flag.add(model)
                except _Fatal as e:  # this model will not take the request; try the fallback
                    last = str(e)
                    break
                except httpx.TransportError as e:
                    if started:  # half an answer was already given out; cannot start over
                        raise LLMError("connection lost mid-answer: %s" % type(e).__name__)
                    last = "network error: %s" % type(e).__name__
                if started:
                    raise LLMError(last)
        raise LLMError(last)

    async def _stream_once(self, payload):
        client = self._http()
        t0 = asyncio.get_running_loop().time()  # first_token_s counts from sending the request
        async with client.stream("POST", URL, json=payload, headers=self._headers()) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", "replace")
                raise self._failure(resp.status_code, body)
            text, calls, cost, first = [], {}, 0.0, None
            loop = asyncio.get_running_loop()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):  # blank keep-alives and ": OPENROUTER PROCESSING"
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if chunk.get("error"):
                    raise _Retry("stream error: %s" % self._scrub(str(chunk["error"])[:200]))
                cost = float((chunk.get("usage") or {}).get("cost") or cost)
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        if first is None:
                            first = loop.time() - t0
                        text.append(piece)
                        yield {"type": "text", "delta": piece}
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                            if first is None:
                                first = loop.time() - t0
            if not text and not calls:
                raise _Retry("empty answer")
            yield {
                "type": "done",
                "text": "".join(text),
                "tool_calls": [calls[i] for i in sorted(calls)],
                "cost": cost,
                "model": payload["model"],
                "first_token_s": first,
            }

    def _failure(self, status, body):
        """Turn a bad HTTP answer into _Retry (worth another go) or LLMError (give up on this model)."""
        body = self._scrub(body[:300])
        if status == 400 and "reasoning" in body.lower():
            return _Retry("HTTP 400 about reasoning; retrying without it", drop_reasoning=True)
        if retryable(status, body):
            return _Retry("HTTP %d: %s" % (status, body))
        return _Fatal("HTTP %d: %s" % (status, body))

    # ------------------------------------------------------------ one-shot call

    async def complete(self, messages, plugins=None, max_tokens=700):
        """Non-streaming call.  Returns {"text", "cost", "urls", "model"}; raises LLMError."""
        last = "no attempt made"
        for model in self.models:
            for attempt in range(TRIES_PER_MODEL):
                if attempt:
                    await self._backoff(attempt)
                payload = self._payload(model, messages, False, plugins=plugins, max_tokens=max_tokens)
                try:
                    resp = await self._http().post(URL, json=payload, headers=self._headers())
                except httpx.TransportError as e:
                    last = "network error: %s" % type(e).__name__
                    continue
                if resp.status_code == 200:
                    body = resp.json()
                    try:
                        message = body["choices"][0]["message"]
                        text = (message.get("content") or "").strip()
                    except (KeyError, IndexError, TypeError, AttributeError):
                        text, message = "", {}
                    if text:
                        urls = []
                        for ann in message.get("annotations") or []:
                            url = (ann.get("url_citation") or {}).get("url")
                            if url and url not in urls:
                                urls.append(url)
                        cost = float((body.get("usage") or {}).get("cost") or 0)
                        return {"text": text, "cost": cost, "urls": urls, "model": model}
                    last = "empty answer"
                    continue
                failure = self._failure(resp.status_code, resp.text)
                last = str(failure)
                if isinstance(failure, _Retry) and failure.drop_reasoning:
                    self._no_reasoning_flag.add(model)
                if isinstance(failure, _Fatal):
                    break  # this model will not work for this request; go to the fallback
        raise LLMError(last)


class _Retry(Exception):
    def __init__(self, message, drop_reasoning=False):
        super().__init__(message)
        self.drop_reasoning = drop_reasoning


class _Fatal(Exception):
    pass


# A process-wide client so repeated questions reuse one connection.
_default = None


def default_llm():
    global _default
    if _default is None:
        _default = LLM()
    return _default


async def close_default():
    global _default
    if _default is not None:
        await _default.aclose()
        _default = None


# aclosing lets callers close a half-read stream() generator deterministically on cancel.
aclosing = contextlib.aclosing

"""docqa.voice: wake word, follow-up window, barge-in words, audio_ctx, VAD segmentation, and the voice-turn
wiring through the server with a fake VAD, a fake Whisper and a fake harness.  No audio device, no model.
Run: ./venv/bin/python tests/test_docqa_voice.py"""
import asyncio
import io
import os
import sys
import time
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from docqa import embed, harness, voice

embed.set_embedder(None)
from test_docqa_server import Env, fake_answer, fake_speaker, hang_answer, make_collection, read_log
import tempfile


# ---------------------------------------------------------------- wake word

def test_wake_word_matches_and_strips():
    cases = [
        ("Watson, how heavy is the parcel?", "how heavy is the parcel?"),
        ("watson how heavy", "how heavy"),
        ("Wattson, what is the total?", "what is the total?"),
        ("Whatson. What is the total?", "What is the total?"),
        ("Watsen, who signed it", "who signed it"),
        ("Hey Watson, who signed it", "who signed it"),
        ("OK, Watson: who signed it", "who signed it"),
        ("What's on, how heavy is the parcel?", "how heavy is the parcel?"),
        ("What son, how heavy is the parcel?", "how heavy is the parcel?"),
        ("What'sen, how heavy is the parcel?", "how heavy is the parcel?"),
        ("What'sen? How heavy is the parcel?", "How heavy is the parcel?"),
        ("What's in? How heavy is the parcel?", "How heavy is the parcel?"),
        ("What'son, how heavy is the parcel?", "how heavy is the parcel?"),
        ("Watson", ""),
        ("Watson.", ""),
        ("What's on", ""),
    ]
    for text, rest in cases:
        ok, got = voice.wake_split(text)
        assert ok and got == rest, (text, ok, got)
    for text in ["What's on the shipping label?", "What is the total?", "Wilson, how heavy?", "Whatever, how heavy",
                 "How heavy is the parcel, Watson?", "Watts per square metre", "What's in the report?", "What's the total?", "Wait, how heavy is it?",
                 "What's on page 3", "Which one is heavier?", "", "Was that the total?"]:
        ok, got = voice.wake_split(text)
        assert not ok and got == text, (text, ok, got)


def test_stop_words():
    for t in ["stop", "Stop.", "Wait!", "cancel", "Never mind.", "nevermind", "That's enough", "that is enough",
              "please stop", "Stop, please", "stop it"]:
        assert voice.is_stop(t), t
    for t in ["stop the truck count", "wait for it to finish loading", "how many stops", "", "cancel the order please now"]:
        assert not voice.is_stop(t), t


def test_decide():
    def d(text, active, in_window):
        return voice.decide(text, active, in_window, wake=True)
    assert d("Watson, how heavy is it?", False, False) == ("ask", "how heavy is it?")
    assert d("Watson, how heavy is it?", True, False) == ("ask", "how heavy is it?")      # barge-in with a question
    assert d("Watson, stop", True, False) == ("stop",)
    assert d("Watson, stop", False, False) == ("stop",)                                   # harmless when idle
    assert d("Watson.", False, False) == ("wake",)
    assert d("stop", True, False) == ("stop",)
    assert d("Never mind.", True, False) == ("stop",)
    assert d("stop", False, False)[0] == "ignore" and d("stop", False, True)[0] == "ignore"
    assert d("and what about the weight", False, False) == ("ignore", "no wake word")
    assert d("and what about the weight", False, True) == ("ask", "and what about the weight")   # follow-up window
    assert d("and what about the weight", True, True)[0] == "ignore"                       # Watson is still talking
    assert d("Thank you.", False, True)[0] == "ignore" and d("you", False, True)[0] == "ignore"
    assert d("[BLANK_AUDIO]", False, True)[0] == "ignore" and d("(music)", False, False)[0] == "ignore"
    assert d("[BLANK_AUDIO] Watson, hello there", False, False) == ("ask", "hello there")



def test_decide_without_wake_word():
    def d(text, active=False, in_window=False):
        return voice.decide(text, active, in_window, wake=False)
    assert d("What's in the channel?") == ("ask", "What's in the channel?")
    assert d("who is the chancellor of the university") == ("ask", "who is the chancellor of the university")
    assert d("Watson, who is the chancellor?") == ("ask", "who is the chancellor?")     # wake word still stripped
    assert d("Let's go.") == ("ignore", "too short") and d("Thank you.")[0] == "ignore"
    assert d("In this, in this, in this, in this, in this, in this, in this, in this,") == ("ignore", "repeated words")
    assert d("is it the one in the box or the one on the shelf")[0] == "ask"
    assert d("[Inaudible]")[0] == "ignore" and d("(speaking in foreign language)")[0] == "ignore"
    assert d("who is the chancellor", active=True)[0] == "ignore"                        # Watson is busy
    assert d("stop", active=True) == ("stop",)
    old = os.environ.pop("WATSON_WAKE_WORD", None)
    try:
        assert voice.decide("who is the chancellor", False, False) == ("ask", "who is the chancellor")   # default off
        os.environ["WATSON_WAKE_WORD"] = "on"
        assert voice.decide("who is the chancellor", False, False) == ("ignore", "no wake word")
    finally:
        os.environ.pop("WATSON_WAKE_WORD", None)
        if old is not None:
            os.environ["WATSON_WAKE_WORD"] = old


# ---------------------------------------------------------------- audio_ctx and prompt

def test_audio_ctx_sizing():
    sr = voice.SAMPLE_RATE
    assert voice.audio_ctx_for(3 * sr) == voice.MIN_AUDIO_CTX       # short clips get the 384 floor
    assert voice.audio_ctx_for(int(2.9 * sr)) == 384               # the live clip that looped at 204
    assert voice.audio_ctx_for(10 * sr) == 500 + 64
    for secs in (0.4, 1, 2.9, 7.3, 14.99):
        n = int(secs * sr)
        ctx = voice.audio_ctx_for(n)
        assert ctx >= n / 320 and ctx >= 384 and ctx <= max(384, 50 * secs + 66), (secs, ctx)
    assert voice.audio_ctx_for(40 * sr) == 1500                    # capped at the 30 s window
    assert voice.audio_ctx_for(29 * sr) == 1500                    # 1450 + margin would exceed it


def test_collapse_repeats_and_token_cap():
    looped = ("How many bar sells are there in the shipment. How many bar sells are there in the shipment? "
              "How many bar sells are there in the shipment. How many")
    assert voice.collapse_repeats(looped) == "How many bar sells are there in the shipment."
    assert voice.collapse_repeats("Watson, stop. Watson, what is the budget?") == "Watson, stop. Watson, what is the budget?"
    assert voice.max_tokens_for(3 * voice.SAMPLE_RATE) == 40


def test_prompt_from_collection():
    from docqa import store
    with tempfile.TemporaryDirectory() as d:
        folder = os.path.join(d, "c")
        os.makedirs(folder)
        conn = store.open_db(os.path.join(folder, "docs.sqlite"))
        conn.execute("INSERT INTO files(id, name, ext, status, n_chunks) VALUES (1, 'a.pdf', '.pdf', 'ingested', 6)")
        for i in range(6):
            store.add_chunk(conn, 1, "p.%d" % i, "", "text",
                            "a.pdf > Harbour Logistics Report > Fleet\nThe Zorblax pump failed. Then the Zorblax valve and "
                            "the Quenby depot reported that the trucks then were late, and then it was Zorblax again.")
        conn.commit()
        conn.close()
        p = voice.build_prompt(os.path.join(folder, "docs.sqlite"))
    assert p.startswith("Watson."), p
    assert "Harbour Logistics Report" in p and "Zorblax" in p, p
    assert "Then" not in p and "The" not in p.split("Terms:")[-1], p             # sentence starters are not terms
    assert len(p) <= 200, len(p)


# ---------------------------------------------------------------- VAD segmentation on a synthetic signal

B = voice.BLOCK


def fake_prob(block):
    return 0.9 if np.abs(block).mean() > 0.05 else 0.05


def blocks(seconds, level):
    n = round(seconds / voice.BLOCK_S)
    return [np.full(B, level, dtype=np.float32) for _ in range(n)]


def run_segmenter(parts, seg=None):
    """parts: [(seconds, level)] -> list of events with the block index they happened on."""
    seg = seg or voice.Segmenter()
    out, i = [], 0
    for secs, level in parts:
        for b in blocks(secs, level):
            ev = seg.feed(fake_prob(b), b, i * voice.BLOCK_S)
            if ev:
                out.append((i, ev))
            i += 1
    return out


def test_segmenter_cuts_speech_with_preroll_and_hangover():
    ev = run_segmenter([(1.0, 0.0), (1.5, 0.3), (1.5, 0.0)])
    assert [e[1][0] for e in ev] == ["start", "end"], ev
    (i_start, (_, start_t)), (i_end, (_, utt)) = ev
    assert abs(start_t - 1.0) < 0.04, start_t                      # the first speech block
    assert abs(i_start * voice.BLOCK_S - (1.0 + voice.ONSET_S)) < 0.07    # confirmed after the onset
    assert abs(utt["speech_end_t"] - 2.5) < 0.07, utt["speech_end_t"]
    assert abs(utt["end_t"] - utt["speech_end_t"] - voice.HANGOVER_S) < 0.07
    secs = len(utt["audio"]) / voice.SAMPLE_RATE
    assert abs(secs - (voice.PREROLL_S + 1.5 + voice.TAIL_S)) < 0.1, secs     # pre-roll + speech + short tail
    assert np.allclose(utt["audio"][:int(0.2 * voice.SAMPLE_RATE)], 0)          # the pre-roll is silence
    assert utt["forced"] is False


def test_segmenter_ignores_blips_and_bridges_short_pauses():
    assert run_segmenter([(0.5, 0.0), (0.15, 0.3), (1.0, 0.0)]) == []           # a 150 ms click is not speech
    ev = run_segmenter([(0.5, 0.0), (0.5, 0.3), (0.4, 0.0), (0.5, 0.3), (1.0, 0.0)])   # 0.4 s pause < 0.6 s
    assert [e[1][0] for e in ev] == ["start", "end"], [e[1][0] for e in ev]
    assert len(ev[1][1][1]["audio"]) / voice.SAMPLE_RATE > 1.3
    ev = run_segmenter([(0.5, 0.3), (0.8, 0.0), (0.5, 0.3), (1.0, 0.0)])         # 0.8 s pause: two utterances
    assert [e[1][0] for e in ev] == ["start", "end", "start", "end"]


def test_segmenter_max_length_forces_an_end():
    ev = run_segmenter([(0.3, 0.0), (20.0, 0.3)])
    ends = [e[1][1] for e in ev if e[1][0] == "end"]
    assert ends and ends[0]["forced"] is True
    assert abs(len(ends[0]["audio"]) / voice.SAMPLE_RATE - voice.MAX_UTTERANCE_S) < 0.1


# ---------------------------------------------------------------- wiring through the server

class FakeVAD:
    def prob(self, block):
        return fake_prob(block)

    def reset(self):
        pass


class FakeASR:
    def __init__(self, script):
        self.script = list(script)            # texts, one per utterance
        self.calls = []

    def warm(self):
        pass

    def transcribe(self, audio, prompt=""):
        self.calls.append({"samples": len(audio), "prompt": prompt})
        time.sleep(0.05)
        return {"text": self.script.pop(0), "ms": 50, "audio_ctx": voice.audio_ctx_for(len(audio))}


def tone_wav(seconds, level=0.3):
    x = (np.sin(np.arange(int(seconds * 16000)) * 0.3) * level * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.tobytes())
    return buf.getvalue()


def voice_env(texts, speaker=None):
    asr = FakeASR(texts)
    seg = voice.Segmenter(hangover_s=0.2)

    def factory(pilot):
        return voice.VoiceController(pilot, asr=asr, vad=FakeVAD(), segmenter=seg, on=False)
    return Env(speaker=speaker, voice=factory), asr


def wait_for(cond, timeout=15):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def feed(e, seconds=1.0):
    assert wait_for(lambda: not e.pilot.voice._feeding.is_set()), "the previous WAV is still playing"
    r = e.client.post("/api/voice/wav", content=tone_wav(seconds))
    assert r.status_code == 200, r.text
    return r.json()


def test_voice_turn_end_to_end_with_followup_and_ignored_speech():
    calls = []
    orig = harness.answer
    harness.answer = fake_answer(calls=calls)
    played = []
    try:
        env, asr = voice_env(["Watson, how many trucks?", "and the weight?", "a stray remark about nothing"],
                             speaker=fake_speaker(played))
        with env as e:
            import asyncio as aio
            box = {}

            async def sub():
                box["q"] = aio.Queue()
                e.pilot.subscribers.add(box["q"])
            aio.run_coroutine_threadsafe(sub(), e.pilot.loop).result(5)
            assert e.client.get("/api/voice").json()["state"] == "off"
            assert e.client.get("/api/dbs").json()["voice"] is True

            feed(e)                                                        # 1. a wake-word question
            assert wait_for(lambda: any(r.get("kind") == "turn" for r in _log(e))), "no turn logged"
            rec = [r for r in _log(e) if r["kind"] == "turn"][0]
            assert rec["question"] == "how many trucks?" and rec["session"] == "voice"
            v = rec["voice"]
            assert v["text"] == "Watson, how many trucks?" and v["whisper_ms"] == 50 and v["followup"] is False
            assert v["audio_ctx"] > 0 and v["speech_end_to_transcript_ms"] >= 0
            t = rec["timings"]
            assert t["speech_end_to_first_say_ms"] > t["first_say_ms"] and t["speech_end_to_first_audio_ms"] > t["first_audio_ms"]
            assert t["whisper_ms"] == 50
            assert played == ["Let me check.", "Eighteen trucks."], played
            assert asr.calls[0]["samples"] > 1.0 * 16000                     # the clip, with pre-roll
            time.sleep(voice.ECHO_TAIL_S + 0.2)

            feed(e)                                                        # 2. follow-up inside the window: no wake word
            assert wait_for(lambda: len([r for r in _log(e) if r["kind"] == "turn"]) == 2), "no follow-up turn"
            rec2 = [r for r in _log(e) if r["kind"] == "turn"][1]
            assert rec2["question"] == "and the weight?" and rec2["voice"]["followup"] is True
            assert calls[1]["history"] and calls[1]["history"][0]["question"] == "how many trucks?"
            assert wait_for(lambda: not e.pilot.active())
            e.pilot.last_done = time.monotonic() - 30                        # the window has closed

            feed(e)                                                        # 3. no wake word, outside the window
            assert wait_for(lambda: e.pilot.voice.state == "ignored"), e.pilot.voice.state
            assert e.pilot.voice.text == "a stray remark about nothing"
            assert len([r for r in _log(e) if r["kind"] == "turn"]) == 2
            states = _drain_states(box["q"])
            assert "hearing" in states and "transcribing" in states and "ignored" in states, states
    finally:
        harness.answer = orig


def _log(e):
    try:
        return read_log(e.data)
    except FileNotFoundError:
        return []


def _items(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def _drain_states(q):
    return [x["state"] for x in _items(q) if x["type"] == "voice"]


def test_global_events_mirror_a_voice_turn():
    orig = harness.answer
    harness.answer = fake_answer()
    try:
        env, asr = voice_env(["Watson, how many trucks?"])
        with env as e:
            import asyncio as aio
            box = {}

            async def sub():
                box["q"] = aio.Queue()
                e.pilot.subscribers.add(box["q"])
            aio.run_coroutine_threadsafe(sub(), e.pilot.loop).result(5)
            feed(e)
            assert wait_for(lambda: any(r.get("kind") == "turn" for r in _log(e)))
            time.sleep(0.2)
            evs = _items(box["q"])
            kinds = [x["type"] for x in evs]
            assert "voice_turn" in kinds, kinds
            turn_events = [x["ev"]["type"] for x in evs if x["type"] == "turn_event"]
            assert turn_events[0] == "turn" and turn_events[-1] == "final" and "say" in turn_events, turn_events
            ids = {x["turn_id"] for x in evs if x["type"] in ("voice_turn", "turn_event")}
            assert len(ids) == 1
    finally:
        harness.answer = orig


def test_barge_in_by_voice_stops_the_answer_and_a_wake_question_replaces_it():
    played = []
    orig = harness.answer
    harness.answer = hang_answer
    try:
        env, asr = voice_env(["Watson, tell me everything", "Watson, stop"], speaker=fake_speaker(played))
        with env as e:
            feed(e)
            assert wait_for(lambda: e.pilot.turn is not None and e.pilot.active()), "answer did not start"
            task = e.pilot.turn.task
            time.sleep(0.3)
            assert not task.done()
            feed(e)                                                        # "Watson, stop" while it works
            assert wait_for(task.done), "the answer was not stopped"
            assert wait_for(lambda: _log(e) and _log(e)[-1]["status"] == "stopped")
            assert not e.pilot.speaker.busy
            assert len([r for r in _log(e) if r["kind"] == "turn"]) == 1      # "stop" is not a question
    finally:
        harness.answer = orig


def test_handle_window_rules_and_wake_only():
    """The policy with hand-made utterances: window edges, echo tail, 'Watson.' alone, busy ignore, stop without wake."""
    orig = harness.answer
    harness.answer = fake_answer()
    try:
        env, asr = voice_env([])
        with env as e:
            p, v = e.pilot, e.pilot.voice
            now = time.monotonic()

            def utt(text, start):
                return {"text": text, "whisper_ms": 10, "audio_ctx": 100, "audio_s": 1.0, "hangover_ms": 600,
                        "speech_end_to_transcript_ms": 700, "speech_end_t": start + 1.0, "start_t": start, "end_t": start + 1.6}

            def run(u):
                asyncio.run_coroutine_threadsafe(v.handle(u), p.loop).result(10)

            def turns():
                return len([r for r in _log(e) if r["kind"] == "turn"])

            p.last_done = now - 3                                           # Watson finished 3 s ago
            run(utt("and the weight", now - 1))                             # speech began 2 s after: inside the window
            assert wait_for(lambda: turns() == 1)
            p.last_done = now - 20
            run(utt("and the weight", now - 1))                             # 19 s after: outside
            assert v.state == "ignored" and turns() == 1
            p.last_done = now - 3
            run(utt("and the weight", now - 2.8))                           # 0.2 s after Watson went quiet: room echo
            assert v.state == "ignored" and turns() == 1
            p.last_done = None
            run(utt("Watson", now))                                         # wake word alone opens the window
            assert p.last_done == now + 1.0
            run(utt("how heavy is it", now + 3))
            assert wait_for(lambda: turns() == 2)
            assert _log(e)[-1]["question"] == "how heavy is it"
            wait_for(lambda: not p.active())
            run(utt("stop", time.monotonic()))                              # idle: a bare "stop" does nothing
            assert v.state == "ignored"
            os.environ["WATSON_WAKE_WORD"] = "off"                          # wake word off
            try:
                wait_for(lambda: not p.active())
                n = turns()
                t0 = time.monotonic()
                p.last_done = t0 - 0.2
                run(utt("the chancellor is doctor reyes", t0 - 0.1))          # began 0.1 s after Watson stopped: echo
                assert v.state == "ignored" and turns() == n
                run(utt("the chancellor is doctor reyes", t0 + 1) | {"during_speech": True})   # heard while he spoke
                assert v.state == "ignored" and turns() == n
                run(utt("Waits.", t0 - 0.1))                                  # echo heard as a bare wake word
                assert v.state == "ignored" and p.last_done == t0 - 0.2
                p.last_done = t0 - 30
                run(utt("who is the chancellor", t0))                         # idle, no wake word: a question
                assert wait_for(lambda: turns() == n + 1)
                assert _log(e)[-1]["question"] == "who is the chancellor"
            finally:
                os.environ["WATSON_WAKE_WORD"] = "on"
    finally:
        harness.answer = orig


TESTS = [test_wake_word_matches_and_strips, test_stop_words, test_decide, test_decide_without_wake_word, test_audio_ctx_sizing, test_collapse_repeats_and_token_cap,
         test_prompt_from_collection, test_segmenter_cuts_speech_with_preroll_and_hangover,
         test_segmenter_ignores_blips_and_bridges_short_pauses, test_segmenter_max_length_forces_an_end,
         test_voice_turn_end_to_end_with_followup_and_ignored_speech, test_global_events_mirror_a_voice_turn,
         test_barge_in_by_voice_stops_the_answer_and_a_wake_question_replaces_it,
         test_handle_window_rules_and_wake_only]

if __name__ == "__main__":
    os.environ["WATSON_WAKE_WORD"] = "on"      # the end-to-end tests below were written for the wake word
    for t in TESTS:
        t()
        print("ok", t.__name__)
    print("all %d passed" % len(TESTS))

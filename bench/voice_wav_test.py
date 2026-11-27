"""Spoken-question test without a person: plays three WAV clips through the server's microphone path in real time.

    python bench/voice_wav_test.py [--url http://127.0.0.1:8301] [--collection demo]

The server must run with --voice.  Clips (tests/voice_wavs, made by `say`; copy them next to this script's
parent on the Pi, or into ./voice_wavs beside this script): question.wav "Watson, how heavy is the parcel on the shipping label?", followup.wav (no
wake word, right after the answer) and stop.wav ("Watson, stop.", played while a long answer is running).
Prints, per clip: speech end -> transcript, Whisper time, speech end -> first SAY, speech end -> first audio.
"""
import argparse
import json
import os
import threading
import time
import wave

import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
WAVS = next(p for p in (os.path.join(HERE, "..", "tests", "voice_wavs"), os.path.join(HERE, "voice_wavs"))
            if os.path.isdir(p))


class Events(threading.Thread):
    """Collects /api/events with arrival times."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.items, self.cond = url, [], threading.Condition()

    def run(self):
        with httpx.stream("GET", self.url + "/api/events", timeout=None) as r:
            for line in r.iter_lines():
                if line.startswith("data:"):
                    with self.cond:
                        self.items.append((time.monotonic(), json.loads(line[5:])))
                        self.cond.notify_all()

    def wait(self, pred, timeout=60, start=0):
        end = time.monotonic() + timeout
        with self.cond:
            while True:
                for i in range(start, len(self.items)):
                    if pred(self.items[i][1]):
                        return i, self.items[i]
                left = end - time.monotonic()
                if left <= 0:
                    return None, None
                self.cond.wait(left)


def play(url, name):
    data = open(os.path.join(WAVS, name), "rb").read()
    t0 = time.monotonic()
    r = httpx.post(url + "/api/voice/wav", content=data, timeout=30)
    r.raise_for_status()
    return t0, r.json()["seconds"]


def secs(ms):
    return "-" if ms is None else "%.2f s" % (ms / 1000)


def report(label, final, rec):
    tm = final["timings"]
    print("%-9s heard %r\n          speech end -> transcript %s (Whisper %s ms, audio_ctx %s) | -> first SAY %s | -> first audio %s | done %s"
          % (label, rec.get("text"), secs(tm.get("speech_end_to_transcript_ms")), tm.get("whisper_ms"), rec.get("audio_ctx"),
             secs(tm.get("speech_end_to_first_say_ms")), secs(tm.get("speech_end_to_first_audio_ms")), secs(tm.get("total_ms"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8301")
    ap.add_argument("--collection", default="demo")
    a = ap.parse_args()
    url = a.url.rstrip("/")
    httpx.post(url + "/api/dbs/select", json={"name": a.collection}, timeout=10).raise_for_status()
    ev = Events(url)
    ev.start()
    ev.wait(lambda e: e["type"] == "voice", 10)

    for label, clip in (("question", "question.wav"), ("follow-up", "followup.wav")):
        start = len(ev.items)
        play(url, clip)
        i, hit = ev.wait(lambda e: e["type"] == "voice_turn", 40, start)
        if hit is None:
            print("%-9s NO TURN (ignored?)  last voice state: %s" % (label, [e for _, e in ev.items[start:] if e["type"] == "voice"][-1:]))
            continue
        tid = hit[1]["turn_id"]
        _, fin = ev.wait(lambda e: e["type"] == "turn_event" and e["turn_id"] == tid and e["ev"]["type"] == "final", 90, i)
        if fin is None:
            print(label, "turn did not finish")
            continue
        recs = [e for e in ev.items if e[1]["type"] == "turn_event" and e[1]["turn_id"] == tid and e[1]["ev"]["type"] == "turn"]
        info = voice_record(url, tid)
        report(label, fin[1]["ev"], info)
        print("          question asked: %r | answer: %s" % (hit[1]["question"], _say(ev, tid)))
        time.sleep(1.5)                                   # past the echo tail, inside the 8 s follow-up window

    # stop during a long answer
    stopped = {}

    def long_answer():
        with httpx.stream("POST", url + "/api/ask", json={"question": "Summarise the board minutes, the annual report and the fleet report in detail.", "session": "wavtest"}, timeout=None) as r:
            for line in r.iter_lines():
                if line.startswith("data:"):
                    e = json.loads(line[5:])
                    if e["type"] in ("say", "speaking") and "t_say" not in stopped:
                        stopped["t_say"] = time.monotonic()
                    if e["type"] == "stopped":
                        stopped["t_stopped"] = time.monotonic()
                    if e["type"] == "final":
                        stopped["final"] = e
                        return

    th = threading.Thread(target=long_answer, daemon=True)
    th.start()
    for _ in range(300):
        if "t_say" in stopped:
            break
        time.sleep(0.1)
    time.sleep(0.5)
    t0, seconds = play(url, "stop.wav")
    th.join(60)
    clip_s = wave.open(os.path.join(WAVS, "stop.wav")).getnframes() / 16000
    if "t_stopped" in stopped:
        print("stop      answer was running; 'Watson, stop' stopped it %.2f s after the clip ended (clip %.1f s)"
              % (stopped["t_stopped"] - (t0 + clip_s), clip_s))
    else:
        print("stop      NOT STOPPED; final status:", stopped.get("final", {}).get("status"))


def voice_record(url, tid):
    """The logged voice block of a turn, read from the server's /api/events history is not kept, so use the log file path."""
    for path in ("data/pilot_log.jsonl", os.path.join(HERE, "..", "data", "pilot_log.jsonl")):
        if os.path.exists(path):
            for line in reversed(open(path).read().splitlines()[-20:]):
                r = json.loads(line)
                if r.get("turn_id") == tid and r.get("kind") == "turn":
                    return r.get("voice") or {}
    return {}


def _say(ev, tid):
    return " ".join(e["ev"]["text"] for _, e in ev.items if e["type"] == "turn_event" and e["turn_id"] == tid and e["ev"]["type"] == "say")


if __name__ == "__main__":
    main()

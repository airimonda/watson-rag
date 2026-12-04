"""Spoken questions for the pilot: microphone -> voice activity detection -> Whisper -> Pilot.ask.

    python -m docqa.server --voice            (the server starts this; there is no separate process)

One capture thread reads 512-sample blocks (16 kHz mono) from the microphone and runs the Silero VAD on
each; a Segmenter cuts speech into utterances; a worker thread runs Whisper (pywhispercpp) on them; the
transcript goes back to the server's event loop, which decides what it means (decide()):

  - starts with the wake word "Watson"  -> a question (the wake word is stripped); while Watson is
    answering or speaking it also cuts him off first (Pilot.ask stops the old turn)
  - "Watson, stop" / bare stop, wait, cancel, never mind, that's enough while Watson is active -> Pilot.stop()
  - within FOLLOWUP_S after Watson finished speaking, a follow-up needs no wake word
  - anything else is ignored (the page shows "ignored: ...")

The wake word is off by default (env WATSON_WAKE_WORD=off): then any clear sentence of MIN_ASK_WORDS or more
words, heard while Watson is idle, is a question. A leading "Watson" is still stripped, stop words still work,
and while Watson speaks a long clip still needs "Watson" or a stop word (his own voice comes back through the
mic). WATSON_WAKE_WORD=on restores the wake word.

Settings: env WATSON_WHISPER_MODEL (ggml file), WATSON_VAD_MODEL (silero_vad.onnx), WATSON_WHISPER_THREADS (4).
`feed_wav` plays a WAV file through the same path in real time instead of the microphone (test mode).
Everything heavy (sounddevice, onnxruntime, pywhispercpp) is imported lazily, so the pure logic here
runs anywhere; tests swap the VAD, the Whisper wrapper and the microphone for fakes.
"""
import asyncio
import collections
import difflib
import io
import json
import logging
import math
import os
import queue
import re
import threading
import time
import wave

import numpy as np

from docqa import store

log = logging.getLogger("docqa.voice")

SAMPLE_RATE = 16000
BLOCK = 512                          # samples per VAD block: 32 ms
BLOCK_S = BLOCK / SAMPLE_RATE
THRESHOLD = 0.5                      # VAD probability that counts as speech
ONSET_S = 0.25                       # speech starts after this long above THRESHOLD
PREROLL_S = 0.3                      # audio kept from before the onset
HANGOVER_S = 0.6                     # speech ends after this long below THRESHOLD
TAIL_S = 0.2                         # silence kept after the last speech block when cutting the clip
MAX_UTTERANCE_S = 15.0
FOLLOWUP_S = 8.0                     # after Watson finishes speaking, no wake word needed
ECHO_TAIL_S = 0.4                    # speech starting this soon after Watson went quiet is room echo
STALE_S = 8.0                        # a clip that ended longer ago than this is not transcribed
BARGE_MAX_S = 2.5                    # while Watson speaks, longer clips are his own echo and are skipped
MIN_ASR_S = 0.3
MIN_ASK_WORDS = 3                    # wake word off: shorter transcripts ("Let's go.") are ignored
MAX_PENDING = 4                      # utterances waiting for Whisper; older ones are dropped

DEFAULT_WHISPER = "~/docqa-bench/models/ggml-tiny.en-q5_1.bin"
DEFAULT_VAD = "~/docqa-dev/models/silero_vad.onnx"
SESSION = "voice"


def wake_required():
    """WATSON_WAKE_WORD=on: questions must start with "Watson". Default off (any clear sentence is a question)."""
    return (os.environ.get("WATSON_WAKE_WORD") or "off").strip().lower() in ("1", "on", "true", "yes")


def whisper_path():
    return os.path.expanduser(os.environ.get("WATSON_WHISPER_MODEL") or DEFAULT_WHISPER)


def vad_path():
    return os.path.expanduser(os.environ.get("WATSON_VAD_MODEL") or DEFAULT_VAD)


# ---------------------------------------------------------------- wake word, stop words, decisions

WAKE = "watson"
_LEAD = {"hey", "ok", "okay", "hi", "hello"}
_PUNCT = " \t\r\n,.:;!?-–—…\"'"
_TOKEN = re.compile(r"[A-Za-z0-9']+")
_BRACKETED = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*")      # [BLANK_AUDIO], (music), *cough*
_STOP = {"stop", "wait", "cancel", "never mind", "nevermind", "that's enough", "thats enough",
         "that is enough", "stop it", "stop that", "stop talking", "enough"}
_JUNK = {"you", "thank you", "thanks", "thanks for watching", "thank you for watching", "bye", "okay", "ok",
         "uh", "um", "hmm", "yeah", "the end"}


def clean_transcript(text):
    """Whisper's annotations ([BLANK_AUDIO], (music)) removed, spaces collapsed."""
    return re.sub(r"\s+", " ", _BRACKETED.sub(" ", text or "")).strip()


def _ratio(word):
    return difflib.SequenceMatcher(None, word, WAKE).ratio()


def wake_split(text):
    """(True, the text after the wake word) if the text starts with Watson, else (False, text).

    Whisper (tiny.en) spells it many ways.  A close spelling counts anywhere ("Wattson", "Whatson", "Watsen").
    A looser one ("What'sen", "What's on", "What son", "What's in") only counts when punctuation or the end of
    the text follows it, because "What's on page 3?" and "What's in the report?" are real questions."""
    toks = list(_TOKEN.finditer(text))
    i = 0
    if len(toks) > 1 and toks[0].group().lower() in _LEAD:
        i = 1
    if i >= len(toks):
        return False, text

    def punct_after(end):
        return text[end:end + 1] in tuple(",.:;!?-\u2013\u2014\u2026") or not text[end:].strip()

    w = toks[i].group().lower().replace("'", "")
    if _ratio(w) >= 0.8:
        return True, text[toks[i].end():].lstrip(_PUNCT)
    if w[:1] == "w" and _ratio(w) >= 0.7 and punct_after(toks[i].end()):
        return True, text[toks[i].end():].lstrip(_PUNCT)
    if i + 1 < len(toks):
        two = w + toks[i + 1].group().lower().replace("'", "")
        end = toks[i + 1].end()
        if w[:1] == "w" and _ratio(two) >= 0.7 and punct_after(end):
            return True, text[end:].lstrip(_PUNCT)
    return False, text


def is_stop(text):
    t = re.sub(r"[^a-z' ]", " ", (text or "").lower())
    t = re.sub(r"\b(please|watson)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t in _STOP


def decide(text, active, in_window, wake=None):
    """What a transcript means.  Returns ("ask", question) | ("stop",) | ("wake",) | ("ignore", why).

    active: Watson is answering or speaking right now.  in_window: a follow-up without wake word is allowed.
    wake: whether questions need the wake word (default: wake_required())."""
    if wake is None:
        wake = wake_required()
    text = clean_transcript(text)
    if not re.search(r"[A-Za-z0-9]", text):
        return ("ignore", "nothing heard")
    has_wake, rest = wake_split(text)
    if has_wake:
        if is_stop(rest):
            return ("stop",)
        if not re.search(r"[A-Za-z0-9]", rest):
            return ("wake",)
        return ("ask", rest)
    if active:
        return ("stop",) if is_stop(text) else ("ignore", "Watson is busy")
    if in_window:
        norm = re.sub(r"[^a-z' ]", "", text.lower()).strip()
        if norm in _JUNK or len(_TOKEN.findall(text)) < 2:
            return ("ignore", "too short for a follow-up")
        return ("ask", text)
    if not wake:
        norm = re.sub(r"[^a-z' ]", "", text.lower()).strip()
        toks = [t.lower() for t in _TOKEN.findall(text)]
        if norm in _JUNK or len(toks) < MIN_ASK_WORDS:
            return ("ignore", "too short")
        if len(toks) >= 6 and len(set(toks)) / len(toks) < 0.4:
            return ("ignore", "repeated words")              # Whisper looping on noise: "in this, in this, ..."
        return ("ask", text)
    return ("ignore", "no wake word")


# ---------------------------------------------------------------- audio sizing and the Whisper prompt

MIN_AUDIO_CTX = 384   # 7.7 s window. Below this tiny.en loops: on the Pi gate audio_ctx 256 repeated
                      # itself (WER 30%), and a live 2.9 s question at 204 repeated one sentence 16x (20.8 s).


def audio_ctx_for(n_samples, margin=64, cap=1500, floor=MIN_AUDIO_CTX):
    """Whisper encoder positions for a clip: 50 per second of audio plus a margin, never below
    `floor` (see MIN_AUDIO_CTX) or what the clip needs, capped at the full 30 s window (1500)."""
    need = math.ceil(n_samples / 320)
    return min(cap, max(floor, need + margin))


def max_tokens_for(n_samples):
    """Upper bound on text tokens for a clip (speech is ~3-4 tokens/s): stops a decoding loop early."""
    return int(n_samples / SAMPLE_RATE * 8) + 16


def collapse_repeats(text):
    """Keep one copy of sentences Whisper repeated, and drop a trailing fragment of a repeat."""
    parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+", text.strip()) if p.strip()]
    out, seen = [], set()
    for p in parts:
        key = re.sub(r"[^a-z0-9 ]", "", p.lower()).strip()
        if not key or key in seen or any(s.startswith(key) for s in seen):
            continue
        seen.add(key)
        out.append(p)
    return " ".join(out)


_CAP = re.compile(r"\b[A-Z][A-Za-z0-9]{2,}\b")
_WORD = re.compile(r"\b[A-Za-z][A-Za-z0-9]{2,}\b")


def build_prompt(db_path, max_chars=200, sample=3000):
    """A Whisper initial prompt from a collection: the wake word, document titles and the capitalised terms
    that are not just sentence starts (a word counts when it is written capitalised far more often than not)."""
    conn = store.connect_ro(db_path)
    try:
        n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        step = max(1, n // sample)
        rows = conn.execute("SELECT text FROM chunks WHERE id % ? = 0 LIMIT ?", (step, sample * 2)).fetchall()
        files = [r[0] for r in conn.execute("SELECT name FROM files WHERE status != 'unpacked' ORDER BY n_chunks DESC LIMIT 40")]
    finally:
        conn.close()
    cap, low, titles = collections.Counter(), collections.Counter(), collections.Counter()
    for (text,) in rows:
        text = text or ""
        head = text.split("\n", 1)[0].split(" > ")
        if len(head) >= 2 and 3 <= len(head[1]) <= 60:
            titles[head[1].strip()] += 1
        body = text.split("\n", 1)[1][:800] if len(head) >= 2 and "\n" in text else text[:800]    # not the header line
        cap.update(_CAP.findall(body))
        low.update(w for w in _WORD.findall(body) if w[0].islower())
    terms = [w for w, c in cap.most_common(80) if c >= 3 and c >= 2 * low.get(w.lower(), 0)][:14]
    names = [t for t, _ in titles.most_common(6)] or [os.path.splitext(f)[0].replace("_", " ") for f in files[:6]]
    out = "Watson."
    # every prompt character costs Whisper decode time (~1.3 ms each on a Pi 4B), so the budget is short:
    # at most ~40% titles, the rest rare capitalised terms
    for label, items, budget in (("Documents", names, max_chars * 2 // 5), ("Terms", terms, max_chars)):
        kept = ""
        for it in items:
            nxt = kept + (", " if kept else "") + it
            if len(out) + len(" %s: %s." % (label, nxt)) > budget:
                break
            kept = nxt
        if kept:
            out += " %s: %s." % (label, kept)
    return out


# ---------------------------------------------------------------- cutting speech into utterances

class Segmenter:
    """Turns a stream of (VAD probability, block, time) into utterances.  Pure: no audio library, no clock.

    feed() returns None, ("start", t), or ("end", utterance) where utterance is a dict with
    audio (float32), start_t (first block of the speech onset), speech_end_t (last block above threshold),
    end_t (when the end was detected: speech_end_t + the hangover), forced (cut at the maximum length)."""

    def __init__(self, threshold=THRESHOLD, onset_s=ONSET_S, preroll_s=PREROLL_S, hangover_s=HANGOVER_S,
                 tail_s=TAIL_S, max_s=MAX_UTTERANCE_S, block_s=BLOCK_S):
        self.threshold = threshold
        self.onset = max(1, round(onset_s / block_s))
        self.preroll = round(preroll_s / block_s)
        self.hangover = max(1, round(hangover_s / block_s))
        self.tail = round(tail_s / block_s)
        self.max_blocks = round(max_s / block_s)
        self.ring = collections.deque(maxlen=self.onset + self.preroll)    # (block, t) before the onset
        self.reset()

    def reset(self):
        self.ring.clear()
        self.run = 0                  # consecutive speech blocks while idle
        self.blocks = None            # the utterance being collected, or None when idle
        self.times = []
        self.below = 0
        self.last_speech = -1         # index into blocks of the last speech block
        self.speech_t = None

    @property
    def in_speech(self):
        return self.blocks is not None

    def feed(self, prob, block, t):
        speech = prob >= self.threshold
        if self.blocks is None:
            self.ring.append((block, t))
            self.run = self.run + 1 if speech else 0
            if self.run < self.onset:
                return None
            items = list(self.ring)                                # pre-roll + the onset blocks
            self.blocks = [b for b, _ in items]
            self.times = [x for _, x in items]
            self.last_speech = len(self.blocks) - 1
            self.below = 0
            self.start_t = self.times[len(items) - self.onset]
            self.speech_t = t
            self.ring.clear()
            return ("start", self.start_t)
        self.blocks.append(block)
        self.times.append(t)
        if speech:
            self.last_speech = len(self.blocks) - 1
            self.speech_t = t
            self.below = 0
        else:
            self.below += 1
        forced = len(self.blocks) >= self.max_blocks
        if self.below >= self.hangover or forced:
            keep = self.blocks[:self.last_speech + 1 + self.tail]
            utt = {"audio": np.concatenate(keep).astype(np.float32), "start_t": self.start_t,
                   "speech_end_t": self.speech_t, "end_t": t, "forced": forced}
            self.reset()
            return ("end", utt)
        return None


# ---------------------------------------------------------------- the real VAD, Whisper and microphone

class SileroVAD:
    """Silero VAD (v5 onnx): 512-sample blocks at 16 kHz, 64 samples of context, state carried across blocks.
    One thread, no spinning (an idle spinning onnxruntime thread would eat a whole Pi core)."""

    def __init__(self, path=None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(path or vad_path(), opts, providers=["CPUExecutionProvider"])
        self.sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)

    def prob(self, block):
        x = np.concatenate([self.context, block.reshape(1, -1).astype(np.float32)], axis=1)
        out, self.state = self.sess.run(None, {"input": x, "state": self.state, "sr": self.sr})
        self.context = x[:, -64:]
        return float(out[0][0])


class WhisperASR:
    """pywhispercpp loaded once.  transcribe(audio, prompt) -> {"text", "ms", "audio_ctx"}."""

    def __init__(self, path=None, threads=4):
        self.path, self.threads = path or whisper_path(), threads
        self.model = None

    def load(self):
        if self.model is None:
            from pywhispercpp.model import Model
            self.model = Model(self.path, n_threads=self.threads)
        return self.model

    def warm(self):
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), "")

    def transcribe(self, audio, prompt=""):
        model = self.load()
        ctx = audio_ctx_for(len(audio))
        params = dict(no_context=True, single_segment=True, audio_ctx=ctx, language="en", print_progress=False,
                      print_realtime=False, print_timestamps=False, max_tokens=max_tokens_for(len(audio)))
        if prompt:
            params["initial_prompt"] = prompt
        t0 = time.monotonic()
        segs = model.transcribe(audio.astype(np.float32), **params)
        ms = round((time.monotonic() - t0) * 1000)
        raw = " ".join(s.text.strip() for s in segs).strip()
        return {"text": collapse_repeats(raw), "raw": raw, "ms": ms, "audio_ctx": ctx}


class SoundDeviceMic:
    """Blocking reads of 512-sample float32 blocks from the default input (PipeWire's default source)."""

    def __init__(self):
        import sounddevice as sd
        self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK, dtype="float32")
        self.stream.start()

    def read(self):
        data, _overflow = self.stream.read(BLOCK)
        return data[:, 0].copy()

    def close(self):
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


def wav_to_audio(data):
    """float32 mono 16 kHz from WAV bytes (any rate or channel count; 8/16/32-bit PCM)."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except (wave.Error, EOFError) as e:
        raise ValueError("not a PCM WAV file: %s" % e)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise ValueError("unsupported WAV sample width %d" % width)
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    x = (x - 128) / 128 if width == 1 else x / float(2 ** (8 * width - 1))
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != SAMPLE_RATE:
        x = np.interp(np.arange(int(len(x) * SAMPLE_RATE / rate)) * rate / SAMPLE_RATE, np.arange(len(x)), x)
    return x.astype(np.float32)


# ---------------------------------------------------------------- the controller

class VoiceController:
    """Owns the capture thread, the Whisper worker and the policy; talks to the Pilot on its event loop."""

    def __init__(self, pilot, asr=None, vad=None, mic_factory=SoundDeviceMic, segmenter=None, on=True):
        self.pilot = pilot
        self.asr = asr
        self.vad = vad
        self.mic_factory = mic_factory
        self.seg = segmenter or Segmenter()
        self.want_on = on
        self.on = False
        self.state = "off"
        self.text = ""
        self.error = None
        self.loop = None
        self._lock = threading.Lock()                # one block at a time through the VAD and segmenter
        self._stop = threading.Event()
        self._gen = 0                                # bumped by set_on: an old capture thread exits
        self._feeding = threading.Event()
        self._work = queue.Queue()
        self._worker = None
        self._prompt_key, self._prompt = None, ""

    # ----- lifecycle

    def start(self, loop):
        self.loop = loop
        self._worker = threading.Thread(target=self._work_loop, daemon=True, name="voice-asr")
        self._worker.start()
        if self.want_on:
            self.set_on(True)
        else:
            self._publish()

    def close(self):
        self._stop.set()
        self._work.put(None)
        self.set_on(False)

    def snapshot(self):
        return {"type": "voice", "state": self.state, "text": self.text, "on": self.on, "error": self.error}

    def set_on(self, on):
        if on and not self.on:
            self.on, self.error = True, None
            self._gen += 1
            self._set_state("listening", "")
            threading.Thread(target=self._capture_loop, args=(self._gen,), daemon=True, name="voice-capture").start()
        elif not on and self.on:
            self.on = False
            self._gen += 1                           # the capture loop sees this and closes the microphone
            with self._lock:
                self.seg.reset()
                if self.vad:
                    self.vad.reset()
            self._set_state("off", "")
        return self.on

    # ----- state, published to every page through Pilot.publish

    def _set_state(self, state, text=None):
        self.state = state
        if text is not None:
            self.text = text
        self._publish()

    def _publish(self, **extra):
        ev = dict(self.snapshot(), **extra)
        if self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.pilot.publish, ev)

    # ----- capture thread

    def _capture_loop(self, gen):
        mic = None
        try:
            mic = self.mic_factory()
            while self._gen == gen and not self._stop.is_set():
                block = mic.read()
                if not self._feeding.is_set():           # test audio replaces the microphone while it plays
                    self.process(block, time.monotonic())
        except Exception as e:
            log.exception("microphone failed")
            if self._gen == gen:
                self.error = "%s: %s" % (type(e).__name__, e)
                self.on = False
                self._set_state("off")
        finally:
            if mic is not None:
                mic.close()

    def process(self, block, t):
        """One 512-sample block: VAD, then the segmenter.  Called from the capture thread or the WAV feeder."""
        with self._lock:
            ev = self.seg.feed(self.vad.prob(block), block, t)
            if ev is None:
                return
            if ev[0] == "start":
                self._set_state("hearing")
            else:
                self.vad.reset()
                utt = ev[1]
                utt["hangover_ms"] = round((utt["end_t"] - utt["speech_end_t"]) * 1000)
                if len(utt["audio"]) < MIN_ASR_S * SAMPLE_RATE:
                    self._set_state("listening")
                    return
                # While Watson is talking the mic hears his own voice (seen live on the Pi). Mark the clip;
                # the Whisper worker then checks only its start before spending time on all of it.
                # The clip is checked when it ends, often just after Watson went quiet, so "speaking now"
                # is not enough: it counts if Watson spoke at any point after the clip began.
                last_done = getattr(self.pilot, "last_done", None)
                utt["during_speech"] = (bool(getattr(getattr(self.pilot, "speaker", None), "busy", False))
                                        or bool(getattr(self.pilot, "active", lambda: False)())
                                        or (last_done is not None and last_done >= utt["start_t"] - ECHO_TAIL_S))
                self._set_state("transcribing")
                self._work.put(utt)
                while self._work.qsize() > MAX_PENDING:
                    try:
                        self._work.get_nowait()
                    except queue.Empty:
                        break

    # ----- test mode: a WAV through the same path, in real time

    def feed_wav(self, data):
        """Plays WAV bytes through the VAD as if they came from the microphone (real-time pacing, then silence
        for the hangover so the last utterance ends).  Returns the clip length in seconds; the work happens on a thread."""
        audio = wav_to_audio(data)
        audio = np.concatenate([audio, np.zeros(round((self.seg.hangover * BLOCK_S + 0.3) * SAMPLE_RATE), dtype=np.float32)])
        n = len(audio) // BLOCK
        if self._feeding.is_set():
            raise RuntimeError("a WAV is already playing")
        self._feeding.set()

        def run():
            try:
                t0 = time.monotonic()
                for i in range(n):
                    due = t0 + (i + 1) * BLOCK_S             # a block is complete once its last sample has "arrived"
                    wait = due - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    self.process(audio[i * BLOCK:(i + 1) * BLOCK], time.monotonic())
            except Exception:
                log.exception("WAV feed failed")
            finally:
                self._feeding.clear()

        threading.Thread(target=run, daemon=True, name="voice-feed").start()
        return len(audio) / SAMPLE_RATE

    # ----- Whisper worker

    def _prompt_for(self, name):
        if not name:
            return ""
        try:
            conn = store.connect_ro(self.pilot.db_path(name))
            try:
                n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            finally:
                conn.close()
            if self._prompt_key != (name, n):           # collection changed (or grew): rebuild
                self._prompt = build_prompt(self.pilot.db_path(name))
                self._prompt_key = (name, n)
                log.info("whisper prompt for %s: %s", name, self._prompt)
        except Exception:
            log.exception("could not build the Whisper prompt")
            self._prompt = ""
        return self._prompt

    def _work_loop(self):
        try:
            self.asr.warm()
        except Exception:
            log.exception("Whisper warm-up failed")
        while not self._stop.is_set():
            utt = self._work.get()
            if utt is None:
                return
            # Keep only the newest clip and never transcribe one that ended long ago: on the Pi a
            # live question waited 85 s behind earlier clips (Whisper itself took 0.86 s).
            dropped = 0
            while True:
                try:
                    newer = self._work.get_nowait()
                except queue.Empty:
                    break
                if newer is None:
                    return
                utt, dropped = newer, dropped + 1
            if time.monotonic() - utt["speech_end_t"] > STALE_S:
                dropped += 1
                utt = None
            if dropped:
                log.info("dropped %d stale clip(s) waiting for Whisper", dropped)
                self._log_dropped(dropped)
            if utt is None:
                self._finish_idle()
                continue
            # A long clip heard while Watson speaks is usually his own voice. Transcribe only its first
            # BARGE_MAX_S: go on only if that starts with the wake word or a stop word (a barge-in).
            n_probe = int(BARGE_MAX_S * SAMPLE_RATE)
            if utt.get("during_speech") and len(utt["audio"]) > n_probe:
                try:
                    probe = self.asr.transcribe(utt["audio"][:n_probe], "")["text"]
                except Exception:
                    log.exception("Whisper failed on the barge-in probe")
                    probe = ""
                if not (wake_split(probe)[0] or is_stop(probe)):
                    self._log_skipped_echo(len(utt["audio"]) / SAMPLE_RATE, probe)
                    self._finish_idle()
                    continue
            try:
                res = self.asr.transcribe(utt["audio"], self._prompt_for(self.pilot.selected))
            except Exception as e:
                log.exception("Whisper failed")
                self._finish_idle()
                continue
            now = time.monotonic()
            utt = {k: v for k, v in utt.items() if k != "audio"} | {
                "text": res["text"], "whisper_ms": res["ms"], "audio_ctx": res["audio_ctx"],
                "transcript_t": now, "audio_s": round(utt["end_t"] - utt["start_t"], 2)}
            utt["speech_end_to_transcript_ms"] = round((now - utt["speech_end_t"]) * 1000)
            if self.loop is not None and not self.loop.is_closed():
                asyncio.run_coroutine_threadsafe(self.handle(utt), self.loop)

    def _log_skipped_echo(self, seconds, probe=""):
        try:
            path = os.path.join(getattr(self.pilot, "data", "."), "voice_log.jsonl")
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "action": "skipped_echo",
                                    "audio_s": round(seconds, 2), "probe": probe}, ensure_ascii=False) + "\n")
        except Exception:
            log.exception("could not write voice_log.jsonl")

    def _log_dropped(self, n):
        try:
            path = os.path.join(getattr(self.pilot, "data", "."), "voice_log.jsonl")
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "action": "dropped_stale",
                                    "count": n}) + "\n")
        except Exception:
            log.exception("could not write voice_log.jsonl")

    def _log_heard(self, utt, action, in_window):
        """Every utterance (asked, stopped or ignored) goes to <data>/voice_log.jsonl.

        The Pi keeps no user journal, so without this an ignored utterance leaves no trace.
        """
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "text": utt["text"], "action": action[0],
               "detail": action[1] if len(action) > 1 else None, "followup_window": in_window,
               "whisper_ms": utt["whisper_ms"], "audio_ctx": utt["audio_ctx"], "audio_s": utt.get("audio_s"),
               "speech_end_to_transcript_ms": utt.get("speech_end_to_transcript_ms")}
        try:
            path = os.path.join(getattr(self.pilot, "data", "."), "voice_log.jsonl")
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            log.exception("could not write voice_log.jsonl")

    def _finish_idle(self):
        if not self.seg.in_speech and self._work.empty():
            self._set_state("listening")

    # ----- policy, on the event loop

    async def handle(self, utt):
        pilot = self.pilot
        text = utt["text"]
        in_window = (pilot.last_done is not None and not pilot.active()
                     and utt["start_t"] >= pilot.last_done + ECHO_TAIL_S
                     and utt["start_t"] - pilot.last_done <= FOLLOWUP_S)
        # A clip heard while Watson spoke, or just after, is usually his own voice from the speaker: treat
        # it as "Watson is busy" (only "Watson, ..." or a stop word gets through), wake word on or off.
        echo = bool(utt.get("during_speech")) or (pilot.last_done is not None
                                                  and utt["start_t"] < pilot.last_done + ECHO_TAIL_S)
        action = decide(text, pilot.active() or echo, in_window)
        if action[0] == "stop" and not pilot.active():
            action = ("ignore", "nothing to stop")
        if action[0] == "wake" and (echo or not wake_required()):
            action = ("ignore", "wake word alone")
        log.info("heard %r -> %s (whisper %d ms, ctx %d)", text, action[0], utt["whisper_ms"], utt["audio_ctx"])
        self._log_heard(utt, action, in_window)
        quiet = not self.seg.in_speech and self._work.empty()
        shown = clean_transcript(text)
        if action[0] == "ignore":
            if shown and action[1] != "nothing heard":
                self.state, self.text = "ignored", shown
                self._publish(why=action[1])
            elif quiet:
                self._set_state("listening")
            return
        if action[0] == "stop":
            await pilot.stop()
        elif action[0] == "wake":
            pilot.last_done = utt["speech_end_t"]        # "Watson." alone: the next utterance is the question
        else:
            pilot.select_default()
            if not pilot.selected:
                self.state, self.text = "ignored", shown
                self._publish(why="no collection yet")
                return
        self.text = shown
        if quiet:
            self.state = "listening"
        self._publish(heard=True)
        if action[0] == "ask":
            info = {k: utt[k] for k in ("whisper_ms", "audio_ctx", "audio_s", "hangover_ms", "speech_end_to_transcript_ms")}
            info.update(text=text, speech_end_t=utt["speech_end_t"], followup=action[1] == shown)
            await pilot.ask_voice(action[1], info)


def build(pilot, whisper_model=None, vad_model=None, threads=None):
    """The real thing: Silero VAD + pywhispercpp + the default microphone."""
    threads = threads or int(os.environ.get("WATSON_WHISPER_THREADS") or 4)
    return VoiceController(pilot, asr=WhisperASR(whisper_model, threads), vad=SileroVAD(vad_model))

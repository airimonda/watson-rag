"""Speak Watson's SAY sentences aloud with Piper, on the machine that runs the server.

    sp = Speaker(on_event=callback)       # callback({"type": "speaking", "state": "start"|"end", ...})
    sp.say("The fleet has 18 reefer trucks.")   # queued; every sentence is spoken, in order
    sp.stop()                              # silence now: kills playback, drops everything queued

Two worker threads: one turns text into PCM with Piper, the other plays PCM, so the next sentence is
synthesised while the current one plays.  Voice: env WATSON_PIPER_VOICE (a .onnx file), default
~/docqa-bench/voices/en_US-joe-medium.onnx.  Playback: `aplay` on Linux, `afplay` on macOS.
If piper-tts or the voice file is missing the Speaker logs once and stays silent (enabled == False).

Leftover math (LaTeX, symbols, "x^2", "a = b") is turned into words by docqa.spoken just before synthesis;
the text in the "speaking" events stays as it was said.

synth and play can be replaced (tests do) : synth(text) -> (sample_rate, pcm_bytes), play(rate, pcm).
"""
import logging
import os
import platform
import queue
import subprocess
import tempfile
import threading
import time
import wave

from docqa.spoken import to_spoken

log = logging.getLogger("docqa.speak")

DEFAULT_VOICE = "~/docqa-bench/voices/en_US-joe-medium.onnx"   # low male (~90 Hz), unlike the user (mezzo-soprano)


def voice_path():
    return os.path.expanduser(os.environ.get("WATSON_PIPER_VOICE") or DEFAULT_VOICE)


def load_piper(path=None):
    """Returns synth(text) -> (rate, pcm), or None (after logging why) if Piper cannot be used."""
    path = path or voice_path()
    try:
        from piper import PiperVoice
    except ImportError:
        log.warning("piper-tts is not importable: running silent (pip install piper-tts)")
        return None
    if not os.path.exists(path):
        log.warning("Piper voice not found at %s (set WATSON_PIPER_VOICE): running silent", path)
        return None
    try:
        voice = PiperVoice.load(path)
    except Exception as e:
        log.warning("could not load Piper voice %s: %s: running silent", path, e)
        return None
    rate = voice.config.sample_rate

    def synth(text):
        if hasattr(voice, "synthesize_stream_raw"):          # piper-tts 1.2
            return rate, b"".join(voice.synthesize_stream_raw(text))
        return rate, b"".join(c.audio_int16_bytes for c in voice.synthesize(text))   # piper-tts 1.3+

    return synth


class Playback:
    """The current aplay/afplay process, so stop() can kill it."""

    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    def play(self, rate, pcm):
        if platform.system() == "Darwin":
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                path = f.name
            try:
                with wave.open(path, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(rate)
                    w.writeframes(pcm)
                self._run(["afplay", path])
            finally:
                os.unlink(path)
        else:
            self._run(["aplay", "-q", "-r", str(rate), "-f", "S16_LE", "-c", "1"], pcm)

    def _run(self, cmd, stdin_data=None):
        with self.lock:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if stdin_data is not None else None,
                                         stderr=subprocess.DEVNULL)
            proc = self.proc
        try:
            if stdin_data is not None:
                try:
                    proc.stdin.write(stdin_data)
                    proc.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
            proc.wait()
        finally:
            with self.lock:
                self.proc = None

    def kill(self):
        with self.lock:
            proc = self.proc
        if proc is not None and proc.poll() is None:
            proc.kill()


class Speaker:
    def __init__(self, enabled=True, synth=None, play=None, on_event=None):
        """enabled=False: say() does nothing (--no-speak).  Otherwise Piper is loaded unless synth is given."""
        self.on_event = on_event
        self._playback = Playback()
        self._play = play or self._playback.play
        self._synth = None
        if enabled:
            self._synth = synth or load_piper()
        self.enabled = self._synth is not None
        self._gen = 0                 # bumped by stop(): work from an older generation is dropped
        self._lock = threading.Lock()
        self._pending = 0             # sentences said but not yet finished or dropped
        self._text_q = queue.Queue()
        self._pcm_q = queue.Queue()
        if self.enabled:
            threading.Thread(target=self._synth_loop, daemon=True, name="speak-synth").start()
            threading.Thread(target=self._play_loop, daemon=True, name="speak-play").start()

    @property
    def busy(self):
        return self._pending > 0

    def say(self, text):
        if not self.enabled or not text.strip():
            return
        with self._lock:
            self._pending += 1
            gen = self._gen
        self._text_q.put((gen, text))

    def stop(self):
        with self._lock:
            self._gen += 1
        for q in (self._text_q, self._pcm_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        self._playback.kill()
        with self._lock:                      # the worker that was mid-sentence drops its own count
            self._pending = 0

    def _done_one(self, gen):
        with self._lock:
            if gen == self._gen and self._pending > 0:
                self._pending -= 1

    def _emit(self, **ev):
        if self.on_event:
            try:
                self.on_event(dict(type="speaking", **ev))
            except Exception:
                log.exception("speaking callback failed")

    def _synth_loop(self):
        while True:
            gen, text = self._text_q.get()
            if gen != self._gen:
                continue
            try:
                rate, pcm = self._synth(to_spoken(text))   # safety net: any math left in the text becomes words
            except Exception:
                log.exception("Piper failed on %r", text)
                self._done_one(gen)
                continue
            if gen == self._gen:
                self._pcm_q.put((gen, text, rate, pcm))

    def _play_loop(self):
        while True:
            gen, text, rate, pcm = self._pcm_q.get()
            if gen != self._gen:
                continue
            self._emit(state="start", text=text, t=time.monotonic())
            try:
                self._play(rate, pcm)
            except Exception:
                log.exception("playback failed")
            self._done_one(gen)
            if gen == self._gen:
                self._emit(state="end", text=text, t=time.monotonic(), last=not self.busy)

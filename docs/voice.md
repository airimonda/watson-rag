# Spoken questions

`python -m docqa.server --voice` (the systemd unit passes it) adds a microphone front end in the same
process (`docqa/voice.py`):

```
USB mic (16 kHz) -> Silero VAD (32 ms blocks) -> utterance -> Whisper tiny.en (whisper.cpp) -> decide() -> answer path
```

The screen has a **Listening** switch and shows the voice state (listening, hearing, transcribing,
ignored) and what was heard. A question asked by voice appears as a normal turn.

## Cutting speech into utterances

`Segmenter` marks speech when the VAD probability stays above 0.5 for 0.25 s, keeps 0.3 s of audio
from before that, and ends the utterance after 0.6 s below the threshold (0.2 s of silence is
kept). Utterances are capped at 15 s. Utterances shorter than 0.3 s, or older than 8 s by the time
Whisper is free, are dropped; at most 4 wait for Whisper.

Whisper gets a short prompt built from the selected collection (document titles and its frequent
capitalised terms) so names come out right. Each prompt character costs ~1.3 ms on a Pi 4B. The
audio window is sized to the clip, never below 384 frames (below that tiny.en loops).

## What a transcript means (`decide`)

- **No wake word (default).** Any clear sentence of 3 or more words heard while Watson is idle is a
  question. Shorter ones, Whisper's noise tags such as "[Inaudible]", stock phrases ("thank you
  for watching") and repeat loops ("in this, in this, in this ...") are ignored and shown as
  "ignored: ...". A leading "Watson" is stripped.
- **Wake word on** (`WATSON_WAKE_WORD=on`). A question must start with "Watson" (Whisper's
  spellings "What's on," / "What'sen" are accepted). For 8 s after Watson finishes speaking, a
  follow-up needs no wake word.
- **Barge-in.** While Watson answers or speaks, "Watson, <new question>" replaces the answer, and
  "Watson, stop", or just stop / wait / cancel / never mind / that's enough, silences it.
- **Echo.** There is no echo cancellation. Speech heard while Watson speaks, or within 0.4 s after,
  is treated as his own voice and ignored unless it starts with "Watson" or is a stop word. While
  he speaks, clips longer than 2.5 s are skipped as echo.

PipeWire's WebRTC echo cancellation is an option if the speaker is loud next to the microphone
(module `libpipewire-module-echo-cancel` with `monitor.mode = true`). It costs ~10% of a core and
cut the microphone level ten-fold in our test, so it is off.

## Testing without a person

`POST /api/voice/wav` plays a WAV through the same path in real time.
`python bench/voice_wav_test.py` runs the three clips in `tests/voice_wavs/` (question, follow-up,
stop) and prints speech end → transcript / first SAY / first audio. Every voice turn logs Whisper
ms, `audio_ctx`, the transcript and those timings in `data/pilot_log.jsonl`; every decision goes
to `data/voice_log.jsonl`.

## Numbers (Pi 4B)

Speech end → transcript takes 1.3-1.6 s: 0.6 s of VAD hangover plus 0.7-1.0 s of Whisper. The rest
is the answer path (first SAY ~3-4 s median after the question reaches the harness). The service
idles at ~10% of one core.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `WATSON_WAKE_WORD` | `off` | `on` requires "Watson, ..." |
| `WATSON_WHISPER_MODEL` | `~/docqa-bench/models/ggml-tiny.en-q5_1.bin` | Whisper model |
| `WATSON_VAD_MODEL` | `~/docqa-dev/models/silero_vad.onnx` | Silero VAD model |
| `WATSON_WHISPER_THREADS` | `4` | Whisper threads |
| `WATSON_PIPER_VOICE` | `~/docqa-bench/voices/en_US-joe-medium.onnx` | Piper voice (low male, chosen to sound unlike the user) |

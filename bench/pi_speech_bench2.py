"""Step-1 gate, round 2: the two fixes the plan lists for stages that missed.

  whisper: shrink the encoder window (audio_ctx) instead of always encoding 30 s
  tts:     Piper voices (low / medium) as the Kokoro fallback
Run on the Pi from ~/docqa-bench:  venv/bin/python pi_speech_bench2.py
"""
import json
import subprocess
import sys
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAY_TEXTS = {
    "clause_5w": "Here is what I found.",
    "say_12w": "The board approved fifty two million pesos for the Davao warehouse.",
    "say_20w": "The board approved fifty two million pesos for the Davao warehouse. Construction starts in the third quarter. Details are on the screen.",
}


def whisper_job(model, audio_ctx):
    import soundfile as sf
    import jiwer
    from pywhispercpp.model import Model
    m = Model(str(HERE / "models" / model), n_threads=4, audio_ctx=audio_ctx,
              print_progress=False, print_realtime=False, no_context=True, single_segment=True)
    refs = dict(l.strip().split("|", 1) for l in open(HERE / "clips" / "refs.txt") if "|" in l)
    m.transcribe(sf.read(HERE / "clips" / next(iter(refs)), dtype="float32")[0])  # warm-up
    lats, hyps = [], []
    for name in refs:
        a, _ = sf.read(HERE / "clips" / name, dtype="float32")
        t = time.perf_counter()
        hyps.append(" ".join(s.text for s in m.transcribe(a)).strip())
        lats.append(time.perf_counter() - t)
    norm = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip()])
    wer = jiwer.wer([norm(r) for r in refs.values()], [norm(h) for h in hyps])
    lats.sort()
    return {"kind": "whisper", "model": model, "audio_ctx": audio_ctx, "latency_median": round(lats[len(lats) // 2], 3),
            "latency_max": round(lats[-1], 3), "wer": round(wer, 3), "sample_hyp": hyps[1]}


def piper_job(voice):
    from piper import PiperVoice
    v = PiperVoice.load(str(HERE / "voices" / f"{voice}.onnx"))
    list(v.synthesize("Warm up."))
    out = {}
    for key, text in SAY_TEXTS.items():
        best = None
        for _ in range(2):
            t = time.perf_counter()
            first = None
            n = 0
            for chunk in v.synthesize(text):  # one chunk per sentence
                first = first or time.perf_counter() - t
                n += len(chunk.audio_int16_bytes) // 2
                sr = chunk.sample_rate
            dt = time.perf_counter() - t
            if best is None or dt < best[0]:
                best = (dt, first, n / sr)
        out[key] = {"synth_s": round(best[0], 2), "first_chunk_s": round(best[1], 2),
                    "audio_s": round(best[2], 2), "rtf": round(best[0] / best[2], 2)}
    import psutil
    return {"kind": "piper", "voice": voice, "rss_mb": round(psutil.Process().memory_info().rss / 1e6), "texts": out}


def main():
    jobs = []
    for model in ["ggml-tiny.en-q5_1.bin", "ggml-base.en-q5_1.bin"]:
        for ctx in [256, 384, 512]:
            jobs.append(["whisper", model, str(ctx)])
    for voice in ["en_US-lessac-low", "en_US-lessac-medium", "en_US-amy-medium"]:
        jobs.append(["piper", voice])
    results = []
    for job in jobs:
        p = subprocess.run([sys.executable, __file__, *job], capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("{")]
        res = json.loads(line[-1]) if line and not p.returncode else {"job": job, "error": p.stderr[-400:]}
        res["temp"] = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout.strip()
        results.append(res)
        print(json.dumps(res), flush=True)
        (HERE / "results2.json").write_text(json.dumps(results, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == "whisper":
        print(json.dumps(whisper_job(sys.argv[2], int(sys.argv[3]))))
    elif sys.argv[1] == "piper":
        print(json.dumps(piper_job(sys.argv[2])))

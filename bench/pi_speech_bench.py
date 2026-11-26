"""Step-1 gate: time on-device Whisper (whisper.cpp via pywhispercpp) and Kokoro (kokoro-onnx) on the Pi.

Each model runs in its own process so peak RSS is per model.
  python pi_speech_bench.py whisper MODEL.bin CLIPS_DIR [threads]
  python pi_speech_bench.py kokoro MODEL.onnx VOICES.bin [threads]
  python pi_speech_bench.py all            # runs every model found in ./models, writes results.json
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

SAY_TEXTS = {
    "clause_5w": "Here is what I found.",
    "say_12w": "The board approved fifty two million pesos for the Davao warehouse.",
    "say_20w": "The board approved fifty two million pesos for the Davao warehouse. Construction starts in the third quarter. Details are on the screen.",
}


def rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / 1e6


def bench_whisper(model_path, clips_dir, threads):
    import numpy as np
    import soundfile as sf
    import jiwer
    from pywhispercpp.model import Model

    t0 = time.perf_counter()
    m = Model(model_path, n_threads=threads, print_progress=False, print_realtime=False)
    load_s = time.perf_counter() - t0
    refs = dict(l.strip().split("|", 1) for l in open(Path(clips_dir) / "refs.txt") if "|" in l)
    rows, hyps, gold = [], [], []
    # warm-up on the first clip
    first = sf.read(Path(clips_dir) / next(iter(refs)), dtype="float32")[0]
    m.transcribe(first)
    for name, ref in refs.items():
        audio, sr = sf.read(Path(clips_dir) / name, dtype="float32")
        assert sr == 16000
        t = time.perf_counter()
        segs = m.transcribe(audio)
        dt = time.perf_counter() - t
        hyp = " ".join(s.text for s in segs).strip()
        rows.append({"clip": name, "dur": round(len(audio) / sr, 2), "latency": round(dt, 3), "hyp": hyp})
        hyps.append(hyp)
        gold.append(ref)
    norm = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip()])
    wer = jiwer.wer([norm(g) for g in gold], [norm(h) for h in hyps])
    lat = sorted(r["latency"] for r in rows)
    return {"kind": "whisper", "model": Path(model_path).name, "threads": threads, "load_s": round(load_s, 2),
            "latency_median": lat[len(lat) // 2], "latency_max": lat[-1],
            "rtf_median": round(sorted(r["latency"] / r["dur"] for r in rows)[len(rows) // 2], 3),
            "wer": round(wer, 3), "rss_mb": round(rss_mb()), "rows": rows}


def bench_kokoro(model_path, voices_path, threads):
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    t0 = time.perf_counter()
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    k = Kokoro.from_session(sess, voices_path)
    load_s = time.perf_counter() - t0
    k.create("Warm up.", voice="af_heart", speed=1.0, lang="en-us")
    out = {}
    for key, text in SAY_TEXTS.items():
        times = []
        for _ in range(2):
            t = time.perf_counter()
            samples, sr = k.create(text, voice="af_heart", speed=1.0, lang="en-us")
            times.append(time.perf_counter() - t)
        dt = min(times)
        audio_s = len(samples) / sr
        out[key] = {"synth_s": round(dt, 2), "audio_s": round(audio_s, 2), "rtf": round(dt / audio_s, 2)}
    return {"kind": "kokoro", "model": Path(model_path).name, "threads": threads, "load_s": round(load_s, 2),
            "rss_mb": round(rss_mb()), "texts": out}


def run_all():
    models = HERE / "models"
    clips = HERE / "clips"
    results = []
    jobs = []
    for name in ["ggml-tiny.en.bin", "ggml-tiny.en-q5_1.bin", "ggml-base.en.bin", "ggml-base.en-q5_1.bin", "ggml-small.en-q5_1.bin"]:
        if (models / name).exists():
            jobs.append(["whisper", str(models / name), str(clips), "4"])
    for name in ["kokoro-v1.0.int8.onnx", "kokoro-v1.0.onnx"]:
        if (models / name).exists():
            jobs.append(["kokoro", str(models / name), str(models / "voices-v1.0.bin"), "4"])
    for job in jobs:
        print("running", job[0], Path(job[1]).name, flush=True)
        p = subprocess.run([sys.executable, __file__, *job], capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("{")]
        if p.returncode or not line:
            results.append({"kind": job[0], "model": Path(job[1]).name, "error": p.stderr[-500:]})
        else:
            results.append(json.loads(line[-1]))
        results[-1]["after"] = pi_state()
        print(json.dumps({k: v for k, v in results[-1].items() if k != "rows"}), flush=True)
        # save after every model so a reboot or dropped ssh loses nothing
        (HERE / "results.json").write_text(json.dumps({"results": results}, indent=2))
    print("done", pi_state(), flush=True)


def pi_state():
    def vc(*a):
        try:
            return subprocess.run(["vcgencmd", *a], capture_output=True, text=True).stdout.strip()
        except OSError:
            return None
    return {"temp": vc("measure_temp"), "arm_hz": vc("measure_clock", "arm"), "throttled": vc("get_throttled")}


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "all":
        run_all()
    elif mode == "whisper":
        print(json.dumps(bench_whisper(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 4)))
    elif mode == "kokoro":
        print(json.dumps(bench_kokoro(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 4)))

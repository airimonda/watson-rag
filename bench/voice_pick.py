"""Pick Watson's Piper voice: synthesis speed on the Pi and speaking pitch (F0).

  python bench/voice_pick.py [voice.onnx ...]    (default: every .onnx in ~/docqa-bench/voices)

Watson's voice should be easy to tell apart from the user's (a mezzo-soprano, speaking F0 around
165-255 Hz), so a low voice keeps its own echo separable. Prints, per voice: time to synthesise a
5-word and a 12-word sentence, real-time factor, and median F0 of voiced frames.
"""
import glob
import os
import sys
import time

import numpy as np

SENTENCES = ["Here is what I found.",
             "The board approved fifty two million pesos for the Davao warehouse expansion."]


def f0_median(pcm, rate):
    """Median pitch of voiced 40 ms frames by autocorrelation (60-400 Hz)."""
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    n = int(0.04 * rate)
    lo, hi = int(rate / 400), int(rate / 60)
    out = []
    for i in range(0, len(x) - n, n):
        f = x[i:i + n] - x[i:i + n].mean()
        if np.sqrt((f * f).mean()) < 0.02:
            continue  # silence
        ac = np.correlate(f, f, "full")[n - 1:]
        if ac[0] <= 0:
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / ac[0] > 0.4:  # clearly periodic = voiced
            out.append(rate / lag)
    return round(float(np.median(out))) if out else None


def main():
    from piper import PiperVoice
    paths = sys.argv[1:] or sorted(glob.glob(os.path.expanduser("~/docqa-bench/voices/*.onnx")))
    print("voice | 5 words s | 12 words s | x real time | median F0 Hz")
    for p in paths:
        v = PiperVoice.load(p)
        rate = v.config.sample_rate
        b"".join(c.audio_int16_bytes for c in v.synthesize("Warm up."))
        row, f0s = [], []
        for s in SENTENCES:
            t = time.perf_counter()
            pcm = b"".join(c.audio_int16_bytes for c in v.synthesize(s))
            dt = time.perf_counter() - t
            row.append((dt, len(pcm) / 2 / rate))
            f0s.append(f0_median(pcm, rate))
        rtf = sum(d for d, _ in row) / sum(a for _, a in row)
        print("%s | %.2f | %.2f | %.2f | %s" % (os.path.basename(p)[:-5], row[0][0], row[1][0], rtf,
                                                 [f for f in f0s if f]))


if __name__ == "__main__":
    main()

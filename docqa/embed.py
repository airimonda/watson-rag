"""Sentence-level embeddings for semantic search: Model2Vec static vectors, CPU + numpy only.

One model per process, loaded lazily on first use.  If model2vec is not installed or the
model cannot be loaded, `get()` returns None (logged once) and search stays BM25-only.

The model comes from env WATSON_EMBED_MODEL (a local folder or a Hugging Face id); by default
a local folder models/potion-base-8M is used when it exists, else the Hugging Face id.
"""
import logging
import os
import threading

import numpy as np

log = logging.getLogger("docqa.embed")

DEFAULT_MODEL = "minishlab/potion-base-8M"
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
BATCH = 256

_lock = threading.Lock()
_state = {"embedder": None, "tried": False}
seconds = 0.0   # total time spent inside Embedder.encode, for ingest timing reports


def model_name(spec):
    """Stable identity of a model: the last path segment, so a local copy equals its HF id."""
    return os.path.basename(spec.rstrip("/\\")) if spec else ""


def resolve():
    """The spec to load: env var, else local models/<default name> if present, else the HF id."""
    spec = os.environ.get("WATSON_EMBED_MODEL")
    if spec:
        return spec
    local = os.path.join(MODELS_DIR, model_name(DEFAULT_MODEL))
    return local if os.path.isdir(local) else DEFAULT_MODEL


class Embedder:
    """Wraps anything with encode(list[str]) -> array; output is unit-length float32."""

    def __init__(self, model, name):
        self.model = model
        self.name = name
        self.dim = int(self.encode(["probe"]).shape[1])

    def encode(self, texts):
        global seconds
        import time
        t = time.perf_counter()
        out = np.asarray(self.model.encode(list(texts)), dtype=np.float32)
        seconds += time.perf_counter() - t
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)

    def encode_batched(self, texts, batch=BATCH):
        parts = [self.encode(texts[i:i + batch]) for i in range(0, len(texts), batch)]
        return np.concatenate(parts) if parts else np.zeros((0, self.dim), np.float32)


def get():
    """The process-wide Embedder, or None when unavailable (logged once)."""
    with _lock:
        if _state["tried"]:
            return _state["embedder"]
        _state["tried"] = True
        spec = resolve()
        try:
            from model2vec import StaticModel

            _state["embedder"] = Embedder(StaticModel.from_pretrained(spec), model_name(spec))
        except Exception as e:  # missing package, missing/corrupt model, no network
            log.warning("semantic search off, keyword search only (embedder unavailable: %s: %s)",
                        type(e).__name__, str(e)[:200])
        return _state["embedder"]


def set_embedder(embedder):
    """Install (or, with None, disable) the embedder; used by tests and to force BM25-only."""
    with _lock:
        _state["embedder"] = embedder
        _state["tried"] = True


def reset():
    """Forget the cached embedder so the next get() loads again."""
    with _lock:
        _state["embedder"] = None
        _state["tried"] = False

"""Sentence-level embeddings for semantic search, CPU only.

Two backends, one interface (Embedder):
  * Model2Vec static vectors (default, numpy only);
  * an ONNX Runtime encoder (no torch) for pretrained sentence models such as
    Snowflake/snowflake-arctic-embed-s: CLS pooling, L2 norm, a query prefix, passages without one.

One model per process, loaded lazily on first use.  If the backend is not installed or the
model cannot be loaded, `get()` returns None (logged once) and search stays BM25-only.

The model comes from env WATSON_EMBED_MODEL (a local folder or a Hugging Face id); by default
a local folder models/potion-base-8M is used when it exists, else the Hugging Face id.  A local
folder that holds model.onnx (or onnx/model.onnx) and tokenizer.json, or a Hugging Face id listed in
ONNX_MODELS, selects the ONNX backend; anything else is loaded as Model2Vec.  Vectors from one model
cannot be searched with another: store.meta_mismatch compares the model name and size.
"""
import json
import logging
import os
import threading

import numpy as np

log = logging.getLogger("docqa.embed")

DEFAULT_MODEL = "minishlab/potion-base-8M"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# ONNX models we know, by model_name(): where to get them, how they pool, which prefixes they need.
# A local folder may override any key with a watson_embed.json file (fetch_models writes one).
ONNX_MODELS = {
    "snowflake-arctic-embed-s": {
        "repo": "Snowflake/snowflake-arctic-embed-s", "pooling": "cls", "max_length": 512,
        "query_prefix": BGE_QUERY_PREFIX, "passage_prefix": "",
    },
}
ONNX_FILES = ("onnx/model.onnx", "tokenizer.json")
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
    """Wraps anything with encode(list[str]) -> array; output is unit-length float32.

    encode() is for passages (chunks) and adds passage_prefix; encode_query() is for search
    questions and adds query_prefix. Both prefixes are empty for Model2Vec.
    """

    def __init__(self, model, name, query_prefix="", passage_prefix=""):
        self.model = model
        self.name = name
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.dim = int(self.encode(["probe"]).shape[1])

    def _encode(self, texts, prefix):
        global seconds
        import time
        t = time.perf_counter()
        out = np.asarray(self.model.encode([prefix + x for x in texts]), dtype=np.float32)
        seconds += time.perf_counter() - t
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)

    def encode(self, texts):
        """Passage vectors, one row per text."""
        return self._encode(list(texts), self.passage_prefix)

    def encode_query(self, texts):
        """Query vectors, one row per text (with the model's query prefix)."""
        return self._encode(list(texts), self.query_prefix)

    def encode_batched(self, texts, batch=BATCH):
        parts = [self.encode(texts[i:i + batch]) for i in range(0, len(texts), batch)]
        return np.concatenate(parts) if parts else np.zeros((0, self.dim), np.float32)


class OnnxModel:
    """A BERT-style sentence encoder run by ONNX Runtime with a `tokenizers` tokenizer (no torch).

    encode(texts) returns the pooled, not yet normalised vectors; Embedder normalises them.
    Texts are sorted by length and run in small batches, so padding stays short; the result
    order is the input order.
    """

    def __init__(self, onnx_path, tokenizer_path, pooling="cls", max_length=512, batch=8, threads=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.pooling = pooling
        self.batch = batch
        self.tok = Tokenizer.from_file(tokenizer_path)
        self.tok.enable_truncation(max_length=max_length)
        pad = self.tok.token_to_id("[PAD]")
        self.tok.enable_padding(pad_id=0 if pad is None else pad, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or int(os.environ.get("WATSON_EMBED_THREADS", "0")) or min(4, os.cpu_count() or 1)
        # no spinning: an idle spinning ORT thread would eat a whole core on the Pi (same as voice.py)
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        # no memory arena: the arena keeps its peak forever, and one batch of long chunks pushed the
        # Pi adapter to 2.2 GB RSS and into swap (2026-12-02 stack A run)
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def encode(self, texts):
        texts = list(texts)
        if not texts:
            return np.zeros((0, 0), np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        parts = []
        for start in range(0, len(order), self.batch):
            enc = self.tok.encode_batch([texts[i] for i in order[start:start + self.batch]])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
            hidden = self.session.run(None, feed)[0]
            if self.pooling == "mean":
                m = feed["attention_mask"][:, :, None].astype(np.float32)
                parts.append((hidden * m).sum(1) / np.maximum(m.sum(1), 1e-9))
            else:  # cls
                parts.append(hidden[:, 0])
        flat = np.concatenate(parts).astype(np.float32)
        out = np.empty_like(flat)
        out[order] = flat
        return out


def onnx_files(spec):
    """(onnx path, tokenizer path, settings dict) when `spec` is an ONNX model, else None.

    A local folder qualifies with model.onnx or onnx/model.onnx plus tokenizer.json; a
    Hugging Face id qualifies when its short name is in ONNX_MODELS (downloaded once into the
    Hugging Face cache; use docqa.fetch_models to keep a copy under models/).
    """
    name = model_name(spec)
    settings = dict(ONNX_MODELS.get(name, {"pooling": "cls", "max_length": 512, "query_prefix": "", "passage_prefix": ""}))
    if os.path.isdir(spec):
        extra = os.path.join(spec, "watson_embed.json")
        if os.path.exists(extra):
            with open(extra) as f:
                settings.update(json.load(f))
        # watson_embed.json may name another export, e.g. "onnx_file": "onnx/model_int8.onnx"
        names = [settings["onnx_file"]] if settings.get("onnx_file") else ["model.onnx", "onnx/model.onnx"]
        onnx = next((os.path.join(spec, f) for f in names if os.path.exists(os.path.join(spec, f))), None)
        tok = os.path.join(spec, "tokenizer.json")
        if onnx is None or not os.path.exists(tok):
            return None
        return onnx, tok, settings
    if name in ONNX_MODELS and spec == ONNX_MODELS[name]["repo"]:
        from huggingface_hub import hf_hub_download

        paths = [hf_hub_download(spec, f) for f in ONNX_FILES]
        return paths[0], paths[1], settings
    return None


def load(spec):
    """The Embedder for `spec` (see the module docstring); raises when it cannot be loaded."""
    found = onnx_files(spec)
    if found:
        onnx, tok, st = found
        model = OnnxModel(onnx, tok, st.get("pooling", "cls"), int(st.get("max_length", 512)), int(st.get("batch", 8)))
        return Embedder(model, model_name(spec), st.get("query_prefix", ""), st.get("passage_prefix", ""))
    from model2vec import StaticModel

    return Embedder(StaticModel.from_pretrained(spec), model_name(spec))


def get():
    """The process-wide Embedder, or None when unavailable (logged once)."""
    with _lock:
        if _state["tried"]:
            return _state["embedder"]
        _state["tried"] = True
        spec = resolve()
        try:
            _state["embedder"] = load(spec)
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

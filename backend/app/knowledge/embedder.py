"""Sentence embeddings for searching the clinic health guide by MEANING, not by keywords.

Model: multilingual-e5-small (intfloat, MIT; ONNX int8 from Xenova/multilingual-e5-small), in backend/models/embed/.
It understands Tamil script, Tanglish, Hindi, Telugu and English, so the patient's own words can be searched directly.
Runs on this machine (~20 ms per question, 1 CPU thread): no patient text leaves it, no API credits.
Missing model or EMBED_SEARCH=0 -> embed() returns None and the guide falls back to keyword search.
"""

import os
import threading
from pathlib import Path

import numpy as np
from loguru import logger

MODEL_DIR = Path(os.getenv("EMBED_MODEL_DIR") or Path(__file__).resolve().parents[2] / "models" / "embed")
MAX_TOKENS = 128

_lock = threading.Lock()
_loaded = False
_model = None   # (onnxruntime session, tokenizer)


def _get():
    global _loaded, _model
    with _lock:
        if _loaded:
            return _model
        _loaded = True
        if os.getenv("EMBED_SEARCH") == "0":
            return None
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            session = ort.InferenceSession(str(MODEL_DIR / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"])
            tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
            tok.enable_truncation(MAX_TOKENS)
            tok.enable_padding()
            _model = (session, tok)
        except Exception as e:  # noqa: BLE001 - any problem means: keyword search, as before
            logger.warning(f"Search model not available in {MODEL_DIR} ({type(e).__name__}); health guide uses keyword search")
        return _model


def embed(texts: list[str], kind: str = "query") -> np.ndarray | None:
    """Unit-length vectors, one per text. kind='query' for questions, 'passage' for guide entries (e5 convention)."""
    m = _get()
    if m is None or not texts:
        return None
    session, tok = m
    enc = tok.encode_batch([f"{kind}: {t}" for t in texts])
    ids = np.array([e.ids for e in enc], dtype=np.int64)
    mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
    hidden = session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
    pooled = (hidden * mask[..., None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1)
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


def available() -> bool:
    return _get() is not None

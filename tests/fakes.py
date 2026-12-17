"""A deterministic stand-in for Mistral: hashed bag-of-words embeddings, scripted chat replies."""

import hashlib
import json

import numpy as np

from app.mistral_client import CallStats
from app.retrieval.bm25 import tokenize

DIM = 256


def fake_embedding(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for tok in tokenize(text):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    v[0] += 0.05  # avoid all-zero vectors
    return v


class FakeLLM:
    def __init__(self, handlers: dict | None = None):
        self.handlers = handlers or {}
        self.stats = CallStats()
        self.calls: list[str] = []

    def embed(self, texts):
        self.calls.append("embed")
        return np.vstack([fake_embedding(t) for t in texts])

    def chat(self, messages, *, json_mode=False, temperature=0.0, purpose="chat"):
        self.calls.append(purpose)
        handler = self.handlers.get(purpose)
        if handler is None:
            raise AssertionError(f"unexpected LLM call: {purpose}")
        out = handler(messages) if callable(handler) else handler
        return out if isinstance(out, str) else json.dumps(out)

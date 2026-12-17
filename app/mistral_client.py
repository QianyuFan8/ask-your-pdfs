"""Thin wrapper around the Mistral SDK: batching, retries with backoff and call accounting.

Everything else in the app depends on the small ``LLMClient`` protocol, so tests can swap in a
fake client and never call the network.
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from app.config import Settings

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


@dataclass
class CallStats:
    chat_calls: int = 0
    embed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    by_purpose: dict[str, int] = field(default_factory=dict)

    def snapshot(self) -> dict:
        return {
            "chat_calls": self.chat_calls,
            "embed_calls": self.embed_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


class LLMClient(Protocol):
    stats: CallStats

    def embed(self, texts: list[str]) -> np.ndarray: ...

    def chat(
        self, messages: list[dict], *, json_mode: bool = False, temperature: float = 0.0,
        purpose: str = "chat",
    ) -> str: ...


def parse_json(text: str) -> dict:
    """Parse a JSON object from a model reply, tolerating code fences."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in model reply")
    return json.loads(text[start : end + 1])


class MistralLLM:
    def __init__(self, settings: Settings):
        from mistralai.client import Mistral  # imported lazily so tests need no key

        key = settings.mistral_api_key.get_secret_value()
        if not key:
            raise LLMError("MISTRAL_API_KEY is not set (use an env var or a .env file)")
        self._client = Mistral(api_key=key, timeout_ms=int(settings.llm_timeout_s * 1000))
        self._s = settings
        self.stats = CallStats()
        self._stats_lock = threading.Lock()  # embed() and concurrent requests update stats

    def _with_retries(self, fn):
        from mistralai.client.errors import MistralError

        delay = 1.0
        for attempt in range(self._s.llm_max_retries + 1):
            try:
                return fn()
            except MistralError as e:
                if e.status_code not in RETRYABLE_STATUS or attempt == self._s.llm_max_retries:
                    raise LLMError(f"Mistral API error {e.status_code}") from e
                log.warning("Mistral %s, retrying in %.1fs", e.status_code, delay)
            except Exception as e:  # network errors, timeouts
                if attempt == self._s.llm_max_retries:
                    raise LLMError(f"Mistral request failed: {type(e).__name__}") from e
                log.warning("Mistral request failed (%s), retrying", type(e).__name__)
            time.sleep(delay + random.random() * 0.5)
            delay *= 2

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        res = self._with_retries(
            lambda: self._client.embeddings.create(model=self._s.embed_model, inputs=batch))
        with self._stats_lock:
            self.stats.embed_calls += 1
            if res.usage:
                self.stats.prompt_tokens += res.usage.prompt_tokens or 0
        return [d.embedding for d in sorted(res.data, key=lambda d: d.index)]

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed in batches; several batches are in flight at once (network-bound, so threads
        help), and results keep the input order."""
        bs = self._s.embed_batch_size
        batches = [texts[i : i + bs] for i in range(0, len(texts), bs)]
        workers = max(1, min(self._s.embed_concurrency, len(batches)))
        if workers == 1:
            results = [self._embed_batch(b) for b in batches]
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="embed") as pool:
                results = list(pool.map(self._embed_batch, batches))
        return np.asarray([v for batch in results for v in batch], dtype=np.float32)

    def chat(self, messages, *, json_mode=False, temperature=0.0, purpose="chat") -> str:
        kwargs = {"model": self._s.chat_model, "messages": messages, "temperature": temperature,
                  "random_seed": self._s.llm_seed}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        res = self._with_retries(lambda: self._client.chat.complete(**kwargs))
        with self._stats_lock:
            self.stats.chat_calls += 1
            self.stats.by_purpose[purpose] = self.stats.by_purpose.get(purpose, 0) + 1
            if res.usage:
                self.stats.prompt_tokens += res.usage.prompt_tokens or 0
                self.stats.completion_tokens += res.usage.completion_tokens or 0
        content = res.choices[0].message.content
        if isinstance(content, list):  # content chunks
            content = "".join(getattr(c, "text", "") for c in content)
        return content or ""

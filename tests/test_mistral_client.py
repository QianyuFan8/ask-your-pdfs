"""MistralLLM batching, with the SDK client replaced by a stub (no network)."""

import random
import threading
import time
from types import SimpleNamespace

from app.config import Settings
from app.mistral_client import CallStats, MistralLLM


class StubEmbeddings:
    def __init__(self):
        self.in_flight = self.peak = 0
        self.lock = threading.Lock()
        self.overlapped = threading.Event()  # set once two requests are in flight together

    def create(self, model, inputs):
        with self.lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            if self.in_flight >= 2:
                self.overlapped.set()
        # Hold the first request until a second one arrives (if requests run concurrently),
        # instead of relying on timing; a sequential caller just waits out the short timeout.
        self.overlapped.wait(timeout=0.3)
        time.sleep(random.uniform(0.0, 0.02))  # batches finish out of order
        with self.lock:
            self.in_flight -= 1
        data = [SimpleNamespace(index=i, embedding=[float(t)]) for i, t in enumerate(inputs)]
        return SimpleNamespace(data=list(reversed(data)), usage=SimpleNamespace(prompt_tokens=1))


def make_llm(**settings) -> tuple[MistralLLM, StubEmbeddings]:
    llm = MistralLLM.__new__(MistralLLM)
    stub = StubEmbeddings()
    llm._client = SimpleNamespace(embeddings=stub)
    llm._s = Settings(_env_file=None, **settings)
    llm.stats = CallStats()
    llm._stats_lock = threading.Lock()
    return llm, stub


def test_parallel_embedding_keeps_input_order():
    llm, stub = make_llm(embed_batch_size=3, embed_concurrency=4)
    vectors = llm.embed([str(i) for i in range(20)])
    assert vectors[:, 0].tolist() == list(range(20))
    assert llm.stats.embed_calls == 7 and llm.stats.prompt_tokens == 7
    assert 1 < stub.peak <= 4


def test_sequential_embedding_when_concurrency_is_one():
    llm, stub = make_llm(embed_batch_size=3, embed_concurrency=1)
    assert llm.embed(["1", "2", "3", "4"])[:, 0].tolist() == [1, 2, 3, 4]
    assert stub.peak == 1

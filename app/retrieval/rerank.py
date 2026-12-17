"""LLM re-ranking with Mistral (pointwise relevance grades in one call).

A cross-encoder (e.g. ms-marco-MiniLM-L-6-v2) would be cheaper per query and is a common
production choice. We use the Mistral chat model instead to avoid a second model stack
(PyTorch, ~2 GB image) in a deliberately simple system, and because the grade doubles as our
second evidence gate.
"""

from __future__ import annotations

import logging

from app.generation.prompts import RERANK_SYSTEM
from app.mistral_client import LLMClient, LLMError, parse_json

log = logging.getLogger(__name__)
MAX_CHARS = 1500


def llm_rerank(llm: LLMClient, query: str, passages: list[str]) -> list[int] | None:
    """Return a 0-3 relevance grade per passage, or None if the model reply is unusable."""
    if not passages:
        return []
    numbered = "\n\n".join(
        f"<passage id={i + 1}>\n{p[:MAX_CHARS]}\n</passage>" for i, p in enumerate(passages)
    )
    messages = [
        {"role": "system", "content": RERANK_SYSTEM},
        {"role": "user", "content": f"Question: {query}\n\n{numbered}"},
    ]
    try:
        data = parse_json(llm.chat(messages, json_mode=True, purpose="rerank"))
        grades = [0] * len(passages)
        for item in data.get("grades", []):
            i = int(item["id"]) - 1
            if 0 <= i < len(passages):
                grades[i] = max(0, min(3, int(item["score"])))
        return grades
    except (LLMError, ValueError, KeyError, TypeError) as e:
        log.warning("re-ranking failed, keeping fusion order: %s", type(e).__name__)
        return None

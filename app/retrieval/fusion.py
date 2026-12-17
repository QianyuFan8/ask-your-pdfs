"""Reciprocal Rank Fusion and near-duplicate removal.

Why RRF: BM25 scores are unbounded and corpus-dependent, cosine similarities live in [-1, 1].
Weighted score fusion needs per-query normalization and a tuned weight. RRF only uses ranks,
so the two retrievers never need score calibration. It still has parameters (the constant k and
how many candidates each retriever contributes), which we keep at the common defaults.
"""

from __future__ import annotations

import numpy as np


def rrf(ranked_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def dedup(candidates: list[int], matrix: np.ndarray, threshold: float,
          kinds: list[str] | None = None) -> list[int]:
    """Keep the best-ranked of any pair of chunks whose embeddings are nearly identical.

    With `kinds`, only chunks of the same kind are compared: a table and the prose of the same
    section can embed very closely (they share the section label) without repeating each other.
    """
    kept: list[int] = []
    for c in candidates:
        same = [k for k in kept if kinds is None or kinds[k] == kinds[c]]
        if same and float(np.max(matrix[same] @ matrix[c])) >= threshold:
            continue
        kept.append(c)
    return kept

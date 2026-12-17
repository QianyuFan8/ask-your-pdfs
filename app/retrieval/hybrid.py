"""Hybrid retrieval: BM25 + dense -> RRF -> dedup -> LLM re-rank -> two evidence gates."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.config import Settings
from app.mistral_client import LLMClient
from app.retrieval.fusion import dedup, rrf
from app.retrieval.rerank import llm_rerank
from app.store import ChunkRecord, KnowledgeBase, index_text


@dataclass
class Retrieved:
    chunk: ChunkRecord
    cosine: float
    fused_rank: int
    grade: int | None = None


@dataclass
class RetrievalResult:
    hits: list[Retrieved]
    gate_failed: str | None = None  # None | "empty" | "similarity" | "relevance"
    debug: dict = field(default_factory=dict)


def retrieve(kb: KnowledgeBase, llm: LLMClient, query: str, search_text: str, top_k: int,
             s: Settings) -> RetrievalResult:
    records, matrix = kb.snapshot()
    if not records:
        return RetrievalResult(hits=[], gate_failed="empty")

    qvec = llm.embed([query])[0]
    sims = matrix @ (qvec / max(float(np.linalg.norm(qvec)), 1e-12))
    n = len(records)
    k = min(s.candidates_per_retriever, n)
    dense_ids = [int(i) for i in np.argsort(-sims, kind="stable")[:k]]
    bm25_hits = kb.bm25_search(search_text, s.candidates_per_retriever, limit=n)
    bm25_ids = [i for i, _ in bm25_hits]

    fused = [i for i, _ in rrf([dense_ids, bm25_ids], k=s.rrf_k)]
    fused = dedup(fused, matrix, s.dedup_cosine)[: s.fused_top_n]
    hits = [Retrieved(records[i], float(sims[i]), rank) for rank, i in enumerate(fused, 1)]

    grades = None
    if s.rerank_enabled:
        grades = llm_rerank(
            llm, query, [index_text(h.chunk.filename, h.chunk.section, h.chunk.text) for h in hits]
        )
        if grades is not None:
            for h, g in zip(hits, grades, strict=True):
                h.grade = g
            hits.sort(key=lambda h: (-(h.grade or 0), h.fused_rank))
            hits = [h for h in hits if (h.grade or 0) > 0] or hits[:1]
    hits = hits[:top_k]

    debug = {
        "bm25": [{"id": records[i].id, "score": round(sc, 3)} for i, sc in bm25_hits[:10]],
        "dense": [{"id": records[i].id, "cosine": round(float(sims[i]), 3)} for i in dense_ids[:10]],
        "fused": [records[i].id for i in fused],
        "final": [{"id": h.chunk.id, "cosine": round(h.cosine, 3), "grade": h.grade,
                   "fused_rank": h.fused_rank} for h in hits],
        "rerank": "on" if grades is not None else ("failed" if s.rerank_enabled else "off"),
    }

    # Gate 1: the top-k chunks must meet the similarity threshold.
    max_cos = max((h.cosine for h in hits), default=0.0)
    debug["max_cosine"] = round(max_cos, 3)
    if max_cos < s.similarity_threshold:
        return RetrievalResult(hits=hits, gate_failed="similarity", debug=debug)
    # Gate 2 (independent): the re-ranker must find at least one chunk relevant enough.
    if grades is not None:
        max_grade = max((h.grade or 0 for h in hits), default=0)
        debug["max_grade"] = max_grade
        if max_grade < s.min_rerank_score:
            return RetrievalResult(hits=hits, gate_failed="relevance", debug=debug)
    return RetrievalResult(hits=hits, debug=debug)

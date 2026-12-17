"""Hybrid retrieval: BM25 + dense -> RRF -> dedup -> LLM re-rank -> two evidence gates."""

from __future__ import annotations

import re
import time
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


def mentioned_documents(records: list[ChunkRecord], query: str) -> list[str]:
    """Documents whose name (file stem before the first '-', e.g. 'amazon') the query mentions."""
    q = query.lower()
    names = dict.fromkeys(r.filename for r in records)
    return [f for f in names
            if (stem := re.split(r"[-_. ]", f.lower())[0]) and len(stem) >= 3
            and re.search(rf"\b{re.escape(stem)}\b", q)]


def retrieve(kb: KnowledgeBase, llm: LLMClient, query: str, search_text: str, top_k: int,
             s: Settings, original: str | None = None) -> RetrievalResult:
    records, matrix, bm25 = kb.snapshot()
    if not records:
        return RetrievalResult(hits=[], gate_failed="empty")

    # Search with the rewritten query and the user's original wording (one embedding call):
    # a rewrite that drifts ("Services segment" when Services is a product category) cannot
    # then hide the chunk the original words would have found. Dense similarity per chunk is
    # the best match over the variants.
    variants = list(dict.fromkeys(v.strip() for v in (query, original or "") if v.strip()))
    t0 = time.perf_counter()
    qvecs = llm.embed(variants)
    t_embed = time.perf_counter()
    qvecs = qvecs / np.maximum(np.linalg.norm(qvecs, axis=1, keepdims=True), 1e-12)
    sims = (matrix @ qvecs.T).max(axis=1)
    if original and original.strip() not in search_text:
        search_text = f"{search_text} {original}"
    n = len(records)
    kinds = [r.kind for r in records]
    bm25_hits = kb.bm25_search(search_text, max(s.candidates_per_retriever, 200), limit=n,
                                 index=bm25)

    def fuse(allowed: np.ndarray | None, depth: int) -> list[int]:
        """RRF of dense and BM25 rankings, optionally restricted to some chunks."""
        order = np.argsort(-sims, kind="stable")
        if allowed is not None:
            order = order[allowed[order]]
        dense_ids = [int(i) for i in order[: s.candidates_per_retriever]]
        bm25_ids = [i for i, _ in bm25_hits if allowed is None or allowed[i]]
        bm25_ids = bm25_ids[: s.candidates_per_retriever]
        fused_ids = [i for i, _ in rrf([dense_ids, bm25_ids], k=s.rrf_k)]
        head = dedup(fused_ids, matrix, s.dedup_cosine, kinds)[:depth]
        # RRF favours chunks both retrievers found, so a chunk ranked first by only one of them
        # can fall outside the top `depth`. Each retriever's top few always reach re-ranking.
        floor = dense_ids[: s.retriever_floor] + bm25_ids[: s.retriever_floor]
        return head + [i for i in dict.fromkeys(floor) if i not in head]

    # A question that names several documents ("compare Apple, Alphabet and Amazon") gets a
    # candidate quota per document, so one document cannot crowd the others out of the top-k.
    docs = mentioned_documents(records, query)
    if len(docs) >= 2:
        per_doc = max(3, s.fused_top_n // len(docs))
        doc_ids = np.array([r.filename for r in records])
        lists = [fuse(doc_ids == d, per_doc) for d in docs]
        width = max(len(lst) for lst in lists)
        fused = [i for group in zip(*[lst + [None] * (width - len(lst)) for lst in lists],
                                    strict=True) for i in group if i is not None]
        top_k = max(top_k, 2 * len(docs))
    else:
        fused = fuse(None, s.fused_top_n)
    dense_ids = [int(i) for i in np.argsort(-sims, kind="stable")[: s.candidates_per_retriever]]
    hits = [Retrieved(records[i], float(sims[i]), rank) for rank, i in enumerate(fused, 1)]

    t_search = time.perf_counter()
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
    if len(docs) >= 2:
        # Keep the best chunk of every named document, then fill up by rank.
        firsts = [next(h for h in hits if h.chunk.filename == d) for d in docs
                  if any(h.chunk.filename == d for h in hits)]
        hits = firsts + [h for h in hits if h not in firsts]
    hits = hits[:top_k]
    t_rerank = time.perf_counter()

    debug = {
        "documents_named": docs,
        "bm25": [{"id": records[i].id, "score": round(sc, 3)} for i, sc in bm25_hits[:10]],
        "dense": [{"id": records[i].id, "cosine": round(float(sims[i]), 3)} for i in dense_ids[:10]],
        "fused": [records[i].id for i in fused],
        "final": [{"id": h.chunk.id, "cosine": round(h.cosine, 3), "grade": h.grade,
                   "fused_rank": h.fused_rank} for h in hits],
        "rerank": "on" if grades is not None else ("failed" if s.rerank_enabled else "off"),
        "similarity_threshold": s.similarity_threshold,
        "min_rerank_score": s.min_rerank_score,
        # True candidate counts per stage (the id lists above are truncated for readability).
        "counts": {"bm25": min(len(bm25_hits), s.candidates_per_retriever),
                   "semantic": len(dense_ids), "fused": len(fused), "final": len(hits)},
        "timings_ms": {"embed": int((t_embed - t0) * 1000),
                       "search": int((t_search - t_embed) * 1000),
                       "rerank": int((t_rerank - t_search) * 1000)},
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

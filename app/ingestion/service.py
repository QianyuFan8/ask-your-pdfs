"""Ingestion of one uploaded file: validate -> extract -> chunk -> embed -> store."""

from __future__ import annotations

import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from app.config import Settings
from app.ingestion.chunker import chunk_document
from app.ingestion.extract import ExtractionError, extract_pdf
from app.ingestion.validate import UploadRejected, validate_pdf_bytes
from app.mistral_client import LLMClient, LLMError
from app.schemas import IngestFileResult
from app.store import KnowledgeBase, index_text

log = logging.getLogger(__name__)
# PDF parsing is CPU-bound pure Python, so it runs in worker processes: threads would take turns
# on the GIL. "spawn" avoids forking a process that already runs threads. Workers start lazily.
_parser_pool = ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1),
                                   mp_context=multiprocessing.get_context("spawn"))


def ingest_file(kb: KnowledgeBase, llm: LLMClient, filename: str, data: bytes, s: Settings
                ) -> IngestFileResult:
    res = IngestFileResult(filename=filename, status="rejected")
    try:
        doc_id = validate_pdf_bytes(filename, data, s)
    except UploadRejected as e:
        res.reason = str(e)
        return res
    res.doc_id = doc_id
    if kb.has_document(doc_id):
        res.status, res.reason = "duplicate", "identical file already ingested"
        return res

    try:
        doc = _parser_pool.submit(extract_pdf, data, s.max_pages).result(timeout=s.parse_timeout_s)
    except FutureTimeout:
        res.reason = f"parsing took longer than {s.parse_timeout_s:.0f}s"
        return res
    except ExtractionError as e:
        res.reason = str(e)
        return res

    res.pages = len(doc.pages)
    if not doc.has_text:
        res.reason = "no extractable text (scanned PDF? OCR is not supported)"
        return res
    if doc.empty_pages:
        shown = ", ".join(map(str, doc.empty_pages[:10]))
        res.warnings.append(f"no text on page(s) {shown}{' …' if len(doc.empty_pages) > 10 else ''}")

    chunks = chunk_document(doc, s.chunk_target_tokens, s.chunk_max_tokens, s.table_max_rows)
    try:
        vectors = llm.embed([index_text(filename, c.section, c.text) for c in chunks])
    except LLMError as e:
        res.status, res.reason = "failed", f"embedding failed: {e}"
        return res

    stored = kb.add_document(doc_id, filename, len(doc.pages), chunks, vectors)
    if stored == 0:  # a concurrent request stored the same file first
        res.status, res.reason = "duplicate", "identical file already ingested"
        return res
    res.status, res.chunks = "ingested", stored
    res.tables = sum(c.kind == "table" for c in chunks)
    log.info("ingested %s: %d pages, %d chunks", doc_id[:12], len(doc.pages), stored)
    return res

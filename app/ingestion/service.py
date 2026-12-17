"""Ingestion of one uploaded file: validate -> extract -> chunk -> embed -> store."""

from __future__ import annotations

import logging
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool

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
_parser_pool_lock = threading.Lock()


def _new_parser_pool() -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1),
                               mp_context=multiprocessing.get_context("spawn"))


_parser_pool = _new_parser_pool()


def _replace_parser_pool(failed: ProcessPoolExecutor) -> None:
    """Terminate a timed-out or broken parser pool and start a fresh one for later uploads.

    Only the pool that failed is replaced: when several files hit the same broken pool, the
    first one replaces it and the others reuse the new pool. ProcessPoolExecutor has no public
    way to stop running workers, so the private process map is used: a timed-out parse must not
    keep consuming CPU and memory.
    """
    global _parser_pool
    with _parser_pool_lock:
        if _parser_pool is not failed:
            return
        for process in getattr(failed, "_processes", {}).values():
            process.terminate()
        failed.shutdown(wait=False, cancel_futures=True)
        _parser_pool = _new_parser_pool()


def _parse_with_timeout(data: bytes, max_pages: int, timeout_s: float):
    """Parse in a worker process. Terminating a timed-out worker also stops the other parses
    running in that pool; those see BrokenProcessPool and are retried once on the new pool."""
    for attempt in (1, 2):
        with _parser_pool_lock:
            pool = _parser_pool
        try:
            future = pool.submit(extract_pdf, data, max_pages)
        except RuntimeError:  # another file's timeout shut this pool down after we picked it
            if attempt == 2:
                raise
            continue
        try:
            return future.result(timeout=timeout_s)
        except FutureTimeout:
            future.cancel()
            _replace_parser_pool(pool)
            raise
        except BrokenProcessPool:
            _replace_parser_pool(pool)
            if attempt == 2:
                raise
    raise AssertionError("unreachable")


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
        doc = _parse_with_timeout(data, s.max_pages, s.parse_timeout_s)
    except FutureTimeout:
        res.reason = f"parsing took longer than {s.parse_timeout_s:.0f}s"
        return res
    except ExtractionError as e:
        res.reason = str(e)
        return res
    except BrokenProcessPool:
        res.status, res.reason = "failed", "the PDF parser process crashed (file too complex?)"
        return res
    except Exception as e:
        log.exception("PDF parsing failed for %s", filename)
        res.status, res.reason = "failed", f"parsing failed ({type(e).__name__})"
        return res
    try:
        res.pages = len(doc.pages)
        if not doc.has_text:
            res.reason = "no extractable text (scanned PDF? OCR is not supported)"
            return res
        if doc.empty_pages:
            shown = ", ".join(map(str, doc.empty_pages[:10]))
            res.warnings.append(f"no text on page(s) {shown}{' …' if len(doc.empty_pages) > 10 else ''}")

        chunks = chunk_document(doc, s.chunk_target_tokens, s.chunk_max_tokens, s.table_max_rows)
        vectors = llm.embed([index_text(filename, c.section, c.text) for c in chunks])
    except LLMError as e:
        res.status, res.reason = "failed", f"embedding failed: {e}"
        return res
    except Exception as e:
        log.exception("ingestion failed for %s", filename)
        res.status, res.reason = "failed", f"ingestion failed ({type(e).__name__})"
        return res

    try:
        stored = kb.add_document(doc_id, filename, len(doc.pages), chunks, vectors)
    except Exception as e:
        log.exception("storing ingestion failed for %s", filename)
        res.status, res.reason = "failed", f"storage failed ({type(e).__name__})"
        return res
    if stored == 0:  # a concurrent request stored the same file first
        res.status, res.reason = "duplicate", "identical file already ingested"
        return res
    res.status, res.chunks = "ingested", stored
    res.tables = sum(c.kind == "table" for c in chunks)
    log.info("ingested %s: %d pages, %d chunks", doc_id[:12], len(doc.pages), stored)
    return res

"""FastAPI application: POST /ingest, POST /query, GET/DELETE /documents, GET /health."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.ingestion.service import ingest_file
from app.ingestion.validate import safe_filename
from app.mistral_client import LLMClient, LLMError, MistralLLM
from app.pipeline import answer_query
from app.schemas import IngestFileResult, IngestResponse, QueryRequest, QueryResponse
from app.store import KnowledgeBase

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")


class RateLimiter:
    """Sliding-window limit per client IP (in-memory; fine for a single-process prototype)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def __call__(self, request: Request) -> None:
        key = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                raise HTTPException(429, "rate limit exceeded, try again in a minute")
            q.append(now)


def create_app(settings: Settings | None = None, llm: LLMClient | None = None,
               kb: KnowledgeBase | None = None) -> FastAPI:
    s = settings or get_settings()
    app = FastAPI(title="PDF question answering (RAG)", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=s.allowed_origins,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])
    state = {"kb": kb or KnowledgeBase(s.data_dir), "llm": llm}
    limiter = RateLimiter(s.rate_limit_per_minute)

    def get_llm() -> LLMClient:
        if state["llm"] is None:
            try:
                state["llm"] = MistralLLM(s)
            except LLMError as e:
                raise HTTPException(503, str(e)) from e
        return state["llm"]

    @app.get("/health")
    def health() -> dict:
        kb_: KnowledgeBase = state["kb"]
        return {"status": "ok", "documents": len(kb_.documents()), "chunks": len(kb_.records)}

    @app.get("/documents")
    def documents() -> list[dict]:
        return state["kb"].documents()

    @app.delete("/documents/{doc_id}", dependencies=[Depends(limiter)])
    def delete_document(doc_id: str) -> dict:
        if not state["kb"].delete_document(doc_id):
            raise HTTPException(404, "document not found")
        return {"deleted": doc_id}

    @app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(limiter)])
    def ingest(files: list[UploadFile] = File(...), llm_: LLMClient = Depends(get_llm)):
        if len(files) > s.max_files_per_request:
            raise HTTPException(413, f"at most {s.max_files_per_request} files per request")
        limit = s.max_file_mb * 1024 * 1024
        results: list[IngestFileResult | None] = []
        jobs: list[tuple[int, str, bytes]] = []
        seen: set[str] = set()
        for f in files:
            name = safe_filename(f.filename)
            data = f.file.read(limit + 1)  # never read more than the limit into memory
            if len(data) > limit:
                results.append(IngestFileResult(filename=name, status="rejected",
                                                reason=f"file exceeds {s.max_file_mb} MB"))
            elif (digest := hashlib.sha256(data).hexdigest()) in seen:
                # The same file twice in one upload: decided here, so parallel processing
                # cannot change which copy counts as the duplicate.
                results.append(IngestFileResult(filename=name, status="duplicate", doc_id=digest,
                                                reason="identical file already in this upload"))
            else:
                seen.add(digest)
                results.append(None)
                jobs.append((len(results) - 1, name, data))
        # Files are processed in parallel: one file's parsing overlaps another's embedding calls.
        with ThreadPoolExecutor(max_workers=max(1, min(s.ingest_concurrency, len(jobs)))) as pool:
            futures = {i: pool.submit(ingest_file, state["kb"], llm_, name, data, s)
                       for i, name, data in jobs}
            for i, fut in futures.items():
                results[i] = fut.result()
        return IngestResponse(results=results)

    @app.post("/query", response_model=QueryResponse, dependencies=[Depends(limiter)])
    def query(req: QueryRequest, llm_: LLMClient = Depends(get_llm)):
        try:
            result = answer_query(state["kb"], llm_, req.question,
                                  [m.model_dump() for m in req.history], s,
                                  debug=req.debug and s.allow_debug)
        except LLMError as e:
            log.error("LLM failure during query: %s", e)
            raise HTTPException(502, "the language model is unavailable, please retry") from e
        return QueryResponse(**result.__dict__)

    return app


app = create_app()

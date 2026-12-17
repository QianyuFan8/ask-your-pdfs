from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default_factory=list, max_length=40)
    debug: bool = False


class Citation(BaseModel):
    n: int
    chunk_id: int
    filename: str
    section: str
    pages: str
    kind: str
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    intent: str
    answer_format: str
    searched: bool
    refused: bool
    refusal_reason: str | None
    citations: list[Citation]
    disclaimer: str | None
    not_covered: str | None = None
    removed_claims: list[dict]
    verification: str | None = None  # on | failed | off | skipped; None if nothing was verified
    timings_ms: dict[str, int]
    llm_calls: dict[str, int]
    debug: dict | None = None


class IngestFileResult(BaseModel):
    filename: str
    status: Literal["ingested", "duplicate", "rejected", "failed"]
    reason: str | None = None
    doc_id: str | None = None
    pages: int | None = None
    chunks: int | None = None
    tables: int | None = None
    warnings: list[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    results: list[IngestFileResult]

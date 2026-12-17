"""The query pipeline: guard -> intent -> retrieve -> gates -> generate -> verify -> render."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from app.config import Settings
from app.generation.generate import Draft, Unit, chitchat_reply, generate_answer
from app.generation.verify import verify
from app.mistral_client import LLMClient
from app.query.guard import ADVICE_REFUSAL, CANNED, DISCLAIMERS, INSUFFICIENT, PII_REFUSAL, redact
from app.query.intent import plan_query
from app.retrieval.hybrid import retrieve
from app.store import ChunkRecord, KnowledgeBase


class CountingLLM:
    """Per-request wrapper that counts calls without sharing state across requests."""

    def __init__(self, inner: LLMClient):
        self._inner = inner
        self.calls: dict[str, int] = {}

    def embed(self, texts):
        self.calls["embed"] = self.calls.get("embed", 0) + 1
        return self._inner.embed(texts)

    def chat(self, messages, *, json_mode=False, temperature=0.0, purpose="chat"):
        self.calls[purpose] = self.calls.get(purpose, 0) + 1
        return self._inner.chat(messages, json_mode=json_mode, temperature=temperature,
                                purpose=purpose)


@dataclass
class QueryResult:
    answer: str
    intent: str
    answer_format: str = "text"
    searched: bool = False
    refused: bool = False
    refusal_reason: str | None = None
    citations: list[dict] = field(default_factory=list)
    disclaimer: str | None = None
    not_covered: str | None = None
    removed_claims: list[dict] = field(default_factory=list)
    # LLM claim check: "on" (ran), "failed" (model call failed; citation and figure checks only),
    # "off" (disabled), "skipped" (nothing left to check); None when no answer was verified.
    verification: str | None = None
    timings_ms: dict[str, int] = field(default_factory=dict)
    llm_calls: dict[str, int] = field(default_factory=dict)
    debug: dict | None = None


@contextmanager
def _timer(timings: dict, name: str):
    t0 = time.perf_counter()
    yield
    timings[name] = int((time.perf_counter() - t0) * 1000)


def _renumber(units: list[Unit], chunks: list[ChunkRecord]) -> tuple[dict[int, int], list[dict]]:
    """Number sources 1..N in order of first use; only cited sources are returned."""
    mapping: dict[int, int] = {}
    for u in units:
        for s in u.sources:
            mapping.setdefault(s, len(mapping) + 1)
    citations = []
    for old, new in mapping.items():
        c = chunks[old - 1]
        snippet = c.text if len(c.text) <= 400 else c.text[:400].rsplit(" ", 1)[0] + " …"
        snippet = redact(snippet, ("ssn", "card"))[0]
        citations.append({"n": new, "chunk_id": c.id, "filename": c.filename,
                          "section": c.section, "pages": c.pages, "kind": c.kind,
                          "snippet": snippet})
    return mapping, citations


def _marks(sources: list[int], mapping: dict[int, int]) -> str:
    return "".join(f"[{mapping[s]}]" for s in sorted(sources, key=lambda s: mapping[s]))


def render(draft: Draft, units: list[Unit], mapping: dict[int, int]) -> str:
    if draft.fmt == "table":
        cols = draft.columns + ["Source"]
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join([*(u.cells or []), _marks(u.sources, mapping)]) + " |"
                  for u in units]
        return "\n".join(lines)
    if draft.fmt in ("list", "summary"):
        return "\n".join(f"- {u.text} {_marks(u.sources, mapping)}" for u in units)
    return " ".join(f"{u.text} {_marks(u.sources, mapping)}" for u in units)


def answer_query(kb: KnowledgeBase, base_llm: LLMClient, question: str, history: list[dict],
                 s: Settings, debug: bool = False) -> QueryResult:
    llm = CountingLLM(base_llm)
    timings: dict[str, int] = {}
    t_start = time.perf_counter()

    def done(result: QueryResult) -> QueryResult:
        timings["total"] = int((time.perf_counter() - t_start) * 1000)
        result.timings_ms, result.llm_calls = timings, llm.calls
        if not debug:
            result.debug = None
        return result

    # 1. Input guard: redact PII from the question and history before any LLM sees it.
    question, found = redact(question)
    history = [{"role": m["role"], "content": redact(m["content"])[0]}
               for m in history[-s.max_history_turns * 2:]]
    dbg: dict = {"input_pii_redacted": sorted(found)}

    # 2. Intent + query rewrite.
    with _timer(timings, "intent"):
        plan = plan_query(llm, question, history)
    dbg["plan"] = plan.__dict__.copy()

    if plan.intent == "pii_request":
        return done(QueryResult(answer=PII_REFUSAL, intent=plan.intent, refused=True,
                                refusal_reason="personal_information", debug=dbg))
    if plan.intent == "chitchat":
        with _timer(timings, "chitchat"):
            reply = CANNED[plan.small_talk] if plan.small_talk else chitchat_reply(llm, question)
        return done(QueryResult(answer=reply, intent=plan.intent, debug=dbg))

    disclaimer = DISCLAIMERS.get(plan.sensitive_domain)
    base = {"intent": plan.intent, "answer_format": plan.answer_format, "searched": True,
            "disclaimer": disclaimer}

    def insufficient(stage: str, **extra) -> QueryResult:
        if plan.sensitive_domain == "financial_advice":
            # Nothing factual to report on an advice question: decline the recommendation
            # explicitly rather than with a bare "insufficient evidence".
            return done(QueryResult(answer=ADVICE_REFUSAL, refused=True,
                                    refusal_reason="investment_advice", debug=dbg, **base, **extra))
        return done(QueryResult(answer=INSUFFICIENT, refused=True,
                                refusal_reason=f"insufficient_evidence:{stage}", debug=dbg,
                                **base, **extra))

    # 3. Retrieval + evidence gates.
    top_k = s.summary_top_k if plan.answer_format == "summary" else s.final_top_k
    with _timer(timings, "retrieval"):
        ret = retrieve(kb, llm, plan.standalone_query, plan.search_text, top_k, s,
                       original=question)
    dbg["retrieval"] = ret.debug
    if ret.gate_failed:
        return insufficient(ret.gate_failed)
    chunks = [h.chunk for h in ret.hits]

    # 4. Generation (format-specific template, JSON output).
    with _timer(timings, "generate"):
        draft = generate_answer(llm, plan.standalone_query, plan.answer_format,
                                plan.sensitive_domain, chunks)
    if draft.insufficient:
        return insufficient("model")

    # 5. Verification: citations, figures, LLM evidence check.
    with _timer(timings, "verify"):
        units, removed, llm_check = verify(llm if s.llm_verify_enabled else None, draft, chunks)
    dbg["llm_verification"] = llm_check
    removed_out = [{"text": redact(r.text, ("ssn", "card"))[0], "reason": r.reason}
                   for r in removed]
    if not units:
        return insufficient("verification", removed_claims=removed_out, verification=llm_check)

    # 6. Output guard + rendering with renumbered citations.
    for u in units:
        u.text = redact(u.text, ("ssn", "card"))[0]
        if u.cells:
            u.cells = [redact(c, ("ssn", "card"))[0] for c in u.cells]
    not_covered = redact(draft.not_covered, ("ssn", "card"))[0] \
        if draft.not_covered else None
    mapping, citations = _renumber(units, chunks)
    return done(QueryResult(answer=render(draft, units, mapping), citations=citations,
                            not_covered=not_covered, removed_claims=removed_out,
                            verification=llm_check, debug=dbg, **base))

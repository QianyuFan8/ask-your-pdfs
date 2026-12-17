"""Intent detection and query transformation.

Two stages:
1. A rule-based fast path for exact small-talk messages ("hello", "thanks"): no LLM call, no search.
2. One Mistral call (JSON mode) that returns routing (intent, needs search), answer shaping
   (format), the sensitive domain, a standalone rewrite of the question and BM25 keywords.
   Routing and answer format are separate fields so they can be controlled independently.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.generation.prompts import INTENT_SYSTEM
from app.mistral_client import LLMClient, LLMError, parse_json
from app.query.guard import small_talk_kind

log = logging.getLogger(__name__)

INTENTS = {"knowledge_query", "chitchat", "pii_request"}
FORMATS = {"text", "list", "table", "summary"}
DOMAINS = {"none", "medical", "legal", "financial_advice"}


@dataclass
class QueryPlan:
    intent: str
    answer_format: str = "text"
    sensitive_domain: str = "none"
    standalone_query: str = ""
    keywords: list[str] = field(default_factory=list)
    small_talk: str | None = None  # set by the rule fast path
    source: str = "llm"  # "rule" | "llm" | "fallback"

    @property
    def needs_search(self) -> bool:
        return self.intent == "knowledge_query"

    @property
    def search_text(self) -> str:
        return " ".join([self.standalone_query, *self.keywords])


def plan_query(llm: LLMClient, question: str, history: list[dict]) -> QueryPlan:
    kind = small_talk_kind(question)
    if kind:
        return QueryPlan(intent="chitchat", small_talk=kind, standalone_query=question,
                         source="rule")

    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history)
    user = f"<conversation>\n{convo}\n</conversation>\n<question>\n{question}\n</question>"
    try:
        data = parse_json(llm.chat(
            [{"role": "system", "content": INTENT_SYSTEM}, {"role": "user", "content": user}],
            json_mode=True, purpose="intent",
        ))
    except (LLMError, ValueError) as e:
        log.warning("intent detection failed (%s); falling back to search", type(e).__name__)
        return QueryPlan(intent="knowledge_query", standalone_query=question, source="fallback")

    def pick(key: str, allowed: set[str], default: str) -> str:
        value = data.get(key)
        return value if value in allowed else default

    rewritten = data.get("standalone_query")
    keywords = data.get("keywords") if isinstance(data.get("keywords"), list) else []
    return QueryPlan(
        intent=pick("intent", INTENTS, "knowledge_query"),
        answer_format=pick("answer_format", FORMATS, "text"),
        sensitive_domain=pick("sensitive_domain", DOMAINS, "none"),
        standalone_query=rewritten.strip()[:500] if isinstance(rewritten, str) and
        rewritten.strip() else question,
        keywords=[str(k)[:60] for k in keywords[:8]],
    )

"""Answer generation with format-specific templates and structured (JSON) output.

The model returns claims as data (sentences, list items or table rows), each with the source
numbers that support it. Citation markers are added by our code after verification, so the
model can never print a citation that we did not check.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.generation.prompts import CHITCHAT_SYSTEM, answer_system
from app.mistral_client import LLMClient, LLMError, parse_json
from app.store import ChunkRecord

log = logging.getLogger(__name__)


@dataclass
class Unit:
    """One verifiable claim: a sentence, a list item or a table row."""
    text: str
    sources: list[int]
    cells: list[str] | None = None


@dataclass
class Draft:
    fmt: str
    units: list[Unit] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    insufficient: bool = False


def sources_block(chunks: list[ChunkRecord]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        kind = " · table" if c.kind == "table" else ""
        parts.append(f"[{i}] ({c.title}{kind})\n{c.text}")
    return "<sources>\n" + "\n\n".join(parts) + "\n</sources>"


def _sources(raw) -> list[int]:
    if not isinstance(raw, list):
        return []
    out = []
    for x in raw:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            continue
    return out


def parse_draft(fmt: str, data: dict) -> Draft:
    draft = Draft(fmt=fmt)
    if data.get("insufficient_evidence") is True:
        draft.insufficient = True
        return draft
    if fmt == "table":
        cols = [str(c) for c in data.get("columns", []) if str(c).strip()]
        draft.columns = cols
        for row in data.get("rows", []):
            cells = [str(c) for c in row.get("cells", [])] if isinstance(row, dict) else []
            if cols and len(cells) == len(cols):
                draft.units.append(Unit(" | ".join(cells), _sources(row.get("sources")), cells))
    else:
        key = "sentences" if fmt == "text" else "items"
        for item in data.get(key, []):
            if isinstance(item, dict) and str(item.get("text", "")).strip():
                draft.units.append(Unit(str(item["text"]).strip(), _sources(item.get("sources"))))
    if not draft.units:
        draft.insufficient = True
    return draft


def generate_answer(llm: LLMClient, question: str, fmt: str, sensitive_domain: str,
                    chunks: list[ChunkRecord]) -> Draft:
    messages = [
        {"role": "system", "content": answer_system(fmt, sensitive_domain)},
        {"role": "user", "content": f"{sources_block(chunks)}\n\nQuestion: {question}"},
    ]
    raw = llm.chat(messages, json_mode=True, temperature=0.1, purpose="generate")
    try:
        return parse_draft(fmt, parse_json(raw))
    except (ValueError, AttributeError) as e:
        log.warning("could not parse answer JSON: %s", type(e).__name__)
        return Draft(fmt=fmt, insufficient=True)


def chitchat_reply(llm: LLMClient, question: str) -> str:
    try:
        return llm.chat([{"role": "system", "content": CHITCHAT_SYSTEM},
                         {"role": "user", "content": question}], temperature=0.3,
                        purpose="chitchat").strip()
    except LLMError:
        return "Hello! Ask me a question about your uploaded documents."

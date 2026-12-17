"""Post-generation verification (the hallucination filter).

Every claim (sentence / list item / table row) goes through, in order:
1. Citation check: it must cite at least one existing source.
2. Numeric check (deterministic, free): every figure in the claim must appear in the cited
   sources, allowing for rounding and for "in millions"-style table units. Catches "60 days"
   when the source says "30 days", which embedding similarity cannot.
3. LLM check (one Mistral call for all claims): supported / unsupported / contradicted.
Claims that fail are removed, not greyed out. If nothing is left, the answer becomes
"insufficient evidence". The LLM verifier can also be wrong, which is why step 2 exists.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.generation.generate import Draft, Unit
from app.generation.prompts import VERIFY_SYSTEM
from app.mistral_client import LLMClient, LLMError, parse_json
from app.store import ChunkRecord

log = logging.getLogger(__name__)

_NUM = re.compile(
    r"(?<![\w.])\$?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(%|percent|trillion|billion|million|"
    r"thousand|bn|mn|tn|[bmk]\b)?",
    re.I,
)
_SCALE = {"trillion": 1e12, "tn": 1e12, "billion": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6,
          "mn": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3}
_IMPLIED_UNITS = (1.0, 1e3, 1e6, 1e9)  # tables are often "in thousands/millions"


@dataclass(frozen=True)
class Figure:
    value: float      # absolute value after applying an explicit scale word
    tolerance: float  # half a unit of the last stated digit, e.g. 391.0 billion -> 0.05e9
    explicit_scale: bool


def figures(text: str) -> list[Figure]:
    out = []
    for m in _NUM.finditer(text):
        whole, frac, unit = m.group(1), m.group(2) or "", (m.group(3) or "").lower()
        scale = _SCALE.get(unit, 1.0)
        decimals = len(frac) - 1 if frac else 0
        value = float(whole.replace(",", "") + frac) * scale
        out.append(Figure(value, 0.5 * 10 ** -decimals * scale, unit in _SCALE))
    return out


def _is_trivial(f: Figure) -> bool:
    # Single-digit counts ("three segments", "Item 7") are too ambiguous to check.
    return not f.explicit_scale and f.value < 10 and f.value == int(f.value)


def numbers_supported(claim: str, source_text: str) -> bool:
    src = figures(source_text)
    for f in figures(claim):
        if _is_trivial(f):
            continue
        ok = any(
            abs(f.value - s.value * unit) <= f.tolerance + 1e-9
            for s in src
            for unit in ((1.0,) if s.explicit_scale else _IMPLIED_UNITS)
        )
        if not ok:
            return False
    return True


@dataclass
class Removed:
    text: str
    reason: str


def verify(llm: LLMClient | None, draft: Draft, chunks: list[ChunkRecord]
           ) -> tuple[list[Unit], list[Removed], str]:
    """Return (kept units, removed claims, llm_check status)."""
    kept: list[Unit] = []
    removed: list[Removed] = []
    n = len(chunks)
    for u in draft.units:
        valid = sorted({s for s in u.sources if 1 <= s <= n})
        if not valid:
            removed.append(Removed(u.text, "no valid citation"))
            continue
        u.sources = valid
        cited = "\n".join(chunks[s - 1].text for s in valid)
        if not numbers_supported(u.text, cited):
            removed.append(Removed(u.text, "figure not found in cited sources"))
            continue
        kept.append(u)

    if llm is None or not kept:
        return kept, removed, "off" if llm is None else "skipped"

    used = sorted({s for u in kept for s in u.sources})
    src = "\n\n".join(f"[{s}] {chunks[s - 1].text}" for s in used)
    claims = "\n".join(f"{i}. {u.text} (cites {u.sources})" for i, u in enumerate(kept, 1))
    try:
        data = parse_json(llm.chat(
            [{"role": "system", "content": VERIFY_SYSTEM},
             {"role": "user", "content": f"<sources>\n{src}\n</sources>\n\nClaims:\n{claims}"}],
            json_mode=True, purpose="verify",
        ))
        verdicts = {int(v["id"]): (str(v.get("verdict", "")), str(v.get("reason", "")))
                    for v in data.get("verdicts", []) if isinstance(v, dict) and "id" in v}
    except (LLMError, ValueError, KeyError, TypeError) as e:
        log.warning("LLM verification failed (%s); keeping deterministic checks", type(e).__name__)
        return kept, removed, "failed"

    final = []
    for i, u in enumerate(kept, 1):
        verdict, reason = verdicts.get(i, ("supported", ""))  # missing verdict: keep (lenient)
        if verdict in ("unsupported", "contradicted"):
            removed.append(Removed(u.text, f"{verdict}: {reason}".strip(": ")))
        else:
            final.append(u)
    return final, removed, "on"

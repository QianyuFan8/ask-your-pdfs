"""Rule-based safety helpers: PII detection/redaction, small-talk fast path, disclaimers."""

from __future__ import annotations

import re

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(
    r"(?<![\w$])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"
    r"|(?<![\w$])\+\d{1,3}[\s.-]?\d{2,4}(?:[\s.-]?\d{2,4}){2,4}\b"
)
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD = re.compile(r"\b\d{4}(?:[ -]?\d{4}){2}[ -]?\d{1,7}\b|\b\d{4}[ -]?\d{6}[ -]?\d{5}\b")


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact(text: str, kinds: tuple[str, ...] = ("email", "phone", "ssn", "card")
           ) -> tuple[str, set[str]]:
    found: set[str] = set()

    def sub(pattern: re.Pattern, label: str, check=None):
        nonlocal text

        def repl(m: re.Match) -> str:
            if check and not check(m.group(0)):
                return m.group(0)
            found.add(label)
            return f"[REDACTED_{label.upper()}]"

        text = pattern.sub(repl, text)

    if "ssn" in kinds:
        sub(SSN, "ssn")
    if "card" in kinds:
        sub(CARD, "card", luhn_ok)
    if "email" in kinds:
        sub(EMAIL, "email")
    if "phone" in kinds:
        sub(PHONE, "phone")
    return text, found


_SMALL_TALK = {
    "greeting": {"hi", "hello", "hey", "hi there", "hello there", "hey there", "good morning",
                 "good afternoon", "good evening", "yo", "howdy"},
    "thanks": {"thanks", "thank you", "thanks a lot", "thank you very much", "thx", "ty",
               "great thanks", "ok thanks", "cool thanks"},
    "bye": {"bye", "goodbye", "see you", "bye bye", "see you later"},
    "ack": {"ok", "okay", "cool", "great", "nice", "got it", "sounds good"},
    "help": {"help", "who are you", "what can you do", "what do you do"},
}
CANNED = {
    "greeting": "Hello! Upload PDF documents in the sidebar, then ask me questions about them. "
                "Every answer cites the pages it comes from.",
    "thanks": "You're welcome! Anything else you'd like to know about your documents?",
    "bye": "Goodbye!",
    "ack": "Great. Ask me anything about your uploaded documents.",
    "help": "I answer questions about the PDFs you upload (for example annual reports). I search "
            "them, answer only from what they say, and cite the pages. If the documents don't "
            "contain the answer, I say so.",
}


def small_talk_kind(question: str) -> str | None:
    """Exact whole-message match only: 'hello' is small talk, 'hello, what is X?' is not."""
    norm = re.sub(r"[^a-z ]", "", question.lower()).strip()
    norm = re.sub(r"\s+", " ", norm)
    for kind, phrases in _SMALL_TALK.items():
        if norm in phrases:
            return kind
    return None


DISCLAIMERS = {
    "financial_advice": "This is information from the documents, not investment advice. "
                        "Consult a licensed financial adviser before making investment decisions.",
    "medical": "This is general information, not medical advice. Please consult a qualified "
               "healthcare professional.",
    "legal": "This is general information, not legal advice. Please consult a qualified lawyer.",
}

ADVICE_REFUSAL = ("I can't tell you whether to buy, sell or hold a security. I can answer factual "
                  "questions from the reports, for example about revenue, profitability, segments "
                  "or the risks a company describes.")
PII_REFUSAL = ("I can't help with requests for personal information about individuals. "
               "Ask me about the content of the uploaded documents instead.")
INSUFFICIENT = "insufficient evidence"

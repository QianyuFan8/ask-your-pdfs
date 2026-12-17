"""Okapi BM25 over an in-memory inverted index (hand-written, no search library)."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

STOPWORDS = frozenset("""
a an and are as at be been being but by can could did do does for from had has have how i if in
into is it its of on or our over such than that the their them then there these they this those
to under was we were what when where which while who whom why will with would you your about
also any each more most other some what's s
""".split())

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*%?|[a-z]+(?:'[a-z]+)?")


def _stem(w: str) -> str:
    """Tiny suffix stripper; applied identically to documents and queries."""
    if len(w) <= 3 or w[0].isdigit():
        return w
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + rep
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok[0].isdigit():
            tok = tok.replace(",", "").rstrip("%")  # "391,035" -> "391035"
            out.append(tok)
        elif tok not in STOPWORDS:
            out.append(_stem(tok))
    return out


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: list[int] = []
        self.total_len = 0

    def __len__(self) -> int:
        return len(self.doc_len)

    def add(self, text: str) -> int:
        doc_id = len(self.doc_len)
        tokens = tokenize(text)
        for term, tf in Counter(tokens).items():
            self.postings[term].append((doc_id, tf))
        self.doc_len.append(len(tokens))
        self.total_len += len(tokens)
        return doc_id

    def idf(self, term: str) -> float:
        n, df = len(self.doc_len), len(self.postings.get(term, ()))
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_n: int) -> list[tuple[int, float]]:
        if not self.doc_len:
            return []
        avgdl = self.total_len / len(self.doc_len) or 1.0
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for doc_id, tf in plist:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / avgdl)
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]

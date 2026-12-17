"""Structure-aware, recursive chunking.

1. Headings (bold or larger lines; numbered "Part II" / "Item 7." / "Note 3" lines as top level)
   start a new section.
2. Inside a section, lines are joined into paragraphs (vertical gaps), paragraphs into sentences,
   and sentences are packed greedily up to ~chunk_target_tokens, never crossing a section.
3. Consecutive chunks share one sentence of overlap so a fact on a boundary is not cut in half.
4. Tables become their own chunks (Markdown, with caption/unit line); large tables are split by
   rows with the header repeated in every piece.
Token counts are estimated as len(text) / 4, which is close enough for sizing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingestion.extract import ExtractedDoc, Line, TableBlock


@dataclass
class Chunk:
    text: str
    section: str
    page_start: int
    page_end: int
    kind: str  # "text" | "table"


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


_STRUCT_HEADING = re.compile(
    r"^(part\s+[ivx]+\s*$|item\s+\d{1,2}[a-z]?\s*[.:]|note\s+\d{1,2}\s*[.:\u2013\u2014-])", re.I
)
_TOC_ENTRY = re.compile(r"\s\d{1,3}$")  # "Item 7. Management's Discussion ... 23"


def heading_level(line: Line, body_size: float) -> int:
    """1 = numbered structural heading (Part/Item/Note), 2 = other heading, 0 = body text.

    Documents without such numbering get level-2 sections from bold or larger lines. Real
    headings are set in bold, while tables of contents and cross-references ("see Note 14 ...")
    use the same words in regular weight, so weight matters.
    """
    text = line.text
    if len(text) < 3 or len(text) > 120 or not re.search(r"[A-Za-z]", text):
        return 0
    large = body_size > 0 and line.size >= body_size * 1.2
    if _STRUCT_HEADING.match(text) and (line.bold or large) and not _TOC_ENTRY.search(text):
        return 1
    sentence_like = text.endswith((".", ",", ";", ":")) or len(text.split()) > 12
    if (line.bold or large) and not sentence_like:
        return 2
    return 0


def is_heading(line: Line, body_size: float) -> bool:
    return heading_level(line, body_size) > 0


# Abbreviations that end with a period but do not end a sentence.
_ABBREV = {
    "inc", "corp", "co", "ltd", "llc", "no", "nos", "u.s", "e.g", "i.e", "etc", "vs", "mr",
    "mrs", "ms", "dr", "st", "fig", "approx", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec", "sec", "u.k", "a.m", "p.m",
}
_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9$])")


def split_sentences(text: str) -> list[str]:
    parts = _SENT_SPLIT.split(text)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if out:
            last_word = out[-1].rsplit(" ", 1)[-1].rstrip(".").lower()
            if last_word in _ABBREV or re.fullmatch(r"[a-z]", last_word):
                out[-1] = f"{out[-1]} {p}"
                continue
        out.append(p)
    return out


def _split_long(sentence: str, max_tokens: int) -> list[str]:
    """Last-resort split by words for run-on 'sentences' (lists, legal text)."""
    words, pieces, cur = sentence.split(), [], []
    for w in words:
        cur.append(w)
        if est_tokens(" ".join(cur)) >= max_tokens:
            pieces.append(" ".join(cur))
            cur = []
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _join_lines(lines: list[str]) -> str:
    text = ""
    for ln in lines:
        if text.endswith("-") and ln[:1].islower():
            text = text[:-1] + ln  # de-hyphenate words broken across lines
        else:
            text = f"{text} {ln}" if text else ln
    return text


def table_to_markdown(rows: list[list[str]]) -> str:
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def table_chunks(table: TableBlock, section: str, page: int, max_rows: int) -> list[Chunk]:
    header, body = table.markdown_rows[0], table.markdown_rows[1:]
    out = []
    for i in range(0, max(len(body), 1), max_rows):
        md = table_to_markdown([header] + body[i : i + max_rows])
        text = f"{table.caption}\n{md}" if table.caption else md
        out.append(Chunk(text=text, section=section, page_start=page, page_end=page, kind="table"))
    return out


@dataclass
class _Sentence:
    text: str
    page: int
    row: bool = False  # a line of a statement/table that was not detected as a table


_TRAILING_FIGURES = re.compile(r"(?:\s+(?:\$\s?)?\(?-?\d[\d,]*(?:\.\d+)?\)?%?|\s+[—–-]){2,}\s*$")


def is_figure_row(line: str) -> bool:
    """'Total net sales 574,785 637,959 716,924': a row of a borderless table.

    A row ends with at least two figures (or dashes for empty cells); prose that merely
    mentions "fiscal 2024 and 2023" does not.
    """
    return len(line) < 160 and bool(_TRAILING_FIGURES.search(" " + line))


class _Packer:
    def __init__(self, target: int, max_tokens: int):
        self.target, self.max = target, max_tokens
        self.buf: list[_Sentence] = []
        self.chunks: list[Chunk] = []

    def add(self, s: _Sentence, section: str) -> None:
        pieces = [s.text] if est_tokens(s.text) <= self.max else _split_long(s.text, self.target)
        for piece in pieces:
            cur = sum(est_tokens(x.text) for x in self.buf)
            if self.buf and cur + est_tokens(piece) > self.target:
                self.flush(section, overlap=True)
            self.buf.append(_Sentence(piece, s.page, s.row))

    def flush(self, section: str, overlap: bool = False) -> None:
        if not self.buf:
            return
        text = self.buf[0].text
        for prev, cur in zip(self.buf, self.buf[1:], strict=False):
            text += ("\n" if prev.row or cur.row else " ") + cur.text
        self.chunks.append(Chunk(
            text=text, section=section,
            page_start=self.buf[0].page, page_end=self.buf[-1].page, kind="text",
        ))
        last = self.buf[-1]
        # Carry one sentence of overlap, unless it alone is already a big chunk.
        self.buf = [last] if overlap and est_tokens(last.text) < self.target // 2 else []


def chunk_document(doc: ExtractedDoc, target: int, max_tokens: int, table_max_rows: int
                   ) -> list[Chunk]:
    top, sub = "", ""
    just_headed = False
    section = ""
    packer = _Packer(target, max_tokens)
    table_out: list[Chunk] = []
    para: list[str] = []
    para_page = 1

    def end_paragraph() -> None:
        nonlocal para
        if para:
            rows = sum(is_figure_row(ln) for ln in para)
            if rows >= 2 and rows >= len(para) / 2:
                # A statement printed without ruling lines: keep one row per line.
                for ln in para:
                    packer.add(_Sentence(ln, para_page, row=True), section)
            else:
                for sent in split_sentences(_join_lines(para)):
                    packer.add(_Sentence(sent, para_page), section)
        para = []

    for page in doc.pages:
        prev: Line | None = None
        for line in page.lines:
            level = heading_level(line, doc.body_font_size)
            if level:
                end_paragraph()
                packer.flush(section)
                if level == 1:
                    top, sub = line.text[:120], ""
                elif sub and just_headed:
                    # Consecutive bold lines ("CONSOLIDATED STATEMENTS OF OPERATIONS" then
                    # "(in millions)") form one heading.
                    sub = f"{sub} {line.text}"[:120]
                else:
                    sub = line.text[:80]
                just_headed = True
                section = f"{top} > {sub}" if top and sub else (top or sub)
                prev = None
                continue
            just_headed = False
            gap = line.top - prev.bottom if prev else 0.0
            if prev is None or gap > max(line.size, 1.0) * 0.8:
                end_paragraph()
                para_page = page.number
            para.append(line.text)
            prev = line
        end_paragraph()  # paragraphs rarely span pages in reports; keeps page numbers exact
        for t in page.tables:
            table_out.extend(table_chunks(t, section, page.number, table_max_rows))
    packer.flush(section)
    # Drop fragments too small to be useful on their own (e.g. a stray "Continued").
    chunks = [c for c in packer.chunks + table_out if est_tokens(c.text) >= 8 or c.kind == "table"]
    return chunks

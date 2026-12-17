"""PDF -> pages of text lines (with font size) and tables, using pdfplumber.

Design notes
- Tables are detected first. Their cell text is removed from the body text (so it is not indexed
  twice) and serialized to Markdown together with the 1-2 caption lines above them, which in
  annual reports usually carry the unit, e.g. "(In millions, except per share amounts)".
- Body lines keep their average font size so the chunker can detect headings.
- Repeated headers/footers and bare page numbers are removed after all pages are read.
"""

from __future__ import annotations

import io
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

import pdfplumber


class ExtractionError(ValueError):
    pass


@dataclass
class Line:
    text: str
    size: float
    top: float
    bottom: float
    bold: bool = False


@dataclass
class TableBlock:
    markdown_rows: list[list[str]]  # first row is the header
    caption: str
    top: float


@dataclass
class Page:
    number: int  # 1-based
    lines: list[Line] = field(default_factory=list)
    tables: list[TableBlock] = field(default_factory=list)


@dataclass
class ExtractedDoc:
    pages: list[Page]
    body_font_size: float
    empty_pages: list[int]

    @property
    def has_text(self) -> bool:
        return any(p.lines or p.tables for p in self.pages)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")  # soft hyphen
    return re.sub(r"[ \t]+", " ", text).strip()


def _clean_cell(cell: str | None) -> str:
    return normalize((cell or "").replace("\n", " ")).replace("|", "/")


def _merge_symbol_cells(row: list[str]) -> list[str]:
    """Financial tables often put "$" and "%" in cells of their own: glue them to the number."""
    row = list(row)
    for j, cell in enumerate(row):
        if cell in ("%", ")%", "%)"):
            k = next((i for i in range(j - 1, -1, -1) if row[i]), None)
            if k is not None:
                row[k], row[j] = row[k] + cell, ""
        elif cell == "$":
            k = next((i for i in range(j + 1, len(row)) if row[i]), None)
            if k is not None:
                row[k], row[j] = "$" + row[k], ""
    return row


def _table_rows(raw: list[list[str | None]]) -> list[list[str]]:
    rows = [_merge_symbol_cells([_clean_cell(c) for c in row]) for row in raw]
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep = [j for j in range(width) if any(r[j] for r in rows)]
    return [[r[j] for j in keep] for r in rows]


_BOLD = re.compile(r"bold|black|heavy|semibold|demi", re.I)


def _is_bold(fontname: str) -> bool:
    return bool(_BOLD.search(fontname.split("+")[-1]))


def _join_caption(lines: list[str]) -> str:
    """Join caption lines; prose wraps with spaces, header/figure lines stay on their own line."""
    text = ""
    for ln in lines:
        if not text:
            text = ln
        elif text.endswith("-") and ln[:1].islower():
            text = text[:-1] + ln
        elif text.endswith(":") or re.search(r"\d\)?%?$", text) or re.search(r"\d\)?%?$", ln):
            text = f"{text}\n{ln}"
        else:
            text = f"{text} {ln}"
    return text


def _inside(obj: dict, bbox: tuple[float, float, float, float]) -> bool:
    x0, top, x1, bottom = bbox
    cx = (obj["x0"] + obj["x1"]) / 2
    cy = (obj["top"] + obj["bottom"]) / 2
    return x0 <= cx <= x1 and top <= cy <= bottom


def _extract_page(page, number: int) -> Page:
    out = Page(number=number)
    tables = []
    for t in page.find_tables():
        rows = _table_rows(t.extract())
        # A "table" with one row or one column is usually a layout artefact: keep it as text.
        if len(rows) >= 2 and len(rows[0]) >= 2:
            tables.append((t.bbox, rows))

    bboxes = [b for b, _ in tables]
    body = page.filter(lambda o: not any(_inside(o, b) for b in bboxes)) if bboxes else page

    # x_tolerance 1.5 (default 3) keeps tightly kerned display fonts from gluing words together.
    for ln in body.extract_text_lines(keep_blank_chars=False, x_tolerance=1.5):
        text = normalize(ln["text"])
        if not text:
            continue
        chars = [c for c in ln.get("chars", []) if not c["text"].isspace()]
        sizes = [c["size"] for c in chars if c.get("size")]
        bold = sum(_is_bold(c.get("fontname", "")) for c in chars) > 0.6 * max(len(chars), 1)
        out.lines.append(
            Line(text=text, size=statistics.fmean(sizes) if sizes else 0.0,
                 top=ln["top"], bottom=ln["bottom"], bold=bold)
        )

    # Attach the lines right above each table to it: its title, unit line ("(In millions)"),
    # header rows that the detector missed, and a sentence introducing it ("The following table
    # shows net sales by segment (dollars in millions):"). We walk upwards over closely spaced
    # lines and stop at the end of the previous paragraph (a line ending with a full stop).
    used: set[int] = set()
    for bbox, rows in tables:
        edge = bbox[1]
        above = sorted((i for i, ln in enumerate(out.lines) if ln.bottom <= edge + 1),
                       key=lambda i: -out.lines[i].bottom)
        picked: list[int] = []
        for i in above[:5]:
            ln = out.lines[i]
            if i in used or edge - ln.bottom > 30 or len(ln.text) > 200:
                break
            if ln.text.endswith(".") and not ln.text.endswith(")."):
                break
            picked.append(i)
            edge = ln.top
        used.update(picked)
        caption = _join_caption([out.lines[i].text for i in reversed(picked)])
        out.tables.append(TableBlock(markdown_rows=rows, caption=caption, top=bbox[1]))
    out.lines = [ln for i, ln in enumerate(out.lines) if i not in used]
    return out


_PAGE_NUM = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$|^[ivxlc]{1,6}$", re.I)


def _signature(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower())


def _strip_headers_footers(pages: list[Page]) -> None:
    """Drop lines that repeat at the top/bottom of most pages, plus bare page numbers."""
    if len(pages) >= 4:
        counts: Counter[str] = Counter()
        for p in pages:
            edge = p.lines[:2] + p.lines[-2:]
            counts.update({_signature(ln.text) for ln in edge})
        repeated = {s for s, c in counts.items() if c >= max(3, len(pages) // 2)}
    else:
        repeated = set()
    for p in pages:
        n = len(p.lines)
        p.lines = [
            ln for i, ln in enumerate(p.lines)
            if not _PAGE_NUM.match(ln.text)
            and not ((i < 2 or i >= n - 2) and _signature(ln.text) in repeated)
        ]


def extract_pdf(data: bytes, max_pages: int) -> ExtractedDoc:
    try:
        pdf = pdfplumber.open(io.BytesIO(data))
    except Exception as e:  # encrypted, corrupt, not really a PDF
        raise ExtractionError(f"cannot open PDF ({type(e).__name__})") from e
    with pdf:
        if len(pdf.pages) == 0:
            raise ExtractionError("PDF has no pages")
        if len(pdf.pages) > max_pages:
            raise ExtractionError(f"PDF has {len(pdf.pages)} pages (limit {max_pages})")
        try:
            pages = [_extract_page(p, i + 1) for i, p in enumerate(pdf.pages)]
        except Exception as e:
            raise ExtractionError(f"failed to parse PDF ({type(e).__name__})") from e

    _strip_headers_footers(pages)
    sizes = [ln.size for p in pages for ln in p.lines if ln.size]
    body = statistics.median(sizes) if sizes else 0.0
    empty = [p.number for p in pages if not p.lines and not p.tables]
    return ExtractedDoc(pages=pages, body_font_size=body, empty_pages=empty)

import pytest

from app.config import Settings
from app.ingestion.chunker import chunk_document, est_tokens, split_sentences
from app.ingestion.extract import ExtractionError, extract_pdf
from app.ingestion.validate import UploadRejected, safe_filename, validate_pdf_bytes
from tests.pdf_factory import make_blank_pdf, make_report_pdf

S = Settings(_env_file=None)


def test_validate_rejects_non_pdf_and_oversize():
    with pytest.raises(UploadRejected):
        validate_pdf_bytes("a.txt", b"%PDF-1.7", S)
    with pytest.raises(UploadRejected):
        validate_pdf_bytes("a.pdf", b"<html>not a pdf</html>", S)
    with pytest.raises(UploadRejected):
        validate_pdf_bytes("a.pdf", b"", S)
    small = Settings(_env_file=None, max_file_mb=0)
    with pytest.raises(UploadRejected):
        validate_pdf_bytes("a.pdf", b"%PDF-1.7 data", small)


def test_validate_returns_stable_hash():
    data = make_report_pdf(pages=1)
    assert validate_pdf_bytes("a.pdf", data, S) == validate_pdf_bytes("b.PDF", data, S)


def test_safe_filename_strips_paths():
    assert safe_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert "/" not in safe_filename("C:\\x\\..\\y<script>.pdf")


def test_garbage_pdf_is_rejected():
    with pytest.raises(ExtractionError):
        extract_pdf(b"%PDF-1.7\nthis is not really a pdf", max_pages=10)


def test_page_limit():
    with pytest.raises(ExtractionError):
        extract_pdf(make_report_pdf(pages=3), max_pages=2)


def test_blank_pdf_has_no_text():
    doc = extract_pdf(make_blank_pdf(), max_pages=10)
    assert not doc.has_text and doc.empty_pages == [1]


def test_extraction_tables_headers_and_footers():
    doc = extract_pdf(make_report_pdf(pages=4), max_pages=10)
    all_text = " ".join(ln.text for p in doc.pages for ln in p.lines)
    # Repeated running header and page numbers are removed
    assert "Acme Corp | 2024 Form 10-K" not in all_text
    # The table is extracted once, with its unit caption, and its cells are not in body text
    page2 = doc.pages[1]
    assert len(page2.tables) == 1
    t = page2.tables[0]
    assert t.markdown_rows[0] == ["Segment", "2024", "2023"]
    assert t.caption == "(In millions)"
    assert "391,035" not in all_text


def test_chunks_follow_sections_and_keep_pages():
    doc = extract_pdf(make_report_pdf(pages=4), max_pages=10)
    chunks = chunk_document(doc, target=120, max_tokens=200, table_max_rows=40)
    text_chunks = [c for c in chunks if c.kind == "text"]
    assert {c.section for c in text_chunks} >= {"Item 1. Business", "Item 4. Legal Proceedings"}
    for c in text_chunks:
        assert c.page_start == c.page_end  # one section per page in this fixture
        assert c.section.startswith(f"Item {c.page_start}.")
        assert est_tokens(c.text) <= 200
    table = [c for c in chunks if c.kind == "table"]
    assert len(table) == 1 and "| Total | 391,035 | 383,285 |" in table[0].text
    assert table[0].section == "Item 2. Risk Factors" and table[0].page_start == 2


def test_sentence_split_respects_abbreviations():
    s = split_sentences("Apple Inc. reported results. Revenue rose 2%. See Note 3 in the U.S. filing.")
    assert s == ["Apple Inc. reported results.", "Revenue rose 2%.", "See Note 3 in the U.S. filing."]


def test_large_tables_are_split_with_header_repeated():
    from app.ingestion.chunker import table_chunks
    from app.ingestion.extract import TableBlock

    rows = [["Name", "Value"]] + [[f"r{i}", str(i)] for i in range(95)]
    chunks = table_chunks(TableBlock(rows, "(In millions)", 0), "Item 8", 5, max_rows=40)
    assert len(chunks) == 3
    assert all(c.text.startswith("(In millions)\n| Name | Value |") for c in chunks)


def test_borderless_statement_rows_stay_on_their_own_lines():
    from app.ingestion.chunker import chunk_document
    from app.ingestion.extract import ExtractedDoc, Line, Page

    rows = ["(in millions)", "Year Ended December 31, 2024 2025",
            "Net product sales $ 272,311 $ 296,266", "Net service sales 365,648 420,658",
            "Total net sales 637,959 716,924"]
    page = Page(1, [Line(t, 10, 100 + 12 * i, 110 + 12 * i) for i, t in enumerate(rows)])
    chunks = chunk_document(ExtractedDoc([page], 10, []), 300, 500, 40)
    assert chunks[0].text.splitlines() == rows

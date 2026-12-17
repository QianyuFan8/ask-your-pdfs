from app.generation.generate import Draft, Unit, parse_draft
from app.generation.verify import numbers_supported, verify
from app.pipeline import _renumber
from app.query.guard import luhn_ok, redact, small_talk_kind
from app.store import ChunkRecord
from tests.fakes import FakeLLM


def test_small_talk_requires_exact_match():
    assert small_talk_kind("Hello!") == "greeting"
    assert small_talk_kind("  thank you  ") == "thanks"
    assert small_talk_kind("Hello, what was Apple's revenue?") is None
    assert small_talk_kind("hi, list the risk factors") is None


def test_redaction():
    text, found = redact("Mail jane.doe@example.com or call (617) 555-0134, SSN 123-45-6789, "
                         "card 4111 1111 1111 1111")
    assert found == {"email", "phone", "ssn", "card"}
    assert "jane.doe" not in text and "6789" not in text and "4111" not in text


def test_redaction_leaves_financial_figures_alone():
    text = "Net sales were $391,035 million in 2024 and 383,285 in 2023 (2023-2024)."
    assert redact(text) == (text, set())
    assert not luhn_ok("1234 5678 9012 3456")


def test_output_metadata_redacts_sensitive_figures():
    chunks = [ChunkRecord(1, "d", "a.pdf", "Item 7", 3, 3, "text",
                          "The card 4111 1111 1111 1111 appears here.")]
    _, citations = _renumber([Unit("A claim", [1])], chunks)
    assert "4111 1111" not in citations[0]["snippet"]


def test_numbers_must_match_cited_source():
    src = "(In millions) Total net sales | 391,035 | 383,285. Returns are accepted within 30 days."
    assert numbers_supported("Net sales were $391.0 billion", src)
    assert numbers_supported("Returns are accepted within 30 days", src)
    assert not numbers_supported("Returns are accepted within 60 days", src)
    assert not numbers_supported("Net sales were $395 billion", src)


def _chunks():
    return [ChunkRecord(1, "d", "a.pdf", "Item 7", 3, 3, "text", "The return window is 30 days."),
            ChunkRecord(2, "d", "a.pdf", "Item 8", 9, 9, "text", "Refunds take 5 business days.")]


def test_verify_removes_bad_citations_figures_and_llm_rejections():
    draft = Draft("text", [
        Unit("The return window is 30 days.", [1]),
        Unit("Refunds take 24 hours.", [99]),               # citation does not exist
        Unit("Refunds take 15 business days.", [2]),         # figure not in source
        Unit("Refunds are processed by the bank.", [2]),     # LLM: unsupported
    ])
    llm = FakeLLM({"verify": {"verdicts": [{"id": 1, "verdict": "supported"},
                                           {"id": 2, "verdict": "unsupported", "reason": "x"}]}})
    kept, removed, status = verify(llm, draft, _chunks())
    assert [u.text for u in kept] == ["The return window is 30 days."]
    assert [r.reason.split(":")[0] for r in removed] == [
        "no valid citation", "figure not found in cited sources", "unsupported"]
    assert status == "on"


def test_parse_table_requires_per_row_sources_shape():
    d = parse_draft("table", {"columns": ["Policy", "Limit"], "rows": [
        {"cells": ["Return", "30 days"], "sources": [1]},
        {"cells": ["broken row"], "sources": [2]}]})
    assert len(d.units) == 1 and d.units[0].cells == ["Return", "30 days"]
    assert parse_draft("text", {"insufficient_evidence": True}).insufficient


def test_table_source_column_is_read_as_citations():
    d = parse_draft("table", {"columns": ["Company", "Revenue", "Source"], "rows": [
        {"cells": ["Amazon", "$716,924", "[3]"], "sources": []},
        {"cells": ["Apple", "$478,834", "2"], "sources": [1]}]})
    assert d.columns == ["Company", "Revenue"]
    assert [(u.cells, u.sources) for u in d.units] == [
        (["Amazon", "$716,924"], [3]), (["Apple", "$478,834"], [1, 2])]

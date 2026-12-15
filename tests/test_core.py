"""Unit tests for the pure logic. No Databricks, no network."""

from __future__ import annotations

from lakehouse_rag import grounding
from lakehouse_rag.answer import answer_question
from lakehouse_rag.chunking import chunk_filing, chunk_text, split_items
from lakehouse_rag.edgar import html_to_text, latest_10k
from lakehouse_rag.extraction import parse_extraction
from lakehouse_rag.retrieval import number_sources, resolve_companies

FILING_TEXT = """
Table of Contents
Item 1. Business 3
Item 1A. Risk Factors 10
Item 7. Management's Discussion and Analysis 30
PART I
Item 1. Business
The Company designs, manufactures and markets smartphones and personal computers.
The Company had approximately 164,000 full-time equivalent employees.
Item 1A. Risk Factors
The Company's operations are subject to global economic conditions.
Item 7. Management's Discussion and Analysis
Total net sales were $391,035 million in 2024.
"""


# --- EDGAR ------------------------------------------------------------------------------------


def test_latest_10k_skips_other_forms_and_amendments():
    submissions = {
        "filings": {
            "recent": {
                "form": ["8-K", "10-K/A", "10-K", "10-K"],
                "accessionNumber": ["a", "b", "0000320193-24-000123", "old"],
                "filingDate": ["2024-12-01", "2024-11-15", "2024-11-01", "2023-11-03"],
                "reportDate": ["", "", "2024-09-28", "2023-09-30"],
                "primaryDocument": ["x.htm", "y.htm", "aapl-20240928.htm", "old.htm"],
            }
        }
    }
    filing = latest_10k(submissions, 320193)
    assert filing.report_date == "2024-09-28"
    assert filing.url == "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm"


def test_latest_10k_none_when_absent():
    assert latest_10k({"filings": {"recent": {"form": ["8-K"]}}}, 1) is None


def test_html_to_text_drops_scripts_and_xbrl_header():
    markup = (
        "<html><head><title>t</title></head><body><ix:header>hidden</ix:header>"
        "<script>var x=1</script><p>Item&nbsp;1.</p><div>Business  text</div></body></html>"
    )
    assert html_to_text(markup) == "Item 1.\nBusiness text"


# --- Chunking ---------------------------------------------------------------------------------


def test_split_items_skips_table_of_contents():
    items = split_items(FILING_TEXT)
    assert set(items) == {"1", "1A", "7"}
    assert "164,000" in items["1"]
    assert "$391,035 million" in items["7"]


def test_split_items_merges_running_page_headers():
    # Some filers repeat the Item as a header on every page; the section must not be cut there.
    text = (
        "Item 7. MD&A\n1\n"  # table of contents
        "ITEM 7. MANAGEMENT'S DISCUSSION\nRevenue grew 15%.\n41\n"
        "Item 7\nCloud revenue was $168.9 billion.\n42\n"
        "Item 7\nOperating income increased.\n43\n"
        "ITEM 8. FINANCIAL STATEMENTS\nBalance sheet."
    )
    items = split_items(text)
    assert "Revenue grew 15%" in items["7"] and "$168.9 billion" in items["7"]
    assert "Operating income increased" in items["7"]
    assert "Item 7\n" not in items["7"]


def test_chunk_text_respects_max_and_keeps_everything():
    text = "\n".join(f"Paragraph {i} " + "word " * 40 for i in range(30))
    chunks = chunk_text(text, max_chars=500, overlap=50)
    assert all(len(c) <= 500 for c in chunks)
    assert "Paragraph 29" in chunks[-1]


def test_chunk_text_splits_a_single_long_paragraph():
    chunks = chunk_text("This is a sentence. " * 200, max_chars=300, overlap=0)
    assert len(chunks) > 5 and all(len(c) <= 300 for c in chunks)


def test_chunk_ids_are_stable_and_labelled():
    chunks = chunk_filing("AAPL", "2024", FILING_TEXT)
    assert chunks[0].chunk_id == "AAPL-2024-1-000"
    assert {c.item_title for c in chunks} >= {"Business", "Risk Factors"}


# --- Extraction -------------------------------------------------------------------------------


def test_parse_extraction_validates_items_and_drops_nulls():
    raw = """```json
    {"company_name": {"value": "Apple Inc.", "item": "Item 1", "quote": "Apple Inc."},
     "total_revenue": {"value": "$391,035 million", "item": "7", "quote": "Total net sales were $391,035 million"},
     "net_income": null,
     "auditor": {"value": "Ernst & Young LLP", "item": "99", "quote": "EY"},
     "made_up_field": {"value": "x", "item": "1"}}
    ```"""
    facts = parse_extraction(raw, "AAPL", "2024", {"1", "1A", "7"})
    assert {f.field for f in facts} == {"company_name", "total_revenue"}  # Item 99 does not exist
    assert next(f for f in facts if f.field == "company_name").source_item == "1"


def test_parse_extraction_tolerates_garbage():
    assert parse_extraction("I could not do that.", "AAPL", "2024", {"1"}) == []


# --- Retrieval --------------------------------------------------------------------------------


def test_resolve_companies_by_name_alias_and_ticker():
    assert [c.ticker for c in resolve_companies("Compare Apple and MSFT revenue")] == ["AAPL", "MSFT"]
    assert [c.ticker for c in resolve_companies("What does Google spend on R&D?")] == ["GOOGL"]
    assert resolve_companies("what is metadata in a filing?") == []  # 'meta' only as a whole word


def test_number_sources_puts_facts_first():
    facts = [{"ticker": "AAPL", "fiscal_year": "2024", "field": "employees", "value": "164,000", "source_item": "1"}]
    chunks = [{"ticker": "AAPL", "fiscal_year": "2024", "item": "7", "item_title": "MD&A", "text": "Sales grew."}]
    sources = number_sources(facts, chunks)
    assert [s.sid for s in sources] == ["S1", "S2"] and sources[0].kind == "fact"


# --- Grounding --------------------------------------------------------------------------------


def _sources():
    facts = [
        {
            "ticker": "AAPL",
            "fiscal_year": "2024",
            "field": "total_revenue",
            "value": "$391,035 million",
            "source_item": "7",
        }
    ]
    return number_sources(facts, [])


def test_parse_citations_forms():
    assert grounding.parse_citations("x [S1, S3] y [S4][S5-S7]") == ["S1", "S3", "S4", "S5", "S6", "S7"]


def test_mechanical_check_catches_fabricated_citation_and_wrong_number():
    answer = (
        "Apple's total revenue was $391,035 million in fiscal 2024 [S1]. "
        "Apple's total revenue was $400,000 million in fiscal 2024 [S1]. "
        "Apple has 9 billion customers worldwide [S9]."
    )
    result = grounding.mechanical_check(answer, _sources())
    statuses = [s.status for s in result.sentences]
    assert statuses[0] == "unchecked"  # right number, and the fiscal year is the source's own
    assert statuses[1] == "unsupported" and "400000" in result.sentences[1].reason
    assert statuses[2] == "unsupported" and "not retrieved" in result.sentences[2].reason


def test_mechanical_check_leaves_supported_numbers_for_the_judge():
    result = grounding.mechanical_check("Apple reported total revenue of $391,035 million [S1].", _sources())
    assert result.sentences[0].status == "unchecked"


def test_uncited_claim_is_unsupported_but_disclaimer_is_not_a_claim():
    result = grounding.mechanical_check(
        "Apple is the largest company in the world.\nI could not find that in the filings.", _sources()
    )
    assert [s.status for s in result.sentences] == ["unsupported", "not_a_claim"]


def test_out_of_scope_reply_is_not_covered_even_with_citations():
    for reply in (
        "The provided sources do not mention Netflix's main risks [S1][S2].",
        "The filings I have don't cover Netflix.",
        "The filings you have do not cover it.",
        "The 10-K filings I have don't cover that.",
        "The numbered sources do not answer the question, as there is no mention of Netflix. [S1]",
    ):
        result = grounding.finalise(grounding.mechanical_check(reply, _sources()))
        assert result.verdict == "not_covered", reply


def test_table_header_is_skipped_and_short_cited_rows_are_claims():
    answer = "| Company | Total Revenue |\n| --- | --- |\n| Apple | $391,035 million [S1] |\n| Apple | $500,000 million [S1] |"
    result = grounding.mechanical_check(answer, _sources())
    assert [s.text for s in result.sentences] == [
        "| Apple | $391,035 million [S1] |",
        "| Apple | $500,000 million [S1] |",
    ]
    assert [s.status for s in result.sentences] == ["unchecked", "unsupported"]


def test_verdicts():
    result = grounding.mechanical_check("Apple reported total revenue of $391,035 million [S1].", _sources())
    assert grounding.apply_judgement(result, '{"0": "supported"}').verdict == "grounded"
    result = grounding.mechanical_check("Apple reported total revenue of $391,035 million [S1].", _sources())
    assert grounding.apply_judgement(result, '{"0": "unsupported"}').verdict == "withheld"
    result = grounding.mechanical_check("Apple reported total revenue of $391,035 million [S1].", _sources())
    assert grounding.apply_judgement(result, "not json").verdict == "not_verified"


# --- Pipeline ---------------------------------------------------------------------------------


def test_answer_question_end_to_end_with_fakes():
    facts = [
        {
            "ticker": "AAPL",
            "fiscal_year": "2024",
            "field": "total_revenue",
            "value": "$391,035 million",
            "source_item": "7",
        }
    ]
    calls = []

    def complete(messages):
        calls.append(messages)
        if len(calls) == 1:
            assert "[S1]" in messages[-1]["content"]
            return "Apple's total revenue was $391,035 million [S1]."
        return '{"0": "supported"}'

    answer = answer_question(
        "What was Apple's revenue?",
        fetch_facts=lambda tickers: facts if tickers == ["AAPL"] else [],
        search_chunks=lambda q, tickers, k: [],
        complete=complete,
    )
    assert answer.grounding.verdict == "grounded"
    assert [c.ticker for c in answer.companies] == ["AAPL"]
    assert len(calls) == 2

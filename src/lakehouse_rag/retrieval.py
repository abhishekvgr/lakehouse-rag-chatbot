"""Which companies a question is about, and the numbered sources the model may cite.

Two kinds of source go into the context: extracted facts (exact, short) and text chunks from
vector search (for anything the facts do not cover). Each gets an ID, [S1], [S2], ..., and the
model must cite those IDs. The grounding check later holds it to them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .companies import COMPANIES, Company


@dataclass(frozen=True)
class Source:
    sid: str
    kind: str  # "fact" or "chunk"
    ticker: str
    item: str
    label: str
    text: str
    url: str = ""
    fiscal_year: str = ""


def resolve_companies(question: str) -> list[Company]:
    """Companies named in the question, by ticker (as a whole upper-case word) or by name."""
    found: list[Company] = []
    lowered = question.lower()
    for company in COMPANIES:
        names = (company.name.lower().split(",")[0].replace(" inc.", "").strip(), *company.aliases)
        by_ticker = re.search(rf"\b{re.escape(company.ticker)}\b", question) is not None
        by_name = any(re.search(rf"(?<![\w&]){re.escape(n)}(?![\w&])", lowered) for n in names)
        if by_ticker or by_name:
            found.append(company)
    return found


def number_sources(facts: list[dict], chunks: list[dict]) -> list[Source]:
    """Facts first (they are the most exact), then chunks, numbered S1..Sn."""
    sources: list[Source] = []
    for row in facts:
        sources.append(
            Source(
                sid=f"S{len(sources) + 1}",
                kind="fact",
                ticker=row["ticker"],
                item=row["source_item"],
                label=f"{row['ticker']} FY{row['fiscal_year']} · {row['field']} (Item {row['source_item']})",
                text=f"{row['field']}: {row['value']}" + (f' — "{row["quote"]}"' if row.get("quote") else ""),
                url=row.get("url", ""),
                fiscal_year=str(row.get("fiscal_year", "")),
            )
        )
    for row in chunks:
        sources.append(
            Source(
                sid=f"S{len(sources) + 1}",
                kind="chunk",
                ticker=row["ticker"],
                item=row["item"],
                label=f"{row['ticker']} FY{row['fiscal_year']} · Item {row['item']} {row.get('item_title', '')}".strip(),
                text=row["text"],
                url=row.get("url", ""),
                fiscal_year=str(row.get("fiscal_year", "")),
            )
        )
    return sources


def format_context(sources: list[Source]) -> str:
    return "\n\n".join(f"[{s.sid}] {s.label}\n{s.text}" for s in sources)

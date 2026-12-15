"""Split a 10-K into its Items, then into chunks small enough to embed.

A 10-K repeats every Item heading at least twice: once in the table of contents, once where the
section starts. Taking the text between consecutive headings and keeping, for each Item, the
longest stretch picks the real section and drops the table of contents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ITEM_HEADING = re.compile(r"^\s*item\s+(\d{1,2}[a-c]?)\s*[.:\-—–]?\s*(.{0,120})$", re.IGNORECASE | re.MULTILINE)

ITEM_TITLES = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Common Equity",
    "6": "[Reserved]",
    "7": "Management's Discussion and Analysis",
    "7A": "Market Risk Disclosures",
    "8": "Financial Statements",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors and Executive Officers",
    "11": "Executive Compensation",
    "12": "Security Ownership",
    "13": "Certain Relationships",
    "14": "Principal Accountant Fees",
    "15": "Exhibits",
    "16": "Form 10-K Summary",
}


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    ticker: str
    fiscal_year: str
    item: str
    item_title: str
    seq: int
    text: str


PAGE_HEADER = re.compile(r"(?im)^[ \t]*item[ \t]+\d{1,2}[a-c]?(?:[ \t]*,[ \t]*\d{1,2}[a-c]?)*[ \t]*\n")
"""A bare running page header such as "Item 7" or "Item 2, 3, 4" on a line of its own."""


def split_items(text: str) -> dict[str, str]:
    """Map each Item number ('1', '1A', '7', ...) to the text of its section.

    Consecutive headings for the same Item are one section: some filers (Microsoft, for one)
    repeat "Item 7" at the top of every page, and those running headers are dropped. Each Item
    keeps its longest section, which skips the table of contents."""
    matches = [m for m in ITEM_HEADING.finditer(text) if m.group(1).upper() in ITEM_TITLES]
    runs: list[tuple[str, int, int]] = []  # (item, start, end)
    for i, match in enumerate(matches):
        item = match.group(1).upper()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        if runs and runs[-1][0] == item:
            runs[-1] = (item, runs[-1][1], end)
        else:
            runs.append((item, match.start(), end))

    best: dict[str, str] = {}
    for item, start, end in runs:
        body = PAGE_HEADER.sub("", text[start:end]).strip()
        if len(body) > len(best.get(item, "")):
            best[item] = body
    return best


def chunk_text(text: str, max_chars: int = 2000, overlap: int = 200) -> list[str]:
    """Pack paragraphs into chunks of at most max_chars, carrying a short overlap between chunks
    so a sentence cut at a boundary still has its context. A single paragraph longer than
    max_chars is split on sentence ends."""
    paragraphs: list[str] = []
    for para in (p.strip() for p in text.split("\n")):
        if not para:
            continue
        while len(para) > max_chars:
            cut = para.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            paragraphs.append(para[:cut].strip())
            para = para[cut:].strip()
        paragraphs.append(para)

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue
        chunks.append(current)
        tail = current[-overlap:] if overlap else ""
        current = f"{tail}\n{para}" if tail and len(tail) + len(para) < max_chars else para
    if current:
        chunks.append(current)
    return chunks


def chunk_filing(ticker: str, fiscal_year: str, text: str, **kwargs) -> list[Chunk]:
    """Every chunk of a filing, labelled with its Item so answers can cite the section."""
    out: list[Chunk] = []
    for item, body in split_items(text).items():
        for seq, piece in enumerate(chunk_text(body, **kwargs)):
            out.append(
                Chunk(
                    chunk_id=f"{ticker}-{fiscal_year}-{item}-{seq:03d}",
                    ticker=ticker,
                    fiscal_year=fiscal_year,
                    item=item,
                    item_title=ITEM_TITLES[item],
                    seq=seq,
                    text=piece,
                )
            )
    return out

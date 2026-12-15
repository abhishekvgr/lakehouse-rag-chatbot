"""The companies whose 10-K filings the project ingests.

Kept small on purpose: ten well-known filers are enough to show the pipeline and to write evals
whose answers anyone can check.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Company:
    ticker: str
    cik: int
    name: str
    aliases: tuple[str, ...] = ()


COMPANIES: tuple[Company, ...] = (
    Company("AAPL", 320193, "Apple Inc.", ("apple",)),
    Company("MSFT", 789019, "Microsoft Corporation", ("microsoft",)),
    Company("GOOGL", 1652044, "Alphabet Inc.", ("alphabet", "google")),
    Company("AMZN", 1018724, "Amazon.com, Inc.", ("amazon",)),
    Company("NVDA", 1045810, "NVIDIA Corporation", ("nvidia",)),
    Company("META", 1326801, "Meta Platforms, Inc.", ("meta", "facebook")),
    Company("TSLA", 1318605, "Tesla, Inc.", ("tesla",)),
    Company("JPM", 19617, "JPMorgan Chase & Co.", ("jpmorgan", "jp morgan", "chase")),
    Company("JNJ", 200406, "Johnson & Johnson", ("johnson & johnson", "j&j")),
    Company("WMT", 104169, "Walmart Inc.", ("walmart",)),
)

BY_TICKER = {c.ticker: c for c in COMPANIES}

"""SEC EDGAR: find a company's latest 10-K and turn its HTML into plain text.

EDGAR asks automated clients to send a User-Agent naming who they are (a name and a contact
email) and to stay under 10 requests a second. The User-Agent is configuration, never hardcoded:
set it in the ingest notebook's widget or the SEC_USER_AGENT environment variable.
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"


@dataclass(frozen=True)
class Filing:
    cik: int
    form: str
    accession: str
    filing_date: str
    report_date: str
    primary_document: str

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik=self.cik, accession=self.accession.replace("-", ""), document=self.primary_document
        )


def latest_10k(submissions: dict, cik: int) -> Filing | None:
    """The most recent original 10-K in an EDGAR submissions document (amendments skipped)."""
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    for i, form in enumerate(forms):  # EDGAR lists newest first
        if form == "10-K":
            return Filing(
                cik=cik,
                form=form,
                accession=recent["accessionNumber"][i],
                filing_date=recent["filingDate"][i],
                report_date=recent["reportDate"][i],
                primary_document=recent["primaryDocument"][i],
            )
    return None


class _TextExtractor(HTMLParser):
    """Collects visible text, with a line break at block-level tags. Skips scripts, styles and
    the hidden XBRL header that inline-XBRL filings carry."""

    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section"}
    SKIP = {"script", "style", "ix:header", "head", "title"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(markup: str) -> str:
    """Visible text of an HTML filing, one paragraph per line, whitespace normalised."""
    parser = _TextExtractor()
    parser.feed(markup)
    text = html.unescape("".join(parser.parts)).replace("\xa0", " ")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def _get(url: str, user_agent: str) -> bytes:
    if not user_agent or "@" not in user_agent:
        raise ValueError("SEC requires a User-Agent with a name and contact email, e.g. 'Jane Doe jane@example.com'")
    request = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept-Encoding": "identity"})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 (fixed SEC hosts)
        body = response.read()
    time.sleep(0.2)  # well under EDGAR's 10 requests a second
    return body


def fetch_latest_10k(cik: int, user_agent: str) -> tuple[Filing, str]:
    """Download a company's latest 10-K. Returns the filing and its plain text."""
    submissions = json.loads(_get(SUBMISSIONS_URL.format(cik=cik), user_agent))
    filing = latest_10k(submissions, cik)
    if filing is None:
        raise LookupError(f"No 10-K found for CIK {cik}")
    markup = _get(filing.url, user_agent).decode("utf-8", errors="replace")
    return filing, html_to_text(markup)

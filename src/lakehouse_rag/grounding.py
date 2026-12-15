"""The hallucination guardrail: check an answer, sentence by sentence, against its sources.

Two layers:
1. Mechanical checks that are certain. A citation to a source that was never retrieved is
   fabricated. A number in a sentence that appears in none of the sources it cites was not read
   from them. A factual sentence with no citation at all is unsupported.
2. An LLM judge for everything else, labelling each remaining sentence supported or not.

The verdict is shown to the user: grounded, partly unsupported (those sentences flagged), or
withheld when too much of it is unsupported.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .retrieval import Source

CITATION = re.compile(r"\[(S\d+(?:\s*[,–\-]\s*S?\d+)*)\]")
NUMBER = re.compile(r"(?<![\w.])\$?\d[\d,]*(?:\.\d+)?%?")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(\"'])")


@dataclass
class SentenceCheck:
    text: str
    citations: list[str]
    status: str = "unchecked"  # supported | unsupported | not_a_claim | unchecked
    reason: str = ""


@dataclass
class GroundingResult:
    sentences: list[SentenceCheck] = field(default_factory=list)
    verdict: str = "grounded"  # grounded | partly_unsupported | withheld | not_verified | not_covered

    @property
    def unsupported(self) -> list[SentenceCheck]:
        return [s for s in self.sentences if s.status == "unsupported"]


def parse_citations(text: str) -> list[str]:
    """Source IDs cited in a sentence. '[S2, S4]', '[S2][S4]' and ranges '[S2-S4]' all work."""
    ids: list[str] = []
    for group in CITATION.findall(text):
        for part in re.split(r"\s*,\s*", group):
            bounds = re.split(r"\s*[–\-]\s*", part)
            if len(bounds) == 2:
                lo, hi = (int(b.lstrip("S")) for b in bounds)
                ids.extend(f"S{n}" for n in range(lo, hi + 1))
            else:
                ids.append(part.strip())
    return ids


TABLE_SEPARATOR = re.compile(r"\|?[\s:|-]+\|?")


def split_sentences(answer: str) -> list[str]:
    """Sentences and table rows. A markdown table row is checked as its own claim; the header row
    (the one above the |---| separator) only names columns, so it is skipped."""
    lines = [line.strip() for line in answer.splitlines()]
    out: list[str] = []
    for i, line in enumerate(lines):
        if not line or TABLE_SEPARATOR.fullmatch(line):
            continue
        if line.startswith("|"):
            is_header = i + 1 < len(lines) and TABLE_SEPARATOR.fullmatch(lines[i + 1] or "x")
            if not is_header:
                out.append(line)
            continue
        out.extend(s.strip() for s in SENTENCE_END.split(line) if s.strip())
    return out


def _normalise_number(token: str) -> str:
    return token.replace("$", "").replace(",", "").rstrip("%")


def _numbers(text: str) -> set[str]:
    return {_normalise_number(t) for t in NUMBER.findall(CITATION.sub("", text))}


DISCLAIMER = re.compile(
    r"(?i)(sorry|i (could|can)(\s?not|n't)|i (did|do)(\s?not|n't)|i (only|don't) have|"
    r"(the |these )?((provided|available|numbered|given|retrieved) )?(10-k )?(sources|filings|context|documents|reports)"
    r"( (i|you|we) have)? (do not|don't|does not|doesn't|did not|didn't) (mention|cover|contain|include|answer|say|discuss|address))"
)
"""Lines that say the sources don't answer: not claims about the filings, even when they cite."""


def _is_claim(sentence: str) -> bool:
    """Headings, greetings and 'I could not find…' lines are not claims about the filings."""
    plain = CITATION.sub("", sentence).strip(" *#|-")
    if sentence.lstrip().startswith("|"):
        # A table row is short by nature; it states a fact when it carries a figure or a citation.
        return bool(CITATION.search(sentence) or NUMBER.search(plain))
    if len(plain.split()) < 4:
        return False
    return not DISCLAIMER.match(plain)


def mechanical_check(answer: str, sources: list[Source]) -> GroundingResult:
    by_id = {s.sid: s for s in sources}
    result = GroundingResult()
    for text in split_sentences(answer):
        cited = parse_citations(text)
        check = SentenceCheck(text=text, citations=cited)
        if not _is_claim(text):
            check.status = "not_a_claim"
        elif not cited:
            check.status, check.reason = "unsupported", "no citation"
        elif any(c not in by_id for c in cited):
            check.status, check.reason = "unsupported", "cites a source that was not retrieved"
        else:
            cited_numbers = set().union(*(_numbers(f"{by_id[c].text} {by_id[c].fiscal_year}") for c in cited))
            missing = {n for n in _numbers(text) if n not in cited_numbers and len(n) > 1}
            if missing:
                check.status = "unsupported"
                check.reason = f"number(s) not in the cited sources: {', '.join(sorted(missing))}"
        result.sentences.append(check)
    return result


def judge_prompt(result: GroundingResult, sources: list[Source]) -> str:
    """Ask the judge only about sentences the mechanical checks left open."""
    by_id = {s.sid: s for s in sources}
    items = []
    for i, s in enumerate(result.sentences):
        if s.status != "unchecked":
            continue
        evidence = "\n".join(f"[{c}] {by_id[c].text[:1500]}" for c in s.citations if c in by_id)
        items.append(f"#{i}\nSENTENCE: {s.text}\nEVIDENCE:\n{evidence}")
    joined = "\n\n".join(items)
    return (
        "For each numbered sentence, decide whether its EVIDENCE fully supports it. "
        'Reply with JSON only: {"<number>": "supported" | "unsupported"}.\n\n' + joined
    )


def apply_judgement(result: GroundingResult, raw: str, block_ratio: float = 0.6) -> GroundingResult:
    """Fold the judge's labels in and set the overall verdict."""
    try:
        start, end = raw.find("{"), raw.rfind("}") + 1
        labels = {int(k.strip("#")): v for k, v in json.loads(raw[start:end]).items()}
    except (ValueError, json.JSONDecodeError):
        labels = None
    for i, s in enumerate(result.sentences):
        if s.status == "unchecked":
            if labels is None:
                result.verdict = "not_verified"
                return result
            s.status = "supported" if labels.get(i) == "supported" else "unsupported"
            if s.status == "unsupported":
                s.reason = "judge: evidence does not support it"
    return finalise(result, block_ratio)


def finalise(result: GroundingResult, block_ratio: float = 0.6) -> GroundingResult:
    claims = [s for s in result.sentences if s.status in {"supported", "unsupported"}]
    bad = [s for s in claims if s.status == "unsupported"]
    if not claims and not any(s.status == "unchecked" for s in result.sentences):
        result.verdict = "not_covered"  # nothing was claimed: the filings don't answer it
    elif claims and len(bad) / len(claims) >= block_ratio:
        result.verdict = "withheld"
    elif bad:
        result.verdict = "partly_unsupported"
    else:
        result.verdict = "grounded"
    return result

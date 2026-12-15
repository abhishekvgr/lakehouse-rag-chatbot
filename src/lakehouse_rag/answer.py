"""Prompt assembly and the question → cited answer pipeline.

The pipeline takes its Databricks dependencies as plain callables (fetch facts, search chunks,
call the model), so tests and evals can swap in fakes and the app passes in the real clients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import grounding
from .companies import Company
from .retrieval import Source, format_context, number_sources, resolve_companies

SYSTEM_PROMPT = """You answer questions about companies' annual reports (Form 10-K).

Rules:
- Use ONLY the numbered sources in the context. If they do not answer the question, reply only:
  "The filings I have don't cover that." with no citations.
- Cite the source ID for every fact, at the end of the sentence that uses it, like [S2] or [S1][S4].
- Copy numbers exactly as the source writes them. Do not convert units or compute new figures.
- Be concise. Use a short markdown table when comparing companies."""

FetchFacts = Callable[[list[str]], list[dict]]
SearchChunks = Callable[[str, list[str], int], list[dict]]
Complete = Callable[[list[dict]], str]


@dataclass
class Answer:
    text: str
    sources: list[Source]
    companies: list[Company]
    grounding: grounding.GroundingResult


def build_messages(question: str, sources: list[Source], history: list[dict] | None = None) -> list[dict]:
    context = format_context(sources) if sources else "(no sources found)"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend((history or [])[-6:])  # last three turns, text only
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    return messages


def answer_question(
    question: str,
    fetch_facts: FetchFacts,
    search_chunks: SearchChunks,
    complete: Complete,
    history: list[dict] | None = None,
    num_chunks: int = 6,
    check_grounding: bool = True,
) -> Answer:
    companies = resolve_companies(question)
    tickers = [c.ticker for c in companies]
    facts = fetch_facts(tickers) if tickers else []
    chunks = search_chunks(question, tickers, num_chunks)
    sources = number_sources(facts, chunks)

    draft = complete(build_messages(question, sources, history))

    result = grounding.mechanical_check(draft, sources)
    if check_grounding and any(s.status == "unchecked" for s in result.sentences):
        verdict_raw = complete([{"role": "user", "content": grounding.judge_prompt(result, sources)}])
        result = grounding.apply_judgement(result, verdict_raw)
    else:
        result = grounding.finalise(result)
        if any(s.status == "unchecked" for s in result.sentences):
            result.verdict = "not_verified"  # judge off: say so rather than claim grounded
    return Answer(text=draft, sources=sources, companies=companies, grounding=result)

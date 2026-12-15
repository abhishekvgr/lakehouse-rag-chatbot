"""Field extraction: turn a 10-K into a small set of facts, each tied to the Item it came from.

The model is asked for JSON only. Everything it returns is validated here: unknown fields are
dropped, a value must come with the Item it was read from, and an Item the filing does not have
is rejected. A fact that fails validation is not stored, so the chat never cites it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

# name -> (description for the prompt, the Items worth sending for it)
FIELDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "company_name": ("Registrant's exact legal name", ("1",)),
    "fiscal_year_end": ("Last day of the fiscal year this report covers, e.g. 'September 28, 2024'", ("1", "5", "7")),
    "headquarters": ("City and state (or country) of principal executive offices", ("1", "2")),
    "employees": ("Total number of employees as stated, with its 'as of' date", ("1",)),
    "segments": ("Reportable business segments, comma separated", ("1", "7")),
    "total_revenue": (
        "Total net revenue for the fiscal year, with currency and unit; if a table states '(In millions)' or similar, add that unit, e.g. '$391,035 million'",
        ("7",),
    ),
    "net_income": (
        "Net income for the fiscal year, with currency and unit; if a table states '(In millions)' or similar, add that unit, e.g. '$93,736 million'",
        ("7",),
    ),
    "top_risks": ("The three risk factors the filing presents first, one short phrase each", ("1A",)),
    "auditor": ("Independent registered public accounting firm", ("8", "9A", "14")),
    "share_repurchases": ("Share repurchase activity or authorization for the year, briefly", ("5", "7")),
}

MAX_CHARS_PER_ITEM = 12_000


@dataclass(frozen=True)
class Fact:
    ticker: str
    fiscal_year: str
    field: str
    value: str
    source_item: str
    quote: str


def items_for_extraction(items: dict[str, str]) -> dict[str, str]:
    """The Items the fields need, each trimmed to MAX_CHARS_PER_ITEM so a prompt stays small."""
    wanted = sorted({item for _, items_ in FIELDS.values() for item in items_})
    return {item: items[item][:MAX_CHARS_PER_ITEM] for item in wanted if item in items}


def build_prompt(items: dict[str, str]) -> str:
    field_lines = "\n".join(f'- "{name}": {desc}' for name, (desc, _) in FIELDS.items())
    sections = "\n\n".join(f"=== ITEM {item} ===\n{text}" for item, text in items.items())
    return f"""You extract facts from a company's annual report (Form 10-K).

Return ONLY a JSON object. For each field below that the sections state, give:
  "<field>": {{"value": "<the value>", "item": "<Item number it was read from, e.g. 7>", "quote": "<a short exact quote, under 200 characters, that shows it>"}}
Use null for a field the sections do not state. Never guess or compute a value.

Fields:
{field_lines}

Sections:
{sections}
"""


def _json_object(raw: str) -> dict:
    """The JSON object in a model reply, tolerating a ```json fence or text around it."""
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.DOTALL)
    candidate = fenced.group(1) if fenced else raw[raw.find("{") : raw.rfind("}") + 1]
    return json.loads(candidate)


def parse_extraction(raw: str, ticker: str, fiscal_year: str, available_items: set[str]) -> list[Fact]:
    """Validated facts from a model reply. Malformed entries are dropped, never repaired."""
    try:
        data = _json_object(raw)
    except (ValueError, json.JSONDecodeError):
        return []
    facts: list[Fact] = []
    for field in FIELDS:
        entry = data.get(field)
        if not isinstance(entry, dict):
            continue
        value = str(entry.get("value") or "").strip()
        item = str(entry.get("item") or "").upper().replace("ITEM", "").strip(" .")
        quote = str(entry.get("quote") or "").strip()
        if not value or value.lower() in {"null", "none", "n/a"} or item not in available_items:
            continue
        facts.append(Fact(ticker, fiscal_year, field, value, item, quote[:300]))
    return facts

"""The eval cases file parses and every case is well formed."""

from pathlib import Path

import yaml

from lakehouse_rag.companies import BY_TICKER

KEYS = {"id", "question", "companies", "must_mention", "must_not_mention", "grounded", "min_citations"}


def test_cases_are_well_formed():
    cases = yaml.safe_load((Path(__file__).parent.parent / "evals" / "cases.yaml").read_text())
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "duplicate case id"
    for case in cases:
        assert set(case) <= KEYS, f"{case['id']}: unknown key {set(case) - KEYS}"
        assert case["question"].strip()
        assert all(t in BY_TICKER for t in case.get("companies", [])), case["id"]

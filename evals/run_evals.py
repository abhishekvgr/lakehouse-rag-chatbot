"""Score the live pipeline against evals/cases.yaml.

    databricks auth login --host <workspace-url>
    DATABRICKS_WAREHOUSE_ID=<id> python evals/run_evals.py [--case <id>]

Each run is saved to evals/.runs/ (gitignored) so you can compare with the last one.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from lakehouse_rag.answer import answer_question  # noqa: E402
from lakehouse_rag.grounding import parse_citations  # noqa: E402


def check(case: dict, answer) -> list[str]:
    """Failure messages for one case; empty means it passed."""
    failures = []
    text = answer.text.lower()
    got = sorted(c.ticker for c in answer.companies)
    if "companies" in case and got != sorted(case["companies"]):
        failures.append(f"companies {got} != {sorted(case['companies'])}")
    for s in case.get("must_mention", []):
        if s.lower() not in text:
            failures.append(f"missing '{s}'")
    for s in case.get("must_not_mention", []):
        if s.lower() in text:
            failures.append(f"should not mention '{s}'")
    if case.get("grounded") and answer.grounding.verdict != "grounded":
        failures.append(f"verdict {answer.grounding.verdict}")
    if len(set(parse_citations(answer.text))) < case.get("min_citations", 0):
        failures.append(f"fewer than {case['min_citations']} citations")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", help="run only these case ids")
    args = parser.parse_args()

    from lakehouse_rag.databricks_io import DatabricksBackend, Settings

    backend = DatabricksBackend(Settings.from_env())
    cases = yaml.safe_load((ROOT / "cases.yaml").read_text())
    if args.case:
        cases = [c for c in cases if c["id"] in args.case]

    results = []
    for case in cases:
        started = time.time()
        answer = answer_question(case["question"], backend.fetch_facts, backend.search_chunks, backend.complete)
        failures = check(case, answer)
        results.append(
            {
                "id": case["id"],
                "passed": not failures,
                "failures": failures,
                "verdict": answer.grounding.verdict,
                "seconds": round(time.time() - started, 1),
                "answer": answer.text,
            }
        )
        print(f"{'PASS' if not failures else 'FAIL'}  {case['id']:<28} {'; '.join(failures)}")

    passed = sum(r["passed"] for r in results)
    print(f"\n{passed}/{len(results)} passed")
    runs = ROOT / ".runs"
    runs.mkdir(exist_ok=True)
    (runs / f"{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(results, indent=2))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

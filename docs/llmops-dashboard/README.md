# LLMOps dashboard (mockup)

> **Mockup with made-up sample data.** This page shows the planned LLMOps layer for the Lakehouse RAG chatbot. None of the numbers are real measurements yet.

![LLMOps dashboard mockup](screenshot.png)

**Live page:** turn on GitHub Pages for this repo (Settings → Pages → deploy from branch, folder `/docs`), then open `/llmops-dashboard/`.

## What it shows

- **Regression evals in CI:** pass rate and LLM-judge groundedness per CI run, with an 85% deploy gate and prompt release markers (a bad v1.4 prompt gets caught and rolled back).
- **Tracing:** daily p50/p95 latency and cost per query.
- **A/B test of chunking strategies:** fixed, recursive, section-aware and semantic chunking scored on the same golden questions, with 95% intervals.
- **Prompt versioning:** a registry of prompt versions tied to the eval run that approved each one.
- **Recent traces:** latency, cost, grounding check and user feedback per question.

## Planned implementation

| Piece | Tooling |
|---|---|
| Tracing | Langfuse or MLflow Tracing (retrieval, rerank and LLM spans) |
| Evals in CI | GitHub Actions runs the golden set on each PR and fails under the gate |
| Prompt versioning | MLflow Prompt Registry or Langfuse prompts |
| A/B tests | One Vector Search index per chunking strategy, scored by the same eval suite |
| Storage | Traces and eval results in Delta tables (bronze → gold) |

## Files

- `index.html`: standalone page (D3 from a CDN, data embedded, no build step)
- `data/*.csv`: the sample datasets behind the page

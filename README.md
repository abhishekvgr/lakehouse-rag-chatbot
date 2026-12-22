# lakehouse-rag-chatbot

Ask questions about public companies' annual reports (SEC Form 10-K) and get answers where **every
fact is cited** and **checked against its source** before you see it. Built on Databricks: a
medallion pipeline in Delta Lake, LLM field extraction, Vector Search, and a Databricks App.

![Demo: three questions answered with citations and a grounding badge](docs/demo.gif)

## What it does

Every answer cites its sources (`[S9]`, `[S18]`, …), and each citation links to the filing on SEC
EDGAR. A badge shows the result of the grounding check: ✅ Grounded, ⚠️ Partly unsupported,
⛔ Withheld, ❔ Not verified, or ℹ️ Not in the filings when the question is outside the 10 companies.

![Architecture](docs/architecture.png)

Three ideas carry the design:

1. **Facts before prose.** A job extracts ten fields from each filing (revenue, net income,
   fiscal year end, headquarters, employees, segments, top risks, auditor, …). Each fact keeps the
   10-K Item it came from and a supporting quote. Facts are exact, so they go first in the context.
   Vector Search over chunked text covers everything else.
2. **Every claim is cited.** Sources are numbered `[S1]…[Sn]`, and the model must cite one in
   every sentence.
3. **Every answer is checked.** The grounding check runs in two layers:
   - **Mechanical checks.** A citation to a source that was never retrieved, a number that isn't in
     its cited source, or an uncited claim is flagged with certainty.
   - **An LLM judge.** It labels each remaining sentence supported or not.

   Unsupported sentences are struck through, and a mostly unsupported answer is withheld.

## How it is built

| Layer | Where | What |
|---|---|---|
| Bronze | `notebooks/01_ingest_filings.py` → `filings` | Latest 10-K for 10 companies from SEC EDGAR, as plain text |
| Silver | `notebooks/02_extract_facts.py` → `facts` | LLM (Foundation Model APIs) extracts 10 fields as JSON; validated, never repaired |
| Gold | `notebooks/03_chunk_and_index.py` → `chunks`, `chunks_index` | Split by 10-K Item, ~2,000-char chunks, Delta Sync Vector Search index |
| App | `app/app.py` | Streamlit Databricks App: resolve companies → facts + chunks → cited answer → grounding check |
| Logic | `src/lakehouse_rag/` | Pure Python: EDGAR parsing, chunking, extraction parsing, context, grounding. **Unit-tested with no Databricks.** |
| Deploy | `databricks.yml`, `resources/` | Databricks Asset Bundle: the 3-task job and the app |
| CI/CD | `.github/workflows/` | Lint, format and tests on every PR; bundle validate; manual deploy |
| Evals | `evals/` | Questions with checks, scored against the live app; each run saved to compare with the last |

## Run it

### 1. Locally: the tests (no Databricks needed)

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -U pip        # editable installs need a recent pip
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest -q
```

### 2. On Databricks

You need a workspace with Unity Catalog, serverless jobs, Foundation Model APIs and Vector Search,
plus a SQL warehouse.

```bash
brew install databricks/tap/databricks          # Databricks CLI
databricks auth login --host https://<your-workspace>.cloud.databricks.com

databricks bundle deploy -t dev \
  --var="warehouse_id=<sql-warehouse-id>" \
  --var="sec_user_agent=Your Name you@example.com"

databricks bundle run ingest_extract_index -t dev   # ~10–15 min, first index sync included
databricks bundle run chat -t dev                   # starts the app and prints its URL
```

SEC requires a User-Agent with your name and contact email for automated downloads. It's passed
as a variable and never committed. To keep it out of your shell history, set
`export BUNDLE_VAR_sec_user_agent="Your Name you@example.com"` in your shell profile and drop the
`--var`.

On **Databricks Free Edition** this all works as is: use the `workspace` catalog (the default) and
the built-in *Serverless Starter Warehouse*.

After the first deploy, grant the app's service principal `SELECT` on the `facts` table and the
`chunks_index` (Catalog Explorer → Permissions).

### 3. Evals

```bash
pip install -e ".[app,dev]"
DATABRICKS_WAREHOUSE_ID=<id> python evals/run_evals.py
```

Edit `evals/cases.yaml` to add questions. Only put answers there that you have checked in the
filing.

## CI/CD with GitHub Actions

- **`ci.yml`** runs on every push and pull request: ruff, format check and pytest. Once the repo has
  Databricks settings, it also runs `databricks bundle validate`.
- **`deploy.yml`** is run by hand (Actions → *Deploy to Databricks*). It runs `bundle deploy`, and
  can optionally run the job.

Repository settings it reads, with no secrets in the code:

| Kind | Name |
|---|---|
| Variable | `DATABRICKS_HOST`, `DATABRICKS_WAREHOUSE_ID`, `SEC_USER_AGENT` |
| Secret | `DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET` (a service principal's OAuth credentials) |

## Roadmap

A **[mockup of the planned LLMOps dashboard](https://abhishekvgr.github.io/lakehouse-rag-chatbot/llmops-dashboard/)** ([source](docs/llmops-dashboard/)) shows where the items below are headed: regression evals in CI, tracing, prompt versioning, latency and cost tracking, and an A/B test of chunking strategies. It uses made-up sample data, not real measurements.

- [ ] Review step: a table where a person marks extracted facts verified or corrected, with
      verified values winning in answers
- [ ] Charts drawn from facts (the model returns a chart spec, never the numbers)
- [ ] Multi-year filings and year-over-year questions
- [ ] MLflow tracing and `mlflow.evaluate` for the eval suite
- [ ] Evals on every pull request against a dev deployment

## Data

Filings come from [SEC EDGAR](https://www.sec.gov/edgar), which is public. Companies: AAPL, MSFT,
GOOGL, AMZN, NVDA, META, TSLA, JPM, JNJ and WMT. Edit `src/lakehouse_rag/companies.py` to change
them.

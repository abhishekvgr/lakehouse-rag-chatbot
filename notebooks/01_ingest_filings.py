# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Ingest 10-K filings (bronze)
# MAGIC
# MAGIC Downloads each company's latest 10-K from SEC EDGAR and writes one row per filing to the
# MAGIC `filings` Delta table: identifiers, dates, the EDGAR URL and the filing's plain text.
# MAGIC
# MAGIC SEC asks every automated client for a User-Agent with a name and contact email. Set the
# MAGIC `sec_user_agent` widget (or job parameter), e.g. `Jane Doe jane@example.com`.

# COMMAND ----------

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))  # the repo's src/, synced by the bundle

from lakehouse_rag.companies import COMPANIES  # noqa: E402
from lakehouse_rag.edgar import fetch_latest_10k  # noqa: E402

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")  # noqa: F821
dbutils.widgets.text("schema", "lakehouse_rag")  # noqa: F821
dbutils.widgets.text("sec_user_agent", "")  # noqa: F821

catalog = dbutils.widgets.get("catalog")  # noqa: F821
schema = dbutils.widgets.get("schema")  # noqa: F821
user_agent = dbutils.widgets.get("sec_user_agent")  # noqa: F821

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")  # noqa: F821

# COMMAND ----------

rows, failures = [], []
for company in COMPANIES:
    try:
        filing, text = fetch_latest_10k(company.cik, user_agent)
    except Exception as exc:  # one bad company should not stop the rest
        failures.append((company.ticker, repr(exc)))
        continue
    rows.append(
        {
            "ticker": company.ticker,
            "cik": company.cik,
            "company": company.name,
            "form": filing.form,
            "accession": filing.accession,
            "filing_date": filing.filing_date,
            "report_date": filing.report_date,
            "fiscal_year": filing.report_date[:4],
            "url": filing.url,
            "text": text,
            "chars": len(text),
        }
    )
    print(f"{company.ticker}: {filing.report_date} · {len(text):,} characters")

print(f"\n{len(rows)} filings downloaded, {len(failures)} failed")
for ticker, error in failures:
    print(f"  {ticker}: {error}")

# COMMAND ----------

from pyspark.sql import functions as F  # noqa: E402

df = spark.createDataFrame(rows).withColumn("ingested_at", F.current_timestamp())  # noqa: F821
df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.{schema}.filings")
display(spark.table(f"{catalog}.{schema}.filings").drop("text"))  # noqa: F821

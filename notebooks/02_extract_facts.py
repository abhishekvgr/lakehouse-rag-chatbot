# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Extract facts (silver)
# MAGIC
# MAGIC For each filing, sends the relevant 10-K Items to a Foundation Model API endpoint and asks
# MAGIC for ten fields as JSON, each with the Item it came from and a short supporting quote.
# MAGIC Replies are validated in `lakehouse_rag.extraction`; anything malformed is dropped, not
# MAGIC repaired. Output: the `facts` table, one row per company and field, marked `unreviewed`
# MAGIC until a person checks it.

# COMMAND ----------

# MAGIC %pip install -q "openai>=1.40"

# COMMAND ----------

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

from databricks.sdk import WorkspaceClient  # noqa: E402

from lakehouse_rag.chunking import split_items  # noqa: E402
from lakehouse_rag.extraction import build_prompt, items_for_extraction, parse_extraction  # noqa: E402

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")  # noqa: F821
dbutils.widgets.text("schema", "lakehouse_rag")  # noqa: F821
dbutils.widgets.text("llm_endpoint", "databricks-meta-llama-3-3-70b-instruct")  # noqa: F821

catalog = dbutils.widgets.get("catalog")  # noqa: F821
schema = dbutils.widgets.get("schema")  # noqa: F821
llm_endpoint = dbutils.widgets.get("llm_endpoint")  # noqa: F821

client = WorkspaceClient().serving_endpoints.get_open_ai_client()

# COMMAND ----------

filings = spark.table(f"{catalog}.{schema}.filings").select("ticker", "fiscal_year", "url", "text").collect()  # noqa: F821

fact_rows = []
for f in filings:
    items = split_items(f.text)
    prompt = build_prompt(items_for_extraction(items))
    reply = client.chat.completions.create(
        model=llm_endpoint, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=1500
    )
    facts = parse_extraction(reply.choices[0].message.content or "", f.ticker, f.fiscal_year, set(items))
    print(f"{f.ticker}: {len(items)} items found, {len(facts)} facts kept")
    for fact in facts:
        fact_rows.append({**fact.__dict__, "url": f.url, "review_status": "unreviewed"})

# COMMAND ----------

from pyspark.sql import functions as F  # noqa: E402

(
    spark.createDataFrame(fact_rows)  # noqa: F821
    .withColumn("extracted_at", F.current_timestamp())
    .write.mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(f"{catalog}.{schema}.facts")
)
display(spark.table(f"{catalog}.{schema}.facts").orderBy("ticker", "field"))  # noqa: F821

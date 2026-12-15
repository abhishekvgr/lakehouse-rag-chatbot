# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Chunk and index (gold)
# MAGIC
# MAGIC Splits each filing into its Items, packs each Item into ~2,000-character chunks, and writes
# MAGIC them to the `chunks` Delta table with Change Data Feed on. A Vector Search Delta Sync index
# MAGIC over that table embeds each chunk with a Foundation Model embedding endpoint and keeps itself
# MAGIC in step with the table.

# COMMAND ----------

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

from lakehouse_rag.chunking import chunk_filing  # noqa: E402

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")  # noqa: F821
dbutils.widgets.text("schema", "lakehouse_rag")  # noqa: F821
dbutils.widgets.text("vs_endpoint", "lakehouse-rag-vs")  # noqa: F821
dbutils.widgets.text("embedding_endpoint", "databricks-gte-large-en")  # noqa: F821

catalog = dbutils.widgets.get("catalog")  # noqa: F821
schema = dbutils.widgets.get("schema")  # noqa: F821
vs_endpoint = dbutils.widgets.get("vs_endpoint")  # noqa: F821
embedding_endpoint = dbutils.widgets.get("embedding_endpoint")  # noqa: F821

chunks_table = f"{catalog}.{schema}.chunks"
index_name = f"{catalog}.{schema}.chunks_index"

# COMMAND ----------

rows = []
for f in spark.table(f"{catalog}.{schema}.filings").select("ticker", "fiscal_year", "url", "text").collect():  # noqa: F821
    for c in chunk_filing(f.ticker, f.fiscal_year, f.text):
        rows.append({**c.__dict__, "url": f.url})
print(f"{len(rows):,} chunks")

(
    spark.createDataFrame(rows)  # noqa: F821
    .write.mode("overwrite")
    .option("overwriteSchema", "true")
    .option("delta.enableChangeDataFeed", "true")
    .saveAsTable(chunks_table)
)
spark.sql(f"ALTER TABLE {chunks_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")  # noqa: F821

# COMMAND ----------

from databricks.sdk import WorkspaceClient  # noqa: E402
from databricks.sdk.service.vectorsearch import (  # noqa: E402
    DeltaSyncVectorIndexSpecRequest,
    EmbeddingSourceColumn,
    EndpointType,
    PipelineType,
    VectorIndexType,
)

w = WorkspaceClient()

if vs_endpoint not in {e.name for e in w.vector_search_endpoints.list_endpoints()}:
    w.vector_search_endpoints.create_endpoint_and_wait(name=vs_endpoint, endpoint_type=EndpointType.STANDARD)


def wait_until_ready(name: str, timeout_s: int = 3600) -> None:
    """Block until the index can serve queries. A new endpoint or index can take many minutes."""
    deadline = time.time() + timeout_s
    while True:
        status = w.vector_search_indexes.get_index(index_name=name).status
        if status and status.ready:
            print(f"{name} ready: {status.indexed_row_count} rows indexed")
            return
        if time.time() > deadline:
            raise TimeoutError(f"{name} not ready after {timeout_s}s: {status.message if status else ''}")
        print(f"waiting: {status.detailed_state if status else 'unknown'}")
        time.sleep(30)


existing = {i.name for i in w.vector_search_indexes.list_indexes(endpoint_name=vs_endpoint)}
if index_name in existing:
    wait_until_ready(index_name)  # a sync request on an index that is still building is rejected
    w.vector_search_indexes.sync_index(index_name=index_name)
    print(f"Sync started for {index_name}")
else:
    w.vector_search_indexes.create_index(
        name=index_name,
        endpoint_name=vs_endpoint,
        primary_key="chunk_id",
        index_type=VectorIndexType.DELTA_SYNC,
        delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
            source_table=chunks_table,
            pipeline_type=PipelineType.TRIGGERED,
            embedding_source_columns=[
                EmbeddingSourceColumn(name="text", embedding_model_endpoint_name=embedding_endpoint)
            ],
        ),
    )
    print(f"Created {index_name}; the first sync embeds every chunk")
wait_until_ready(index_name)

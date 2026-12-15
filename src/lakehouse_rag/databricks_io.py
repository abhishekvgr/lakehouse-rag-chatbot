"""Adapters from the pipeline's plain callables to Databricks services.

- Facts: a SQL query on the facts table through a SQL warehouse (Statement Execution API).
- Chunks: a similarity query on the Vector Search index.
- Completions: a Model Serving endpoint (Foundation Model APIs) through its OpenAI-compatible
  client.

All of them authenticate with the Databricks SDK's default chain: in a Databricks App that is the
app's own service principal, locally your `databricks auth login` profile. No token is read or
stored here.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    catalog: str
    schema: str
    warehouse_id: str
    llm_endpoint: str
    vector_index: str

    @property
    def facts_table(self) -> str:
        return f"{self.catalog}.{self.schema}.facts"

    @classmethod
    def from_env(cls) -> Settings:
        catalog = os.environ.get("RAG_CATALOG", "workspace")
        schema = os.environ.get("RAG_SCHEMA", "lakehouse_rag")
        missing = [k for k in ("DATABRICKS_WAREHOUSE_ID",) if not os.environ.get(k)]
        if missing:
            raise RuntimeError(f"Missing setting(s): {', '.join(missing)}")
        return cls(
            catalog=catalog,
            schema=schema,
            warehouse_id=os.environ["DATABRICKS_WAREHOUSE_ID"],
            llm_endpoint=os.environ.get("RAG_LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct"),
            vector_index=os.environ.get("RAG_VECTOR_INDEX", f"{catalog}.{schema}.chunks_index"),
        )


class DatabricksBackend:
    def __init__(self, settings: Settings):
        from databricks.sdk import WorkspaceClient  # imported here so tests never need it

        self.settings = settings
        self.w = WorkspaceClient()
        self._openai = self.w.serving_endpoints.get_open_ai_client()

    def fetch_facts(self, tickers: list[str]) -> list[dict]:
        from databricks.sdk.service.sql import StatementParameterListItem

        params = [StatementParameterListItem(name=f"t{i}", value=t) for i, t in enumerate(tickers)]
        placeholders = ", ".join(f":t{i}" for i in range(len(tickers)))
        statement = (
            f"SELECT ticker, fiscal_year, field, value, source_item, quote, url "
            f"FROM {self.settings.facts_table} WHERE ticker IN ({placeholders}) ORDER BY ticker, field"
        )
        response = self.w.statement_execution.execute_statement(
            warehouse_id=self.settings.warehouse_id, statement=statement, parameters=params, wait_timeout="30s"
        )
        columns = [c.name for c in response.manifest.schema.columns]
        rows = (response.result.data_array or []) if response.result else []
        return [dict(zip(columns, row)) for row in rows]

    def search_chunks(self, question: str, tickers: list[str], k: int) -> list[dict]:
        columns = ["chunk_id", "ticker", "fiscal_year", "item", "item_title", "text", "url"]
        filters = json.dumps({"ticker": tickers}) if tickers else None
        response = self.w.vector_search_indexes.query_index(
            index_name=self.settings.vector_index,
            columns=columns,
            query_text=question,
            num_results=k,
            filters_json=filters,
        )
        rows = (response.result.data_array or []) if response.result else []
        return [dict(zip(columns, row[: len(columns)])) for row in rows]

    def complete(self, messages: list[dict]) -> str:
        response = self._openai.chat.completions.create(
            model=self.settings.llm_endpoint, messages=messages, temperature=0, max_tokens=1200
        )
        return response.choices[0].message.content or ""

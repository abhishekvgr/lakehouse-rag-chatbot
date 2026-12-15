"""Cited question answering over SEC 10-K filings on Databricks.

Everything in this package is plain Python with no Databricks import at module level, so the
logic (EDGAR parsing, chunking, extraction parsing, context building, grounding) is unit-tested
on a laptop. The notebooks and the app wire it to Databricks.
"""

__version__ = "0.1.0"

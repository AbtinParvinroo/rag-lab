"""Convert validated tabular batches into citation-ready text documents for RAG."""
from __future__ import annotations

import hashlib

from rcag.contracts.stage_io import DocumentBatch, TableBatch
from rcag.core import ComponentError, Document


def _render_cell(value) -> str:
    if value is None:
        return ""
    if value is True:
        return "true"
    if value is False:
        return "false"
    return str(value)


def table_to_documents(tables: TableBatch) -> DocumentBatch:
    if not isinstance(tables, TableBatch):
        raise ComponentError("table-to-documents requires a TableBatch input")
    documents = []
    for index, row in enumerate(tables.rows):
        text = " | ".join(
            f"{column}: {_render_cell(value)}" for column, value in zip(tables.columns, row)
        )
        row_id = hashlib.sha256(f"{tables.source}\0{index}\0{text}".encode("utf-8")).hexdigest()
        documents.append(Document(row_id, text, tables.source or "table", {
            **tables.metadata, "row_index": index, "row_id": row_id,
            "columns": list(tables.columns), "transformed_from": "table",
        }))
    return DocumentBatch(tuple(documents))

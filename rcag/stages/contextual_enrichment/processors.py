"""Stage-local Processing Units for the contextual_enrichment family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _contextualize_chunks(ports, config, ctx):
    from rcag.stages.contextual_enrichment.prefix import contextualize_chunks
    from rcag.contracts.stage_io import ChunkBatch
    generator = getattr(ctx.rag, "generator", None) if ctx.rag is not None else None
    output = contextualize_chunks(ports["documents"].documents, ports["chunks"].chunks, generator,
        max_chunks=config.get("max_chunks", 32), max_document_chars=config.get("max_document_chars", 12000),
        max_prefix_chars=config.get("max_prefix_chars", 400))
    return {"chunks": ChunkBatch(output)}

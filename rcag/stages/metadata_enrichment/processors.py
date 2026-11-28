"""Stage-local Processing Units for the metadata_enrichment family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _document_stats(ports, config, ctx):
    from rcag.contracts.stage_io import DocumentBatch
    from rcag.stages.processing.document_stats import DocumentStatsEnricher
    return {"documents": DocumentBatch(tuple(DocumentStatsEnricher().enrich(doc) for doc in ports["documents"].documents))}


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_source_metadata_impl = _make_component_adapter('source-metadata', 'metadata_enricher', 'documents', 'documents')
def _component_source_metadata(ports, config, ctx):
    """Stage-local wrapper around the trusted source-metadata component adapter."""
    return _component_source_metadata_impl(ports, config, ctx)

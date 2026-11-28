"""Stage-local Processing Units for the cleaning family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _pii_redact(ports, config, ctx):
    from rcag.contracts.stage_io import DocumentBatch
    from rcag.stages.processing.pii import RegexPIIRedactor
    batch = ports["documents"]
    redactor = RegexPIIRedactor(config.get("mask_emails", True), config.get("mask_phones", True), config.get("replacement", "[REDACTED]"))
    return {"documents": DocumentBatch(tuple(redactor.redact(doc) for doc in batch.documents))}


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_text_cleaner_impl = _make_component_adapter('text-cleaner', 'cleaner', 'documents', 'documents')
def _component_text_cleaner(ports, config, ctx):
    """Stage-local wrapper around the trusted text-cleaner component adapter."""
    return _component_text_cleaner_impl(ports, config, ctx)

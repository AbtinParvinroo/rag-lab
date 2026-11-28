"""Stage-local Processing Units for the context_assembly family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _assemble(ports, config, ctx):
    if ctx.rag is None:
        raise ConfigurationError("Context stage requires an injected RAGPipeline")
    text, sources = ctx.rag.context_assembler.assemble(ports["evidence"])
    return {"context": {"text": text, "evidence": sources}}

def _source_diverse_context(ports, config, ctx):
    from rcag.stages.retrieval.advanced import source_diverse
    from rcag.retrieval import ContextAssembler
    evidence = source_diverse(ports["evidence"], top_k=config.get("top_k", 10))
    text, selected = ContextAssembler(max_chars=config.get("max_chars", 24000), separator=config.get("separator", "\n\n")).assemble(evidence)
    return {"context": {"text": text, "evidence": selected}}


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_default_context_assembler_impl = _make_component_adapter('default', 'context_assembler', 'items', 'input')
def _component_default_context_assembler(ports, config, ctx):
    """Stage-local wrapper around the trusted default component adapter."""
    return _component_default_context_assembler_impl(ports, config, ctx)

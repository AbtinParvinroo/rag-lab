"""Stage-local Processing Units for the chunking family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _sentence_chunk(ports, config, ctx):
    from rcag.contracts.stage_io import ChunkBatch
    from rcag.stages.chunking.advanced import SentenceAwareChunker
    batch = ports["documents"]
    chunker = SentenceAwareChunker(config.get("chunk_size", 1000), config.get("overlap_sentences", 1))
    return {"chunks": ChunkBatch(tuple(chunk for doc in batch.documents for chunk in chunker.chunk(doc)))}

def _markdown_section_chunk(ports, config, ctx):
    from rcag.contracts.stage_io import ChunkBatch
    from rcag.stages.chunking.advanced import MarkdownSectionChunker
    batch = ports["documents"]
    chunker = MarkdownSectionChunker(config.get("chunk_size", 1000), config.get("overlap", 100))
    return {"chunks": ChunkBatch(tuple(chunk for doc in batch.documents for chunk in chunker.chunk(doc)))}

def _semantic_boundary_chunk(ports, config, ctx):
    from rcag.contracts.stage_io import ChunkBatch
    from rcag.stages.chunking.advanced import EmbeddingBoundaryChunker
    if ctx.rag is None or not callable(getattr(getattr(ctx.rag, "embedder", None), "embed_batch", None)):
        raise ConfigurationError("semantic-boundary requires a trusted RAGPipeline with an embedder")
    chunker = EmbeddingBoundaryChunker(ctx.rag.embedder,
        max_chunk_chars=config.get("max_chunk_chars", 1800),
        min_similarity=config.get("min_similarity", 0.45),
        overlap_sentences=config.get("overlap_sentences", 0))
    return {"chunks": ChunkBatch(tuple(chunk for doc in ports["documents"].documents for chunk in chunker.chunk(doc)))}


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_recursive_impl = _make_component_adapter('recursive', 'chunker', 'documents', 'chunks')
def _component_recursive(ports, config, ctx):
    """Stage-local wrapper around the trusted recursive component adapter."""
    return _component_recursive_impl(ports, config, ctx)


_component_hierarchical_impl = _make_component_adapter('hierarchical', 'chunker', 'documents', 'chunks')
def _component_hierarchical(ports, config, ctx):
    """Stage-local wrapper around the trusted hierarchical component adapter."""
    return _component_hierarchical_impl(ports, config, ctx)

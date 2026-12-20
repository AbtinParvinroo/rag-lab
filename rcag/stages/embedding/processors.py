"""Stage-local Processing Units for the embedding family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _feature_hashing(ports, config, ctx):
    from rcag.stages.embedding.features import signed_feature_hashing
    return {"vectors": signed_feature_hashing(ports["chunks"].chunks, config.get("dimensions", 512))}

def _openai_embeddings(ports, config, ctx):
    from rcag.registry import registry
    from rcag.contracts.stage_io import VectorBatch
    chunks = ports["chunks"].chunks
    embedder = registry.create("openai-compatible-embeddings", "embedder",
        base_url=config["base_url"], model=config["model"],
        api_key_env=config.get("api_key_env"), timeout=config.get("timeout", 30.0),
        batch_size=config.get("batch_size", 64))
    texts = [chunk.text for chunk in chunks]
    if texts: embedder.fit(texts)
    vectors = embedder.embed_batch(texts)
    return {"vectors": VectorBatch(tuple(c.chunk_id for c in chunks), tuple(tuple(float(v) for v in row) for row in vectors),
        tuple({**c.metadata,"doc_id":c.doc_id,"source":c.metadata.get("source","")} for c in chunks))}

def _contextualized_embedding(ports, config, ctx):
    from rcag.stages.embedding.features import embed_contextualized_chunks
    embedder = getattr(ctx.rag, "embedder", None) if ctx.rag is not None else None
    return {"vectors": embed_contextualized_chunks(ports["chunks"].chunks, embedder)}


def _image_clip(ports, config, ctx):
    """Embed image batches with a CLIP model (optional sentence-transformers)."""
    from rcag.stages.embedding.media import embed_images_clip
    return {"vectors": embed_images_clip(
        ports["images"], model_name=config.get("model_name", "clip-ViT-B-32"),
        batch_size=config.get("batch_size", 16),
    )}


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_tfidf_impl = _make_component_adapter('tfidf', 'embedder', 'chunks', 'vectors')
def _component_tfidf(ports, config, ctx):
    """Stage-local wrapper around the trusted tfidf component adapter."""
    return _component_tfidf_impl(ports, config, ctx)


_component_sentence_transformers_impl = _make_component_adapter('sentence-transformers', 'embedder', 'chunks', 'vectors')
def _component_sentence_transformers(ports, config, ctx):
    """Stage-local wrapper around the trusted sentence-transformers component adapter."""
    return _component_sentence_transformers_impl(ports, config, ctx)

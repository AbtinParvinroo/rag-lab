"""Deterministic feature hashing and contextual-text embedding helpers."""
from __future__ import annotations
import hashlib
import math
import re
from rcag.core import ConfigurationError, ComponentError
from rcag.contracts.stage_io import VectorBatch


def signed_feature_hashing(chunks, dimensions: int = 512) -> VectorBatch:
    if type(dimensions) is not int or not 16 <= dimensions <= 65536:
        raise ConfigurationError("feature-hashing dimensions must be in 16..65536")
    from rcag.stages.retrieval.textnorm import tokenize
    ids, vectors, metadata = [], [], []
    for chunk in chunks:
        vector = [0.0] * dimensions
        for term in tokenize(chunk.text):
            digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
            number = int.from_bytes(digest, "big")
            vector[number % dimensions] += 1.0 if (number >> 63) == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm: vector = [v / norm for v in vector]
        ids.append(chunk.chunk_id); vectors.append(tuple(vector))
        metadata.append({**chunk.metadata, "doc_id": chunk.doc_id, "text": chunk.text,
                         "start_offset": chunk.start_offset, "end_offset": chunk.end_offset,
                         "embedding_method": "signed_feature_hashing", "semantic_embedding": False})
    return VectorBatch(tuple(ids), tuple(vectors), tuple(metadata))


def embed_contextualized_chunks(chunks, embedder) -> VectorBatch:
    if not callable(getattr(embedder, "embed_batch", None)):
        raise ConfigurationError("contextualized embedding requires a trusted injected embedder")
    texts = [c.metadata.get("embedding_text", c.text) for c in chunks]
    vectors = embedder.embed_batch(texts)
    if len(vectors) != len(chunks): raise ComponentError("contextualized embedder output count mismatch")
    return VectorBatch(tuple(c.chunk_id for c in chunks), tuple(tuple(float(v) for v in row) for row in vectors),
        tuple({**c.metadata, "doc_id": c.doc_id, "source": c.metadata.get("source", ""), "text": c.text} for c in chunks))

"""Stage-local Processing Units for the indexing family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _register_index(ports, config, ctx):
    if ctx.rag is None or ctx.index_registry is None or not ctx.owner_id:
        raise ConfigurationError('Indexing stage requires trusted RAGPipeline, owner and IndexRegistry')
    # Indexing is a side effect: this stage is strictly non-retryable.
    ctx.rag.index(ports['path'])
    generation = getattr(ctx.rag, '_active_generation', None)
    if generation is None:
        raise ComponentError('Indexing did not activate an index generation')
    handle = ctx.index_registry.register(owner=ctx.owner_id,
             backend=ctx.rag.config.vector_store_id, generation=str(generation), accessor=ctx.rag)
    return {'handle': handle}


class _FeatureHashQueryEmbedder:
    """Query encoder exactly matching RCAG's deterministic feature hashing."""
    def __init__(self, dimensions):
        self.dimensions = dimensions
    def fit(self, texts):
        return self
    def embed_batch(self, texts):
        import hashlib, math, re
        result = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for term in re.findall(r"\w+", str(text).casefold(), flags=re.UNICODE):
                digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
                number = int.from_bytes(digest, "big")
                vector[number % self.dimensions] += 1.0 if (number >> 63) == 0 else -1.0
            norm = math.sqrt(sum(value * value for value in vector))
            result.append([value / norm for value in vector] if norm else vector)
        return result

class _VectorStoreAccessor:
    def __init__(self, store, embedder, *, top_k=5, min_score=0.0):
        self.store, self.embedder, self.top_k, self.min_score = store, embedder, top_k, min_score
    def retrieve(self, query):
        if not isinstance(query, str) or not query.strip():
            raise ConfigurationError("Vector index query must be a non-empty string")
        vectors = self.embedder.embed_batch([query])
        if len(vectors) != 1 or not vectors[0]:
            raise ComponentError("Query encoder returned no vector")
        return self.store.search(vectors[0], top_k=self.top_k, min_score=self.min_score)
    def close(self):
        close = getattr(self.store, "close", None)
        if callable(close):
            close()

def _build_query_embedder(method, chunks, vectors, config, ctx):
    texts = [chunk.text for chunk in chunks]
    if method == "feature-hashing":
        dimensions = config.get("dimensions", len(vectors.vectors[0]))
        if dimensions != len(vectors.vectors[0]):
            raise ConfigurationError("indexing/vector-batch dimensions differ from the upstream feature-hashing stage")
        return _FeatureHashQueryEmbedder(dimensions)
    if method == "tfidf":
        from rcag.stages.embedding.models import TfidfEmbedder
        embedder = TfidfEmbedder(config.get("max_features", 20000))
        embedder.fit(texts)
        probe = embedder.embed_batch([texts[0]])[0]
        if probe and len(probe) != len(vectors.vectors[0]):
            raise ConfigurationError("indexing/vector-batch TF-IDF configuration differs from the upstream embedding stage")
        return embedder
    if method == "sentence-transformers":
        from rcag.stages.embedding.models import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder(config.get("model_name", ""), config.get("device", "cpu"))
        embedder.fit(texts)
        return embedder
    if method == "openai-compatible":
        from rcag.stages.embedding.models import OpenAICompatibleEmbedder
        base_url, model = config.get("base_url"), config.get("model_name")
        if not base_url or not model:
            raise ConfigurationError("openai-compatible vector indexing requires matching base_url and model_name config")
        embedder = OpenAICompatibleEmbedder(base_url, model, config.get("api_key_env"),
            config.get("timeout", 30.0), config.get("batch_size", 64))
        embedder.fit(texts)
        return embedder
    if method == "contextualized-text":
        embedder = getattr(ctx.rag, "embedder", None) if ctx.rag is not None else None
        if not callable(getattr(embedder, "embed_batch", None)):
            raise ConfigurationError("contextualized-text indexing requires the same trusted RAGPipeline embedder for query encoding")
        return embedder
    raise ConfigurationError("embedding_method must be feature-hashing, tfidf, sentence-transformers, openai-compatible, or contextualized-text")

def _index_vector_batch(ports, config, ctx):
    """Persist vectors aligned by chunk ID and return an owner-bound local handle."""
    import hashlib
    from rcag.index_handles import IndexRegistry
    from rcag.stages.indexing.vector_store import SQLiteVectorStore
    import math
    path = config.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ConfigurationError("indexing/vector-batch path must be a non-empty SQLite file path")
    top_k = config.get("top_k", 5)
    if type(top_k) is not int or not 1 <= top_k <= 1000:
        raise ConfigurationError("indexing/vector-batch top_k must be in 1..1000")
    min_score = config.get("min_score", 0.0)
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not math.isfinite(float(min_score)) or not -1.0 <= float(min_score) <= 1.0:
        raise ConfigurationError("indexing/vector-batch min_score must be finite and in -1..1")
    method = config.get("embedding_method")
    if method == "feature-hashing":
        dimensions = config.get("dimensions", 512)
        if type(dimensions) is not int or not 16 <= dimensions <= 65536:
            raise ConfigurationError("indexing/vector-batch feature-hashing dimensions must be in 16..65536")
    chunks = ports["chunks"].chunks
    batch = ports["vectors"]
    if not chunks or not batch.ids:
        raise ConfigurationError("indexing/vector-batch requires at least one chunk and vector")
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    if len(by_id) != len(chunks) or set(by_id) != set(batch.ids):
        raise ComponentError("VectorBatch IDs must match ChunkBatch IDs exactly and uniquely")
    if not batch.vectors or not batch.vectors[0]:
        raise ComponentError("VectorBatch must contain non-empty vectors")
    dim = len(batch.vectors[0])
    ordered_chunks = [by_id[item_id] for item_id in batch.ids]
    ordered_vectors = [list(vector) for vector in batch.vectors]
    method = config["embedding_method"]
    embedder = _build_query_embedder(method, ordered_chunks, batch, config, ctx)
    query_probe = embedder.embed_batch([ordered_chunks[0].text])
    if len(query_probe) != 1 or len(query_probe[0]) != dim:
        raise ConfigurationError("Query encoder dimension does not match VectorBatch dimension")
    store = SQLiteVectorStore(config["path"], vector_dim=dim)
    try:
        store.upsert(ordered_chunks, ordered_vectors)
    except Exception:
        store.close()
        raise
    accessor = _VectorStoreAccessor(store, embedder, top_k=config.get("top_k", 5), min_score=config.get("min_score", 0.0))
    registry = ctx.index_registry
    owner = ctx.owner_id
    if not isinstance(registry, IndexRegistry) or not isinstance(owner, str) or not owner:
        accessor.close()
        raise ConfigurationError("indexing/vector-batch requires a trusted IndexRegistry and owner ID")
    generation = hashlib.sha256((str(config["path"]) + "\0" + "\0".join(batch.ids)).encode()).hexdigest()[:24]
    try:
        handle = registry.register(owner=owner, backend="sqlite-vector", generation=generation,
                                   accessor=accessor, close_on_revoke=True)
    except Exception:
        accessor.close()
        raise
    return {"handle": handle}

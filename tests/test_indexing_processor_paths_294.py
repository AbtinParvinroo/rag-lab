"""Behavioral tests for indexing stage processors and vector-batch handles."""
import builtins
from types import SimpleNamespace

import pytest

from rcag.contracts.stage_io import ChunkBatch, VectorBatch
from rcag.core import Chunk, ComponentError, ConfigurationError
from rcag.index_handles import IndexRegistry
from rcag.stages.embedding.models import TfidfEmbedder
from rcag.stages.indexing.processors import (
    _FeatureHashQueryEmbedder,
    _VectorStoreAccessor,
    _build_query_embedder,
    _index_vector_batch,
    _register_index,
)


def _ctx(rag=None, registry=None, owner="owner"):
    return SimpleNamespace(rag=rag, index_registry=registry if registry is not None else IndexRegistry(),
                           owner_id=owner, stage_id="index")


def _chunks(*texts):
    return ChunkBatch(tuple(
        Chunk(f"c{index}", "d1", text, 0, len(text), {"source": f"{index}.txt"})
        for index, text in enumerate(texts, start=1)
    ))


def _vectors(ids, dim=16):
    return VectorBatch(tuple(ids), tuple(tuple([1.0] + [0.0] * (dim - 1)) for _ in ids))


def _config(tmp_path, **overrides):
    base = {"path": str(tmp_path / "vectors.sqlite3"), "embedding_method": "feature-hashing", "dimensions": 16}
    base.update(overrides)
    return base


def test_register_index_requires_trusted_context_and_active_generation(tmp_path):
    with pytest.raises(ConfigurationError, match="requires trusted RAGPipeline"):
        _register_index({"path": str(tmp_path)}, {}, _ctx(rag=None))
    with pytest.raises(ConfigurationError, match="requires trusted RAGPipeline"):
        _register_index({"path": str(tmp_path)}, {}, _ctx(rag=SimpleNamespace(), owner=""))

    class Rag:
        def __init__(self, generation):
            self._active_generation = generation
            self.config = SimpleNamespace(vector_store_id="sqlite")
            self.indexed = []

        def index(self, path):
            self.indexed.append(path)

        def retrieve(self, query):
            return []

    rag = Rag(None)
    with pytest.raises(ComponentError, match="did not activate"):
        _register_index({"path": str(tmp_path)}, {}, _ctx(rag=rag))
    assert rag.indexed == [str(tmp_path)]

    active = Rag("g1")
    registry = IndexRegistry()
    handle = _register_index({"path": str(tmp_path)}, {}, _ctx(rag=active, registry=registry))["handle"]
    assert handle.backend == "sqlite" and handle.generation == "g1"
    assert registry.resolve(handle, owner="owner") is active


def test_feature_hash_query_embedder_is_deterministic_and_handles_empty_text():
    embedder = _FeatureHashQueryEmbedder(16)
    assert embedder.fit(["ignored"]) is embedder
    empty = embedder.embed_batch([""])
    assert empty == [[0.0] * 16]
    first = embedder.embed_batch(["Ada built engines"])
    second = embedder.embed_batch(["Ada built engines"])
    assert first == second and len(first[0]) == 16


def test_vector_store_accessor_validates_query_and_embedder_output():
    class Store:
        def __init__(self):
            self.closed = False

        def search(self, vector, top_k=5, min_score=0.0):
            return [("hit", tuple(vector), top_k, min_score)]

        def close(self):
            self.closed = True

    class Embedder:
        def __init__(self, output):
            self.output = output

        def embed_batch(self, texts):
            return self.output

    store = Store()
    accessor = _VectorStoreAccessor(store, Embedder([[1.0, 0.0]]), top_k=3, min_score=0.2)
    assert accessor.retrieve("alpha")[0] == ("hit", (1.0, 0.0), 3, 0.2)
    for bad_query in ("", "   ", None, 5):
        with pytest.raises(ConfigurationError, match="non-empty string"):
            accessor.retrieve(bad_query)
    for output in ([], [[]]):
        with pytest.raises(ComponentError, match="returned no vector"):
            _VectorStoreAccessor(store, Embedder(output)).retrieve("alpha")
    accessor.close()
    assert store.closed is True
    _VectorStoreAccessor(object(), Embedder([[1.0]])).close()


def test_build_query_embedder_supports_feature_hashing_tfidf_contextualized_and_rejects_bad_config():
    chunks = _chunks("alpha beta", "gamma")
    vectors = _vectors(("c1", "c2"), 2)
    embedder = _build_query_embedder("feature-hashing", chunks.chunks, vectors, {"dimensions": 2}, _ctx())
    assert isinstance(embedder, _FeatureHashQueryEmbedder) and embedder.dimensions == 2
    with pytest.raises(ConfigurationError, match="dimensions differ"):
        _build_query_embedder("feature-hashing", chunks.chunks, vectors, {"dimensions": 3}, _ctx())

    texts = [chunk.text for chunk in chunks.chunks]
    tfidf_embedder = TfidfEmbedder(50).fit(texts)
    tfidf_vectors = VectorBatch(("c1", "c2"), tuple(tuple(row) for row in tfidf_embedder.embed_batch(texts)))
    tfidf = _build_query_embedder("tfidf", chunks.chunks, tfidf_vectors, {"max_features": 50}, _ctx())
    assert tfidf.fitted and len(tfidf.embed_batch(["alpha"])[0]) == len(tfidf_vectors.vectors[0])
    with pytest.raises(ConfigurationError, match="TF-IDF configuration differs"):
        _build_query_embedder("tfidf", chunks.chunks, tfidf_vectors, {"max_features": 1}, _ctx())

    with pytest.raises(ConfigurationError, match="base_url and model_name"):
        _build_query_embedder("openai-compatible", chunks.chunks, vectors, {}, _ctx())
    with pytest.raises(ValueError, match="model_name"):
        _build_query_embedder("sentence-transformers", chunks.chunks, vectors, {"model_name": ""}, _ctx())
    with pytest.raises(ConfigurationError, match="contextualized-text"):
        _build_query_embedder("contextualized-text", chunks.chunks, vectors, {}, _ctx())
    with pytest.raises(ConfigurationError, match="embedding_method must be"):
        _build_query_embedder("unknown", chunks.chunks, vectors, {}, _ctx())

    class RagEmbedder:
        def embed_batch(self, texts):
            return [[1.0, 0.0] for _ in texts]

    rag = SimpleNamespace(embedder=RagEmbedder())
    assert _build_query_embedder("contextualized-text", chunks.chunks, vectors, {}, _ctx(rag=rag)) is rag.embedder


def test_build_query_embedder_sentence_transformers_missing_dependency(monkeypatch):
    real_import = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("simulated missing sentence_transformers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(ComponentError, match="sentence-transformers"):
        _build_query_embedder("sentence-transformers", _chunks("alpha").chunks, _vectors(("c1",), 2),
                              {"model_name": "offline-model"}, _ctx())


def test_index_vector_batch_validates_configuration_before_opening_store(tmp_path):
    chunks = _chunks("alpha")
    vectors = _vectors(("c1",), 16)
    ctx = _ctx()
    ports = {"chunks": chunks, "vectors": vectors}

    for path in (None, "", "   ", 5):
        with pytest.raises(ConfigurationError, match="path must be"):
            _index_vector_batch(ports, _config(tmp_path, path=path), ctx)
    for top_k in (0, 1001, True, "5"):
        with pytest.raises(ConfigurationError, match="top_k"):
            _index_vector_batch(ports, _config(tmp_path, top_k=top_k), ctx)
    for min_score in (True, "0", 1.1, -1.1, float("nan")):
        with pytest.raises(ConfigurationError, match="min_score"):
            _index_vector_batch(ports, _config(tmp_path, min_score=min_score), ctx)
    for dimensions in (15, 65537, True, "16"):
        with pytest.raises(ConfigurationError, match="dimensions"):
            _index_vector_batch(ports, _config(tmp_path, dimensions=dimensions), ctx)
    with pytest.raises(ConfigurationError, match="at least one chunk"):
        _index_vector_batch({"chunks": _chunks(), "vectors": VectorBatch((), ())}, _config(tmp_path), ctx)
    with pytest.raises(ComponentError, match="IDs must match"):
        _index_vector_batch({"chunks": _chunks("alpha"), "vectors": _vectors(("other",), 16)}, _config(tmp_path), ctx)
    with pytest.raises(ComponentError, match="IDs must match"):
        _index_vector_batch({"chunks": ChunkBatch((Chunk("c1", "d", "a", 0, 1), Chunk("c1", "d", "b", 0, 1))),
                             "vectors": _vectors(("c1",), 16)}, _config(tmp_path), ctx)
    with pytest.raises(ConfigurationError, match="embedding_method must be"):
        _index_vector_batch(ports, _config(tmp_path, embedding_method="unknown"), ctx)
    with pytest.raises(ConfigurationError, match="dimensions differ"):
        _index_vector_batch(ports, _config(tmp_path, embedding_method="feature-hashing", dimensions=17), _ctx())
    with pytest.raises(ConfigurationError, match="Query encoder dimension"):
        _index_vector_batch(ports, _config(tmp_path, embedding_method="contextualized-text"), _ctx(
            rag=SimpleNamespace(embedder=SimpleNamespace(embed_batch=lambda texts: [[1.0]] * len(texts)))))


def test_index_vector_batch_rejects_untrusted_registry_and_owner(tmp_path):
    chunks = _chunks("alpha")
    vectors = _vectors(("c1",), 16)
    for registry, owner in ((None, "owner"), (object(), "owner"), (IndexRegistry(), "")):
        ctx = SimpleNamespace(rag=None, index_registry=registry, owner_id=owner, stage_id="index")
        with pytest.raises(ConfigurationError, match="trusted IndexRegistry"):
            _index_vector_batch({"chunks": chunks, "vectors": vectors}, _config(tmp_path), ctx)


def test_index_vector_batch_registers_searchable_handle_for_feature_hashing_and_tfidf(tmp_path):
    chunks = _chunks("alpha beta", "gamma delta")
    ids = ("c1", "c2")
    registry = IndexRegistry()
    ctx = _ctx(registry=registry)
    texts = [chunk.text for chunk in chunks.chunks]
    feature_vectors = VectorBatch(ids, tuple(tuple(row) for row in _FeatureHashQueryEmbedder(16).embed_batch(texts)))
    result = _index_vector_batch({"chunks": chunks, "vectors": feature_vectors},
                                 _config(tmp_path / "fh", min_score=0.1), ctx)
    handle = result["handle"]
    assert handle.backend == "sqlite-vector" and len(handle.generation) == 24
    accessor = registry.resolve(handle, owner="owner")
    hits = accessor.retrieve("alpha")
    assert [item.chunk_id for item in hits] == ["c1"]
    registry.revoke(handle, owner="owner")

    embedder = TfidfEmbedder(50).fit(texts)
    vectors = VectorBatch(ids, tuple(tuple(vector) for vector in embedder.embed_batch(texts)))
    tfidf_handle = _index_vector_batch(
        {"chunks": chunks, "vectors": vectors},
        _config(tmp_path / "tfidf", embedding_method="tfidf", max_features=50, min_score=0.1),
        ctx,
    )["handle"]
    assert [item.chunk_id for item in registry.resolve(tfidf_handle, owner="owner").retrieve("gamma")] == ["c2"]


def test_index_vector_batch_closes_accessor_when_registration_fails(tmp_path):
    class FailingRegistry(IndexRegistry):
        def register(self, **kwargs):
            raise RuntimeError("registration failed")

    with pytest.raises(RuntimeError, match="registration failed"):
        _index_vector_batch({"chunks": _chunks("alpha"), "vectors": _vectors(("c1",), 16)},
                            _config(tmp_path), _ctx(registry=FailingRegistry()))

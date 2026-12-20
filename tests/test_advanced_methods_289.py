from __future__ import annotations
from types import SimpleNamespace

import pytest

from rcag.core import Document, RetrievedChunk, ConfigurationError, ComponentError
from rcag.contracts.stage_io import DocumentBatch, ChunkBatch, QueryInput
from rcag.stage_catalog import standard_catalog
from rcag.stages.builtin_processors import BUILTIN_PROCESSORS


def context(**kwargs):
    base = dict(execution_id="exec-test", stage_id="test-stage", rag=None, inputs={},
                index_registry=None, owner_id=None, agent=None, cancel_event=None)
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_catalog_contains_all_new_methods_with_real_processors():
    catalog = standard_catalog()
    assert len(catalog.methods()) == 86
    assert {(x.stage_type, x.method) for x in catalog.methods()} == set(BUILTIN_PROCESSORS)
    for key in [
        ("chunking", "sentence-aware"), ("chunking", "markdown-sections"),
        ("chunking", "semantic-boundary"), ("embedding", "feature-hashing"),
        ("embedding", "openai-compatible"), ("retrieval", "rrf-fusion"),
        ("retrieval", "score-threshold"), ("context_window", "token-budget"),
        ("evaluation", "retrieval-metrics"),
    ]:
        assert catalog.get(key).processor is BUILTIN_PROCESSORS[key]


def test_sentence_aware_chunking_preserves_offsets_and_stable_ids():
    doc = Document("d1", "First sentence. Second sentence! Third sentence?", "manual.md", {"lang": "en"})
    run = BUILTIN_PROCESSORS[("chunking", "sentence-aware")]
    a = run({"documents": DocumentBatch((doc,))}, {"chunk_size": 20, "overlap_sentences": 0}, context())["chunks"].chunks
    b = run({"documents": DocumentBatch((doc,))}, {"chunk_size": 20, "overlap_sentences": 0}, context())["chunks"].chunks
    assert a and [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert all(doc.text[c.start_offset:c.end_offset] == c.text for c in a)
    assert all(c.metadata["chunking_method"] == "sentence-aware" for c in a)


def test_markdown_section_chunking_preserves_absolute_offsets():
    doc = Document("d", "# One\nalpha beta gamma\n## Two\ndelta epsilon", "x.md")
    chunks = BUILTIN_PROCESSORS[("chunking", "markdown-sections")](
        {"documents": DocumentBatch((doc,))}, {"chunk_size": 12, "overlap": 0}, context())["chunks"].chunks
    assert len(chunks) >= 2
    assert all(doc.text[c.start_offset:c.end_offset] == c.text for c in chunks)
    assert any(c.metadata.get("section_heading") == "## Two" for c in chunks)


def test_semantic_boundary_chunker_requires_and_uses_injected_embedder():
    class FakeEmbedder:
        model_name = "fake-deterministic"
        def embed_batch(self, texts):
            return [[1.0, 0.0] if "apple" in t else [0.0, 1.0] for t in texts]
    doc = Document("d", "apple red. apple green. ocean blue. ocean deep.", "x")
    run = BUILTIN_PROCESSORS[("chunking", "semantic-boundary")]
    chunks = run({"documents": DocumentBatch((doc,))}, {"max_chunk_chars": 100, "min_similarity": 0.5}, context(rag=SimpleNamespace(embedder=FakeEmbedder())))['chunks'].chunks
    assert len(chunks) >= 2
    assert all(c.metadata["chunking_method"] == "embedding-boundary" for c in chunks)
    with pytest.raises(ConfigurationError):
        run({"documents": DocumentBatch((doc,))}, {}, context())


def test_feature_hashing_is_deterministic_and_contract_valid():
    doc = Document("d", "alpha beta alpha", "x")
    chunks = BUILTIN_PROCESSORS[("chunking", "recursive")](
        {"documents": DocumentBatch((doc,))}, {"chunk_size": 100, "overlap": 0}, context())["chunks"]
    run = BUILTIN_PROCESSORS[("embedding", "feature-hashing")]
    a = run({"chunks": chunks}, {"dimensions": 64}, context())["vectors"]
    b = run({"chunks": chunks}, {"dimensions": 64}, context())["vectors"]
    assert a == b and len(a.vectors[0]) == 64
    assert a.metadata[0]["semantic_embedding"] is False


def test_pii_redaction_is_marked_as_heuristic_and_stats_are_deterministic():
    doc = Document("d", "Contact jane@example.com at +1 212 555 1212", "x")
    batch = DocumentBatch((doc,))
    redacted = BUILTIN_PROCESSORS[("cleaning", "regex-pii-redaction")](
        {"documents": batch}, {}, context())["documents"].documents[0]
    assert "jane@example.com" not in redacted.text
    assert redacted.metadata["pii_detection_complete"] is False
    stats = BUILTIN_PROCESSORS[("metadata_enrichment", "document-stats")](
        {"documents": DocumentBatch((redacted,))}, {}, context())["documents"].documents[0].metadata["rcag_document_stats"]
    assert stats["character_count"] == len(redacted.text) and len(stats["sha256_utf8"]) == 64


def test_markdown_text_parser_preserves_provenance_but_marks_structure_loss():
    doc = Document("d", "# Title\nA **bold** [link](https://example.com).", "x.md")
    parsed = BUILTIN_PROCESSORS[("parsing", "markdown-text")](
        {"documents": DocumentBatch((doc,))}, {}, context())["documents"].documents[0]
    assert "Title" in parsed.text and "bold" in parsed.text and "https://example.com" not in parsed.text
    assert parsed.metadata["structure_loss_possible"] is True


def test_query_transforms_preserve_top_k_and_metadata_filter():
    query = QueryInput("  what is rcag?  ", top_k=7, metadata_filter={"lang": "en"})
    expanded = BUILTIN_PROCESSORS[("query_transformation", "explicit-synonym-expansion")](
        {"query": query}, {"rules": "rcag=framework,system"}, context())["query"]
    assert expanded.query == "  what is rcag?   framework system"
    assert expanded.top_k == 7 and expanded.metadata_filter == {"lang": "en"}
    keywords = BUILTIN_PROCESSORS[("query_transformation", "keyword-extraction")](
        {"query": QueryInput("What is the retrieval quality in RCAG?", 3)}, {"max_terms": 5}, context())["query"]
    assert keywords.query == "retrieval quality rcag" and keywords.top_k == 3


def test_rrf_fusion_deduplicates_and_is_deterministic():
    a = RetrievedChunk("a", "d", "alpha", 0.9, "s1")
    b = RetrievedChunk("b", "d", "beta", 0.8, "s2")
    c = RetrievedChunk("c", "d", "gamma", 0.7, "s3")
    fused = BUILTIN_PROCESSORS[("retrieval", "rrf-fusion")](
        {"dense": [a, b], "sparse": [b, c]}, {"rrf_k": 60, "top_k": 10}, context())["evidence"]
    assert [x.chunk_id for x in fused] == ["b", "a", "c"]
    assert len({x.chunk_id for x in fused}) == 3


def test_score_threshold_and_source_diversity():
    items = [RetrievedChunk("a", "d", "a", .9, "s1"), RetrievedChunk("b", "d", "b", .8, "s1"), RetrievedChunk("c", "d", "c", .7, "s2")]
    kept = BUILTIN_PROCESSORS[("retrieval", "score-threshold")](
        {"evidence": items}, {"min_score": .75, "top_k": 10}, context())["evidence"]
    assert [x.chunk_id for x in kept] == ["a", "b"]
    diverse = BUILTIN_PROCESSORS[("context_assembly", "source-diverse")](
        {"evidence": items}, {"top_k": 3, "max_chars": 1000}, context())["context"]
    assert [x.source for x in diverse["evidence"]] == ["s1", "s2", "s1"]


def test_lexical_support_explicitly_does_not_claim_entailment():
    evidence = [RetrievedChunk("c1", "d", "Paris is the capital of France", .8, "source")]
    report = BUILTIN_PROCESSORS[("verification", "lexical-support-heuristic")](
        {"answer": "Paris is the capital of France. Bananas are purple.", "evidence": evidence},
        {"min_overlap": .3}, context())["assessment"]
    assert report["method"] == "lexical_overlap_heuristic"
    assert report["semantic_entailment_verified"] is False
    assert report["claim_count"] == 2


def test_retrieval_metrics_known_values():
    result = BUILTIN_PROCESSORS[("evaluation", "retrieval-metrics")](
        {"result": {"retrieved_ids": ["a", "x", "b"], "relevant_ids": ["a", "b"]}},
        {"k": 3}, context())["metrics"]
    assert result["precision_at_k"] == pytest.approx(2/3)
    assert result["recall_at_k"] == 1.0
    assert result["mrr_at_k"] == 1.0
    assert 0 < result["ndcg_at_k"] <= 1


def test_openai_embedding_config_requires_explicit_endpoint_and_model():
    catalog = standard_catalog()
    spec = catalog.get(("embedding", "openai-compatible"))
    with pytest.raises(ConfigurationError):
        catalog.validate_config(spec, {"base_url": "http://127.0.0.1:1234/v1"}, "embed")
    catalog.validate_config(spec, {"base_url": "http://127.0.0.1:1234/v1", "model": "embed-model"}, "embed")


def test_query_decomposition_keeps_original_and_validates_model_output():
    class FakeGenerator:
        model = "fake"
        def generate_prompt(self, prompt):
            return '{"queries":["causes of X", "effects of X", "causes of X"]}'
    rag = SimpleNamespace(generator=FakeGenerator())
    result = BUILTIN_PROCESSORS[("query_transformation", "decompose-query")](
        {"query": "Explain X"}, {"max_queries": 3, "max_query_chars": 200}, context(rag=rag))["queries"]
    assert result["queries"] == ["Explain X", "causes of X", "effects of X"]
    assert result["semantic_quality_verified"] is False


def test_multi_query_fusion_runs_each_query_and_fuses_by_rrf():
    a = RetrievedChunk("a", "d", "alpha", .9, "s1")
    b = RetrievedChunk("b", "d", "beta", .8, "s2")
    c = RetrievedChunk("c", "d", "gamma", .7, "s3")
    class FakeRag:
        def __init__(self): self.queries = []
        def retrieve(self, query):
            self.queries.append(query)
            return [a, b] if query == "q1" else [b, c]
    rag = FakeRag()
    got = BUILTIN_PROCESSORS[("retrieval", "multi-query-fusion")](
        {"queries": {"queries": ["q1", "q2"], "method": "test"}}, {"top_k": 3, "rrf_k": 60}, context(rag=rag))["evidence"]
    assert rag.queries == ["q1", "q2"]
    assert [x.chunk_id for x in got] == ["b", "a", "c"]


def test_contextual_prefix_preserves_original_chunk_and_adds_embedding_text():
    doc = Document("d", "A source document about vector search. More detail about ranking.", "source")
    chunk = BUILTIN_PROCESSORS[("chunking", "recursive")](
        {"documents": DocumentBatch((doc,))}, {"chunk_size": 100, "overlap": 0}, context())["chunks"].chunks[0]
    class FakeGenerator:
        model = "fake-context-model"
        def generate_prompt(self, prompt): return "This chunk belongs to a document about vector search."
    enriched = BUILTIN_PROCESSORS[("contextual_enrichment", "llm-contextual-prefix")](
        {"documents": DocumentBatch((doc,)), "chunks": ChunkBatch((chunk,))},
        {"max_chunks": 5, "max_document_chars": 1000, "max_prefix_chars": 200},
        context(rag=SimpleNamespace(generator=FakeGenerator())))["chunks"].chunks[0]
    assert enriched.text == chunk.text
    assert enriched.metadata["embedding_text"].endswith(chunk.text)
    assert enriched.metadata["contextualization_method"] == "llm_generated_unverified"


def test_contextualized_embedding_uses_embedding_text_but_keeps_source_text():
    doc = Document("d", "Original source text", "source")
    chunk = BUILTIN_PROCESSORS[("chunking", "recursive")](
        {"documents": DocumentBatch((doc,))}, {"chunk_size": 100, "overlap": 0}, context())["chunks"].chunks[0]
    from dataclasses import replace
    chunk = replace(chunk, metadata={**chunk.metadata, "embedding_text": "Context prefix\n\nOriginal source text"})
    class FakeEmbedder:
        def __init__(self): self.inputs = None
        def embed_batch(self, texts): self.inputs = list(texts); return [[1.0, 0.0] for _ in texts]
    embedder = FakeEmbedder()
    result = BUILTIN_PROCESSORS[("embedding", "contextualized-text")](
        {"chunks": ChunkBatch((chunk,))}, {}, context(rag=SimpleNamespace(embedder=embedder)))["vectors"]
    assert embedder.inputs == ["Context prefix\n\nOriginal source text"]
    assert result.metadata[0]["text"] == "Original source text"


def test_catalog_has_all_processors_and_declares_limitations():
    catalog = standard_catalog()
    assert len(catalog.methods()) == 86
    semantic = catalog.get(("chunking", "semantic-boundary"))
    assert "requires_injected_embedder" in semantic.capabilities
    heuristic = catalog.get(("verification", "lexical-support-heuristic"))
    assert "heuristic_only" in heuristic.capabilities
    contextual = catalog.get(("contextual_enrichment", "llm-contextual-prefix"))
    assert "llm_generated_prefix" in contextual.capabilities


def test_bm25_stage_uses_active_sparse_index_and_metadata_filter():
    item = RetrievedChunk("c", "d", "alpha beta", 2.0, "src")
    class FakeSparse:
        def __init__(self): self.call = None
        def search(self, query, top_k, metadata_filter):
            self.call = (query, top_k, metadata_filter); return [item]
    sparse = FakeSparse()
    rag = SimpleNamespace(sparse_index=sparse, config=SimpleNamespace(metadata_filter={"lang": "en"}))
    result = BUILTIN_PROCESSORS[("retrieval", "bm25")](
        {"query": "alpha"}, {"top_k": 4}, context(rag=rag))["evidence"]
    assert result == [item]
    assert sparse.call == ("alpha", 4, {"lang": "en"})


def test_openai_embedding_stage_uses_registry_adapter_without_network(monkeypatch):
    import importlib
    registry_module = importlib.import_module("rcag.registry")
    from rcag.contracts.stage_io import ChunkBatch, VectorBatch
    chunk = BUILTIN_PROCESSORS[("chunking", "recursive")](
        {"documents": DocumentBatch((Document("d", "alpha beta", "src"),))},
        {"chunk_size": 100, "overlap": 0}, context())["chunks"].chunks[0]
    class FakeEmbedder:
        def fit(self, texts): self.texts = list(texts)
        def embed_batch(self, texts): return [[0.25, 0.75] for _ in texts]
    fake = FakeEmbedder()
    monkeypatch.setattr(registry_module.registry, "create", lambda *args, **kwargs: fake)
    vectors = BUILTIN_PROCESSORS[("embedding", "openai-compatible")](
        {"chunks": ChunkBatch((chunk,))}, {"base_url": "http://localhost:8000/v1", "model": "fake"}, context())["vectors"]
    assert isinstance(vectors, VectorBatch)
    assert vectors.vectors == ((0.25, 0.75),)
    assert fake.texts == [chunk.text]


def test_catalog_query_normalizer_preserves_query_input_metadata():
    spec = standard_catalog().get(("query_transformation", "normalize-query"))
    query = QueryInput("  café   retrieval  ", top_k=9, metadata_filter={"language": "fr"})
    result = spec.processor({"query": query}, {}, context())["query"]
    assert result.query == "café retrieval"
    assert result.top_k == 9 and result.metadata_filter == {"language": "fr"}


def test_retrieval_metrics_deduplicates_repeated_retrieved_ids():
    result = BUILTIN_PROCESSORS[("evaluation", "retrieval-metrics")](
        {"result": {"retrieved_ids": ["a", "a", "b"], "relevant_ids": ["a", "b"]}},
        {"k": 3}, context())["metrics"]
    assert result["retrieved_count"] == 2
    assert result["precision_at_k"] == pytest.approx(2 / 3)
    assert result["recall_at_k"] == 1.0


def test_new_methods_execute_as_a_real_compiled_dag(tmp_path):
    from pathlib import Path
    from rcag.compiler import compile_definition
    from rcag.runtime.graph_runtime import GraphRuntime
    (tmp_path / "guide.md").write_text(
        "# Retrieval\nHybrid retrieval combines sparse and dense search. Contact test@example.com.\n## Ranking\nRRF fuses ranked lists.",
        encoding="utf-8")
    definition = Path(__file__).resolve().parents[1] / "examples" / "pipeline_methods_289.yaml"
    compiled = compile_definition(definition.read_text(encoding="utf-8"), from_text=True)
    result = GraphRuntime(compiled).run({"source_path": str(tmp_path)})
    assert result.status == "succeeded"
    vectors = result.outputs["vectors"]
    assert len(vectors.ids) >= 1 and len(vectors.vectors[0]) == 256
    assert all(item["embedding_method"] == "signed_feature_hashing" for item in vectors.metadata)

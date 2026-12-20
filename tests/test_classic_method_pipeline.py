from __future__ import annotations

import importlib.util
import pytest

from rcag.classic_methods import ClassicMethodPipeline
from rcag.core import ConfigurationError
from rcag.stage_catalog import standard_catalog


def test_classic_catalog_exposes_all_existing_methods_plus_typed_input_adapters():
    catalog = standard_catalog()
    assert len(catalog.methods()) == 86
    for method in (
        "input/typed-evidence", "input/typed-context", "input/typed-agent-result",
        "input/typed-document-batch", "input/typed-chunk-batch",
        "input/typed-vector-batch", "input/typed-retrieval-batch",
        "input/typed-generation-input", "input/typed-generation-output",
    ):
        stage_type, name = method.split("/")
        assert catalog.get((stage_type, name)).processor is not None


def test_classic_auto_wiring_runs_multiple_methods_in_order():
    pipeline = ClassicMethodPipeline([
        {"id": "literal", "type": "literal", "method": "value", "config": {"value": "  Ada  Lovelace  "}},
        {"id": "prefix", "type": "transform", "method": "prefix", "config": {"prefix": "Q: "}},
        {"id": "normalize", "type": "transform", "method": "normalize"},
    ], outputs={"answer": "normalize.value"})

    result = pipeline.run()
    assert result.status == "succeeded"
    assert result.outputs == {"answer": "Q: Ada Lovelace"}
    assert result.diagnostics["errors"] == {}


def test_classic_external_binding_and_contract_validation():
    pipeline = ClassicMethodPipeline([
        {"id": "normalize", "type": "transform", "method": "normalize"},
    ], bindings={"normalize.text": "question"})
    result = pipeline.run({"question": "  hello   world "})
    assert result.status == "succeeded"
    assert result.outputs["normalize_value"] == "hello world"

    with pytest.raises(ConfigurationError, match="incompatible contracts"):
        ClassicMethodPipeline([
            {"id": "prefix", "type": "transform", "method": "prefix", "config": {"prefix": "X"}},
            {"id": "query", "type": "query_transformation", "method": "normalize-query"},
        ], bindings={"query.query": "prefix.value"})


def test_classic_api_is_additive_to_legacy_rag_pipeline():
    from rcag.pipeline import RAGPipeline

    with RAGPipeline() as rag:
        result = rag.run_methods([
            {"id": "literal", "type": "literal", "method": "value", "config": {"value": "hello"}},
            {"id": "prefix", "type": "transform", "method": "prefix", "config": {"prefix": "classic: "}},
        ])
    assert result.status == "succeeded"
    assert result.outputs == {"prefix_value": "classic: hello"}


def test_classic_method_catalog_entries_compile_to_typed_pipelines(monkeypatch):
    # Compile-time optional-dependency discovery is stubbed only here. The full
    # execution smoke harness separately reports real optional dependencies.
    real_find_spec = importlib.util.find_spec

    def fixture_find_spec(name, *args, **kwargs):
        if name in {"sentence_transformers", "tiktoken", "pytesseract"}:
            return object()
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fixture_find_spec)
    catalog = standard_catalog()
    for spec in catalog.methods():
        config = {}
        for key, typ in spec.config_schema.items():
            if key == "key":
                config[key] = "payload"
            elif key == "value":
                config[key] = "fixture"
            elif key == "path":
                config[key] = "/tmp/rcag-test-path"
            elif key == "embedding_method":
                config[key] = "feature-hashing"
            elif key in {"base_url"}:
                config[key] = "http://127.0.0.1:12345/v1"
            elif key in {"model", "model_name"}:
                config[key] = "fixture-model"
            elif key in {"max_tokens", "dimensions", "max_features", "top_k", "chunk_size", "parent_chunk_size", "child_chunk_size", "max_chars", "max_documents", "max_chunks", "max_triples", "max_paths", "max_depth", "max_branching", "max_queries", "max_terms", "max_expansions_per_term", "summary_max_chars", "batch_size", "k"}:
                config[key] = 8
            elif key in {"tokenizer_encoding"}:
                config[key] = "cl100k_base"
            elif key in {"unicode_form"}:
                config[key] = "NFKC"
            elif key in {"prefix"}:
                config[key] = "X"
            elif key in {"separator"}:
                config[key] = "\\n"
            elif key in {"replacement"}:
                config[key] = "[REDACTED]"
            elif key in {"rules"}:
                config[key] = "rcag=framework"
            elif key in {"direction"}:
                config[key] = "both"
            elif key in {"on_conflict"}:
                config[key] = "right"
            elif key in {"message"}:
                config[key] = "insufficient evidence"
            elif key in {"template"}:
                config[key] = "Q:{query} C:{context}"
            elif typ is bool:
                config[key] = False
            elif typ is int:
                config[key] = 2
            elif typ is float or (isinstance(typ, tuple) and float in typ):
                config[key] = 0.5
            else:
                config[key] = "fixture"
        pipeline = ClassicMethodPipeline([
            {"id": "stage", "type": spec.stage_type, "method": spec.method, "config": config}
        ], outputs={"result": f"stage.{next(iter(spec.outputs))}"})
        assert pipeline.compiled.normalized["stages"]
        assert pipeline.compiled.normalized["outputs"] == [{"name": "result", "from": f"stage.{next(iter(spec.outputs))}"}]


@pytest.mark.parametrize("transport_mode", ["in_process", "json", "artifact", "auto"])
def test_classic_method_pipeline_executes_local_text_rag_end_to_end(tmp_path, transport_mode):
    from pathlib import Path
    from types import SimpleNamespace
    from rcag.classic_methods import ClassicMethodPipeline
    from rcag.index_handles import IndexRegistry

    class Generator:
        def generate(self, query, context):
            return f"Q={query}; C={context}"

    class Assembler:
        def assemble(self, evidence):
            items = list(evidence)
            return "\\n".join(item.text for item in items), items

    class LocalRagContext:
        generator = Generator()
        context_assembler = Assembler()
        config = SimpleNamespace(vector_store_id="sqlite", metadata_filter=None)
        embedder = None

        def retrieve(self, query):
            return []

        def index(self, path):
            return None

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc.txt").write_text(
        "Ada Lovelace created notes about the Analytical Engine. Retrieval systems search documents.",
        encoding="utf-8",
    )
    pipeline = ClassicMethodPipeline([
        {"id": "ingest", "type": "ingestion", "method": "local-files", "config": {"max_file_bytes": 100000}},
        {"id": "parse", "type": "parsing", "method": "default"},
        {"id": "clean", "type": "cleaning", "method": "text-cleaner", "config": {"unicode_form": "NFKC", "remove_boilerplate": False}},
        {"id": "meta", "type": "metadata_enrichment", "method": "source-metadata"},
        {"id": "chunk", "type": "chunking", "method": "recursive", "config": {"chunk_size": 100, "overlap": 0}},
        {"id": "embed", "type": "embedding", "method": "feature-hashing", "config": {"dimensions": 16}},
        {"id": "index", "type": "indexing", "method": "vector-batch", "config": {
            "path": str(tmp_path / "index.sqlite3"), "embedding_method": "feature-hashing", "dimensions": 16, "top_k": 5,
        }},
        {"id": "query", "type": "input", "method": "query", "config": {"key": "question", "top_k": 5}},
        {"id": "normalize", "type": "query_transformation", "method": "normalize-query"},
        {"id": "query_text", "type": "adapter", "method": "query-text"},
        {"id": "retrieve", "type": "retrieval", "method": "index-handle"},
        {"id": "context", "type": "context_assembly", "method": "rag"},
        {"id": "generate", "type": "generation", "method": "rag"},
    ], bindings={"ingest.path": "corpus_path"}, outputs={"answer": "generate.answer"},
       transport={"mode": transport_mode})

    result = pipeline.run(
        {"corpus_path": str(corpus), "question": "What did Ada create?"},
        rag=LocalRagContext(), index_registry=IndexRegistry(), user_id="test-user",
    )
    assert result.status == "succeeded"
    assert "Ada Lovelace created notes" in result.outputs["answer"]
    assert result.diagnostics["errors"] == {}

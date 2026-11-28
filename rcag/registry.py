from dataclasses import dataclass, field
from typing import Any, Callable
from .core import ConfigurationError

@dataclass(frozen=True)
class ComponentSpec:
    component_id: str
    component_type: str
    factory: Callable[..., Any]
    capabilities: frozenset[str] = field(default_factory=frozenset)
    optional_dependency: str | None = None
    config_schema: dict[str, type] = field(default_factory=dict)
    stage_id: str = "custom"
    input_contract: str = "Any"
    output_contract: str = "Any"
    version: str = "1"
    built_in: bool = False

class ComponentRegistry:
    def __init__(self):
        self._components: dict[str, ComponentSpec] = {}

    def register(self, component_id: str, component_type: str, factory: Callable[..., Any], capabilities=(), optional_dependency=None, config_schema=None, *, stage_id=None, input_contract=None, output_contract=None, version="1", built_in=False):

        key = component_id.strip().lower()
        kind = component_type.strip().lower()
        if not key or not kind or not callable(factory):
            raise ConfigurationError("Component id, type, and callable factory are required.")
        for field_name, field_value in (("stage_id", stage_id), ("input_contract", input_contract), ("output_contract", output_contract), ("version", version)):
            if field_value is not None and (not isinstance(field_value, str) or not field_value.strip()):
                raise ConfigurationError(f"Component {field_name} must be a non-empty string when provided.")
        if key in self._components:
            raise ConfigurationError(f"Component '{key}' is already registered.")
        defaults = {
            "ingestor": ("ingestion", "PathInput", "DocumentBatch"),
            "parser": ("parsing", "DocumentBatch", "DocumentBatch"),
            "cleaner": ("cleaning", "DocumentBatch", "DocumentBatch"),
            "metadata_enricher": ("metadata_enrichment", "DocumentBatch", "DocumentBatch"),
            "chunker": ("chunking", "DocumentBatch", "ChunkBatch"),
            "embedder": ("embedding", "ChunkBatch", "VectorBatch"),
            "vector_store": ("indexing", "VectorBatch", "IndexHandle"),
            "sparse_index": ("sparse_indexing", "ChunkBatch", "SparseIndexHandle"),
            "query_transformer": ("query_transformation", "QueryInput", "QueryInput"),
            "reranker": ("reranking", "RetrievalBatch", "RetrievalBatch"),
            "generator": ("generation", "GenerationInput", "GenerationOutput"),
        }
        inferred = defaults.get(kind, (kind, "Any", "Any"))
        resolved_stage, resolved_input, resolved_output = inferred
        self._components[key] = ComponentSpec(
            key, kind, factory, frozenset(capabilities), optional_dependency,
            dict(config_schema or {}), stage_id or resolved_stage,
            input_contract or resolved_input, output_contract or resolved_output,
            str(version), bool(built_in),
        )

    def validate_config(self, component_id: str, component_type: str, **config):
        key = component_id.strip().lower()
        spec = self._components.get(key)
        if spec is None:
            raise ConfigurationError(f"Unknown component '{key}'. Registered: {', '.join(sorted(self._components)) or '(none)'}")
        if spec.component_type != component_type:
            raise ConfigurationError(f"Component '{key}' is type '{spec.component_type}', not '{component_type}'.")
        unknown = set(config) - set(spec.config_schema)
        if unknown:
            raise ConfigurationError(f"Unknown configuration for '{key}': {', '.join(sorted(unknown))}")
        for name, expected_type in spec.config_schema.items():
            if name not in config:
                continue
            value = config[name]
            valid = isinstance(value, expected_type)
            accepted_types = expected_type if isinstance(expected_type, tuple) else (expected_type,)
            if isinstance(value, bool) and int in accepted_types and bool not in accepted_types:
                valid = False
            if not valid:
                expected_label = expected_type.__name__ if isinstance(expected_type, type) else "one of " + ", ".join(t.__name__ for t in expected_type)
                raise ConfigurationError(f"Configuration '{name}' for '{key}' must be {expected_label}.")
        if spec.optional_dependency:
            try:
                __import__(spec.optional_dependency)
            except ImportError as exc:
                raise ConfigurationError(f"Component '{key}' requires optional dependency '{spec.optional_dependency}'. Install the matching RCAG extra if provided.") from exc
        return spec

    def create(self, component_id: str, component_type: str, **config):
        self.validate_config(component_id, component_type, **config)
        key = component_id.strip().lower()
        spec = self._components[key]
        try:
            return spec.factory(**config)
        except ConfigurationError:
            raise
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"Invalid configuration for component '{key}': {type(exc).__name__}: {exc}") from exc

    def spec(self, component_id: str):
        try:
            return self._components[component_id.strip().lower()]
        except KeyError as exc:
            raise ConfigurationError(f"Unknown component '{component_id}'.") from exc

    def describe(self):
        return [{"component_id": x.component_id, "component_type": x.component_type, "capabilities": sorted(x.capabilities), "optional_dependency": x.optional_dependency, "config_schema": {k: (" | ".join(t.__name__ for t in v) if isinstance(v, tuple) else v.__name__) for k, v in x.config_schema.items()}, "stage_id": x.stage_id, "input_contract": x.input_contract, "output_contract": x.output_contract, "version": x.version, "built_in": x.built_in} for x in sorted(self._components.values(), key=lambda y: y.component_id)]

registry = ComponentRegistry()

def _register_builtins():
    from .chunking import RecursiveChunker, HierarchicalChunker
    from .cleaning import TextCleaner
    from .embedding import TfidfEmbedder, SentenceTransformerEmbedder, OpenAICompatibleEmbedder
    from .generation import OpenAICompatibleGenerator
    from .ingestion import LocalFileIngestor
    from .vector_store import SQLiteVectorStore, FaissVectorStore, QdrantVectorStore
    from .retrieval import LexicalReranker, CrossEncoderReranker, ContextAssembler, DenseRetrievalStrategy, HybridRetrievalStrategy
    from .sparse import BM25Index
    from .metadata import SourceMetadataEnricher
    from .query import NormalizeQueryTransformer
    from .parsing import default_parser_registry
    builtins = [
        ("local-files", "ingestor", LocalFileIngestor, {"bounded_read", "provenance"}, None, {"max_file_bytes": int}),
        ("text-cleaner", "cleaner", TextCleaner, {"unicode_normalization", "provenance"}, None, {"unicode_form": str, "remove_boilerplate": bool}),
        ("default-parsers", "parser", default_parser_registry, {"html", "csv", "json", "extension_dispatch", "provenance"}, None, {}),
        ("recursive", "chunker", RecursiveChunker, {"offsets", "overlap", "matrix_text_windows"}, None, {"chunk_size": int, "overlap": int}),
        ("hierarchical", "chunker", HierarchicalChunker, {"tree_hierarchy", "parent_child", "provenance", "deterministic"}, None, {"parent_chunk_size": int, "child_chunk_size": int, "overlap": int}),
        ("tfidf", "embedder", TfidfEmbedder, {"batch", "deterministic", "local", "sparse_semantics"}, None, {"max_features": int}),
        ("sentence-transformers", "embedder", SentenceTransformerEmbedder, {"batch", "neural", "local"}, "sentence_transformers", {"model_name": str, "device": str}),
        ("openai-compatible-embeddings", "embedder", OpenAICompatibleEmbedder, {"batch", "remote_endpoint", "usage_when_reported"}, None, {"base_url": str, "model": str, "api_key_env": (str, type(None)), "timeout": (int, float), "batch_size": int}),
        ("sqlite", "vector_store", SQLiteVectorStore, {"persistence", "dense_search", "metadata_filter", "upsert", "delete", "local", "candidate_texts"}, None, {"path": str, "vector_dim": (int, type(None))}),
        ("faiss", "vector_store", FaissVectorStore, {"persistence", "dense_search", "local", "candidate_texts"}, "faiss", {"path": str, "vector_dim": int}),
        ("qdrant", "vector_store", QdrantVectorStore, {"persistence", "dense_search", "metadata_filter", "upsert", "delete", "service_backed"}, "qdrant_client", {"path": str, "vector_dim": int, "collection": str, "url": (str, type(None)), "api_key_env": (str, type(None)), "timeout": (int, float)}),
        ("openai-compatible", "generator", OpenAICompatibleGenerator, {"generation", "remote_endpoint", "async"}, None, {"base_url": str, "model": str, "api_key_env": (str, type(None)), "timeout": (int, float), "temperature": (int, float), "max_tokens": int, "system_prompt": str, "allow_private_endpoint": bool}),
        ("lexical", "reranker", LexicalReranker, {"reranking", "local", "deterministic"}, None, {"query_weight": (int, float)}),
        ("cross-encoder", "reranker", CrossEncoderReranker, {"reranking", "neural", "cross_encoder"}, "sentence_transformers", {"model_name": str, "device": str, "batch_size": int}),
        ("bm25", "sparse_index", BM25Index, {"sparse_search", "inverted_index", "persistence", "metadata_filter", "upsert", "delete"}, None, {"path": str, "k1": (int, float), "b": (int, float)}),
        ("source-metadata", "metadata_enricher", SourceMetadataEnricher, {"metadata_enrichment", "deterministic", "provenance"}, None, {}),
        ("normalize-query", "query_transformer", NormalizeQueryTransformer, {"query_transformation", "deterministic", "local"}, None, {}),
        ("dense", "retrieval_strategy", DenseRetrievalStrategy, {"retrieval_strategy", "dense", "deterministic"}, None, {}),
        ("hybrid", "retrieval_strategy", HybridRetrievalStrategy, {"retrieval_strategy", "dense_sparse_fusion", "rrf", "deterministic"}, None, {"rrf_k": int}),
        ("default", "context_assembler", ContextAssembler, {"context_assembly", "deduplication", "source_attribution"}, None, {"max_chars": int, "separator": str, "max_tokens": (int, type(None)), "tokenizer_encoding": (str, type(None))}),
    ]
    for component_id, component_type, factory, capabilities, optional_dependency, schema in builtins:
        stage_id = "retrieval" if component_type == "retrieval_strategy" else "context_assembly" if component_type == "context_assembler" else None
        input_contract = "DenseCandidates|SparseCandidates" if component_type == "retrieval_strategy" else "RetrievalBatch" if component_type == "context_assembler" else None
        output_contract = "RetrievalBatch" if component_type == "retrieval_strategy" else "GenerationInput" if component_type == "context_assembler" else None
        registry.register(component_id, component_type, factory, capabilities, optional_dependency, schema,
                          stage_id=stage_id, input_contract=input_contract, output_contract=output_contract, built_in=True)

_register_builtins()

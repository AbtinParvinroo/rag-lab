"""Resolve a versioned pipeline definition into a validated execution graph."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from ..core import ConfigurationError
from ..pipeline import RAGConfig
from ..registry import ComponentRegistry, registry as default_registry
from .yaml_parser import load_pipeline_definition
from .execution_plan import ExecutionPlan, make_execution_plan

# Contract labels describe stable stage boundaries. Multi-input stages list the
# compatible contract from any direct dependency; the RAG runtime coordinates the
# index handle and query independently at retrieval time.
STAGE_TYPES = {
    "ingestion": {"local-files": ("PathInput", "DocumentBatch", "ingestor", "local-files")},
    "parsing": {"default": ("DocumentBatch", "DocumentBatch", "parser", "default-parsers")},
    "cleaning": {"text-cleaner": ("DocumentBatch", "DocumentBatch", "cleaner", "text-cleaner")},
    "metadata_enrichment": {"source-metadata": ("DocumentBatch", "DocumentBatch", "metadata_enricher", "source-metadata")},
    "chunking": {"recursive": ("DocumentBatch", "ChunkBatch", "chunker", "recursive"), "hierarchical": ("DocumentBatch", "ChunkBatch", "chunker", "hierarchical")},
    "embedding": {
        "tfidf": ("ChunkBatch", "VectorBatch", "embedder", "tfidf"),
        "sentence-transformers": ("ChunkBatch", "VectorBatch", "embedder", "sentence-transformers"),
        "openai-compatible-embeddings": ("ChunkBatch", "VectorBatch", "embedder", "openai-compatible-embeddings"),
    },
    "indexing": {
        "sqlite": ("VectorBatch", "IndexHandle", "vector_store", "sqlite"),
        "faiss": ("VectorBatch", "IndexHandle", "vector_store", "faiss"),
        "qdrant": ("VectorBatch", "IndexHandle", "vector_store", "qdrant"),
    },
    "query_transformation": {"normalize-query": ("QueryInput", "QueryInput", "query_transformer", "normalize-query")},
    "retrieval": {"dense": ("IndexHandle|VectorBatch|QueryInput", "RetrievalBatch", "retrieval_strategy", "dense"), "hybrid": ("IndexHandle|VectorBatch|QueryInput", "RetrievalBatch", "retrieval_strategy", "hybrid")},
    "reranking": {"lexical": ("RetrievalBatch", "RetrievalBatch", "reranker", "lexical"), "cross-encoder": ("RetrievalBatch", "RetrievalBatch", "reranker", "cross-encoder")},
    "context_assembly": {"default": ("RetrievalBatch", "GenerationInput", "context_assembler", "default")},
    "generation": {"openai-compatible": ("RetrievalBatch|GenerationInput", "GenerationOutput", "generator", "openai-compatible")},
}

@dataclass(frozen=True)
class ResolvedStage:
    stage_id: str
    stage_type: str
    method: str
    config: dict[str, Any]
    depends_on: tuple[str, ...]
    input_contract: str
    output_contract: str
    component_id: str
    component_type: str
    component_version: str

@dataclass(frozen=True)
class CompiledDefinition:
    name: str
    schema_version: int
    config: RAGConfig
    stages: tuple[ResolvedStage, ...]
    normalized: dict[str, Any]
    source_yaml: str

    @property
    def execution_plan(self) -> ExecutionPlan:
        """Return a deterministic immutable snapshot of the validated definition."""
        return make_execution_plan(self)


def _strict_config(data: dict, allowed: set[str], where: str):
    unknown = set(data) - allowed
    if unknown:
        raise ConfigurationError(f"Unknown field(s) in {where}: {', '.join(sorted(unknown))}.")


def _stage_config_to_rag(stage_type: str, method: str, config: dict, rag_values: dict, where: str):
    # Each method has an explicit settings contract; these are not silently ignored.
    maps = {
        "ingestion": {"local-files": {"max_file_bytes": ("max_file_bytes", int)}},
        "parsing": {"default": {}},
        "cleaning": {"text-cleaner": {"unicode_form": ("cleaner_config.unicode_form", str), "remove_boilerplate": ("cleaner_config.remove_boilerplate", bool)}},
        "metadata_enrichment": {"source-metadata": {}},
        "chunking": {"recursive": {"chunk_size": ("chunk_size", int), "overlap": ("chunk_overlap", int)}, "hierarchical": {"parent_chunk_size": ("chunker_config.parent_chunk_size", int), "child_chunk_size": ("chunker_config.child_chunk_size", int), "overlap": ("chunker_config.overlap", int)}},
        "embedding": {
            "tfidf": {"max_features": ("max_features", int)},
            "sentence-transformers": {"model_name": ("embedder_config.model_name", str), "device": ("embedder_config.device", str)},
            "openai-compatible-embeddings": {"base_url": ("embedder_config.base_url", str), "model": ("embedder_config.model", str), "api_key_env": ("embedder_config.api_key_env", (str, type(None))), "timeout": ("embedder_config.timeout", (int, float)), "batch_size": ("embedder_config.batch_size", int)},
        },
        "indexing": {
            "sqlite": {},
            "faiss": {},
            "qdrant": {"collection": ("vector_store_config.collection", str), "url": ("vector_store_config.url", (str, type(None))), "api_key_env": ("vector_store_config.api_key_env", (str, type(None))), "timeout": ("vector_store_config.timeout", (int, float))},
        },
        "query_transformation": {"normalize-query": {}},
        "retrieval": {"dense": {"top_k": ("top_k", int), "min_score": ("min_score", (int, float))}, "hybrid": {"top_k": ("top_k", int), "min_score": ("min_score", (int, float)), "rrf_k": ("rrf_k", int)}},
        "reranking": {"lexical": {"query_weight": ("reranker_config.query_weight", (int, float))}, "cross-encoder": {"model_name": ("reranker_config.model_name", str), "device": ("reranker_config.device", str), "batch_size": ("reranker_config.batch_size", int)}},
        "context_assembly": {"default": {"max_chars": ("context_max_chars", int), "max_tokens": ("context_max_tokens", (int, type(None))), "tokenizer_encoding": ("context_tokenizer_encoding", (str, type(None))), "separator": ("context_assembler_config.separator", str)}},
        "generation": {"openai-compatible": {"base_url": ("llm_base_url", str), "model": ("llm_model", str), "api_key_env": ("llm_api_key_env", (str, type(None))), "timeout": ("llm_timeout", (int, float)), "max_tokens": ("llm_max_tokens", int), "system_prompt": ("system_prompt", str), "temperature": ("generation_config.temperature", (int, float)), "allow_private_endpoint": ("generation_config.allow_private_endpoint", bool)}},
    }
    allowed = maps[stage_type][method]
    _strict_config(config, set(allowed), where)
    for key, value in config.items():
        target, expected = allowed[key]
        if not isinstance(value, expected) or (expected is int and isinstance(value, bool)) or (isinstance(expected, tuple) and int in expected and isinstance(value, bool)):
            expected_name = expected.__name__ if isinstance(expected, type) else " or ".join(item.__name__ for item in expected)
            raise ConfigurationError(f"{where}.config.{key} must be {expected_name}.")
        path = target.split(".")
        cursor = rag_values
        for segment in path[:-1]:
            cursor = cursor.setdefault(segment, {})
        cursor[path[-1]] = value
    # Set the actual selected implementation through existing RAGConfig fields.
    selected = {
        "ingestion": ("ingestor_id", "local-files"),
        "cleaning": ("cleaner_id", "text-cleaner"),
        "metadata_enrichment": ("metadata_enricher_id", "source-metadata"),
        "chunking": ("chunker_id", method),
        "embedding": ("embedder_id", method),
        "indexing": ("vector_store_id", method),
        "query_transformation": ("query_transformer_id", method),
        "retrieval": ("retrieval_strategy_id", method),
        "reranking": ("reranker_id", method),
        "generation": ("generation_id", method),
        "context_assembly": ("context_assembler_id", method),
    }
    if stage_type in selected:
        field, value = selected[stage_type]
        rag_values[field] = value
        if stage_type == "retrieval":
            rag_values["retrieval_mode"] = method
    if stage_type == "ingestion":
        rag_values.setdefault("ingestor_config", {})
    elif stage_type == "parsing":
        pass
    elif stage_type == "cleaning":
        rag_values.setdefault("cleaner_config", {})
    elif stage_type == "metadata_enrichment":
        rag_values.setdefault("metadata_enricher_config", {})
    elif stage_type == "chunking":
        rag_values.setdefault("chunker_config", {})
    elif stage_type == "embedding":
        rag_values.setdefault("embedder_config", {})
    elif stage_type == "indexing":
        rag_values.setdefault("vector_store_config", {})
    elif stage_type == "retrieval" and method == "hybrid":
        rag_values["retrieval_mode"] = "hybrid"
    elif stage_type == "reranking":
        rag_values.setdefault("reranker_config", {})
    elif stage_type == "generation":
        rag_values.setdefault("generation_config", {})
    elif stage_type == "context_assembly":
        rag_values.setdefault("context_assembler_config", {})


def compile_definition(path_or_text, *, from_text=False, component_registry: ComponentRegistry | None = None) -> CompiledDefinition:
    from ..stage_catalog import StageCatalog
    stage_catalog = component_registry if isinstance(component_registry, StageCatalog) else None
    definition = load_pipeline_definition(path_or_text, from_text=from_text, stage_catalog=stage_catalog)
    if definition["schema_version"] == "2":
        from .dag_v2 import compile_graph_definition
        return compile_graph_definition(definition, stage_catalog=stage_catalog)
    active_registry = component_registry or default_registry
    pipeline = definition["pipeline"]
    base_config = pipeline["config"]
    allowed_config = set(RAGConfig.__dataclass_fields__)
    _strict_config(base_config, allowed_config, "pipeline.config")
    rag_values = dict(base_config)
    stages_raw = pipeline["stages"]
    stage_ids = [item["id"] for item in stages_raw]
    if len(stage_ids) != len(set(stage_ids)):
        raise ConfigurationError("pipeline.stages contains duplicate stage IDs.")
    canonical_order = ["ingestion", "parsing", "cleaning", "metadata_enrichment", "chunking", "embedding", "indexing", "query_transformation", "retrieval", "reranking", "context_assembly", "generation"]
    stage_by_type = {}
    supplied_order = []
    for item in stages_raw:
        if item["type"] in stage_by_type:
            raise ConfigurationError(f"Only one selected processor is allowed per stage type in schema version 1: '{item['type']}'.")
        if item["type"] not in canonical_order:
            raise ConfigurationError(f"Unknown stage type '{item['type']}'.")
        stage_by_type[item["type"]] = item
        supplied_order.append(canonical_order.index(item["type"]))
    if supplied_order != sorted(supplied_order):
        raise ConfigurationError("pipeline.stages must follow the canonical execution order: ingestion, parsing, cleaning, metadata_enrichment, chunking, embedding, indexing, query_transformation, retrieval, reranking, context_assembly, generation.")
    default_methods = {
        "ingestion": base_config.get("ingestor_id", "local-files"),
        "parsing": "default",
        "cleaning": base_config.get("cleaner_id", "text-cleaner"),
        "metadata_enrichment": base_config.get("metadata_enricher_id", "source-metadata"),
        "chunking": base_config.get("chunker_id", "recursive"),
        "embedding": base_config.get("embedder_id", "tfidf"),
        "indexing": base_config.get("vector_store_id", "sqlite"),
        "query_transformation": base_config.get("query_transformer_id"),
        "retrieval": base_config.get("retrieval_strategy_id") or base_config.get("retrieval_mode", "dense"),
        "reranking": base_config.get("reranker_id"),
        "context_assembly": "default",
        "generation": base_config.get("generation_id", "openai-compatible"),
    }
    required_types = {"ingestion", "parsing", "cleaning", "metadata_enrichment", "chunking", "embedding", "indexing", "retrieval", "context_assembly", "generation"}
    expanded_stages = []
    for stage_type in canonical_order:
        supplied = stage_by_type.get(stage_type)
        if supplied is not None:
            expanded_stages.append(supplied)
            continue
        method = default_methods[stage_type]
        if stage_type not in required_types and not method:
            continue
        expanded_stages.append({"id": f"__rcag_default_{stage_type}", "type": stage_type,
                                "method": method, "config": {}, "depends_on": []})
    expanded_ids = [item["id"] for item in expanded_stages]
    if len(expanded_ids) != len(set(expanded_ids)):
        raise ConfigurationError("A user stage ID conflicts with a compiler-generated default stage ID.")
    definition["pipeline"]["stages"] = expanded_stages
    stages_raw = expanded_stages
    resolved = []
    previous_id = None
    known = {}
    for index, item in enumerate(stages_raw):
        where = f"pipeline.stages[{index}] ('{item['id']}')"
        stage_type, method = item["type"], item["method"]
        if stage_type not in STAGE_TYPES:
            raise ConfigurationError(f"{where}: unknown stage type '{stage_type}'.")
        custom_component = False
        if method in STAGE_TYPES[stage_type]:
            input_contract, output_contract, component_type, component_id = STAGE_TYPES[stage_type][method]
        else:
            expected_type = {
                "ingestion": "ingestor", "cleaning": "cleaner",
                "metadata_enrichment": "metadata_enricher", "chunking": "chunker",
                "embedding": "embedder", "indexing": "vector_store", "retrieval": "retrieval_strategy",
                "query_transformation": "query_transformer", "reranking": "reranker", "generation": "generator", "context_assembly": "context_assembler",
            }.get(stage_type)
            try:
                candidate = active_registry.spec(method)
            except ConfigurationError:
                candidate = None
            if candidate is None or expected_type is None or candidate.component_type != expected_type or candidate.stage_id != stage_type:
                raise ConfigurationError(f"{where}: unsupported or incompatible method '{method}' for stage type '{stage_type}'.")
            input_contract, output_contract = candidate.input_contract, candidate.output_contract
            component_type, component_id = candidate.component_type, candidate.component_id
            custom_component = True
        config = dict(item["config"])
        if custom_component:
            field_map = {
                "ingestion": ("ingestor_id", "ingestor_config"),
                "cleaning": ("cleaner_id", "cleaner_config"),
                "metadata_enrichment": ("metadata_enricher_id", "metadata_enricher_config"),
                "chunking": ("chunker_id", "chunker_config"),
                "embedding": ("embedder_id", "embedder_config"),
                "indexing": ("vector_store_id", "vector_store_config"),
                "query_transformation": ("query_transformer_id", "query_transformer_config"),
                "reranking": ("reranker_id", "reranker_config"),
                "generation": ("generation_id", "generation_config"),
                "retrieval": ("retrieval_strategy_id", "retrieval_strategy_config"),
                "context_assembly": ("context_assembler_id", "context_assembler_config"),
            }
            id_field, config_field = field_map[stage_type]
            effective_component_config = config if config else dict(rag_values.get(config_field, {}))
            active_registry.validate_config(component_id, component_type, **effective_component_config)
            rag_values[id_field] = component_id
            if config or config_field not in rag_values:
                rag_values[config_field] = dict(config)
            if stage_type == "indexing" and "path" in candidate.config_schema:
                rag_values[config_field] = {key: value for key, value in rag_values.get(config_field, {}).items() if key not in {"path", "vector_dim"}}
            version = candidate.version
        elif stage_type == "retrieval":
            # Retrieval strategy is registry-constructed inside the existing RAG engine.
            _stage_config_to_rag(stage_type, method, config, rag_values, where)
            spec = active_registry.spec(component_id)
            if spec.component_type != component_type:
                raise ConfigurationError(f"{where}: registry component '{component_id}' has type '{spec.component_type}', expected '{component_type}'.")
            active_registry.validate_config(component_id, component_type, **({"rrf_k": rag_values.get("rrf_k", 60)} if method == "hybrid" else {}))
            version = spec.version
        elif stage_type == "context_assembly":
            _stage_config_to_rag(stage_type, method, config, rag_values, where)
            spec = active_registry.spec(component_id)
            if spec.component_type != component_type:
                raise ConfigurationError(f"{where}: registry component '{component_id}' has type '{spec.component_type}', expected '{component_type}'.")
            component_config = {"max_chars": rag_values.get("context_max_chars", 24000), "max_tokens": rag_values.get("context_max_tokens"), "tokenizer_encoding": rag_values.get("context_tokenizer_encoding")} | rag_values.get("context_assembler_config", {})
            active_registry.validate_config(component_id, component_type, **component_config)
            version = spec.version
        else:
            _stage_config_to_rag(stage_type, method, config, rag_values, where)
            spec = active_registry.spec(component_id)
            if spec.component_type != component_type:
                raise ConfigurationError(f"{where}: registry component '{component_id}' has type '{spec.component_type}', expected '{component_type}'.")
            version = spec.version
            # Validate using the same registry config contract used at execution time.
            component_config = dict(config)
            if stage_type == "chunking":
                component_config = ({"chunk_size": rag_values.get("chunk_size", 900), "overlap": rag_values.get("chunk_overlap", 120)} if method == "recursive" else {"parent_chunk_size": rag_values.get("chunker_config", {}).get("parent_chunk_size", 1800), "child_chunk_size": rag_values.get("chunker_config", {}).get("child_chunk_size", 450), "overlap": rag_values.get("chunker_config", {}).get("overlap", 60)})
            elif stage_type == "embedding" and method == "tfidf":
                component_config = {"max_features": rag_values.get("max_features", 20000)}
            elif stage_type == "cleaning":
                component_config = rag_values.get("cleaner_config", {})
            elif stage_type == "generation":
                component_config = dict(rag_values.get("generation_config", {}))
                component_config.update({"base_url": rag_values.get("llm_base_url", "http://localhost:8000/v1"), "model": rag_values.get("llm_model", "local-model"), "api_key_env": rag_values.get("llm_api_key_env"), "timeout": rag_values.get("llm_timeout", 60.0), "max_tokens": rag_values.get("llm_max_tokens", 512), "system_prompt": rag_values.get("system_prompt", "Answer using only the supplied context. If the context does not contain the answer, say you do not know.")})
            elif stage_type == "indexing":
                component_config = {"path": "<generation-managed>"} | ({"vector_dim": 1} if "vector_dim" in spec.config_schema else {}) | rag_values.get("vector_store_config", {})
            elif stage_type == "embedding":
                component_config = rag_values.get("embedder_config", {}) | ({"max_features": rag_values.get("max_features", 20000)} if method == "tfidf" else {})
            elif stage_type == "metadata_enrichment":
                component_config = rag_values.get("metadata_enricher_config", {})
            elif stage_type == "ingestion":
                component_config = {"max_file_bytes": rag_values.get("max_file_bytes", 20_000_000)}
            elif stage_type == "parsing":
                component_config = {}
            elif stage_type == "query_transformation":
                component_config = rag_values.get("query_transformer_config", {})
            elif stage_type == "reranking":
                component_config = rag_values.get("reranker_config", {})
            active_registry.validate_config(component_id, component_type, **component_config)
        if item["depends_on"]:
            dependencies = tuple(item["depends_on"])
        else:
            accepted_contracts = set(input_contract.split("|"))
            matching = [known_id for known_id, known_stage in known.items() if known_stage.output_contract in accepted_contracts]
            # Select the latest producer for each accepted contract. This allows the
            # query branch to be independent of the document/index branch while keeping
            # schema-v1 configuration concise and deterministic.
            latest_by_contract = {}
            for known_id in matching:
                latest_by_contract[known[known_id].output_contract] = known_id
            dependencies = tuple(latest_by_contract.values())
        if len(set(dependencies)) != len(dependencies):
            raise ConfigurationError(f"{where}: duplicate dependency IDs.")
        for dep in dependencies:
            if dep not in known:
                raise ConfigurationError(f"{where}: dependency '{dep}' must refer to an earlier stage; forward references and cycles are unsupported in schema version 1.")
            dep_output = known[dep].output_contract
            if dep_output not in input_contract.split("|"):
                raise ConfigurationError(f"{where}: contract mismatch; stage '{dep}' outputs {dep_output}, but '{item['id']}' accepts {input_contract}.")
        stage = ResolvedStage(item["id"], stage_type, method, config, dependencies, input_contract, output_contract, component_id, component_type, version)
        resolved.append(stage)
        known[item["id"]] = stage
        previous_id = item["id"]
    # Config fields set by stage definitions are validated by the original public config contract.
    config_obj = RAGConfig(**rag_values).validate(active_registry)
    if from_text:
        source_yaml = str(path_or_text)
    else:
        from pathlib import Path
        source_yaml = Path(path_or_text).expanduser().read_text(encoding="utf-8")
    return CompiledDefinition(pipeline["name"], 1, config_obj, tuple(resolved), definition, source_yaml)

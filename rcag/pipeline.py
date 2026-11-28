import asyncio
import json
import sqlite3
import time
import hashlib
import os
import shutil
import tempfile
import threading
import uuid
import contextvars
from dataclasses import dataclass, field
from pathlib import Path
from .cleaning import TextCleaner
from .core import ConfigurationError, ComponentError, Document, Chunk, PipelineResult, RetrievedChunk
from .registry import registry
from .concurrency import ReadWriteLock

_RAG_TRACE_ID = contextvars.ContextVar("rcag_pipeline_trace_id", default=None)

@dataclass
class RAGConfig:
    schema_version: int = 1
    chunk_size: int = 900
    chunk_overlap: int = 120
    max_file_bytes: int = 20_000_000
    max_features: int = 20000
    top_k: int = 5
    min_score: float = 1e-12
    metadata_filter: dict | None = None
    database_path: str = "./data/rcag.sqlite3"
    embedder_path: str = "./data/tfidf.json"
    llm_base_url: str = "http://localhost:8000/v1"
    llm_model: str = "local-model"
    llm_api_key_env: str | None = None
    llm_timeout: float = 60.0
    llm_max_tokens: int = 512
    system_prompt: str = "Answer using only the supplied context. If the context does not contain the answer, say you do not know."
    ingestor_id: str = "local-files"
    ingestor_config: dict = field(default_factory=dict)
    cleaner_id: str = "text-cleaner"
    cleaner_config: dict = field(default_factory=dict)
    metadata_enricher_id: str = "source-metadata"
    metadata_enricher_config: dict = field(default_factory=dict)
    query_transformer_id: str | None = None
    query_transformer_config: dict = field(default_factory=dict)
    chunker_id: str = "recursive"
    chunker_config: dict = field(default_factory=dict)
    embedder_id: str = "tfidf"
    embedder_config: dict = field(default_factory=dict)
    vector_store_id: str = "sqlite"
    vector_store_config: dict = field(default_factory=dict)
    generation_id: str = "openai-compatible"
    generation_config: dict = field(default_factory=dict)
    retrieval_mode: str = "dense"
    retrieval_strategy_id: str | None = None
    retrieval_strategy_config: dict = field(default_factory=dict)
    sparse_index_id: str = "bm25"
    sparse_index_config: dict = field(default_factory=dict)
    rrf_k: int = 60
    context_max_chars: int = 24000
    context_assembler_id: str = "default"
    context_assembler_config: dict = field(default_factory=dict)
    context_max_tokens: int | None = None
    context_tokenizer_encoding: str | None = None
    reranker_id: str | None = None
    reranker_config: dict = field(default_factory=dict)
    reranker_top_k: int = 5
    cache_enabled: bool = False
    cache_max_entries: int = 256
    output_required_fields: list[str] = field(default_factory=list)
    output_field_types: dict[str, str] = field(default_factory=dict)
    validate_citations: bool = False
    graph_enabled: bool = False
    graph_max_depth: int = 1
    graph_max_candidates: int = 5
    graph_max_branching: int = 10
    hierarchical_expand_parents: bool = False
    hierarchical_max_parents: int = 2
    grounding_mode: str | None = None
    grounding_policy: str = "report"
    grounding_max_attempts: int = 1

    def validate(self, component_registry=None):
        active_registry = component_registry or registry
        integer_fields = ("schema_version", "chunk_size", "chunk_overlap", "max_file_bytes", "max_features", "top_k", "rrf_k", "context_max_chars", "reranker_top_k", "cache_max_entries", "llm_max_tokens", "graph_max_depth", "graph_max_candidates", "graph_max_branching", "hierarchical_max_parents", "grounding_max_attempts")
        for name in integer_fields:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ConfigurationError(f"{name} must be an integer.")
        if self.context_max_tokens is not None and (not isinstance(self.context_max_tokens, int) or isinstance(self.context_max_tokens, bool)):
            raise ConfigurationError("context_max_tokens must be an integer or null.")
        for name in ("min_score", "llm_timeout"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ConfigurationError(f"{name} must be numeric.")
        for name in ("cache_enabled", "validate_citations", "graph_enabled", "hierarchical_expand_parents"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigurationError(f"{name} must be a boolean.")
        for name in ("ingestor_config", "cleaner_config", "metadata_enricher_config", "query_transformer_config", "chunker_config", "embedder_config", "vector_store_config", "generation_config", "reranker_config", "sparse_index_config", "context_assembler_config", "retrieval_strategy_config", "output_field_types"):
            if not isinstance(getattr(self, name), dict):
                raise ConfigurationError(f"{name} must be a mapping.")
        if self.metadata_filter is not None and not isinstance(self.metadata_filter, dict):
            raise ConfigurationError("metadata_filter must be a mapping or null.")
        if not isinstance(self.output_required_fields, list) or not all(isinstance(value, str) for value in self.output_required_fields):
            raise ConfigurationError("output_required_fields must be a list of strings.")
        for name in ("database_path", "embedder_path", "llm_base_url", "llm_model", "system_prompt", "ingestor_id", "cleaner_id", "metadata_enricher_id", "chunker_id", "embedder_id", "vector_store_id", "generation_id", "retrieval_mode", "sparse_index_id", "context_assembler_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ConfigurationError(f"{name} must be a non-empty string.")
        for name in ("llm_api_key_env", "reranker_id", "context_tokenizer_encoding", "query_transformer_id", "retrieval_strategy_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ConfigurationError(f"{name} must be a non-empty string or null.")
        if self.schema_version != 1:
            raise ConfigurationError(f"Unsupported RAG configuration schema_version '{self.schema_version}'. Supported version: 1.")
        if self.chunk_size < 1 or self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ConfigurationError("Invalid chunk size/overlap.")
        if self.llm_timeout <= 0:
            raise ConfigurationError("llm_timeout must be positive.")
        if self.top_k < 1 or self.max_features < 1 or self.max_file_bytes < 1 or self.rrf_k < 1 or self.context_max_chars < 1:
            raise ConfigurationError("top_k, max_features, max_file_bytes, rrf_k, and context_max_chars must be positive.")
        if not 0 <= self.min_score <= 1:
            raise ConfigurationError("min_score must be between 0 and 1.")
        if not 0 <= self.graph_max_depth <= 4 or not 1 <= self.graph_max_candidates <= 100 or not 1 <= self.graph_max_branching <= 100 or not 1 <= self.hierarchical_max_parents <= 50:
            raise ConfigurationError("Evidence traversal and parent expansion bounds invalid")
        if self.hierarchical_expand_parents and self.chunker_id != "hierarchical":
            raise ConfigurationError("Parent expansion requires hierarchical chunker")
        if self.grounding_mode not in {None, "citations", "exact_quotes"}:
            raise ConfigurationError("grounding_mode must be null, citations or exact_quotes")
        if self.grounding_policy not in {"report", "abstain"}:
            raise ConfigurationError("grounding_policy must be report or abstain")
        if self.grounding_policy == "abstain" and self.grounding_mode != "exact_quotes":
            raise ConfigurationError("Abstention requires exact quote grounding, not citation membership")
        if not 1 <= self.grounding_max_attempts <= 3:
            raise ConfigurationError("grounding_max_attempts must be 1..3")
        if self.retrieval_mode not in {"dense", "hybrid"}:
            raise ConfigurationError("retrieval_mode must be 'dense' or 'hybrid'.")
        if self.retrieval_strategy_id in {"dense", "hybrid"} and self.retrieval_strategy_id != self.retrieval_mode:
            raise ConfigurationError("Built-in retrieval_strategy_id must match retrieval_mode; use a custom registered strategy ID for replacements.")
        effective_context_config = {"max_chars": self.context_max_chars, "max_tokens": self.context_max_tokens,
                                    "tokenizer_encoding": self.context_tokenizer_encoding} | self.context_assembler_config
        if (effective_context_config.get("max_tokens") is None) != (effective_context_config.get("tokenizer_encoding") is None):
            raise ConfigurationError("Effective context assembler max_tokens and tokenizer_encoding must be configured together.")
        if not isinstance(effective_context_config.get("max_chars"), int) or isinstance(effective_context_config.get("max_chars"), bool) or effective_context_config["max_chars"] < 1:
            raise ConfigurationError("Effective context assembler max_chars must be a positive integer.")
        if self.reranker_top_k < 1:
            raise ConfigurationError("reranker_top_k must be positive.")
        if (self.context_max_tokens is None) != (self.context_tokenizer_encoding is None):
            raise ConfigurationError("context_max_tokens and context_tokenizer_encoding must be configured together.")
        if self.context_max_tokens is not None and self.context_max_tokens < 1:
            raise ConfigurationError("context_max_tokens must be positive.")
        if self.cache_max_entries < 1:
            raise ConfigurationError("cache_max_entries must be positive.")
        if not all(isinstance(key, str) and key for key in self.output_field_types):
            raise ConfigurationError("output_field_types keys must be non-empty strings.")
        allowed_output_types = {"str", "int", "float", "bool", "list", "dict"}
        unknown_output_types = set(self.output_field_types.values()) - allowed_output_types
        if unknown_output_types:
            raise ConfigurationError(f"Unsupported output field types: {', '.join(sorted(unknown_output_types))}.")
        if set(self.output_required_fields) - set(self.output_field_types):
            raise ConfigurationError("Every required output field must have a declared output type.")
        if self.validate_citations and self.output_field_types.get("citations") != "list":
            raise ConfigurationError("validate_citations requires output_field_types['citations'] = 'list'.")
        components = [(self.ingestor_id, "ingestor"), (self.cleaner_id, "cleaner"), (self.metadata_enricher_id, "metadata_enricher"), (self.chunker_id, "chunker"), (self.embedder_id, "embedder"), (self.vector_store_id, "vector_store"), (self.generation_id, "generator"), (self.retrieval_strategy_id or self.retrieval_mode, "retrieval_strategy"), (self.context_assembler_id, "context_assembler")]
        if self.reranker_id:
            components.append((self.reranker_id, "reranker"))
        if self.query_transformer_id:
            components.append((self.query_transformer_id, "query_transformer"))
        for component_id, kind in components:
            spec = active_registry.spec(component_id)
            if spec.component_type != kind:
                raise ConfigurationError(f"Configured component '{component_id}' must have type '{kind}'.")
        store_spec = active_registry.spec(self.vector_store_id)
        if "persistence" not in store_spec.capabilities or "path" not in store_spec.config_schema:
            raise ConfigurationError(f"Vector store '{self.vector_store_id}' must declare persistence capability and a generation-managed path config field.")
        if "path" in self.vector_store_config or "vector_dim" in self.vector_store_config:
            raise ConfigurationError("vector_store_config must not override generation-managed path or vector_dim.")
        if self.retrieval_mode == "hybrid":
            if "path" in self.sparse_index_config:
                raise ConfigurationError("sparse_index_config must not override the generation-managed path.")
            sparse_spec = active_registry.spec(self.sparse_index_id)
            if sparse_spec.component_type != "sparse_index" or "sparse_search" not in sparse_spec.capabilities or "persistence" not in sparse_spec.capabilities or "path" not in sparse_spec.config_schema:
                raise ConfigurationError(f"Configured sparse index '{self.sparse_index_id}' must provide sparse_search, persistence, and a generation-managed path config field.")
            store_capabilities = active_registry.spec(self.vector_store_id).capabilities
            if "dense_search" not in store_capabilities:
                raise ConfigurationError(f"Hybrid retrieval requires vector store '{self.vector_store_id}' to declare 'dense_search' capability.")
        # Validate every configured stage's declared schema before any factory loads models
        # or an index build starts. These are the same schemas used by registry.create().
        configs = [
            (self.ingestor_id, "ingestor", (({"max_file_bytes": self.max_file_bytes} if self.ingestor_id == "local-files" else {}) | self.ingestor_config)),
            (self.cleaner_id, "cleaner", self.cleaner_config),
            (self.metadata_enricher_id, "metadata_enricher", self.metadata_enricher_config),
            (self.chunker_id, "chunker", (({"chunk_size": self.chunk_size, "overlap": self.chunk_overlap} if self.chunker_id == "recursive" else {}) | self.chunker_config)),
            (self.embedder_id, "embedder", (({"max_features": self.max_features} if self.embedder_id == "tfidf" else {}) | self.embedder_config)),
            (self.vector_store_id, "vector_store", ({"path": "<generation-managed>"} | ({"vector_dim": 1} if "vector_dim" in active_registry.spec(self.vector_store_id).config_schema else {}) | self.vector_store_config)),
            (self.generation_id, "generator", (({"base_url": self.llm_base_url, "model": self.llm_model, "api_key_env": self.llm_api_key_env, "timeout": self.llm_timeout, "max_tokens": self.llm_max_tokens, "system_prompt": self.system_prompt} if self.generation_id == "openai-compatible" else {}) | self.generation_config)),
            (self.retrieval_strategy_id or self.retrieval_mode, "retrieval_strategy", ({"rrf_k": self.rrf_k} if self.retrieval_mode == "hybrid" and (self.retrieval_strategy_id or self.retrieval_mode) == "hybrid" else {}) | self.retrieval_strategy_config),
            (self.context_assembler_id, "context_assembler", ({"max_chars": self.context_max_chars, "max_tokens": self.context_max_tokens, "tokenizer_encoding": self.context_tokenizer_encoding} | self.context_assembler_config)),
        ]
        if self.reranker_id:
            configs.append((self.reranker_id, "reranker", self.reranker_config))
        if self.query_transformer_id:
            configs.append((self.query_transformer_id, "query_transformer", self.query_transformer_config))
        if self.retrieval_mode == "hybrid":
            configs.append((self.sparse_index_id, "sparse_index", {"path": "<generation-managed>"} | self.sparse_index_config))
        for component_id, kind, component_config in configs:
            active_registry.validate_config(component_id, kind, **component_config)
        return self

    def to_dict(self):
        from dataclasses import asdict
        return asdict(self)

    def to_json(self, path):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ConfigurationError("JSON configuration root must be an object.")
        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ConfigurationError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
        result = cls(**data)
        result.validate()
        return result

    @classmethod
    def from_yaml(cls, path):
        try:
            import yaml
        except ImportError as exc:
            raise ConfigurationError("YAML configuration requires the optional 'pyyaml' dependency.") from exc
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ConfigurationError("YAML configuration root must be a mapping.")
        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ConfigurationError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
        return cls(**data).validate()

class RAGPipeline:
    def __init__(self, config: RAGConfig | None = None, generator=None, component_registry=None, parser_registry=None, *, logger=None, user_id=None):
        self.registry = component_registry or registry
        self.logger = logger
        self.user_id = user_id
        self.config = (config or RAGConfig()).validate(self.registry)
        cfg = self.config
        ingestor_config = (({"max_file_bytes": cfg.max_file_bytes} if cfg.ingestor_id == "local-files" else {}) | cfg.ingestor_config)
        self.ingestor = self.registry.create(cfg.ingestor_id, "ingestor", **ingestor_config)
        self.cleaner = self.registry.create(cfg.cleaner_id, "cleaner", **cfg.cleaner_config)
        self.metadata_enricher = self.registry.create(cfg.metadata_enricher_id, "metadata_enricher", **cfg.metadata_enricher_config)
        self.query_transformer = self.registry.create(cfg.query_transformer_id, "query_transformer", **cfg.query_transformer_config) if cfg.query_transformer_id else None
        self.parser_registry = parser_registry or self.registry.create("default-parsers", "parser")
        chunker_config = (({"chunk_size": cfg.chunk_size, "overlap": cfg.chunk_overlap} if cfg.chunker_id == "recursive" else {}) | cfg.chunker_config)
        self.chunker = self.registry.create(cfg.chunker_id, "chunker", **chunker_config)
        embedder_config = (({"max_features": cfg.max_features} if cfg.embedder_id == "tfidf" else {}) | cfg.embedder_config)
        self.embedder = self.registry.create(cfg.embedder_id, "embedder", **embedder_config)
        generation_config = (({"base_url": cfg.llm_base_url, "model": cfg.llm_model, "api_key_env": cfg.llm_api_key_env, "timeout": cfg.llm_timeout, "max_tokens": cfg.llm_max_tokens, "system_prompt": cfg.system_prompt} if cfg.generation_id == "openai-compatible" else {}) | cfg.generation_config)
        self.generator = generator or self.registry.create(cfg.generation_id, "generator", **generation_config)
        self.reranker = self.registry.create(cfg.reranker_id, "reranker", **cfg.reranker_config) if cfg.reranker_id else None
        context_assembler_config = {"max_chars": cfg.context_max_chars, "max_tokens": cfg.context_max_tokens,
                                    "tokenizer_encoding": cfg.context_tokenizer_encoding} | cfg.context_assembler_config
        self.context_assembler = self.registry.create(cfg.context_assembler_id, "context_assembler", **context_assembler_config)
        retrieval_strategy_id = cfg.retrieval_strategy_id or cfg.retrieval_mode
        retrieval_strategy_config = ({"rrf_k": cfg.rrf_k} if cfg.retrieval_mode == "hybrid" and retrieval_strategy_id == "hybrid" else {}) | cfg.retrieval_strategy_config
        self.retrieval_strategy = self.registry.create(retrieval_strategy_id, "retrieval_strategy", **retrieval_strategy_config)
        from .cache import BoundedCache
        self.cache = BoundedCache(cfg.cache_max_entries)
        self.store = None
        self.sparse_index = None
        self._indexed = False
        self._trace = []
        self._index_lock = threading.Lock()
        self._generation_lock = ReadWriteLock()
        self._closed = False
        self._retrieval_local = threading.local()
        self._active_generation = None
        self._evidence = None
        self._manifest_path = Path(cfg.database_path).expanduser().with_suffix(Path(cfg.database_path).suffix + ".manifest.json")
        self._process_lock_path = self._manifest_path.with_suffix(self._manifest_path.suffix + ".lock")

    @property
    def _last_retrieve_cache_hit(self):
        """Backward-compatible accessor for per-thread cache-hit state."""
        return getattr(self._retrieval_local, "cache_hit", False)

    @property
    def _last_retrieval_stage_seconds(self):
        return getattr(self._retrieval_local, "stage_seconds", {})

    def _create_store(self, vector_dim=None, path_override=None, config_override=None):
        config = dict(config_override if config_override is not None else self.config.vector_store_config)
        config["path"] = str(path_override or config.get("path") or self.config.database_path)
        if "vector_dim" in self.registry.spec(self.config.vector_store_id).config_schema:
            config["vector_dim"] = vector_dim
        return self.registry.create(self.config.vector_store_id, "vector_store", **config)

    def _acquire_process_lock(self):
        """Acquire a non-blocking OS lock shared across processes on this index path."""
        self._process_lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self._process_lock_path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise ConfigurationError("Another process is indexing this RCAG index path.") from exc
            else:
                import fcntl
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise ConfigurationError("Another process is indexing this RCAG index path.") from exc
            return handle
        except Exception:
            handle.close()
            raise

    @staticmethod
    def _release_process_lock(handle):
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def _generation_root(self):
        base_path = Path(self.config.database_path).expanduser()
        return base_path.parent / (base_path.name + ".generations")

    def _cleanup_abandoned_staging(self, max_age_seconds=86400):
        root = self._generation_root()
        if not root.exists():
            return
        cutoff = time.time() - max_age_seconds
        for candidate in root.glob(".staging-*"):
            try:
                if candidate.stat().st_mtime < cutoff:
                    shutil.rmtree(candidate)
            except OSError:
                continue

    def _configuration_fingerprint(self, embedder):
        identity = {"embedder_id": self.config.embedder_id, "embedder_config": self.config.embedder_config, "chunker_id": self.config.chunker_id, "chunker_config": self.config.chunker_config, "chunk_size": self.config.chunk_size, "chunk_overlap": self.config.chunk_overlap, "embedder_class": type(embedder).__module__ + "." + type(embedder).__qualname__, "model_name": getattr(embedder, "model_name", None), "max_features": getattr(embedder, "max_features", None), "vocabulary_hash": hashlib.sha256(json.dumps(getattr(embedder, "vocabulary", {}), sort_keys=True).encode()).hexdigest() if hasattr(embedder, "vocabulary") else None, "dimension": getattr(embedder, "dimension", None)}
        return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    @staticmethod
    def _fsync_directory(directory):
        """Best-effort directory-entry durability after atomic rename."""
        try:
            descriptor = os.open(str(directory), os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError:
            # Some platforms/filesystems do not support opening directories.
            return

    def _index_pipeline_fingerprint(self):
        parser_map = getattr(self.parser_registry, "_parsers", {})
        parser_identity = {}
        for suffix, parser in sorted(parser_map.items()):
            parser_identity[suffix] = getattr(parser, "__module__", type(parser).__module__) + "." + getattr(parser, "__qualname__", type(parser).__qualname__)
        identity = {
            "ingestor_id": self.config.ingestor_id, "ingestor_config": self.config.ingestor_config,
            "max_file_bytes": self.config.max_file_bytes,
            "cleaner_id": self.config.cleaner_id, "cleaner_config": self.config.cleaner_config,
            "metadata_enricher_id": self.config.metadata_enricher_id,
            "metadata_enricher_config": self.config.metadata_enricher_config,
            "chunker_id": self.config.chunker_id, "chunker_config": self.config.chunker_config,
            "chunk_size": self.config.chunk_size, "chunk_overlap": self.config.chunk_overlap,
            "parser_identity": parser_identity,
            "retrieval_mode": self.config.retrieval_mode,
            "query_transformer_id": self.config.query_transformer_id,
            "query_transformer_config": self.config.query_transformer_config,
            "sparse_index_id": self.config.sparse_index_id if self.config.retrieval_mode == "hybrid" else None,
            "sparse_index_config": self.config.sparse_index_config if self.config.retrieval_mode == "hybrid" else None,
            "vector_store_id": self.config.vector_store_id,
            "vector_store_config": self.config.vector_store_config,
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _atomic_json(self, target, payload):
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_path = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, target)
            self._fsync_directory(target.parent)
        finally:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)

    def _trace_operation(self, stage_id, callback, *args):
        if self.logger is None:
            return callback(*args)
        active = _RAG_TRACE_ID.get()
        trace_id = active or uuid.uuid4().hex
        token = _RAG_TRACE_ID.set(trace_id)
        context = {"trace_id": trace_id, "execution_id": trace_id,
                   "pipeline_id": "legacy-rag", "user_id": self.user_id,
                   "stage_id": stage_id, "method_id": stage_id}
        started = time.perf_counter()
        try:
            self.logger.emit(event="stage_started", state="running", **context)
            try:
                outcome = callback(*args)
            except BaseException as exc:
                self.logger.emit(event="stage_finished", state="failed", error_type=type(exc).__name__,
                                 duration_seconds=time.perf_counter() - started, **context)
                raise
            self.logger.emit(event="stage_finished", state="succeeded",
                             duration_seconds=time.perf_counter() - started, **context)
            return outcome
        finally:
            _RAG_TRACE_ID.reset(token)

    def index(self, path):
        return self._trace_operation("indexing", self._index_impl, path)

    def _index_impl(self, path):
        if self._closed:
            raise ConfigurationError("Cannot index with a closed pipeline.")
        if not self._index_lock.acquire(blocking=False):
            raise ConfigurationError("An indexing operation is already running for this pipeline.")
        process_lock_handle = None
        started = time.perf_counter()
        correlation_id = uuid.uuid4().hex
        staging_path = None
        new_store = None
        new_sparse = None
        stage_timings = {}
        try:
            process_lock_handle = self._acquire_process_lock()
            self._cleanup_abandoned_staging()
            stage_started = time.perf_counter()
            documents = []
            component_timings = {"ingestion_seconds": 0.0, "parsing_seconds": 0.0,
                                 "cleaning_seconds": 0.0, "metadata_enrichment_seconds": 0.0}
            source_iterator = iter(self.ingestor.ingest(path))
            while True:
                ingest_started = time.perf_counter()
                try:
                    source_document = next(source_iterator)
                except StopIteration:
                    component_timings["ingestion_seconds"] += time.perf_counter() - ingest_started
                    break
                component_timings["ingestion_seconds"] += time.perf_counter() - ingest_started
                if not isinstance(source_document, Document):
                    raise ComponentError(f"Stage 'ingestion' contract violation: expected Document, got {type(source_document).__name__}.")
                component_started = time.perf_counter()
                parsed_document = self.parser_registry.parse(source_document)
                component_timings["parsing_seconds"] += time.perf_counter() - component_started
                if not isinstance(parsed_document, Document):
                    raise ComponentError("Stage 'parsing' contract violation: parser must return Document.")
                component_started = time.perf_counter()
                cleaned_document = self.cleaner.clean(parsed_document)
                component_timings["cleaning_seconds"] += time.perf_counter() - component_started
                if not isinstance(cleaned_document, Document):
                    raise ComponentError("Stage 'cleaning' contract violation: cleaner must return Document.")
                component_started = time.perf_counter()
                enriched_document = self.metadata_enricher.enrich(cleaned_document)
                component_timings["metadata_enrichment_seconds"] += time.perf_counter() - component_started
                if not isinstance(enriched_document, Document):
                    raise ComponentError("Stage 'metadata_enrichment' contract violation: enricher must return Document.")
                if not isinstance(enriched_document.text, str):
                    raise ComponentError("Stage 'metadata_enrichment' contract violation: Document.text must be a string.")
                if enriched_document.text.strip():
                    documents.append(enriched_document)
            stage_timings.update(component_timings)
            stage_timings["ingest_parse_clean_seconds"] = time.perf_counter() - stage_started
            if not documents:
                raise ConfigurationError("No supported non-empty documents found at the input path.")
            stage_started = time.perf_counter()
            chunks = []
            for document in documents:
                produced_chunks = self.chunker.chunk(document)
                if not isinstance(produced_chunks, (list, tuple)) or not all(isinstance(item, Chunk) for item in produced_chunks):
                    raise ComponentError("Stage 'chunking' contract violation: chunker must return a sequence of Chunk objects.")
                chunks.extend(produced_chunks)
            stage_timings["chunk_seconds"] = time.perf_counter() - stage_started
            if not chunks:
                raise ConfigurationError("Documents produced no chunks.")
            embedder_config = (({"max_features": self.config.max_features} if self.config.embedder_id == "tfidf" else {}) | self.config.embedder_config)
            stage_started = time.perf_counter()
            staged_embedder = self.registry.create(self.config.embedder_id, "embedder", **embedder_config)
            if hasattr(staged_embedder, "fit"):
                staged_embedder.fit([chunk.text for chunk in chunks])
            vectors = staged_embedder.embed_batch([chunk.text for chunk in chunks])
            if len(vectors) != len(chunks) or not vectors:
                raise ConfigurationError("Embedder returned an invalid vector count.")
            dimensions = {len(vector) for vector in vectors}
            if len(dimensions) != 1 or not next(iter(dimensions)):
                raise ConfigurationError("Embedder returned inconsistent or empty vector dimensions.")
            vector_dim = next(iter(dimensions))
            if any(not all(__import__("math").isfinite(float(value)) for value in vector) for vector in vectors):
                raise ConfigurationError("Embedder returned non-finite vector values.")
            stage_timings["embedding_seconds"] = time.perf_counter() - stage_started
            stage_started = time.perf_counter()
            root = self._generation_root()
            root.mkdir(parents=True, exist_ok=True)
            generation_id = uuid.uuid4().hex
            staging_path = root / (".staging-" + generation_id)
            staging_path.mkdir()
            store_path = staging_path / ("index.sqlite3" if self.config.vector_store_id == "sqlite" else "index.faiss" if self.config.vector_store_id == "faiss" else "index")
            store_config = dict(self.config.vector_store_config)
            if self.config.vector_store_id == "qdrant":
                base_collection = store_config.get("collection", "rcag")
                store_config["collection"] = f"{base_collection}__{generation_id}"
            new_store = self._create_store(vector_dim, store_path, store_config)
            new_store.replace_all(chunks, vectors)
            sparse_path = None
            if self.config.retrieval_mode == "hybrid":
                sparse_path = staging_path / "sparse.sqlite3"
                new_sparse = self.registry.create(self.config.sparse_index_id, "sparse_index", path=str(sparse_path), **self.config.sparse_index_config)
                new_sparse.replace_all(chunks)
                if new_sparse.count() != len(chunks):
                    raise ConfigurationError("Staged sparse index count does not match indexed chunks.")
                new_sparse.close()
                new_sparse = None
            if hasattr(staged_embedder, "save"):
                artifact_path = staging_path / "embedder.json"
                staged_embedder.save(str(artifact_path))
            else:
                artifact_path = None
            if hasattr(new_store, "count") and new_store.count() != len(chunks):
                raise ConfigurationError("Staged vector store count does not match indexed chunks.")
            if hasattr(new_store, "records") and len(new_store.records) != len(chunks):
                raise ConfigurationError("Staged vector store record count does not match indexed chunks.")
            from .evidence import build_evidence, EvidenceIndex
            evidence_payload = build_evidence(chunks, graph_enabled=self.config.graph_enabled)
            evidence_path = staging_path / "evidence.json"
            self._atomic_json(evidence_path, evidence_payload)
            staged_evidence = EvidenceIndex(evidence_payload)
            manifest = {"graph_enabled": self.config.graph_enabled, "evidence_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(), "evidence_path": str(evidence_path), "schema_version": 2, "generation_id": generation_id, "status": "complete", "created_at": time.time(), "embedder_id": self.config.embedder_id, "embedder_class": type(staged_embedder).__module__ + "." + type(staged_embedder).__qualname__, "embedder_config_fingerprint": self._configuration_fingerprint(staged_embedder), "index_pipeline_fingerprint": self._index_pipeline_fingerprint(), "vector_dimension": vector_dim, "chunker_id": self.config.chunker_id, "chunk_size": self.config.chunk_size, "chunk_overlap": self.config.chunk_overlap, "vector_store_id": self.config.vector_store_id, "vector_store_config": store_config, "sparse_index_id": self.config.sparse_index_id if self.config.retrieval_mode == "hybrid" else None, "sparse_index_config": self.config.sparse_index_config if self.config.retrieval_mode == "hybrid" else None, "store_path": str(store_path), "sparse_index_path": str(sparse_path) if sparse_path else None, "embedder_artifact_path": str(artifact_path) if artifact_path else None, "document_count": len(documents), "chunk_count": len(chunks)}
            manifest_stage_path = staging_path / "manifest.json"
            self._atomic_json(manifest_stage_path, manifest)
            check = json.loads(manifest_stage_path.read_text(encoding="utf-8"))
            if check != manifest or check.get("status") != "complete" or check.get("vector_dimension") != vector_dim:
                raise ConfigurationError("Staged generation manifest validation failed.")
            final_path = root / generation_id
            new_store.close()
            new_store = None
            os.replace(staging_path, final_path)
            self._fsync_directory(root)
            staging_path = None
            manifest["store_path"] = str(final_path / Path(store_path).name)
            manifest["evidence_path"] = str(final_path / "evidence.json")
            if artifact_path:
                manifest["embedder_artifact_path"] = str(final_path / "embedder.json")
            if sparse_path:
                manifest["sparse_index_path"] = str(final_path / "sparse.sqlite3")
            activated_store = self._create_store(vector_dim, manifest["store_path"], manifest.get("vector_store_config", self.config.vector_store_config))
            activated_sparse = None
            if manifest.get("sparse_index_path"):
                activated_sparse = self.registry.create(self.config.sparse_index_id, "sparse_index", path=manifest["sparse_index_path"], **self.config.sparse_index_config)
                if activated_sparse.count() != len(chunks):
                    activated_store.close()
                    activated_sparse.close()
                    raise ConfigurationError("Activated BM25 index count validation failed.")
            # Readers continue searching the previous immutable generation while
            # the new one is being built; activation waits only for active reads.
            with self._generation_lock.write():
                if self._closed:
                    activated_store.close()
                    if activated_sparse is not None:
                        activated_sparse.close()
                    raise ConfigurationError("Cannot activate a generation on a closed pipeline.")
                try:
                    self._atomic_json(self._manifest_path, manifest)
                except Exception:
                    activated_store.close()
                    if activated_sparse is not None:
                        activated_sparse.close()
                    raise
                old_store = self.store
                old_sparse = self.sparse_index
                self.store = activated_store
                self.sparse_index = activated_sparse
                self.embedder = staged_embedder
                self._evidence = staged_evidence
                self._active_generation = generation_id
                self._indexed = True
                # Cached retrievals from the previous generation must not leak.
                self.cache.clear()
            cleanup_warnings = []
            if old_store is not None:
                try:
                    old_store.close()
                except Exception as exc:
                    cleanup_warnings.append(f"old_vector_store_close:{type(exc).__name__}")
            if old_sparse is not None:
                try:
                    old_sparse.close()
                except Exception as exc:
                    cleanup_warnings.append(f"old_sparse_index_close:{type(exc).__name__}")
            stage_timings["index_persistence_activation_seconds"] = time.perf_counter() - stage_started
            self._trace = [{"stage": "index", "correlation_id": correlation_id, "elapsed_seconds": time.perf_counter() - started, "stage_seconds": dict(stage_timings), "documents": len(documents), "chunks": len(chunks), "generation_id": generation_id}]
            return {"correlation_id": correlation_id, "documents": len(documents), "chunks": len(chunks), "vectors": len(vectors), "embedding_usage": getattr(staged_embedder, "last_usage", None), "cleanup_warnings": cleanup_warnings, "elapsed_seconds": time.perf_counter() - started, "stage_seconds": dict(stage_timings), "database_path": manifest["store_path"], "manifest_path": str(self._manifest_path), "generation_id": generation_id, "embedder": self.config.embedder_id, "vector_store": self.config.vector_store_id}
        except Exception:
            if new_store is not None:
                try:
                    new_store.close()
                except Exception:
                    pass
            if new_sparse is not None:
                try:
                    new_sparse.close()
                except Exception:
                    pass
            if staging_path is not None:
                shutil.rmtree(staging_path, ignore_errors=True)
            raise
        finally:
            if process_lock_handle is not None:
                self._release_process_lock(process_lock_handle)
            self._index_lock.release()

    def load_index(self):
        """Validate a new generation before making it visible to live readers.

        Failed loads leave the currently active generation usable. The activation
        lock also prevents a close() or retrieve() from observing a partial load.
        """
        with self._index_lock:
            if self._closed:
                raise ConfigurationError("Cannot load an index on a closed pipeline.")
            staged_store = staged_sparse = None
            staged_evidence = None
            staged_embedder = None
            generation_id = None
            try:
                if self._manifest_path.exists():
                    manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
                    manifest_version = manifest.get("schema_version")
                    if manifest_version not in {1, 2} or manifest.get("status") != "complete":
                        raise ConfigurationError("Active index manifest is unsupported or incomplete.")
                    if manifest.get("embedder_id") != self.config.embedder_id or manifest.get("vector_store_id") != self.config.vector_store_id:
                        raise ConfigurationError("Active index manifest does not match configured embedder/vector store.")
                    if manifest.get("graph_enabled", False) != self.config.graph_enabled:
                        raise ConfigurationError("Active generation graph extraction mode differs from current configuration; reindex required")
                    if manifest_version == 2 and manifest.get("index_pipeline_fingerprint") != self._index_pipeline_fingerprint():
                        raise ConfigurationError("Active index generation was built with incompatible pipeline-stage configuration.")
                    if self.config.embedder_id == "tfidf":
                        from .embedding import TfidfEmbedder
                        staged_embedder = TfidfEmbedder.load(manifest["embedder_artifact_path"])
                    elif self.config.embedder_id == "sentence-transformers":
                        from .embedding import SentenceTransformerEmbedder
                        staged_embedder = SentenceTransformerEmbedder(**self.config.embedder_config)
                        if int(getattr(staged_embedder, "dimension", -1)) != int(manifest["vector_dimension"]):
                            raise ConfigurationError("Loaded embedding model dimension differs from the active index manifest.")
                    elif self.config.embedder_id == "openai-compatible-embeddings":
                        from .embedding import OpenAICompatibleEmbedder
                        staged_embedder = OpenAICompatibleEmbedder(**self.config.embedder_config)
                        staged_embedder.dimension = int(manifest["vector_dimension"])
                    else:
                        raise ConfigurationError(f"Automatic artifact loading is not implemented for embedder '{self.config.embedder_id}'.")
                    if manifest.get("embedder_config_fingerprint") != self._configuration_fingerprint(staged_embedder):
                        raise ConfigurationError("Active index manifest embedding configuration does not match the loaded embedding artifact.")
                    staged_store = self._create_store(manifest["vector_dimension"], manifest["store_path"], manifest.get("vector_store_config", self.config.vector_store_config))
                    if hasattr(staged_store, "count") and staged_store.count() != int(manifest.get("chunk_count", -1)):
                        raise ConfigurationError("Active vector-store count does not match the generation manifest.")
                    if self.config.retrieval_mode == "hybrid":
                        sparse_path = manifest.get("sparse_index_path")
                        if not sparse_path or not Path(sparse_path).is_file():
                            raise ConfigurationError("Active generation is missing its required BM25 sparse index.")
                        staged_sparse = self.registry.create(self.config.sparse_index_id, "sparse_index", path=sparse_path, **self.config.sparse_index_config)
                        if staged_sparse.count() != int(manifest.get("chunk_count", -1)):
                            raise ConfigurationError("Active BM25 index count does not match the generation manifest.")
                    evidence_file = manifest.get("evidence_path")
                    if evidence_file:
                        expected_hash = manifest.get("evidence_sha256")
                        if expected_hash and hashlib.sha256(Path(evidence_file).read_bytes()).hexdigest() != expected_hash:
                            raise ConfigurationError("Active evidence sidecar failed SHA-256 validation")
                        from .evidence import EvidenceIndex
                        staged_evidence = EvidenceIndex(json.loads(Path(evidence_file).read_text(encoding="utf-8")))
                        if len(staged_evidence.chunks) != int(manifest.get("chunk_count", -1)):
                            raise ConfigurationError("Persisted evidence count differs from active generation")
                    elif self.config.graph_enabled or self.config.hierarchical_expand_parents:
                        raise ConfigurationError("Active generation is missing required evidence index")
                    generation_id = manifest["generation_id"]
                else:
                    if self.config.embedder_id != "tfidf":
                        raise ConfigurationError(f"No generation manifest found and legacy artifact loading is not implemented for embedder '{self.config.embedder_id}'.")
                    if self.config.retrieval_mode == "hybrid":
                        raise ConfigurationError("Legacy index without a generation manifest cannot provide a BM25 sparse index.")
                    from .embedding import TfidfEmbedder
                    staged_embedder = TfidfEmbedder.load(self.config.embedder_path)
                    staged_store = self._create_store(len(staged_embedder.vocabulary))
                with self._generation_lock.write():
                    if self._closed:
                        raise ConfigurationError("Cannot activate an index on a closed pipeline.")
                    old_store, old_sparse = self.store, self.sparse_index
                    self.store, self.sparse_index, self.embedder = staged_store, staged_sparse, staged_embedder
                    self._evidence = staged_evidence
                    self._active_generation = generation_id
                    self._indexed = True
                    self.cache.clear()
                    staged_store = staged_sparse = None
                self._close_retired(old_store, old_sparse)
                return self
            except ConfigurationError:
                raise
            except Exception as exc:
                raise ConfigurationError(f"Unable to recover active index manifest: {type(exc).__name__}.") from exc
            finally:
                self._close_retired(staged_store, staged_sparse)

    @staticmethod
    def _close_retired(store, sparse_index):
        """Release retired resources only after all generation readers finish."""
        try:
            if store is not None:
                store.close()
        finally:
            if sparse_index is not None:
                sparse_index.close()

    def retrieve(self, query):
        return self._trace_operation("retrieval", self._retrieve_impl, query)

    def _retrieve_impl(self, query):
        with self._generation_lock.read():
            if self._closed:
                raise ConfigurationError("Cannot retrieve from a closed pipeline.")
            base = self._retrieve_active(query)
            if self._evidence is not None:
                if self.config.graph_enabled:
                    graph_results = self._evidence.graph_search(query, depth=self.config.graph_max_depth,
                        max_candidates=self.config.graph_max_candidates, branching=self.config.graph_max_branching)
                    base = self._evidence.merge(base, graph_results, top_k=self.config.top_k)
                if self.config.hierarchical_expand_parents:
                    base = self._evidence.expand_parents(base, max_parents=self.config.hierarchical_max_parents)
            return base

    def _retrieve_active(self, query):
        if not self._indexed or self.store is None:
            raise ConfigurationError("Index is not loaded. Call index() or load_index() first.")
        cache_key = None
        self._retrieval_local.cache_hit = False
        if self.config.cache_enabled:
            from .cache import BoundedCache
            cache_key = BoundedCache.make_key("retrieval", query, {
                "generation": self._active_generation or "legacy",
                "embedder_id": self.config.embedder_id,
                "embedder_config": self.config.embedder_config,
                "embedder_class": type(self.embedder).__module__ + "." + type(self.embedder).__qualname__,
                "embedder_model": getattr(self.embedder, "model_name", getattr(self.embedder, "model", None)),
                "mode": self.config.retrieval_mode, "retrieval_strategy_id": self.config.retrieval_strategy_id or self.config.retrieval_mode,
                "retrieval_strategy_config": self.config.retrieval_strategy_config, "top_k": self.config.top_k,
                "min_score": self.config.min_score, "metadata_filter": self.config.metadata_filter,
                "rrf_k": self.config.rrf_k, "hierarchical_expand_parents": self.config.hierarchical_expand_parents,
                "reranker_id": self.config.reranker_id,
                "reranker_config": self.config.reranker_config,
                "query_transformer_id": self.config.query_transformer_id,
                "query_transformer_config": self.config.query_transformer_config,
            })
            cached = self.cache.get(cache_key)
            if cached is not None:
                self._retrieval_local.cache_hit = True
                self._retrieval_local.stage_seconds = {"cache_lookup_seconds": 0.0,
                                                      "query_transformation_seconds": 0.0,
                                                      "query_embedding_seconds": 0.0,
                                                      "dense_search_seconds": 0.0,
                                                      "sparse_search_seconds": 0.0}
                return list(cached)
        transform_started = time.perf_counter()
        transformed_query = self.query_transformer.transform(query) if self.query_transformer else query
        query_transform_seconds = time.perf_counter() - transform_started
        if not isinstance(transformed_query, str) or not transformed_query.strip():
            raise ComponentError("Stage 'query_transformation' contract violation: query transformer must return a non-empty string.")
        embed_started = time.perf_counter()
        query_vector = self.embedder.embed(transformed_query)
        query_embedding_seconds = time.perf_counter() - embed_started
        # A hierarchy has both parent and child vectors. Fetch more candidates
        # before selecting children, or high-scoring parents can exhaust top_k
        # and hide all relevant child evidence.
        hierarchy_mode = self.config.hierarchical_expand_parents
        candidate_k = self.config.top_k * (4 if hierarchy_mode else 2 if self.config.retrieval_mode == "hybrid" or self.reranker else 1)
        output_k = candidate_k if hierarchy_mode else self.config.top_k
        def select_hierarchy(items):
            if not hierarchy_mode:
                return items
            children = [item for item in items if item.metadata.get("node_type") == "child"]
            other = [item for item in items if item.metadata.get("node_type") != "child"]
            return (children + other)[:self.config.top_k]
        dense_started = time.perf_counter()
        dense = self.store.search(query_vector, candidate_k, self.config.metadata_filter, self.config.min_score)
        dense_search_seconds = time.perf_counter() - dense_started
        if not isinstance(dense, (list, tuple)) or not all(isinstance(item, RetrievedChunk) for item in dense):
            raise ComponentError("Stage 'retrieval' contract violation: vector store must return RetrievedChunk objects.")
        if self.config.retrieval_mode == "dense":
            output = self.retrieval_strategy.combine(dense, (), top_k=output_k,
                                                     candidate_k=candidate_k, rrf_k=self.config.rrf_k,
                                                     reranker_enabled=bool(self.reranker))
            if not isinstance(output, (list, tuple)) or not all(isinstance(item, RetrievedChunk) for item in output):
                raise ComponentError("Stage 'retrieval' contract violation: retrieval strategy must return RetrievedChunk objects.")
            self._retrieval_local.stage_seconds = {"query_transformation_seconds": query_transform_seconds,
                                                  "query_embedding_seconds": query_embedding_seconds,
                                                  "dense_search_seconds": dense_search_seconds,
                                                  "sparse_search_seconds": 0.0}
            output = select_hierarchy(output)
            if cache_key is not None:
                self.cache.set(cache_key, list(output))
            return output
        if self.sparse_index is None:
            raise ConfigurationError("Hybrid retrieval requires the generation's persisted BM25 sparse index.")
        sparse_started = time.perf_counter()
        sparse = self.sparse_index.search(transformed_query, candidate_k, self.config.metadata_filter)
        sparse_search_seconds = time.perf_counter() - sparse_started
        self._retrieval_local.stage_seconds = {"query_transformation_seconds": query_transform_seconds,
                                              "query_embedding_seconds": query_embedding_seconds,
                                              "dense_search_seconds": dense_search_seconds,
                                              "sparse_search_seconds": sparse_search_seconds}
        if not isinstance(sparse, (list, tuple)) or not all(isinstance(item, RetrievedChunk) for item in sparse):
            raise ComponentError("Stage 'sparse_retrieval' contract violation: sparse index must return RetrievedChunk objects.")
        output = self.retrieval_strategy.combine(dense, sparse, top_k=output_k,
                                                 candidate_k=candidate_k, rrf_k=self.config.rrf_k,
                                                 reranker_enabled=bool(self.reranker))
        if not isinstance(output, (list, tuple)) or not all(isinstance(item, RetrievedChunk) for item in output):
            raise ComponentError("Stage 'retrieval' contract violation: retrieval strategy must return RetrievedChunk objects.")
        output = select_hierarchy(output)
        if cache_key is not None:
            self.cache.set(cache_key, list(output))
        return output

    def invoke(self, query):
        return self._trace_operation("generation_pipeline", self._invoke_impl, query)

    def _invoke_impl(self, query):
        if not query or not query.strip():
            raise ConfigurationError("Query must not be empty.")
        started = time.perf_counter()
        correlation_id = uuid.uuid4().hex
        retrieval_started = time.perf_counter()
        results = self.retrieve(query)
        retrieval_elapsed = time.perf_counter() - retrieval_started
        retrieval_stage_seconds = dict(getattr(self._retrieval_local, "stage_seconds", {}))
        rerank_started = time.perf_counter()
        if self.reranker is not None:
            results = self.reranker.rerank(query, results, self.config.reranker_top_k)
            if not isinstance(results, (list, tuple)) or not all(isinstance(item, RetrievedChunk) for item in results):
                raise ComponentError("Stage 'reranking' contract violation: reranker must return RetrievedChunk objects.")
        reranking_seconds = time.perf_counter() - rerank_started
        context_started = time.perf_counter()
        assembled = self.context_assembler.assemble(results)
        context_assembly_seconds = time.perf_counter() - context_started
        if not isinstance(assembled, tuple) or len(assembled) != 2 or not isinstance(assembled[0], str):
            raise ComponentError("Stage 'context_assembly' contract violation: assembler must return (context string, source sequence).")
        context, attributed_results = assembled
        if not isinstance(attributed_results, (list, tuple)) or not all(isinstance(item, RetrievedChunk) for item in attributed_results):
            raise ComponentError("Stage 'context_assembly' contract violation: source attribution must contain RetrievedChunk objects.")
        results = attributed_results
        if not context:
            return PipelineResult("I do not know based on the indexed documents.", query, [], {"correlation_id": correlation_id, "retrieved_chunks": 0, "elapsed_seconds": time.perf_counter() - started, "retrieval_seconds": retrieval_elapsed, "retrieval_stage_seconds": retrieval_stage_seconds, "reranking_seconds": reranking_seconds, "context_assembly_seconds": context_assembly_seconds, "generation_seconds": 0.0, "output_validation": "not_run_no_context", "trace": list(self._trace)})
        generation_started = time.perf_counter()
        answer = self.generator.generate(query, context)
        if not isinstance(answer, str):
            raise ComponentError("Stage 'generation' contract violation: generator must return a string.")
        grounding = None
        if self.config.grounding_mode is not None:
            from .grounding import EvidenceVerifier, BoundedAnswerRepair
            verifier = EvidenceVerifier(mode=self.config.grounding_mode)
            if self.config.grounding_policy == "abstain":
                # Avoid replacing the first successful generation with a duplicate call.
                current = [answer]
                def regen(prompt, selected_context):
                    if current:
                        return current.pop()
                    return self.generator.generate(prompt, selected_context)
                checked = BoundedAnswerRepair(verifier, max_attempts=self.config.grounding_max_attempts).run(
                    query, list(results), regen)
                answer = checked.answer
                report = checked.report
                grounding = {"status": checked.status, "attempts": checked.attempts,
                             "assessment": report.status, "method": report.method,
                             "unknown_citations": list(report.unknown_citations)}
            else:
                report = verifier.assess(answer, list(results))
                grounding = {"status": report.status, "method": report.method,
                             "unknown_citations": list(report.unknown_citations),
                             "claim_count": len(report.claims)}
        generation_elapsed = time.perf_counter() - generation_started
        sources = [{"doc_id": item.doc_id, "chunk_id": item.chunk_id, "source": item.source, "score": item.score} for item in results]
        validation_status = "not_configured"
        if self.config.output_field_types:
            from .validation import StructuredOutputValidator, CitationValidator
            python_types = {"str": str, "int": int, "float": (int, float), "bool": bool, "list": list, "dict": dict}
            required = list(self.config.output_required_fields)
            if self.config.validate_citations and "citations" not in required:
                required.append("citations")
            parsed_output = StructuredOutputValidator(required, {key: python_types[value] for key, value in self.config.output_field_types.items()}).validate_json(answer)
            if self.config.validate_citations:
                CitationValidator().validate(parsed_output["citations"], sources)
            validation_status = "passed"
        self._trace.append({"stage": "invoke", "correlation_id": correlation_id, "elapsed_seconds": time.perf_counter() - started, "retrieval_seconds": retrieval_elapsed, "retrieval_stage_seconds": retrieval_stage_seconds, "reranking_seconds": reranking_seconds, "context_assembly_seconds": context_assembly_seconds, "generation_seconds": generation_elapsed, "model_usage": getattr(self.generator, "last_usage", None), "retrieved_chunks": len(results), "cache_hit": getattr(self._retrieval_local, "cache_hit", False), "output_validation": validation_status})
        self._trace = self._trace[-100:]
        return PipelineResult(answer, query, sources, {"correlation_id": correlation_id, "retrieved_chunks": len(results), "context_chars": len(context), "elapsed_seconds": time.perf_counter() - started, "retrieval_seconds": retrieval_elapsed, "retrieval_stage_seconds": retrieval_stage_seconds, "reranking_seconds": reranking_seconds, "context_assembly_seconds": context_assembly_seconds, "generation_seconds": generation_elapsed, "model_usage": getattr(self.generator, "last_usage", None), "cache_hit": getattr(self._retrieval_local, "cache_hit", False), "output_validation": validation_status, "grounding": grounding, "trace": list(self._trace)})

    def run_methods(
        self, stages, inputs=None, *, bindings=None, outputs=None, name="classic_methods",
        agent=None, index_registry=None, transport=None, transfer_root=None,
        cancel_event=None,
    ):
        """Run any registered Stage/Method through the classic ordered Stage API.

        This additive method preserves the legacy ``invoke``/``index`` interface
        while exposing the full typed Stage Catalog to callers that prefer a
        classic ordered list over explicit DAG connections.
        """
        from .classic_methods import ClassicMethodPipeline
        from .index_handles import IndexRegistry

        runner = ClassicMethodPipeline(
            stages, bindings=bindings, outputs=outputs, name=name,
            transport=transport,
        )
        registry_for_stages = index_registry or getattr(self, "_stage_index_registry", None)
        if registry_for_stages is None:
            registry_for_stages = IndexRegistry()
            self._stage_index_registry = registry_for_stages
        return runner.run(
            inputs, rag=self, agent=agent, index_registry=registry_for_stages,
            user_id=self.user_id or "local", logger=self.logger,
            cancel_event=cancel_event, transfer_root=transfer_root,
        )

    async def ainvoke(self, query):
        return await asyncio.to_thread(self.invoke, query)

    def close(self):
        with self._generation_lock.write():
            store, sparse_index = self.store, self.sparse_index
            self.store = self.sparse_index = None
            self._indexed = False
            self._closed = True
            self.cache.clear()
            # A concurrent close() must not return before retirement completes.
            self._close_retired(store, sparse_index)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

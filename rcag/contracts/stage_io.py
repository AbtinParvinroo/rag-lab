"""Typed stage IO contracts. Payloads are shared by implementations, not algorithm-specific."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar
from ..core import Chunk, ConfigurationError, Document, RetrievedChunk, ComponentError

CONTRACT_VERSION = "1"
T = TypeVar("T")

@dataclass(frozen=True)
class StageContext:
    pipeline_name: str
    execution_id: str
    stage_id: str
    config: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class StageInput(Generic[T]):
    value: T
    context: StageContext

@dataclass(frozen=True)
class StageOutput(Generic[T]):
    value: T
    context: StageContext
    diagnostics: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class DocumentBatch:
    documents: tuple[Document, ...]
    def __post_init__(self):
        if not all(isinstance(item, Document) for item in self.documents):
            raise ConfigurationError("DocumentBatch.documents must contain only Document objects.")
        if any(not isinstance(item.doc_id, str) or not item.doc_id or not isinstance(item.text, str) or not isinstance(item.source, str) or not item.source for item in self.documents):
            raise ConfigurationError("DocumentBatch documents require a non-empty ID/source and string text.")
        if any(not isinstance(item.metadata, dict) for item in self.documents):
            raise ConfigurationError("DocumentBatch document metadata must be mappings.")

@dataclass(frozen=True)
class ChunkBatch:
    chunks: tuple[Chunk, ...]
    def __post_init__(self):
        if not all(isinstance(item, Chunk) for item in self.chunks):
            raise ConfigurationError("ChunkBatch.chunks must contain only Chunk objects.")
        if any(not isinstance(item.chunk_id, str) or not item.chunk_id or not isinstance(item.doc_id, str) or not item.doc_id or not isinstance(item.text, str) or not isinstance(item.start_offset, int) or isinstance(item.start_offset, bool) or not isinstance(item.end_offset, int) or isinstance(item.end_offset, bool) or item.start_offset < 0 or item.end_offset < item.start_offset for item in self.chunks):
            raise ConfigurationError("ChunkBatch contains an invalid chunk ID, text, or offset range.")

@dataclass(frozen=True)
class VectorBatch:
    ids: tuple[str, ...]
    vectors: tuple[tuple[float, ...], ...]
    metadata: tuple[dict[str, Any], ...] = ()
    def __post_init__(self):
        if not isinstance(self.ids, (tuple, list)) or not isinstance(self.vectors, (tuple, list)):
            raise ConfigurationError("VectorBatch ids and vectors must be sequences.")
        if any(not isinstance(vector, (tuple, list)) for vector in self.vectors):
            raise ConfigurationError("VectorBatch vectors must be sequences of numeric values.")
        if len(self.ids) != len(self.vectors):
            raise ConfigurationError("VectorBatch ids and vectors must have equal lengths.")
        if self.metadata and len(self.metadata) != len(self.ids):
            raise ConfigurationError("VectorBatch metadata length must match ids.")
        dimension = len(self.vectors[0]) if self.vectors else 0
        if any(not vector or len(vector) != dimension for vector in self.vectors):
            raise ConfigurationError("VectorBatch vectors must have one consistent non-zero dimension.")
        if any(not isinstance(item, str) or not item for item in self.ids):
            raise ConfigurationError("VectorBatch ids must be non-empty strings.")
        if len(set(self.ids)) != len(self.ids):
            raise ConfigurationError("VectorBatch ids must be unique.")
        import math
        if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) for vector in self.vectors for value in vector):
            raise ConfigurationError("VectorBatch vector values must be finite numbers.")
        if self.metadata and any(not isinstance(item, dict) for item in self.metadata):
            raise ConfigurationError("VectorBatch metadata entries must be mappings.")

@dataclass(frozen=True)
class QueryInput:
    query: str
    top_k: int = 5
    metadata_filter: dict[str, Any] | None = None
    def __post_init__(self):
        if not isinstance(self.query, str) or not self.query.strip():
            raise ConfigurationError("QueryInput.query must be a non-empty string.")
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool) or self.top_k < 1:
            raise ConfigurationError("QueryInput.top_k must be a positive integer.")

@dataclass(frozen=True)
class RetrievalBatch:
    query: str
    chunks: tuple[RetrievedChunk, ...]
    def __post_init__(self):
        if not all(isinstance(item, RetrievedChunk) for item in self.chunks):
            raise ConfigurationError("RetrievalBatch.chunks must contain RetrievedChunk objects.")

@dataclass(frozen=True)
class GenerationInput:
    query: str
    context: str
    sources: tuple[dict[str, Any], ...] = ()
    def __post_init__(self):
        if not isinstance(self.query, str) or not self.query.strip() or not isinstance(self.context, str):
            raise ConfigurationError("GenerationInput requires a non-empty query and string context.")
        if not isinstance(self.sources, tuple) or any(not isinstance(item, dict) for item in self.sources):
            raise ConfigurationError("GenerationInput.sources must be a tuple of source mappings.")

@dataclass(frozen=True)
class GenerationOutput:
    text: str
    usage: dict[str, Any] = field(default_factory=dict)
    def __post_init__(self):
        if not isinstance(self.text, str):
            raise ConfigurationError("GenerationOutput.text must be a string.")
        if not isinstance(self.usage, dict):
            raise ConfigurationError("GenerationOutput.usage must be a mapping.")


def validate_stage_input(value: Any, expected_type: type, stage_id: str) -> None:
    if not isinstance(value, expected_type):
        raise ComponentError(
            f"Stage '{stage_id}' input contract violation: expected {expected_type.__name__}, "
            f"received {type(value).__name__}."
        )


def validate_stage_output(value: Any, expected_type: type, stage_id: str) -> None:
    if not isinstance(value, expected_type):
        raise ComponentError(
            f"Stage '{stage_id}' output contract violation: expected {expected_type.__name__}, "
            f"received {type(value).__name__}."
        )

"""Typed stage IO contracts. Payloads are shared by implementations, not algorithm-specific."""
from __future__ import annotations
import math
import re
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


_IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/bmp", "image/webp"})
_MIME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9!#$&^_.+-]{0,63}/[a-z0-9][a-z0-9!#$&^_.+-]{0,63}$")


@dataclass(frozen=True)
class ImageRecord:
    """One immutable image payload with validated media identity and dimensions."""
    image_id: str
    doc_id: str
    source: str
    data: bytes
    mime: str
    width: int
    height: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip() for value in (self.image_id, self.doc_id, self.source)):
            raise ConfigurationError("ImageRecord requires non-empty image_id, doc_id and source strings.")
        if not isinstance(self.data, bytes) or not self.data:
            raise ConfigurationError("ImageRecord.data must be non-empty bytes.")
        if self.mime not in _IMAGE_MIME_TYPES:
            raise ConfigurationError(f"ImageRecord.mime must be one of {sorted(_IMAGE_MIME_TYPES)}.")
        if type(self.width) is not int or self.width < 1 or type(self.height) is not int or self.height < 1:
            raise ConfigurationError("ImageRecord width and height must be positive integers.")
        if not isinstance(self.metadata, dict):
            raise ConfigurationError("ImageRecord metadata must be a mapping.")


@dataclass(frozen=True)
class ImageBatch:
    images: tuple[ImageRecord, ...]

    def __post_init__(self):
        if not isinstance(self.images, (tuple, list)) or not all(isinstance(item, ImageRecord) for item in self.images):
            raise ConfigurationError("ImageBatch.images must contain only ImageRecord objects.")
        items = tuple(self.images)
        if len({item.image_id for item in items}) != len(items):
            raise ConfigurationError("ImageBatch image_id values must be unique.")
        object.__setattr__(self, "images", items)


@dataclass(frozen=True)
class BlobRecord:
    """One immutable binary payload (any media type) with provenance and filename."""
    blob_id: str
    source: str
    filename: str
    mime: str
    data: bytes
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip() for value in (self.blob_id, self.source, self.filename)):
            raise ConfigurationError("BlobRecord requires non-empty blob_id, source and filename strings.")
        if not isinstance(self.data, bytes) or not self.data:
            raise ConfigurationError("BlobRecord.data must be non-empty bytes.")
        if not isinstance(self.mime, str) or not _MIME_PATTERN.match(self.mime):
            raise ConfigurationError("BlobRecord.mime must be a lower-case 'type/subtype' media type.")
        if not isinstance(self.metadata, dict):
            raise ConfigurationError("BlobRecord metadata must be a mapping.")


@dataclass(frozen=True)
class BlobBatch:
    blobs: tuple[BlobRecord, ...]

    def __post_init__(self):
        if not isinstance(self.blobs, (tuple, list)) or not all(isinstance(item, BlobRecord) for item in self.blobs):
            raise ConfigurationError("BlobBatch.blobs must contain only BlobRecord objects.")
        items = tuple(self.blobs)
        if len({item.blob_id for item in items}) != len(items):
            raise ConfigurationError("BlobBatch blob_id values must be unique.")
        object.__setattr__(self, "blobs", items)


@dataclass(frozen=True)
class TableBatch:
    """A schema-bearing rectangular table of JSON-scalar cells (numeric, text, boolean, null)."""
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.columns, (tuple, list)):
            raise ConfigurationError("TableBatch.columns must be a sequence of column names.")
        columns = tuple(self.columns)
        if not columns or any(not isinstance(name, str) or not name.strip() for name in columns):
            raise ConfigurationError("TableBatch.columns must contain non-empty strings.")
        if len(set(columns)) != len(columns):
            raise ConfigurationError("TableBatch column names must be unique.")
        if not isinstance(self.source, str):
            raise ConfigurationError("TableBatch.source must be a string.")
        if not isinstance(self.metadata, dict):
            raise ConfigurationError("TableBatch.metadata must be a mapping.")
        if not isinstance(self.rows, (tuple, list)):
            raise ConfigurationError("TableBatch.rows must be a sequence of row sequences.")
        normalized = []
        width = len(columns)
        for index, row in enumerate(self.rows):
            if not isinstance(row, (tuple, list)) or len(row) != width:
                raise ConfigurationError(f"TableBatch row {index} must have {width} cells matching columns.")
            for cell in row:
                if cell is not None and type(cell) not in (str, int, float, bool):
                    raise ConfigurationError(f"TableBatch row {index} contains unsupported cell type {type(cell).__name__}.")
                if type(cell) is float and not math.isfinite(cell):
                    raise ConfigurationError(f"TableBatch row {index} contains a non-finite number.")
            normalized.append(tuple(row))
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "rows", tuple(normalized))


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

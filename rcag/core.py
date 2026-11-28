from dataclasses import dataclass, field
from typing import Any

class RCAGError(RuntimeError):
    """Base error for explicit RCAG execution failures."""

class ConfigurationError(RCAGError):
    """Raised when configuration is invalid."""

class ComponentError(RCAGError):
    """Raised when a component cannot complete its operation."""

class RetryableComponentError(ComponentError):
    """Explicitly transient component failure eligible for policy-controlled retry."""

@dataclass
class Document:
    doc_id: str
    text: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start_offset: int
    end_offset: int
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class PipelineResult:
    answer: str
    query: str
    sources: list[dict[str, Any]]
    diagnostics: dict[str, Any] = field(default_factory=dict)

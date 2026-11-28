"""Public contract for trusted, registry-selected stage processors."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from ..contracts import StageContext, StageInput, StageOutput
from ..core import ConfigurationError

@dataclass(frozen=True)
class ProcessorMetadata:
    component_id: str
    stage_id: str
    input_contract: str
    output_contract: str
    version: str = "1"
    capabilities: frozenset[str] = frozenset()
    optional_dependency: str | None = None

@runtime_checkable
class StageProcessor(Protocol):
    metadata: ProcessorMetadata
    def validate_config(self, config: dict[str, Any]) -> None: ...
    def process(self, stage_input: StageInput[Any]) -> StageOutput[Any]: ...
    def close(self) -> None: ...

class BaseStageProcessor:
    metadata: ProcessorMetadata
    allowed_config: frozenset[str] = frozenset()
    def __init__(self, **config):
        unknown = set(config) - self.allowed_config
        if unknown:
            raise ConfigurationError(f"Unknown processor configuration: {', '.join(sorted(unknown))}.")
        self.config = dict(config)
    def validate_config(self, config):
        unknown = set(config) - self.allowed_config
        if unknown:
            raise ConfigurationError(f"Unknown processor configuration: {', '.join(sorted(unknown))}.")
    def close(self):
        return None

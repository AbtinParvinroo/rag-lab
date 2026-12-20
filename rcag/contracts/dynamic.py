"""Versioned port contracts and deliberate, restricted object schema extensions.

Only type, properties, required, items and additionalProperties are implemented;
unknown JSON Schema keywords are rejected rather than silently ignored.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping
from ..core import ComponentError, ConfigurationError, RetrievedChunk

_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
          "object": dict, "array": list, "null": type(None)}


def check_schema_definition(schema: dict, path: str = "$") -> None:
    if not isinstance(schema, dict) or set(schema) - {"type", "properties", "required", "items", "additionalProperties"}:
        raise ConfigurationError(f"{path}: unsupported or invalid schema keywords")
    kind = schema.get("type")
    if kind not in _TYPES:
        raise ConfigurationError(f"{path}: schema type must be an explicit supported primitive")
    if kind != "object" and any(k in schema for k in ("properties", "required", "additionalProperties")):
        raise ConfigurationError(f"{path}: object schema keys used on non-object")
    if kind != "array" and "items" in schema:
        raise ConfigurationError(f"{path}: items only valid for arrays")
    if kind == "object":
        props = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(props, dict) or any(not isinstance(k, str) or not k for k in props):
            raise ConfigurationError(f"{path}: properties must be a string-keyed mapping")
        if not isinstance(required, list) or any(not isinstance(k, str) or k not in props for k in required) or len(required) != len(set(required)):
            raise ConfigurationError(f"{path}: required must be unique existing property names")
        if type(schema.get("additionalProperties", False)) is not bool:
            raise ConfigurationError(f"{path}: additionalProperties must be boolean")
        for key, subschema in props.items():
            check_schema_definition(subschema, f"{path}.{key}")
    if kind == "array":
        if "items" not in schema:
            raise ConfigurationError(f"{path}: array items schema is required")
        check_schema_definition(schema["items"], f"{path}[]")


def check_data(value: Any, schema: dict, *, path: str = "$") -> None:
    """Validate a trusted, prevalidated JSON schema. Does not coerce values."""
    kind = schema["type"]
    expected = _TYPES[kind]
    if not isinstance(value, expected) or (type(value) is bool and kind in ("integer", "number")):
        raise ComponentError(f"{path}: expected {kind}; received {type(value).__name__}")
    if kind == "object":
        missing = set(schema.get("required", [])) - value.keys()
        if missing:
            raise ComponentError(f"{path}: missing keys {sorted(missing)}")
        props = schema.get("properties", {})
        extra = value.keys() - props.keys()
        if extra and not schema.get("additionalProperties", False):
            raise ComponentError(f"{path}: unexpected keys {sorted(extra)}")
        for key, subschema in props.items():
            if key in value:
                check_data(value[key], subschema, path=f"{path}.{key}")
    if kind == "array":
        for idx, item in enumerate(value):
            check_data(item, schema["items"], path=f"{path}[{idx}]")


@dataclass(frozen=True)
class PortContract:
    """Stable semantic kind plus optional per-project validated object shape."""
    kind: str
    version: str = "1"
    extension: dict[str, Any] | None = None

    def __post_init__(self):
        if self.kind not in ("Text", "Evidence", "Context", "AgentResult", "JsonObject", "Any",
                             "DocumentBatch", "ChunkBatch", "VectorBatch", "IndexHandle", "QueryInput",
                             "RetrievalBatch", "GenerationInput", "GenerationOutput",
                             "ImageBatch", "BlobBatch", "TableBatch"):
            raise ConfigurationError(f"Unknown port contract '{self.kind}'")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ConfigurationError("Contract version is required")
        if self.extension is not None:
            if self.kind not in {"JsonObject", "Context"}:
                raise ConfigurationError("Object schema extensions require JsonObject or Context ports")
            check_schema_definition(self.extension)
            if self.extension["type"] != "object":
                raise ConfigurationError("Port extension must be an object schema")

    def validate(self, value: Any, *, stage: str, port: str) -> None:
        from ..index_handles import IndexHandle
        from ..agent import AgentResult
        from .stage_io import (DocumentBatch, ChunkBatch, VectorBatch,
                QueryInput, RetrievalBatch, GenerationInput, GenerationOutput,
                ImageBatch, BlobBatch, TableBatch)
        valid = {
            "Text": lambda: isinstance(value, str),
            "Evidence": lambda: isinstance(value, (list, tuple)) and all(isinstance(v, RetrievedChunk) for v in value),
            "Context": lambda: isinstance(value, dict) and isinstance(value.get("text"), str) and isinstance(value.get("evidence"), (list, tuple)) and all(isinstance(v, RetrievedChunk) for v in value["evidence"]),
            "AgentResult": lambda: isinstance(value, AgentResult),
            "JsonObject": lambda: isinstance(value, dict),
            "DocumentBatch": lambda: isinstance(value, DocumentBatch),
            "ChunkBatch": lambda: isinstance(value, ChunkBatch),
            "VectorBatch": lambda: isinstance(value, VectorBatch),
            "IndexHandle": lambda: isinstance(value, IndexHandle),
            "QueryInput": lambda: isinstance(value, QueryInput),
            "RetrievalBatch": lambda: isinstance(value, RetrievalBatch),
            "GenerationInput": lambda: isinstance(value, GenerationInput),
            "GenerationOutput": lambda: isinstance(value, GenerationOutput),
            "ImageBatch": lambda: isinstance(value, ImageBatch),
            "BlobBatch": lambda: isinstance(value, BlobBatch),
            "TableBatch": lambda: isinstance(value, TableBatch),
            "Any": lambda: True,
        }[self.kind]()
        if not valid:
            raise ComponentError(f"Stage '{stage}' port '{port}': expected {self.kind}, received {type(value).__name__}")
        if self.extension is not None:
            # Context owns required reserved fields; extensions validate only
            # additional project metadata, never the rich evidence objects.
            target = {k: v for k, v in value.items() if k not in ("text", "evidence")} if self.kind == "Context" else value
            check_data(target, self.extension, path=f"{stage}.{port}")


def compatible(source: PortContract, target: PortContract) -> bool:
    # Any can only connect to Any: wildcards are not a safe implicit cast.
    if source.kind != target.kind or source.version != target.version:
        return False
    # A source can satisfy a target with a stricter extension only if equal;
    # a plain output cannot guarantee a downstream-required property.
    return target.extension is None or source.extension == target.extension

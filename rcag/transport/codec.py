"""Safe, versioned JSON codec for RCAG stage payloads.

No pickle, dynamic imports, or arbitrary class construction are used. Only the
explicit dataclass allow-list below may cross a serialized stage boundary.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from functools import lru_cache
import base64
import json
import math
from typing import Any

from ..core import ComponentError

WIRE_SCHEMA_VERSION = 1
_TAG = "__rcag_wire_type__"
_DEFAULT_MAX_DEPTH = 64
_DEFAULT_MAX_NODES = 1_000_000


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


@lru_cache(maxsize=1)
def _allowed_types() -> dict[str, type]:
    # Lazy imports keep the codec independent from stage initialization order.
    from ..core import Document, Chunk, RetrievedChunk
    from ..contracts.stage_io import (
        StageContext, StageInput, StageOutput, DocumentBatch, ChunkBatch,
        VectorBatch, QueryInput, RetrievalBatch, GenerationInput, GenerationOutput,
        ImageRecord, ImageBatch, BlobRecord, BlobBatch, TableBatch,
    )
    from ..index_handles import IndexHandle
    from ..agent import AgentAction, AgentObservation, AgentResult

    classes = (
        Document, Chunk, RetrievedChunk, StageContext, StageInput, StageOutput,
        DocumentBatch, ChunkBatch, VectorBatch, QueryInput, RetrievalBatch,
        GenerationInput, GenerationOutput, ImageRecord, ImageBatch, BlobRecord,
        BlobBatch, TableBatch, IndexHandle, AgentAction, AgentObservation, AgentResult,
    )
    return {f"{cls.__module__}.{cls.__qualname__}": cls for cls in classes}


class SafeJSONCodec:
    """Serialize a bounded set of Python values to deterministic JSON bytes."""

    def __init__(self, *, max_depth: int = _DEFAULT_MAX_DEPTH,
                 max_nodes: int = _DEFAULT_MAX_NODES):
        if type(max_depth) is not int or not 1 <= max_depth <= 256:
            raise ValueError("max_depth must be an integer in 1..256")
        if type(max_nodes) is not int or not 1 <= max_nodes <= 10_000_000:
            raise ValueError("max_nodes must be an integer in 1..10000000")
        self.max_depth = max_depth
        self.max_nodes = max_nodes

    def dumps(self, value: Any) -> bytes:
        budget = [self.max_nodes]
        encoded = self._encode(value, 0, set(), budget)
        envelope = {"schema_version": WIRE_SCHEMA_VERSION, "value": encoded}
        try:
            return json.dumps(envelope, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise ComponentError(f"Stage payload cannot be encoded as safe JSON: {type(exc).__name__}") from exc

    def loads(self, payload: bytes) -> Any:
        if not isinstance(payload, bytes):
            raise ComponentError("Serialized stage payload must be bytes")
        try:
            envelope = json.loads(payload.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ComponentError("Serialized stage payload is not valid UTF-8 JSON") from exc
        if not isinstance(envelope, dict) or set(envelope) != {"schema_version", "value"}:
            raise ComponentError("Serialized stage payload envelope is invalid")
        if envelope["schema_version"] != WIRE_SCHEMA_VERSION:
            raise ComponentError("Unsupported stage wire schema version")
        budget = [self.max_nodes]
        return self._decode(envelope["value"], 0, budget)

    def _tick(self, depth: int, budget: list[int]) -> None:
        if depth > self.max_depth:
            raise ComponentError("Stage payload exceeds maximum nesting depth")
        budget[0] -= 1
        if budget[0] < 0:
            raise ComponentError("Stage payload exceeds maximum item count")

    def _encode(self, value: Any, depth: int, seen: set[int], budget: list[int]) -> Any:
        self._tick(depth, budget)
        if value is None or type(value) in (bool, int, str):
            return value
        if type(value) is float:
            if not math.isfinite(value):
                raise ComponentError("Non-finite floats are not allowed in stage transfer")
            return value
        if type(value) is bytes:
            # Binary payloads (images, blobs) cross the JSON boundary as tagged
            # base64 so the same allow-list and limits govern every media type.
            return {_TAG: "bytes", "b64": base64.b64encode(value).decode("ascii")}
        if isinstance(value, (list, tuple, dict)) or is_dataclass(value) and not isinstance(value, type):
            identity = id(value)
            if identity in seen:
                raise ComponentError("Cyclic references are not allowed in stage transfer")
            seen.add(identity)
            try:
                if type(value) is list:
                    return {_TAG: "list", "items": [self._encode(v, depth + 1, seen, budget) for v in value]}
                if type(value) is tuple:
                    return {_TAG: "tuple", "items": [self._encode(v, depth + 1, seen, budget) for v in value]}
                if type(value) is dict:
                    if any(not isinstance(k, str) for k in value):
                        raise ComponentError("Stage transfer mappings require string keys")
                    return {_TAG: "dict", "items": [[k, self._encode(v, depth + 1, seen, budget)]
                                                       for k, v in sorted(value.items())]}
                types = _allowed_types()
                cls = type(value)
                name = f"{cls.__module__}.{cls.__qualname__}"
                if name not in types or types[name] is not cls:
                    raise ComponentError(f"Unregistered dataclass is not serializable: {name}")
                return {_TAG: "dataclass", "name": name,
                        "fields": {field.name: self._encode(getattr(value, field.name), depth + 1, seen, budget)
                                   for field in fields(value)}}
            finally:
                seen.remove(identity)
        raise ComponentError(f"Unsupported stage transfer value type: {type(value).__name__}")

    def _decode(self, value: Any, depth: int, budget: list[int]) -> Any:
        self._tick(depth, budget)
        if value is None or type(value) in (bool, int, str):
            return value
        if type(value) is float:
            if not math.isfinite(value):
                raise ComponentError("Non-finite float in serialized stage payload")
            return value
        if not isinstance(value, dict):
            raise ComponentError("Malformed encoded stage payload value")
        if set(value) == {_TAG, "b64"} and value[_TAG] == "bytes":
            encoded = value["b64"]
            if not isinstance(encoded, str):
                raise ComponentError("Malformed encoded binary payload")
            try:
                return base64.b64decode(encoded.encode("ascii"), validate=True)
            except (ValueError, UnicodeEncodeError) as exc:
                raise ComponentError("Malformed base64 stage payload") from exc
        if set(value) == {_TAG, "items"} and value[_TAG] in {"list", "tuple", "dict"}:
            kind, items = value[_TAG], value["items"]
            if not isinstance(items, list):
                raise ComponentError("Malformed serialized collection")
            if kind == "list":
                return [self._decode(v, depth + 1, budget) for v in items]
            if kind == "tuple":
                return tuple(self._decode(v, depth + 1, budget) for v in items)
            result = {}
            for pair in items:
                if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str) or pair[0] in result:
                    raise ComponentError("Malformed serialized mapping")
                result[pair[0]] = self._decode(pair[1], depth + 1, budget)
            return result
        if set(value) == {_TAG, "name", "fields"} and value[_TAG] == "dataclass":
            name, raw_fields = value["name"], value["fields"]
            types = _allowed_types()
            cls = types.get(name) if isinstance(name, str) else None
            if cls is None or not isinstance(raw_fields, dict):
                raise ComponentError("Serialized dataclass type is not allow-listed")
            expected = {f.name for f in fields(cls)}
            if set(raw_fields) != expected:
                raise ComponentError(f"Serialized {name} fields do not match its contract")
            decoded = {key: self._decode(item, depth + 1, budget) for key, item in raw_fields.items()}
            try:
                return cls(**decoded)
            except Exception as exc:
                raise ComponentError(f"Serialized {name} violates its contract: {type(exc).__name__}") from exc
        raise ComponentError("Unknown or malformed stage transfer tag")

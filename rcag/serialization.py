"""Safe JSON conversion for RCAG runtime outputs and diagnostics.

Known RCAG dataclasses are converted structurally so downstream automation can
consume typed outputs. Opaque IndexHandle identifiers and credential-like fields
are redacted; this helper is for reporting, not lossless persistence.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

_REDACT_MARKERS = ("api_key", "password", "secret", "authorization", "access_token", "refresh_token")


def to_json_safe(value: Any, *, field_name: str | None = None) -> Any:
    """Convert common values to JSON-safe structures and redact sensitive fields."""
    if field_name and any(marker in field_name.lower() for marker in _REDACT_MARKERS):
        return "[redacted]" if value is not None else None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_json_safe(item, field_name=str(key)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((to_json_safe(item) for item in value), key=lambda item: str(item))
    if value.__class__.__name__ == "IndexHandle" and value.__class__.__module__.startswith("rcag"):
        return {
            "type": "IndexHandle",
            "identifier": "[redacted]",
            "backend": value.backend,
            "generation": value.generation,
            "identifier_redacted": True,
        }
    if is_dataclass(value) and value.__class__.__module__.startswith("rcag"):
        return {item.name: to_json_safe(getattr(value, item.name), field_name=item.name) for item in fields(value)}
    return str(value)

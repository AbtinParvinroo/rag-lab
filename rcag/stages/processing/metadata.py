"""Validated metadata enrichment contracts for document provenance."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable
from dataclasses import replace

from rcag.core import ConfigurationError, ComponentError, Document

_KEY_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_.-]{0,63}$")


class SourceMetadataEnricher:
    """Adds deterministic, low-risk source-path metadata to each document."""
    capabilities = frozenset({"metadata_enrichment", "deterministic", "provenance"})

    def enrich(self, document: Document) -> Document:
        path = Path(document.source)
        values = {"source_filename": path.name, "source_stem": path.stem,
                  "source_extension": path.suffix.lower(), "source_parent_name": path.parent.name}
        metadata = dict(document.metadata)
        metadata.update(values)
        return replace(document, metadata=metadata)


class MetadataEnricher:
    """Run explicitly supplied trusted extractor callables and validate their output.

    Extractor functions are Python configuration, never loaded from JSON/YAML. This
    avoids turning untrusted config into executable code.
    """
    capabilities = frozenset({"metadata_enrichment", "validated_extractors"})

    def __init__(self, extractors: dict[str, Callable[[Document], object]] | None = None):
        self.extractors = dict(extractors or {})
        for name, extractor in self.extractors.items():
            if not _KEY_RE.fullmatch(name) or name in {"doc_id", "source", "text"} or not callable(extractor):
                raise ConfigurationError(f"Invalid metadata extractor registration '{name}'.")

    def enrich(self, document: Document) -> Document:
        metadata = dict(document.metadata)
        for name, extractor in self.extractors.items():
            try:
                value = extractor(document)
                json.dumps(value, ensure_ascii=False, allow_nan=False)
            except Exception as exc:
                raise ComponentError(f"Metadata extractor '{name}' failed validation: {type(exc).__name__}.") from exc
            metadata[name] = value
        return replace(document, metadata=metadata)

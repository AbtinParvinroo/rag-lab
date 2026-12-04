"""Model identity and evolution tracking for self-hosted RCAG deployments.

RCAG never ships model weights. It records the *identity* of every model used by
a run (provider, model id, artifact digest, parameters) so that a model change
is observable as an event and a trend instead of a silent quality regression.

Everything here is dependency-free and bounded: digests are opaque strings, the
history ring is capped, and no prompt, document, or credential is ever recorded.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from .core import ConfigurationError

_DIGEST = re.compile(r"^(?:unversioned|(?:sha256:)?[0-9a-f]{8,128})$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$")


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _require_identifier(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ConfigurationError(f"{field_name} must be a non-empty identifier of at most 128 characters")
    return value


def _require_digest(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ConfigurationError(
            f"{field_name} must be 'unversioned' or a hex digest (optionally prefixed with 'sha256:')"
        )
    return value


@dataclass(frozen=True)
class ModelManifest:
    """Immutable identity of the generation and embedding models for one run."""

    provider: str
    model_id: str
    model_digest: str = "unversioned"
    embedding_provider: str = "local"
    embedding_model: str = "tfidf"
    embedding_digest: str = "unversioned"
    parameters: Mapping[str, Any] = field(default_factory=dict)
    runtime_version: str = ""

    def __post_init__(self):
        _require_identifier(self.provider, "provider")
        _require_identifier(self.model_id, "model_id")
        _require_identifier(self.embedding_provider, "embedding_provider")
        _require_identifier(self.embedding_model, "embedding_model")
        _require_digest(self.model_digest, "model_digest")
        _require_digest(self.embedding_digest, "embedding_digest")
        if not isinstance(self.runtime_version, str):
            raise ConfigurationError("runtime_version must be a string")
        if not isinstance(self.parameters, Mapping):
            raise ConfigurationError("parameters must be a mapping")
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))

    @classmethod
    def from_env(
        cls,
        *,
        embedding_model: str | None = None,
        embedding_digest: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        runtime_version: str | None = None,
    ) -> "ModelManifest":
        """Build a manifest from the same environment variables the server uses."""
        if runtime_version is None:
            from . import __version__ as runtime_version
        return cls(
            provider=os.environ.get("RCAG_LLM_PROVIDER", "openai-compatible"),
            model_id=os.environ.get("RCAG_LLM_MODEL", "local-model"),
            model_digest=os.environ.get("RCAG_LLM_MODEL_DIGEST", "unversioned"),
            embedding_provider=os.environ.get("RCAG_EMBEDDING_PROVIDER", "local"),
            embedding_model=embedding_model or os.environ.get("RCAG_EMBEDDING_MODEL", "tfidf"),
            embedding_digest=embedding_digest or os.environ.get("RCAG_EMBEDDING_DIGEST", "unversioned"),
            parameters=dict(parameters or {}),
            runtime_version=runtime_version,
        )

    def fingerprint(self) -> str:
        """Stable SHA-256 over every identity field (parameters included)."""
        payload = {
            "provider": self.provider,
            "model_id": self.model_id,
            "model_digest": self.model_digest,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_digest": self.embedding_digest,
            "parameters": dict(self.parameters),
            "runtime_version": self.runtime_version,
        }
        return "sha256:" + hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "model_digest": self.model_digest,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_digest": self.embedding_digest,
            "parameters": dict(self.parameters),
            "runtime_version": self.runtime_version,
            "fingerprint": self.fingerprint(),
        }


class ModelTracker:
    """Record model identity and quality/evolution scores into a metrics registry.

    The tracker is thread-safe and bounded. It exposes:

    - ``model_info`` / ``embedding_model_info`` gauges (value 1) carrying identity
      labels, so a scrape can tell exactly which model produced the metrics;
    - ``model_changes_total`` when the manifest fingerprint changes;
    - ``model_quality_score`` / ``model_evolution_score`` gauges plus deltas
      between consecutive observations, which is the evolution trend.
    """

    def __init__(self, metrics, *, history: int = 128):
        if not callable(getattr(metrics, "gauge", None)) or not callable(getattr(metrics, "inc", None)):
            raise TypeError("ModelTracker requires a MetricsRegistry-like object")
        if isinstance(history, bool) or not isinstance(history, int) or history < 1:
            raise ValueError("history must be a positive integer")
        self.metrics = metrics
        self._lock = threading.RLock()
        self._current: ModelManifest | None = None
        self._history: deque[dict[str, Any]] = deque(maxlen=history)
        self._scores: deque[dict[str, Any]] = deque(maxlen=history)

    @property
    def current(self) -> ModelManifest | None:
        return self._current

    def observe(self, manifest: ModelManifest) -> str:
        if not isinstance(manifest, ModelManifest):
            raise TypeError("observe() requires a ModelManifest")
        fingerprint = manifest.fingerprint()
        with self._lock:
            previous = self._current
            self._current = manifest
            self._history.append({"observed_at": time.time(), "fingerprint": fingerprint,
                                  "model_id": manifest.model_id, "model_digest": manifest.model_digest})
        generation_labels = {"provider": manifest.provider, "model": manifest.model_id,
                             "digest": manifest.model_digest}
        embedding_labels = {"provider": manifest.embedding_provider, "model": manifest.embedding_model,
                            "digest": manifest.embedding_digest}
        self.metrics.gauge("model_info", 1, **generation_labels)
        self.metrics.gauge("embedding_model_info", 1, **embedding_labels)
        if previous is not None and previous.fingerprint() != fingerprint:
            self.metrics.inc("model_changes", provider=manifest.provider, model=manifest.model_id)
        return fingerprint

    def record_scores(self, *, quality: float, evolution: float,
                      dataset: str | None = None) -> dict[str, float]:
        """Record measured quality/evolution scores and their deltas.

        Scores are expected in ``[0, 1]``. A delta is only emitted when a
        previous observation exists for the same dataset, which keeps unrelated
        evaluations from producing a misleading trend.
        """
        for name, value in (("quality", quality), ("evolution", evolution)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be a number in [0, 1]")
        if dataset is not None:
            _require_identifier(dataset, "dataset")
        labels = {"dataset": dataset} if dataset else {}
        with self._lock:
            previous = self._scores[-1] if self._scores else None
            self._scores.append({"recorded_at": time.time(), "quality": float(quality),
                                 "evolution": float(evolution), "dataset": dataset})
        self.metrics.gauge("model_quality_score", quality, **labels)
        self.metrics.gauge("model_evolution_score", evolution, **labels)
        deltas = {"quality": 0.0, "evolution": 0.0}
        if previous is not None and previous["dataset"] == dataset:
            deltas["quality"] = float(quality) - previous["quality"]
            deltas["evolution"] = float(evolution) - previous["evolution"]
            self.metrics.gauge("model_quality_delta", deltas["quality"], **labels)
            self.metrics.gauge("model_evolution_delta", deltas["evolution"], **labels)
        return deltas

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "current": self._current.to_dict() if self._current else None,
                "history": list(self._history),
                "scores": list(self._scores),
            }

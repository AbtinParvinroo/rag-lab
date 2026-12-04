"""Dependency-free bounded-cardinality metrics and trace context helpers.

Metrics are intentionally in-process; scrape each process or export them through
an external collector. Labels are allow-listed and values are normalized to avoid
PII leakage and unbounded cardinality.
"""
from __future__ import annotations
import math
import re
import threading
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar

_trace_id = ContextVar("rcag_trace_id", default=None)
_ALLOWED_LABELS = frozenset({"stage", "method", "status", "provider", "operation",
                             "model", "digest", "dataset"})
# Model identities legitimately contain '.', '/', ':', '@' and '+'. Unknown or
# unsafe values collapse to "other" so cardinality and log-injection stay bounded.
_LABEL_PATTERNS = {
    "model": re.compile(r"[a-z0-9][a-z0-9._:/@+-]{0,95}"),
    "digest": re.compile(r"(?:sha256:)?[a-z0-9]{8,128}"),
    "dataset": re.compile(r"[a-z0-9][a-z0-9._:-]{0,63}"),
}

class MetricsRegistry:
    def __init__(self, *, namespace="rcag"):
        if not isinstance(namespace, str) or not namespace.replace("_", "").isalnum():
            raise ValueError("namespace must be an identifier")
        self.namespace = namespace
        self._lock = threading.RLock()
        self._counters = defaultdict(float)
        self._gauges = {}
        self._histograms = {}
        self._histogram_bounds = (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0)
        self._series = set()
        self.max_series = 1000

    def _labels(self, labels):
        clean = []
        for key, value in sorted((labels or {}).items()):
            if key not in _ALLOWED_LABELS:
                continue
            val = str(value).lower()
            pattern = _LABEL_PATTERNS.get(key)
            if pattern is not None:
                if not pattern.fullmatch(val):
                    val = "other"
            elif not val.replace("_", "").replace("-", "").isalnum():
                val = "other"
            clean.append((key, val[:96] if key == "model" else val[:64]))
        normalized = tuple(clean)
        with self._lock:
            if normalized not in self._series and len(self._series) >= self.max_series:
                return tuple((key, "other") for key, _ in normalized)
            self._series.add(normalized)
        return normalized

    def inc(self, name, value=1, **labels):
        if not isinstance(name, str) or not name.replace("_", "").isalnum(): raise ValueError("invalid metric name")
        if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or value < 0: raise ValueError("counter increment must be finite and non-negative")
        with self._lock: self._counters[(name, self._labels(labels))] += value

    def gauge(self, name, value, **labels):
        if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value): raise ValueError("gauge value must be finite")
        with self._lock: self._gauges[(name, self._labels(labels))] = float(value)

    def observe(self, name, value, **labels):
        if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or value < 0: raise ValueError("observation must be finite and non-negative")
        with self._lock:
            key = (name, self._labels(labels))
            hist = self._histograms.setdefault(key, {"count": 0, "sum": 0.0, "buckets": [0] * len(self._histogram_bounds)})
            hist["count"] += 1
            hist["sum"] += float(value)
            for index, bound in enumerate(self._histogram_bounds):
                if value <= bound: hist["buckets"][index] += 1

    def render_prometheus(self):
        lines=[]
        with self._lock:
            for (name, labels), value in sorted(self._counters.items()): lines.append(self._line(name+"_total",labels,value))
            for (name, labels), value in sorted(self._gauges.items()): lines.append(self._line(name,labels,value))
            for (name, labels), hist in sorted(self._histograms.items()):
                for bound, count in zip(self._histogram_bounds, hist["buckets"]):
                    lines.append(self._line(name+"_bucket", labels+(('le',str(bound)),), count))
                lines.append(self._line(name+"_bucket",labels+(('le','+Inf'),),hist["count"]))
                lines.append(self._line(name+"_count",labels,hist["count"]))
                lines.append(self._line(name+"_sum",labels,hist["sum"]))
        return "\n".join(lines)+("\n" if lines else "")

    def _line(self, name, labels, value):
        metric = f"{self.namespace}_{name}"
        label_text = ""
        if labels:
            label_text = "{" + ",".join(f'{k}="{v.replace(chr(34), chr(92)+chr(34))}"' for k,v in labels) + "}"
        return f"{metric}{label_text} {value}"

    def snapshot(self):
        with self._lock:
            return {"counters": {repr(k):v for k,v in self._counters.items()}, "gauges":{repr(k):v for k,v in self._gauges.items()}, "histograms":{repr(k):{"count":v["count"],"sum":v["sum"],"buckets":tuple(v["buckets"])} for k,v in self._histograms.items()}}

@contextmanager
def trace_context(trace_id=None):
    """Set/reuse a trace identifier for nested calls and reset it safely."""
    identifier = trace_id or uuid.uuid4().hex
    if not isinstance(identifier, str) or not identifier.strip() or len(identifier) > 128:
        raise ValueError("trace_id must be a non-empty string of at most 128 characters")
    token = _trace_id.set(identifier)
    try: yield identifier
    finally: _trace_id.reset(token)

def current_trace_id():
    return _trace_id.get()

@contextmanager
def measure(registry: MetricsRegistry, operation: str, **labels):
    start=time.perf_counter()
    try:
        yield
    except Exception:
        registry.inc("operations", status="failed", operation=operation, **labels)
        raise
    else:
        registry.inc("operations", status="succeeded", operation=operation, **labels)
    finally:
        registry.observe("operation_duration_seconds", time.perf_counter()-start, operation=operation, **labels)

class ObservabilityHub:
    """Fan out sanitized execution events to a logger and bounded metrics.

    Compatible with both ``logger.emit(event=..., ...)`` and runtime observer
    callbacks that receive one event mapping. Metrics omit trace/user/document IDs.
    """
    def __init__(self, logger, metrics: MetricsRegistry):
        if not callable(getattr(logger, "emit", None)) or not isinstance(metrics, MetricsRegistry):
            raise TypeError("ObservabilityHub requires a logger with emit() and MetricsRegistry")
        self.logger, self.metrics = logger, metrics
        self._model_tracker = None

    @property
    def models(self):
        """Lazily created tracker for model identity and evolution scores."""
        if self._model_tracker is None:
            from .model_manifest import ModelTracker
            self._model_tracker = ModelTracker(self.metrics)
        return self._model_tracker

    def record_model(self, manifest):
        return self.models.observe(manifest)

    def record_model_scores(self, **scores):
        return self.models.record_scores(**scores)

    def emit(self, **event):
        record = self.logger.emit(**event)
        name = event.get("event")
        status = event.get("state")
        stage = event.get("stage_id")
        method = event.get("method_id")
        labels = {"stage": stage, "method": method, "status": status}
        if name == "api_request":
            self.metrics.inc("api_requests", status=status, stage=stage, method=method)
        elif name in {"stage_finished", "stage_failed"}:
            self.metrics.inc("stage_events", status=status, stage=stage, method=method)
        elif name == "job_finished":
            self.metrics.inc("job_events", status=status, stage=stage, method=method)
        duration = event.get("duration_seconds")
        if isinstance(duration, (int, float)) and not isinstance(duration, bool) and math.isfinite(duration) and duration >= 0:
            self.metrics.observe("execution_duration_seconds", duration, **labels)
        return record

    def __call__(self, event):
        if not isinstance(event, dict): raise TypeError("observer event must be a mapping")
        return self.emit(**event)

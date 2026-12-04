import pytest

from rcag.core import ConfigurationError
from rcag.model_manifest import ModelManifest, ModelTracker
from rcag.observability import ExecutionLogger
from rcag.observability_metrics import MetricsRegistry, ObservabilityHub


def _manifest(**overrides):
    base = dict(
        provider="openai-compatible",
        model_id="local-model",
        model_digest="unversioned",
        embedding_provider="local",
        embedding_model="tfidf",
        embedding_digest="unversioned",
        parameters={"temperature": 0},
        runtime_version="2.14.0",
    )
    base.update(overrides)
    return ModelManifest(**base)


def test_manifest_fingerprint_is_stable_and_sensitive():
    assert _manifest().fingerprint() == _manifest().fingerprint()
    assert _manifest().fingerprint() != _manifest(model_digest="sha256:" + "a" * 64).fingerprint()
    assert _manifest().fingerprint() != _manifest(parameters={"temperature": 1}).fingerprint()
    assert _manifest().fingerprint() != _manifest(embedding_digest="sha256:" + "b" * 64).fingerprint()


def test_manifest_rejects_unsafe_identifiers_and_digests():
    with pytest.raises(ConfigurationError):
        _manifest(model_id="bad model\n")
    with pytest.raises(ConfigurationError):
        _manifest(model_digest="not-a-digest")
    with pytest.raises(ConfigurationError):
        _manifest(provider="")
    with pytest.raises(ConfigurationError):
        _manifest(parameters=["not", "a", "mapping"])


def test_manifest_from_env_uses_server_variables(monkeypatch=None):
    import os

    os.environ["RCAG_LLM_MODEL"] = "llama-local"
    os.environ["RCAG_LLM_MODEL_DIGEST"] = "sha256:" + "c" * 64
    try:
        manifest = ModelManifest.from_env(embedding_model="tfidf", runtime_version="2.14.0")
    finally:
        os.environ.pop("RCAG_LLM_MODEL", None)
        os.environ.pop("RCAG_LLM_MODEL_DIGEST", None)
    assert manifest.model_id == "llama-local"
    assert manifest.model_digest == "sha256:" + "c" * 64
    assert manifest.fingerprint().startswith("sha256:")


def test_tracker_emits_identity_and_change_counter():
    metrics = MetricsRegistry()
    tracker = ModelTracker(metrics)
    fingerprint = tracker.observe(_manifest())
    assert fingerprint.startswith("sha256:")
    text = metrics.render_prometheus()
    assert "rcag_model_info" in text
    assert 'model="local-model"' in text
    assert "rcag_model_changes_total" not in text

    tracker.observe(_manifest(model_digest="sha256:" + "d" * 64))
    assert "rcag_model_changes_total" in metrics.render_prometheus()
    assert tracker.current.model_digest == "sha256:" + "d" * 64


def test_tracker_scores_are_bounded_and_trended():
    metrics = MetricsRegistry()
    tracker = ModelTracker(metrics)
    tracker.record_scores(quality=0.5, evolution=0.4, dataset="pilot-v1")
    deltas = tracker.record_scores(quality=0.6, evolution=0.3, dataset="pilot-v1")
    assert abs(deltas["quality"] - 0.1) < 1e-9
    assert abs(deltas["evolution"] + 0.1) < 1e-9
    text = metrics.render_prometheus()
    assert "rcag_model_quality_score" in text
    assert "rcag_model_evolution_delta" in text
    with pytest.raises(ValueError):
        tracker.record_scores(quality=1.5, evolution=0.5)
    with pytest.raises(ValueError):
        tracker.record_scores(quality=0.5, evolution=-0.1)


def test_tracker_history_is_bounded():
    metrics = MetricsRegistry()
    tracker = ModelTracker(metrics, history=2)
    for index in range(5):
        tracker.observe(_manifest(model_id=f"model-{index}"))
    snapshot = tracker.snapshot()
    assert len(snapshot["history"]) == 2
    assert snapshot["current"]["model_id"] == "model-4"


def test_hub_records_model_identity_without_leaking_other_labels():
    metrics = MetricsRegistry()
    hub = ObservabilityHub(ExecutionLogger(), metrics)
    hub.record_model(_manifest())
    hub.record_model_scores(quality=0.7, evolution=0.6)
    assert "rcag_model_info" in metrics.render_prometheus()

    metrics.gauge("custom", 1, model="meta-llama/Llama-3.1:8b", secret="leak")
    output = metrics.render_prometheus()
    assert "secret" not in output
    assert "meta-llama/llama-3.1:8b" in output

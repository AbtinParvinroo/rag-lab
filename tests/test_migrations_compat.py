"""Backward-compatibility and explicit migration tests for persisted RCAG state.

These tests exercise real legacy on-disk formats: an older SQLite job ledger
schema, a schema-1 index manifest, a pre-manifest legacy dense index, legacy
configuration JSON, versioned checkpoints, and versioned compiled artifacts.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from rcag.compiler import build_artifact, inspect_artifact, validate_pipeline
from rcag.compiler.execution_plan import ExecutionPlan
from rcag.core import Chunk, ConfigurationError
from rcag.embedding import TfidfEmbedder
from rcag.execution.job_store import SQLiteJobStore
from rcag.pipeline import RAGConfig, RAGPipeline
from rcag.registry import registry
from rcag.runtime import CheckpointStore

MINIMAL_PIPELINE = """schema_version: 1
pipeline:
  name: migration_compat
  config:
    database_path: ./data/index.sqlite3
    embedder_path: ./data/embedder.json
  stages:
    - id: ingest
      type: ingestion
      method: local-files
"""


def test_legacy_sqlite_job_store_schema_is_migrated_without_losing_jobs(tmp_path):
    path = tmp_path / "jobs.sqlite3"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE rcag_jobs (
          job_id TEXT PRIMARY KEY, status TEXT NOT NULL, payload_json TEXT NOT NULL,
          attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL,
          created_at REAL NOT NULL, updated_at REAL NOT NULL, available_at REAL NOT NULL,
          result_json TEXT, error_type TEXT, idempotency_key TEXT UNIQUE,
          cancel_requested INTEGER NOT NULL DEFAULT 0, payload_sha256 TEXT NOT NULL
        );
        CREATE TABLE rcag_job_events (
          event_id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL,
          from_status TEXT, to_status TEXT NOT NULL, at REAL NOT NULL,
          error_type TEXT, detail_json TEXT NOT NULL DEFAULT '{}',
          FOREIGN KEY(job_id) REFERENCES rcag_jobs(job_id)
        );
        CREATE TABLE rcag_idempotency (
          idempotency_key TEXT PRIMARY KEY, payload_sha256 TEXT NOT NULL,
          job_id TEXT NOT NULL UNIQUE, created_at REAL NOT NULL,
          FOREIGN KEY(job_id) REFERENCES rcag_jobs(job_id)
        );
        INSERT INTO rcag_jobs(
          job_id, status, payload_json, attempts, max_attempts, created_at, updated_at,
          available_at, idempotency_key, payload_sha256
        ) VALUES ('legacy-job', 'queued', '{"q":"legacy"}', 0, 2, 900, 900, 900, 'legacy-key', 'hash');
        INSERT INTO rcag_job_events(job_id, from_status, to_status, at)
        VALUES ('legacy-job', NULL, 'queued', 900);
        """
    )
    connection.commit()
    connection.close()

    store = SQLiteJobStore(path)
    with sqlite3.connect(path) as check:
        columns = {row[1] for row in check.execute("PRAGMA table_info(rcag_jobs)")}
    assert "lease_expires_at" in columns

    legacy = store.get("legacy-job")
    assert legacy is not None and legacy.payload == {"q": "legacy"}
    assert legacy.idempotency_key == "legacy-key"
    assert [event["to_status"] for event in store.events("legacy-job")] == ["queued"]

    claimed = store.claim(now=1000, lease_seconds=5)
    assert claimed is not None and claimed.job_id == "legacy-job"
    assert claimed.attempts == 1
    assert store.recover_expired(now=1004) == ()
    recovered = store.recover_expired(now=1005)
    assert len(recovered) == 1 and recovered[0].status == "retrying"
    assert store.claim(now=1005, lease_seconds=5).attempts == 2
    dead = store.recover_expired(now=1010)
    assert len(dead) == 1 and dead[0].status == "dead_letter"

    # Reopening a migrated database must be idempotent.
    reopened = SQLiteJobStore(path)
    assert reopened.get("legacy-job").status == "dead_letter"


def test_schema_1_index_manifest_remains_loadable_and_unknown_versions_fail(tmp_path):
    base = tmp_path
    source = base / "docs"
    source.mkdir()
    (source / "note.txt").write_text("The legacy manifest stores the quasar fact.", encoding="utf-8")
    config = RAGConfig(database_path=str(base / "index.sqlite3"), embedder_path=str(base / "legacy.json"))

    with RAGPipeline(config, generator=object()) as pipeline:
        result = pipeline.index(source)
    manifest_path = Path(result["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2

    # Simulate a pre-fingerprint schema-1 manifest written by an older RCAG.
    legacy_manifest = dict(manifest)
    legacy_manifest["schema_version"] = 1
    legacy_manifest.pop("index_pipeline_fingerprint", None)
    manifest_path.write_text(json.dumps(legacy_manifest), encoding="utf-8")

    with RAGPipeline(config, generator=object()) as reopened:
        reopened.load_index()
        results = reopened.retrieve("quasar fact")
        assert results and "quasar" in results[0].text

    unsupported = dict(manifest)
    unsupported["schema_version"] = 3
    manifest_path.write_text(json.dumps(unsupported), encoding="utf-8")
    with RAGPipeline(config, generator=object()) as rejected:
        with pytest.raises(ConfigurationError, match="unsupported or incomplete"):
            rejected.load_index()
        assert rejected.store is None


def test_pre_manifest_dense_index_can_still_be_loaded(tmp_path):
    texts = ["alpha beta gamma legacy index", "delta epsilon zeta unrelated"]
    chunks = [
        Chunk(
            chunk_id=f"legacy-chunk-{index}",
            doc_id=f"legacy-doc-{index}",
            text=text,
            start_offset=0,
            end_offset=len(text),
            metadata={"source": f"legacy-{index}.txt"},
        )
        for index, text in enumerate(texts)
    ]
    embedder = TfidfEmbedder(max_features=1000)
    embedder.fit(texts)
    embedder_path = tmp_path / "legacy-tfidf.json"
    embedder.save(str(embedder_path))
    vectors = embedder.embed_batch(texts)

    database_path = tmp_path / "legacy-index.sqlite3"
    store = registry.create("sqlite", "vector_store", path=str(database_path), vector_dim=len(embedder.vocabulary))
    store.replace_all(chunks, vectors)
    store.close()
    assert not Path(str(database_path) + ".manifest.json").exists()

    config = RAGConfig(database_path=str(database_path), embedder_path=str(embedder_path))
    with RAGPipeline(config, generator=object()) as pipeline:
        pipeline.load_index()
        results = pipeline.retrieve("alpha beta legacy")
        assert results and "legacy" in results[0].text


def test_legacy_configuration_json_defaults_to_schema_version_1(tmp_path):
    path = tmp_path / "legacy-config.json"
    path.write_text(
        json.dumps(
            {
                "database_path": str(tmp_path / "index.sqlite3"),
                "embedder_path": str(tmp_path / "embedder.json"),
                "top_k": 3,
            }
        ),
        encoding="utf-8",
    )
    config = RAGConfig.from_json(path)
    assert config.schema_version == 1
    assert config.top_k == 3


def test_checkpoint_schema_version_is_enforced_and_legacy_stage_entries_load(tmp_path):
    path = tmp_path / "checkpoint.json"
    store = CheckpointStore(path)
    fingerprint = "a" * 64
    store.save(
        plan_fingerprint=fingerprint,
        run_id="run-legacy",
        stages={"embed": {"status": "succeeded", "artifact_refs": ["index/gen-1"]}},
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["checkpoint_schema_version"] == 1

    # Older checkpoints may omit component/contract version metadata; loading
    # without expected_versions must remain possible for explicit recovery.
    legacy_payload = dict(payload)
    legacy_payload["stages"] = {"embed": {"status": "succeeded", "artifact_refs": ["index/gen-1"]}}
    path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    loaded = store.load(expected_plan_fingerprint=fingerprint)
    assert loaded["stages"]["embed"]["artifact_refs"] == ["index/gen-1"]

    unsupported = dict(payload)
    unsupported["checkpoint_schema_version"] = 2
    path.write_text(json.dumps(unsupported), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Unsupported or malformed checkpoint schema"):
        store.load(expected_plan_fingerprint=fingerprint)


def test_yaml_and_execution_plan_unsupported_versions_require_explicit_migration(tmp_path):
    for version in ("3", '"1"'):
        definition = MINIMAL_PIPELINE.replace("schema_version: 1", f"schema_version: {version}", 1)
        with pytest.raises(ConfigurationError, match="schema_version must be integer 1"):
            validate_pipeline(definition, from_text=True)

    compiled = validate_pipeline(MINIMAL_PIPELINE, from_text=True)
    plan = compiled.execution_plan.to_dict()
    plan["plan_schema_version"] = 2
    with pytest.raises(ConfigurationError, match="Unsupported execution-plan schema version"):
        ExecutionPlan.from_dict(plan)

    artifact = build_artifact(compiled, tmp_path / "compiled-artifact")
    manifest_path = Path(artifact["artifact_dir"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifact_schema_version"] = 2
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Unsupported artifact type or schema version"):
        inspect_artifact(artifact["artifact_dir"])

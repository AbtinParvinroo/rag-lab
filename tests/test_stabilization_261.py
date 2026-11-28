"""Regression suite for RCAG stabilization, independent of remote services."""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
import threading
import time
from pathlib import Path

import pytest
from tests._symlink_helpers import symlink_or_skip

import rcag
from rcag.compiler import validate_pipeline, compile_pipeline
from rcag.core import ComponentError, ConfigurationError, Document
from rcag.contracts import DocumentBatch, StageOutput
from rcag.evaluation import precision_at_k, recall_at_k, ndcg_at_k, reciprocal_rank
from rcag.ingestion import LocalFileIngestor
from rcag.pipeline import RAGConfig, RAGPipeline
from rcag.runtime import PipelineRunner, StageExecutor


MINIMAL_PIPELINE = '''schema_version: 1
pipeline:
  name: stabilization
  config:
    database_path: ./data/index.sqlite3
    embedder_path: ./data/embedder.json
{config}
  stages:
    - id: ingest
      type: ingestion
      method: local-files
'''


def _workspace(tmp_path, *, hybrid=False, cache=False):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("black hole telescope galaxies orbit observatory", encoding="utf-8")
    config = RAGConfig(
        database_path=str(tmp_path / "db.sqlite3"),
        embedder_path=str(tmp_path / "embedder.json"),
        retrieval_mode="hybrid" if hybrid else "dense",
        cache_enabled=cache,
    )
    return docs, config


@pytest.mark.parametrize("retrieved,truth,k,expected", [
    (["id1", "id1"], {"id1"}, 2, (0.5, 1.0, 1.0)),
    (["a", "a", "b"], {"a", "b"}, 3, (2/3, 1.0, (1 + 1 / math.log2(4))/(1 + 1 / math.log2(3)))),
    (["x", "x"], {"a"}, 2, (0, 0, 0)),
    ([], {"a"}, 4, (0, 0, 0)),
    (["a"], set(), 1, (0, 0, 0)),
])
def test_evaluation_duplicate_gains_never_count_twice(retrieved, truth, k, expected):
    result = (precision_at_k(retrieved, truth, k), recall_at_k(retrieved, truth, k), ndcg_at_k(retrieved, truth, k))
    assert result == pytest.approx(expected)


def test_evaluation_metrics_property_bounds_randomized():
    rng = random.Random(1016)
    pool = list("abcdefgh")
    for _ in range(2500):
        retrieved = rng.choices(pool, k=rng.randint(0, 20))
        relevant = set(rng.choices(pool, k=rng.randint(0, 10)))
        k = rng.randint(1, 20)
        for metric in (precision_at_k(retrieved, relevant, k), recall_at_k(retrieved, relevant, k),
                       ndcg_at_k(retrieved, relevant, k), reciprocal_rank(retrieved, relevant)):
            assert 0 <= metric <= 1.0 + 1e-12


def test_compiler_tokenizer_dependency_from_pipeline_config(tmp_path):
    definition = MINIMAL_PIPELINE.format(config="    context_max_tokens: 100\n    context_tokenizer_encoding: cl100k_base")
    artifact = compile_pipeline(definition, from_text=True, output_dir=tmp_path / "artifact")
    assert "tokenizer" in json.loads(Path(artifact["manifest"]).read_text())["optional_extras"]
    assert "tokenizer" in (tmp_path / "artifact" / "requirements.lock").read_text()


def test_compiler_tokenizer_dependency_from_effective_overrides(tmp_path):
    definition = MINIMAL_PIPELINE.format(config="    context_assembler_config:\n      max_tokens: 100\n      tokenizer_encoding: cl100k_base")
    artifact = compile_pipeline(definition, from_text=True, output_dir=tmp_path / "artifact")
    assert "tokenizer" in json.loads(Path(artifact["manifest"]).read_text())["optional_extras"]


def test_compiler_does_not_overdeclare_tokenizer_when_not_requested(tmp_path):
    artifact = compile_pipeline(MINIMAL_PIPELINE.format(config=""), from_text=True, output_dir=tmp_path / "artifact")
    assert "tokenizer" not in json.loads(Path(artifact["manifest"]).read_text())["optional_extras"]


def test_runtime_rejects_incompatible_rcag_version_before_import(tmp_path, monkeypatch):
    artifact = compile_pipeline(MINIMAL_PIPELINE.format(config=""), from_text=True, output_dir=tmp_path / "artifact")
    monkeypatch.setattr(rcag, "__version__", "0.0.0-incompatible")
    with pytest.raises(ConfigurationError, match="requires RCAG"):
        PipelineRunner(artifact["artifact_dir"])


def test_runtime_rejects_wrong_plan_schema_before_import(tmp_path):
    artifact = compile_pipeline(MINIMAL_PIPELINE.format(config=""), from_text=True, output_dir=tmp_path / "artifact")
    manifest = Path(artifact["manifest"])
    content = json.loads(manifest.read_text())
    content["plan_schema_version"] = 999
    manifest.write_text(json.dumps(content))
    with pytest.raises(ConfigurationError, match="schema"):
        PipelineRunner(artifact["artifact_dir"])


def test_generated_python_has_independent_version_gate(tmp_path):
    artifact = compile_pipeline(MINIMAL_PIPELINE.format(config=""), from_text=True, output_dir=tmp_path / "artifact")
    runner = PipelineRunner(artifact["artifact_dir"])
    module = runner.module
    assert module.validate_compiled_plan()
    module.REQUIRED_RCAG_VERSION = "0.0.0-incompatible"
    with pytest.raises(ValueError, match="requires RCAG"):
        module.validate_compiled_plan()


def test_diagnostics_reserved_keys_cannot_be_forged():
    class Poisoned:
        def process(self, stage_input):
            return StageOutput(stage_input.value, stage_input.context, {
                "state": "failed", "attempts": -99, "stage_id": "forged",
                "duration_seconds": -100, "documents": 1,
            })
    executor = StageExecutor(Poisoned(), pipeline_name="regression", execution_id="execution-1")
    value, summary = executor.execute("clean", "abc", input_type=str, output_type=str)
    assert value == "abc"
    assert summary["stage_id"] == "clean"
    assert summary["state"] == "succeeded"
    assert summary["attempts"] == 1
    assert summary["duration_seconds"] >= 0
    assert summary["documents"] == 1  # backward-compatible custom fields
    assert summary["diagnostics"]["state"] == "failed"  # untrusted namespace


def test_ingestion_rejects_symlink_file_pointing_outside(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    outside = tmp_path / "private.txt"
    outside.write_text("do not index this", encoding="utf-8")
    symlink_or_skip(root / "leak.txt", outside)
    with pytest.raises(ComponentError, match="Symlink"):
        list(LocalFileIngestor().ingest(root))


def test_ingestion_rejects_symlink_directories(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "secret.txt").write_text("private", encoding="utf-8")
    symlink_or_skip(root / "link", outside, target_is_directory=True)
    with pytest.raises(ComponentError, match="Symlink"):
        list(LocalFileIngestor().ingest(root))


def test_ingestion_nested_regular_files_and_explicit_root_file(tmp_path):
    root = tmp_path / "allowed"
    nested = root / "subfolder"
    nested.mkdir(parents=True)
    text = nested / "note.txt"
    text.write_text("trusted nested content", encoding="utf-8")
    ingestor = LocalFileIngestor()
    assert [doc.text for doc in ingestor.ingest(root)] == ["trusted nested content"]
    assert [doc.text for doc in ingestor.ingest(text)] == ["trusted nested content"]


def test_ingestion_enforces_file_size_limit(tmp_path):
    (tmp_path / "note.txt").write_text("oversized sample", encoding="utf-8")
    with pytest.raises(ComponentError, match="size limit"):
        list(LocalFileIngestor(max_file_bytes=5).ingest(tmp_path))


def test_dense_default_excludes_zero_similarity_but_explicit_zero_is_supported(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("apple apple apple apple", encoding="utf-8")
    (docs / "b.txt").write_text("banana banana banana banana", encoding="utf-8")
    config = RAGConfig(database_path=str(tmp_path / "db.sqlite3"))
    with RAGPipeline(config, generator=object()) as pipeline:
        pipeline.index(docs)
        results = pipeline.retrieve("apple")
        assert len(results) == 1
        assert results[0].score > 0
    config.min_score = 0.0
    with RAGPipeline(config, generator=object()) as pipeline:
        pipeline.load_index()
        assert len(pipeline.retrieve("apple")) == 2


def _threaded(target):
    errors = []
    result = []
    def run():
        try:
            result.append(target())
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, result, errors


@pytest.mark.parametrize("hybrid", [False, True])
def test_reindex_waits_for_in_flight_reader_before_closing_old_store(tmp_path, hybrid):
    docs, config = _workspace(tmp_path, hybrid=hybrid)
    with RAGPipeline(config, generator=object()) as pipeline:
        original = pipeline.index(docs)
        old_store = pipeline.store
        old_sparse = pipeline.sparse_index
        search = old_store.search
        entered, resume = threading.Event(), threading.Event()
        def paused_search(*args, **kwargs):
            entered.set()
            if not resume.wait(timeout=8):
                raise TimeoutError("reader was never released")
            return search(*args, **kwargs)
        old_store.search = paused_search
        reader, read_result, read_errors = _threaded(lambda: pipeline.retrieve("telescope"))
        assert entered.wait(5), "the query must have reached the old store"
        (docs / "note.txt").write_text("new quantum electron laser laboratory", encoding="utf-8")
        writer, write_result, write_errors = _threaded(lambda: pipeline.index(docs))
        # In-flight read retains old store; writer may build before acquiring write lease.
        writer.join(timeout=.1)
        assert writer.is_alive(), "writer must not retire the generation while reader is using it"
        assert pipeline.store is old_store
        resume.set()
        reader.join(timeout=8)
        writer.join(timeout=8)
        assert not reader.is_alive() and not writer.is_alive()
        assert read_errors == [] and write_errors == []
        assert read_result[0] and write_result[0]["generation_id"] != original["generation_id"]
        assert pipeline.store is not old_store
        assert pipeline.retrieve("quantum")
        with pytest.raises(Exception):
            old_store.count()  # old SQLite handle is eventually retired
        if old_sparse is not None:
            with pytest.raises(Exception):
                old_sparse.count()


def test_queries_continue_during_background_rebuild(tmp_path):
    docs, config = _workspace(tmp_path)
    with RAGPipeline(config, generator=object()) as pipeline:
        pipeline.index(docs)
        ingestor = pipeline.ingestor
        old_ingest = ingestor.ingest
        rebuilding, resume = threading.Event(), threading.Event()
        def slow_ingest(path):
            rebuilding.set()
            if not resume.wait(timeout=8):
                raise TimeoutError("rebuild not released")
            yield from old_ingest(path)
        ingestor.ingest = slow_ingest
        writer, _, errors = _threaded(lambda: pipeline.index(docs))
        assert rebuilding.wait(5)
        # Rebuild does not hold the generation write lease during heavy work.
        assert pipeline.retrieve("telescope")
        resume.set()
        writer.join(timeout=8)
        assert not writer.is_alive() and errors == []


def test_close_waits_for_reader_and_prevents_future_reads(tmp_path):
    docs, config = _workspace(tmp_path)
    pipeline = RAGPipeline(config, generator=object())
    try:
        pipeline.index(docs)
        entered, resume = threading.Event(), threading.Event()
        old_search = pipeline.store.search
        def blocked(*args, **kwargs):
            entered.set()
            if not resume.wait(8):
                raise TimeoutError("blocked read")
            return old_search(*args, **kwargs)
        pipeline.store.search = blocked
        reader, _, errors = _threaded(lambda: pipeline.retrieve("telescope"))
        assert entered.wait(5)
        closer, _, close_errors = _threaded(pipeline.close)
        closer.join(.1)
        assert closer.is_alive()
        resume.set()
        reader.join(8)
        closer.join(8)
        assert not reader.is_alive() and not closer.is_alive()
        assert errors == [] and close_errors == []
        with pytest.raises(ConfigurationError, match="closed"):
            pipeline.retrieve("telescope")
    finally:
        pipeline.close()


def test_failed_reload_leaves_previous_store_usable(tmp_path):
    docs, config = _workspace(tmp_path)
    with RAGPipeline(config, generator=object()) as pipeline:
        pipeline.index(docs)
        previous_store = pipeline.store
        manifest = pipeline._manifest_path
        previous_contents = manifest.read_text()
        manifest.write_text('{"invalid": true}')
        try:
            with pytest.raises(ConfigurationError):
                pipeline.load_index()
            assert pipeline.store is previous_store
            assert pipeline.retrieve("telescope")
        finally:
            manifest.write_text(previous_contents)


def test_diagnostics_same_thread_and_cache_scope_on_reindex(tmp_path):
    docs, config = _workspace(tmp_path, cache=True)
    with RAGPipeline(config, generator=object()) as pipeline:
        pipeline.index(docs)
        pipeline.retrieve("telescope")
        assert not pipeline._last_retrieve_cache_hit
        pipeline.retrieve("telescope")
        assert pipeline._last_retrieve_cache_hit
        (docs / "note.txt").write_text("laser laboratory quantum electron", encoding="utf-8")
        pipeline.index(docs)
        assert not pipeline.retrieve("telescope")
        assert not pipeline._last_retrieve_cache_hit


def test_close_during_staging_cannot_publish_new_index(tmp_path):
    docs, config = _workspace(tmp_path)
    pipeline = RAGPipeline(config, generator=object())
    try:
        first = pipeline.index(docs)
        manifest = pipeline._manifest_path.read_bytes()
        original_ingest = pipeline.ingestor.ingest
        entered, resume = threading.Event(), threading.Event()
        def waiting_ingest(path):
            entered.set()
            if not resume.wait(8):
                raise TimeoutError("staging timed out")
            yield from original_ingest(path)
        pipeline.ingestor.ingest = waiting_ingest
        writer, _, errors = _threaded(lambda: pipeline.index(docs))
        assert entered.wait(5)
        pipeline.close()
        resume.set()
        writer.join(8)
        assert not writer.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], ConfigurationError)
        assert "closed" in str(errors[0])
        assert pipeline._manifest_path.read_bytes() == manifest
    finally:
        pipeline.close()


def test_many_parallel_readers_never_close_the_current_store(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    docs, config = _workspace(tmp_path, hybrid=True, cache=True)
    with RAGPipeline(config, generator=object()) as pipeline:
        pipeline.index(docs)
        def query(_):
            return bool(pipeline.retrieve("telescope"))
        with ThreadPoolExecutor(max_workers=12) as executor:
            assert all(executor.map(query, range(200)))


def test_posix_root_descriptor_rejects_replaced_ancestor_symlink(tmp_path):
    if os.open not in os.supports_dir_fd or not getattr(os, "O_NOFOLLOW", None):
        pytest.skip("Directory-fd and O_NOFOLLOW not supported on this platform")
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    (allowed / "sub").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ComponentError, match="safely open"):
        LocalFileIngestor._open_scoped_file(
            allowed, allowed / "sub" / "secret.txt", directory_input=True
        )


def test_duplicate_metrics_experiment_report_stays_normalized():
    from rcag.evaluation import run_retrieval_experiment
    experiment = run_retrieval_experiment(
        lambda query: ["a", "a", "a"],
        {"q": "some question"}, {"q": ["a"]}, top_k=3,
    )
    assert experiment["status"] == "succeeded"
    assert experiment["summary"]["recall_at_k"] == 1.0
    assert experiment["summary"]["ndcg_at_k"] == 1.0
    assert experiment["summary"]["precision_at_k"] == pytest.approx(1.0 / 3)


def test_generated_script_direct_mode_rejects_artifact_tampering(tmp_path):
    artifact = compile_pipeline(MINIMAL_PIPELINE.format(config=""), from_text=True, output_dir=tmp_path / "artifact")
    runner = PipelineRunner(artifact["artifact_dir"])
    # Change a hashed file without changing generated Python, then call it directly.
    lock = tmp_path / "artifact" / "requirements.lock"
    lock.write_text(lock.read_text() + "\n# unexpected mutation\n")
    with pytest.raises(ConfigurationError, match="integrity"):
        runner.module.validate_compiled_plan()

import json
from pathlib import Path
import tempfile

import pytest

from rcag import Document
from rcag.compiler import validate_pipeline
from rcag.compiler.execution_plan import ExecutionPlan
from rcag.core import ComponentError, ConfigurationError, RetryableComponentError
from rcag.contracts import DocumentBatch, StageContext, StageOutput
from rcag.runtime import CheckpointStore, RetryPolicy, StageExecutor, StageStateMachine

PIPELINE = '''schema_version: 1
pipeline:
  name: immutable_plan_test
  config: {}
  stages:
    - id: ingest
      type: ingestion
      method: local-files
'''

class FlakyProcessor:
    metadata = None
    def __init__(self):
        self.calls = 0
    def validate_config(self, config):
        assert config == {}
    def process(self, stage_input):
        self.calls += 1
        if self.calls == 1:
            raise RetryableComponentError("temporary service issue")
        return StageOutput(stage_input.value, stage_input.context, {"component": "flaky-test"})


def test_execution_plan_round_trip_is_deterministic_and_defensive():
    compiled = validate_pipeline(PIPELINE, from_text=True)
    plan = compiled.execution_plan
    serialized = plan.to_dict()
    restored = ExecutionPlan.from_dict(json.loads(json.dumps(serialized)))
    assert restored.fingerprint == plan.fingerprint
    assert restored.config == plan.config
    assert restored.stages[0].stage_id == "ingest"
    # Nested values are returned as copies, not mutable internals.
    copy = restored.config
    copy["chunk_size"] = -99
    assert restored.config["chunk_size"] != -99


def test_execution_plan_rejects_tampered_content():
    plan = validate_pipeline(PIPELINE, from_text=True).execution_plan.to_dict()
    plan["stages"][0]["method"] = "untrusted-method"
    with pytest.raises(ConfigurationError, match="fingerprint"):
        ExecutionPlan.from_dict(plan)


def test_state_machine_rejects_invalid_transitions_and_records_events():
    machine = StageStateMachine(["load"])
    machine.transition("load", "ready")
    machine.transition("load", "running")
    machine.transition("load", "succeeded")
    assert machine.state("load") == "succeeded"
    assert len(machine.snapshot()["events"]) == 3
    with pytest.raises(ConfigurationError, match="Invalid stage state transition"):
        machine.transition("load", "running")


def test_stage_executor_retries_only_explicit_retryable_failures():
    processor = FlakyProcessor()
    executor = StageExecutor(processor, pipeline_name="test", execution_id="run-1",
                             retry_policy=RetryPolicy(max_attempts=2, backoff_seconds=0))
    batch = DocumentBatch((Document("d1", "text", "source.txt"),))
    value, diagnostics = executor.execute("clean", batch, input_type=DocumentBatch,
                                          output_type=DocumentBatch)
    assert value is batch
    assert processor.calls == 2
    assert diagnostics["attempts"] == 2
    assert diagnostics["state"] == "succeeded"


def test_checkpoint_is_atomic_versioned_and_plan_bound():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "checkpoint.json"
        store = CheckpointStore(path)
        fingerprint = "a" * 64
        store.save(plan_fingerprint=fingerprint, run_id="run-1", stages={
            "embed": {"status": "succeeded", "component_version": "2", "contract_version": "1", "artifact_refs": ["index/gen-2"]}
        })
        loaded = store.load(expected_plan_fingerprint=fingerprint, expected_versions={"embed": ("2", "1")})
        assert loaded["stages"]["embed"]["artifact_refs"] == ["index/gen-2"]
        with pytest.raises(ConfigurationError, match="fingerprint mismatch"):
            store.load(expected_plan_fingerprint="b" * 64)
        with pytest.raises(ConfigurationError, match="version mismatch"):
            store.load(expected_plan_fingerprint=fingerprint, expected_versions={"embed": ("3", "1")})


def test_hierarchical_chunker_preserves_parent_child_tree_and_offsets():
    from rcag.chunking import HierarchicalChunker
    doc = Document("doc-1", ("Alpha systems connect to beta systems. " * 35), "source.txt", {"topic": "graph"})
    chunks = HierarchicalChunker(parent_chunk_size=300, child_chunk_size=90, overlap=10).chunk(doc)
    parents = [item for item in chunks if item.metadata.get("node_type") == "parent"]
    children = [item for item in chunks if item.metadata.get("node_type") == "child"]
    assert parents and children
    child_ids = {item.chunk_id for item in children}
    assert all(item.metadata["child_chunk_ids"] for item in parents)
    assert all(set(item.metadata["child_chunk_ids"]) <= child_ids for item in parents)
    assert all(item.metadata["parent_chunk_id"] in {p.chunk_id for p in parents} for item in children)
    assert all(doc.text[item.start_offset:item.end_offset] == item.text for item in children)


def test_compiler_accepts_hierarchical_chunking_as_real_builtin():
    definition = '''schema_version: 1
pipeline:
  name: hierarchical_plan
  config: {}
  stages:
    - id: hierarchy
      type: chunking
      method: hierarchical
      config:
        parent_chunk_size: 1200
        child_chunk_size: 300
        overlap: 30
'''
    compiled = validate_pipeline(definition, from_text=True)
    stage = next(item for item in compiled.stages if item.stage_type == "chunking")
    assert stage.component_id == "hierarchical"
    assert compiled.config.chunker_id == "hierarchical"
    assert compiled.config.chunker_config == {"parent_chunk_size": 1200, "child_chunk_size": 300, "overlap": 30}


def test_knowledge_graph_enforces_referential_integrity_and_bounded_provenance_paths():
    from rcag.knowledge_graph import KnowledgeGraph
    graph = KnowledgeGraph()
    a = graph.add_node("Acme", node_type="company", metadata={"country": "US"})
    b = graph.add_node("Widget", node_type="product")
    c = graph.add_node("North Plant", node_type="facility")
    graph.add_edge(a.node_id, b.node_id, "manufactures", provenance=["chunk-1"])
    graph.add_edge(b.node_id, c.node_id, "produced-at", provenance=["chunk-2"])
    paths = graph.traverse([a.node_id], max_depth=2, max_branching=5)
    assert len(paths) == 2
    assert paths[-1].node_ids == (a.node_id, b.node_id, c.node_id)
    assert paths[-1].provenance == ("chunk-1", "chunk-2")
    assert len(graph.traverse([a.node_id], max_depth=1)) == 1
    restored = KnowledgeGraph.from_dict(graph.to_dict())
    assert restored.to_dict() == graph.to_dict()
    with pytest.raises(ConfigurationError, match="endpoints"):
        graph.add_edge("missing", c.node_id, "related")
    with pytest.raises(ConfigurationError, match="max_depth"):
        graph.traverse([a.node_id], max_depth=-1)


def test_hierarchical_chunker_indexes_and_retrieves_through_rag_core():
    from rcag import RAGConfig, RAGPipeline
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        corpus = root / "corpus"
        corpus.mkdir()
        (corpus / "knowledge.txt").write_text(
            "The Orion engine uses a ceramic thermal shield. " * 18, encoding="utf-8"
        )
        config = RAGConfig(
            database_path=str(root / "index.sqlite3"),
            embedder_path=str(root / "tfidf.json"),
            chunker_id="hierarchical",
            chunker_config={"parent_chunk_size": 300, "child_chunk_size": 90, "overlap": 10},
        )
        with RAGPipeline(config, generator=object()) as pipeline:
            report = pipeline.index(corpus)
            results = pipeline.retrieve("ceramic thermal shield")
        assert report["chunks"] > 1
        assert results
        assert any(item.metadata.get("node_type") == "child" for item in results)

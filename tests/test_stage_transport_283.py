"""Transport contract, serialization safety, integrity and DAG integration tests."""
from dataclasses import replace
import json
import pytest
from tests._symlink_helpers import symlink_or_skip

from rcag.core import Document, Chunk, RetrievedChunk
from rcag.core import ComponentError, ConfigurationError
from rcag.contracts import DocumentBatch
from rcag.contracts.dynamic import PortContract
from rcag.transport import SafeJSONCodec, TransferManager
from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.observability import ExecutionLogger


def test_safe_codec_round_trips_contract_types_without_losing_tuples():
    codec = SafeJSONCodec()
    original = DocumentBatch((Document("d1", "alpha", "a.txt", {"lang": "en"}),))
    decoded = codec.loads(codec.dumps(original))
    assert isinstance(decoded, DocumentBatch)
    assert decoded.documents[0].doc_id == "d1"
    assert decoded.documents[0].metadata == {"lang": "en"}
    assert isinstance(decoded.documents, tuple)


def test_safe_codec_rejects_unregistered_objects_and_nonfinite_values():
    codec = SafeJSONCodec()
    class Untrusted:
        pass
    with pytest.raises(ComponentError, match="Unsupported stage transfer"):
        codec.dumps(Untrusted())
    with pytest.raises(ComponentError, match="Non-finite"):
        codec.dumps(float("nan"))


def test_safe_codec_rejects_cycles_and_reserved_tag_forgery():
    codec = SafeJSONCodec()
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(ComponentError, match="Cyclic"):
        codec.dumps(cyclic)
    forged = json.dumps({"schema_version": 1, "value": {"__rcag_wire_type__": "dataclass",
        "name": "os.system", "fields": {}}}).encode()
    with pytest.raises(ComponentError, match="allow-listed"):
        codec.loads(forged)


def test_json_transfer_checks_contract_execution_and_source_ports():
    manager = TransferManager("json")
    contract = PortContract("DocumentBatch", "1")
    manager.begin_execution("execution-1")
    envelope = manager.publish(DocumentBatch((Document("d", "text", "x.txt"),)),
        execution_id="execution-1", source_stage="ingest", source_port="documents", contract=contract)
    restored = manager.receive(envelope, execution_id="execution-1", expected_contract=contract,
        target_stage="clean", target_port="documents", expected_source_stage="ingest",
        expected_source_port="documents")
    assert restored.documents[0].text == "text"
    with pytest.raises(ComponentError, match="another execution"):
        manager.receive(envelope, execution_id="execution-2", expected_contract=contract,
            target_stage="clean", target_port="documents")
    with pytest.raises(ComponentError, match="source port mismatch"):
        manager.receive(envelope, execution_id="execution-1", expected_contract=contract,
            target_stage="clean", target_port="documents", expected_source_port="chunks")
    manager.close()


def test_transfer_detects_payload_tampering_and_contract_mismatch():
    manager = TransferManager("json")
    manager.begin_execution("exec-1")
    source = PortContract("Text", "1")
    envelope = manager.publish("alpha", execution_id="exec-1", source_stage="a",
                               source_port="value", contract=source)
    tampered = replace(envelope, sha256="0" * 64)
    with pytest.raises(ComponentError, match="checksum mismatch"):
        manager.receive(tampered, execution_id="exec-1", expected_contract=source,
                        target_stage="b", target_port="text")
    with pytest.raises(ComponentError, match="contract mismatch"):
        manager.receive(envelope, execution_id="exec-1", expected_contract=PortContract("Text", "2"),
                        target_stage="b", target_port="text")
    manager.close()


def test_artifact_transport_is_atomic_checksummed_and_cleaned(tmp_path):
    root = tmp_path / "transfer-root"
    manager = TransferManager("artifact", artifact_root=root, max_payload_bytes=1_000_000)
    manager.begin_execution("exec-artifact")
    envelope = manager.publish("x" * 1000, execution_id="exec-artifact", source_stage="a",
        source_port="value", contract=PortContract("Text"))
    assert envelope.mode == "artifact"
    session = manager._session_dir
    assert session is not None and session.is_dir()
    restored = manager.receive(envelope, execution_id="exec-artifact",
        expected_contract=PortContract("Text"), target_stage="b", target_port="text")
    assert restored == "x" * 1000
    assert manager.snapshot()["artifact_count"] == 1
    manager.close_execution()
    assert not session.exists()
    manager.close()


def test_auto_transport_uses_inline_json_for_small_and_artifacts_for_large(tmp_path):
    manager = TransferManager("auto", inline_threshold_bytes=64,
                              max_payload_bytes=100_000, artifact_root=tmp_path)
    manager.begin_execution("exec-auto")
    small = manager.publish("small", execution_id="exec-auto", source_stage="a",
        source_port="value", contract=PortContract("Text"))
    large = manager.publish("x" * 2000, execution_id="exec-auto", source_stage="b",
        source_port="value", contract=PortContract("Text"))
    assert small.mode == "json"
    assert large.mode == "artifact"
    assert manager.receive(large, execution_id="exec-auto", expected_contract=PortContract("Text"),
        target_stage="c", target_port="text") == "x" * 2000
    manager.close_execution()
    manager.close()


def test_transport_rejects_oversized_payloads(tmp_path):
    manager = TransferManager("json", inline_threshold_bytes=64, max_payload_bytes=128)
    manager.begin_execution("exec-small-limit")
    with pytest.raises(ComponentError, match="exceeds maximum transfer size"):
        manager.publish("z" * 500, execution_id="exec-small-limit", source_stage="a",
                        source_port="value", contract=PortContract("Text"))
    manager.close()


def _pipeline(mode, *, threshold=262144):
    return {
        "schema_version": "2",
        "pipeline": {"id": "transfer_smoke", "config": {"transport": {
            "mode": mode, "inline_threshold_bytes": threshold, "max_payload_bytes": 1_000_000}}},
        "stages": [
            {"id": "left", "type": "literal", "method": "value", "config": {"value": "alpha"}},
            {"id": "right", "type": "literal", "method": "value", "config": {"value": "beta"}},
            {"id": "merge", "type": "merge", "method": "concat", "config": {"separator": " "}},
        ],
        "connections": [
            {"from": "left.value", "to": "merge.left"},
            {"from": "right.value", "to": "merge.right"},
        ],
        "outputs": [{"from": "merge.value", "name": "answer"}],
    }


@pytest.mark.parametrize("mode", ["in_process", "json", "artifact", "auto"])
def test_graph_runtime_supports_all_transport_modes_and_reports_transfer_stats(mode, tmp_path):
    compiled = compile_graph_definition(_pipeline(mode, threshold=16))
    logger_events = []
    logger = ExecutionLogger(sink=logger_events.append)
    runtime = GraphRuntime(compiled, logger=logger, user_id="test-user", transfer_root=str(tmp_path))
    result = runtime.run()
    assert result.status == "succeeded"
    assert result.outputs == {"answer": "alpha beta"}
    assert result.diagnostics["transfer"]["published"] == 3
    assert result.diagnostics["transfer"]["received"] == 3
    assert any(event.get("event") == "transfer_published" for event in logger_events)
    assert any(event.get("event") == "transfer_received" for event in logger_events)
    if mode in {"artifact", "auto"}:
        assert not list(tmp_path.glob("*/"))


def test_compiler_rejects_invalid_transport_configuration():
    bad = _pipeline("json")
    bad["pipeline"]["config"]["transport"]["max_payload_bytes"] = 0
    with pytest.raises(ConfigurationError, match="max_payload_bytes"):
        compile_graph_definition(bad)


def test_graph_runtime_json_transport_accepts_builtin_contract_values():
    definition = compile_graph_definition(_pipeline("json"))
    # All builtin stages have declared output contracts; JSON transfer remains strict.
    assert GraphRuntime(definition).run().outputs == {"answer": "alpha beta"}


def test_legacy_plan_without_transport_keeps_implicit_in_process_mode():
    definition = compile_graph_definition(_pipeline("in_process"))
    raw = definition.to_dict()
    raw["normalized"]["pipeline"]["config"].pop("transport")
    # Recompile to a legitimate historical fingerprint rather than hand-editing one.
    historical = compile_graph_definition({
        "schema_version": "2", "pipeline": {"id": "transfer_smoke"},
        "stages": _pipeline("in_process")["stages"],
        "connections": _pipeline("in_process")["connections"],
        "outputs": _pipeline("in_process")["outputs"],
    })
    assert historical.normalized["pipeline"]["config"] == {"max_workers": 1, "fail_fast": True}
    assert GraphRuntime(historical).run().outputs == {"answer": "alpha beta"}


def test_safe_codec_round_trips_agent_results_and_index_handles():
    from rcag.agent import AgentAction, AgentObservation, AgentResult
    from rcag.index_handles import IndexHandle
    codec = SafeJSONCodec()
    values = [
        IndexHandle('a' * 48, 'sqlite', 'generation-1'),
        AgentResult('succeeded', 'done', [AgentObservation(1, 'lookup', 'succeeded', {'n': 1})], 1, 0.25),
        AgentAction('tool', 'lookup', {'n': 1}),
    ]
    for value in values:
        restored = codec.loads(codec.dumps(value))
        assert type(restored) is type(value)
        assert restored == value


def test_artifact_transport_rejects_symlink_root(tmp_path):
    real = tmp_path / 'real'
    real.mkdir()
    link = tmp_path / 'link'
    symlink_or_skip(link, real, target_is_directory=True)
    manager = TransferManager('artifact', artifact_root=link)
    with pytest.raises(ConfigurationError, match='symbolic link'):
        manager.begin_execution('symlink-root')
    manager.close()


def test_graph_runtime_fails_cleanly_when_custom_output_cannot_cross_json_boundary(tmp_path):
    from rcag.stage_catalog import StageCatalog, StageMethod
    from rcag.contracts.dynamic import PortContract
    catalog = StageCatalog()
    catalog.register(StageMethod('custom', 'opaque', {}, {'value': PortContract('Any')},
        {}, frozenset(), lambda ports, config, ctx: {'value': object()}, safe_concurrent=True))
    definition = compile_graph_definition({
        'schema_version': '2', 'pipeline': {'id': 'opaque_transport', 'config': {
            'transport': {'mode': 'json', 'inline_threshold_bytes': 64, 'max_payload_bytes': 10000}}},
        'stages': [{'id': 'opaque', 'type': 'custom', 'method': 'opaque', 'config': {}}],
        'outputs': [{'from': 'opaque.value', 'name': 'result'}],
    }, stage_catalog=catalog)
    result = GraphRuntime(definition, stage_catalog=catalog, transfer_root=str(tmp_path)).run()
    assert result.status == 'failed'
    assert result.diagnostics['stages']['opaque']['state'] == 'failed'
    assert 'Unsupported stage transfer value type' in result.diagnostics['errors']['opaque']


def test_transfer_manager_resets_statistics_between_sequential_executions():
    manager = TransferManager('json')
    contract = PortContract('Text')
    for execution in ('one', 'two'):
        manager.begin_execution(execution)
        envelope = manager.publish('value', execution_id=execution, source_stage='s',
            source_port='value', contract=contract)
        manager.receive(envelope, execution_id=execution, expected_contract=contract,
            target_stage='t', target_port='text')
        assert manager.snapshot()['published'] == 1
        assert manager.snapshot()['received'] == 1
        manager.close_execution()
    manager.close()


def test_stage_implementation_layout_and_legacy_imports_resolve_same_classes():
    from rcag.chunking import RecursiveChunker as LegacyChunker
    from rcag.stages.chunking import RecursiveChunker as OrganizedChunker
    from rcag.embedding import TfidfEmbedder as LegacyEmbedder
    from rcag.stages.embedding import TfidfEmbedder as OrganizedEmbedder
    assert LegacyChunker is OrganizedChunker
    assert LegacyEmbedder is OrganizedEmbedder


def test_auto_transport_round_trips_real_index_handle_evidence_context_and_generation(tmp_path):
    from rcag import RAGConfig, RAGPipeline
    from rcag.index_handles import IndexRegistry
    docs = tmp_path / 'docs'
    docs.mkdir()
    (docs / 'facts.txt').write_text(
        'The violet satellite is operated by the orbital research agency. ' * 12,
        encoding='utf-8')

    graph = {
        'schema_version': '2',
        'pipeline': {'id': 'real_auto_transport', 'config': {'max_workers': 1,
            'transport': {'mode': 'auto', 'inline_threshold_bytes': 64,
                          'max_payload_bytes': 2_000_000}}},
        'stages': [
            {'id': 'path', 'type': 'input', 'method': 'external', 'config': {'key': 'source_path'}},
            {'id': 'query', 'type': 'input', 'method': 'external', 'config': {'key': 'query'}},
            {'id': 'index', 'type': 'indexing', 'method': 'rag-handle', 'config': {}},
            {'id': 'retrieval', 'type': 'retrieval', 'method': 'index-handle', 'config': {}},
            {'id': 'context', 'type': 'context_assembly', 'method': 'rag', 'config': {}},
            {'id': 'generation', 'type': 'generation', 'method': 'rag', 'config': {}},
        ],
        'connections': [
            {'from': 'path.value', 'to': 'index.path'},
            {'from': 'index.handle', 'to': 'retrieval.handle'},
            {'from': 'query.value', 'to': 'retrieval.query'},
            {'from': 'retrieval.evidence', 'to': 'context.evidence'},
            {'from': 'query.value', 'to': 'generation.query'},
            {'from': 'context.context', 'to': 'generation.context'},
        ],
        'outputs': [{'from': 'generation.answer', 'name': 'answer'},
                    {'from': 'retrieval.evidence', 'name': 'evidence'}],
    }
    compiled = compile_graph_definition(graph)

    class Generator:
        def generate(self, query, context):
            assert query == 'violet satellite'
            # Return the complete context so this test checks transport, not a
            # deliberately truncated fake-generation response.
            return context

    config = RAGConfig(database_path=str(tmp_path / 'index.sqlite3'),
        embedder_path=str(tmp_path / 'tfidf.json'), retrieval_mode='hybrid')
    registry = IndexRegistry()
    with RAGPipeline(config, generator=Generator()) as rag:
        result = GraphRuntime(compiled, rag=rag, index_registry=registry,
            user_id='owner', transfer_root=str(tmp_path / 'transfer')).run({
                'source_path': str(docs), 'query': 'violet satellite'})
    assert result.status == 'succeeded', result.diagnostics
    assert 'violet satellite' in result.outputs['answer'].lower()
    assert result.outputs['evidence']
    assert result.diagnostics['transfer']['artifact_count'] >= 1
    assert result.diagnostics['transfer']['received'] >= 6
    assert not list((tmp_path / 'transfer').glob('*/'))


@pytest.mark.parametrize("module_name, constructor", [
    ("rcag.stages.indexing.vector_store", "SQLiteVectorStore"),
    ("rcag.stages.retrieval.sparse", "BM25Index"),
    ("rcag.stages.agent.memory", "SQLiteConversationMemory"),
])
def test_sqlite_stage_constructors_close_connection_when_initialization_fails(
    module_name, constructor, monkeypatch, tmp_path
):
    import importlib
    import sqlite3
    module = importlib.import_module(module_name)

    class FailingConnection:
        closed = False
        def execute(self, *_args, **_kwargs):
            raise sqlite3.DatabaseError("synthetic initialization failure")
        def close(self):
            self.closed = True

    connection = FailingConnection()
    monkeypatch.setattr(module.sqlite3, "connect", lambda *_args, **_kwargs: connection)
    cls = getattr(module, constructor)
    with pytest.raises(sqlite3.DatabaseError, match="synthetic initialization failure"):
        if constructor == "SQLiteVectorStore":
            cls(str(tmp_path / "index.sqlite3"))
        elif constructor == "BM25Index":
            cls(str(tmp_path / "sparse.sqlite3"))
        else:
            cls(str(tmp_path / "memory.sqlite3"))
    assert connection.closed is True


def test_execution_logger_refuses_symlink_log_target_on_posix(tmp_path):
    import os
    from rcag.observability import ExecutionLogger
    if os.name == 'nt':
        pytest.skip('O_NOFOLLOW symlink behavior is POSIX-specific')
    actual = tmp_path / 'actual.jsonl'
    actual.write_text('do not overwrite', encoding='utf-8')
    link = tmp_path / 'executions.jsonl'
    symlink_or_skip(link, actual)
    with pytest.raises(OSError, match='symbolic-link'):
        ExecutionLogger(link).emit(event='test', state='failed')
    assert actual.read_text(encoding='utf-8') == 'do not overwrite'


def test_transfer_artifact_root_is_private_on_posix(tmp_path):
    import os
    import stat
    if os.name == 'nt':
        pytest.skip('POSIX mode-bit assertion is not meaningful on Windows')
    root = tmp_path / 'transfer-root'
    manager = TransferManager('artifact', artifact_root=root)
    manager.begin_execution('private-root')
    session = manager._session_dir
    assert session is not None
    assert stat.S_IMODE(session.stat().st_mode) == 0o700
    manager.close_execution()
    manager.close()

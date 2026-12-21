"""Behavioral tests for local-file ingestion, structured parsers and execution logging."""
import builtins
import json

import pytest

from rcag.core import ComponentError, Document
from rcag.observability import (
    ExecutionLogger,
    InstrumentedMethod,
    MultiFileExecutionLogger,
    NullExecutionLogger,
    RotatingExecutionLogger,
)
from rcag.stages.ingestion.local_files import LocalFileIngestor
from rcag.stages.ingestion.parsers import (
    ParserRegistry,
    _csv_text,
    _html_text,
    _json_text,
    default_parser_registry,
)


def test_local_file_ingestor_validation_and_edge_cases(tmp_path):
    with pytest.raises(ValueError, match="max_file_bytes"):
        LocalFileIngestor(0)
    with pytest.raises(ComponentError, match="does not exist"):
        list(LocalFileIngestor().ingest(tmp_path / "missing"))

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "ignored.bin").write_bytes(b"\x00\x01")
    (docs_dir / "empty.txt").write_text("   ", encoding="utf-8")
    (docs_dir / "note.txt").write_text("Ada built engines.", encoding="utf-8")
    documents = list(LocalFileIngestor().ingest(docs_dir))
    assert [doc.metadata["filename"] for doc in documents] == ["note.txt"]
    assert documents[0].metadata["suffix"] == ".txt" and documents[0].metadata["size_bytes"] > 0

    with pytest.raises(ComponentError, match="exceeds configured size limit"):
        list(LocalFileIngestor(max_file_bytes=3).ingest(docs_dir / "note.txt"))

    bad_utf8 = tmp_path / "bad.txt"
    bad_utf8.write_bytes(b"\xff\xfe")
    with pytest.raises(ComponentError, match="Failed to parse 'bad.txt'"):
        list(LocalFileIngestor().ingest(bad_utf8))

    for suffix in (".csv", ".json"):
        empty = tmp_path / f"empty{suffix}"
        empty.write_text("  ", encoding="utf-8")
        with pytest.raises(ComponentError, match="Structured document"):
            list(LocalFileIngestor().ingest(empty))


def test_local_file_ingestor_optional_parser_dependencies_and_regular_file_guard(tmp_path, monkeypatch):
    real_import = builtins.__import__

    def missing(name, *args, **kwargs):
        if name in {"pypdf", "docx"}:
            raise ImportError(f"simulated missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 fixture")
    with pytest.raises(ComponentError, match="requires the optional 'documents' dependency \\(pypdf\\)"):
        list(LocalFileIngestor().ingest(pdf))
    docx = tmp_path / "doc.docx"
    docx.write_bytes(b"fixture")
    with pytest.raises(ComponentError, match="requires the optional 'documents' dependency \\(python-docx\\)"):
        list(LocalFileIngestor().ingest(docx))

    directory = tmp_path / "directory"
    directory.mkdir()
    with pytest.raises(ComponentError):
        LocalFileIngestor._open_scoped_file(tmp_path, directory, directory_input=False)

    import os
    real_open = os.open

    def failing_open(*args, **kwargs):
        raise OSError("denied")

    monkeypatch.setattr(os, "open", failing_open)
    file_path = tmp_path / "safe.txt"
    file_path.write_text("content", encoding="utf-8")
    with pytest.raises(ComponentError, match="Unable to safely open 'safe.txt': OSError"):
        LocalFileIngestor._open_scoped_file(tmp_path, file_path, directory_input=False)
    monkeypatch.setattr(os, "open", real_open)


def test_parser_registry_validates_registration_and_outputs():
    registry = ParserRegistry()
    registry.register("txt", lambda text: text.upper())
    assert registry.parse(Document("d1", "alpha", "file.txt", {"a": 1})).text == "ALPHA"
    with pytest.raises(ValueError, match="already registered"):
        registry.register(".TXT", lambda text: text)
    with pytest.raises(ValueError, match="callable"):
        registry.register("md", "not-callable")
    unchanged = Document("d2", "text", "file.unknown", {})
    assert registry.parse(unchanged) is unchanged

    with pytest.raises(ComponentError, match="Parser failed for 'file.bad'"):
        registry.register("bad", lambda text: (_ for _ in ()).throw(ValueError("bad")))
        registry.parse(Document("d3", "text", "file.bad", {}))
    registry.register("meta", lambda text: (text + "!", {"extra": True}))
    parsed = registry.parse(Document("d4", "text", "file.meta", {"base": 1}))
    assert parsed.text == "text!" and parsed.metadata == {"base": 1, "extra": True}
    registry.register("badtuple", lambda text: (text, "not-a-dict"))
    with pytest.raises(ComponentError, match="invalid metadata"):
        registry.parse(Document("d5", "text", "file.badtuple", {}))
    for index, output in enumerate(("", "  ", 5, None)):
        registry.register(f"empty{index}", lambda text, value=output: value)
        with pytest.raises(ComponentError, match="empty content"):
            registry.parse(Document("d6", "text", f"file.empty{index}", {}))


def test_structured_parsers_handle_html_fallback_csv_and_json_variants(monkeypatch):
    real_import = builtins.__import__

    def missing_bs4(name, *args, **kwargs):
        if name == "bs4":
            raise ImportError("simulated missing bs4")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_bs4)
    text, metadata = _html_text(
        "<html><head><title>Ada &amp; Co</title></head><body><script>evil()</script><p>Hello <b>world</b></p></body></html>"
    )
    assert metadata == {"html_title": "Ada & Co", "html_extractor": "stdlib-fallback"}
    assert "evil" not in text and "Hello world" in text

    plain, plain_meta = _html_text("<p>No title here</p>")
    assert plain == "No title here" and plain_meta["html_title"] == ""

    with pytest.raises(ValueError, match="header row"):
        _csv_text("")
    with pytest.raises(ValueError, match="no data rows"):
        _csv_text("name,age\n")
    csv_text, csv_meta = _csv_text("name,age\nAda,36\n")
    assert "Columns: name, age" in csv_text and "Row 1: name: Ada; age: 36" in csv_text
    assert csv_meta == {"csv_columns": ["name", "age"], "csv_row_count": 1}

    for payload, expected in (
        ({"b": 1, "a": 2}, {"json_type": "object", "json_keys": ["a", "b"]}),
        ([1, 2, 3], {"json_type": "array", "json_item_count": 3}),
        (5, {"json_type": "int"}),
    ):
        formatted, structure = _json_text(json.dumps(payload))
        assert json.loads(formatted) == payload and structure == expected

    parsed = default_parser_registry().parse(
        Document("d1", "name,age\nAda,36\n", "data.csv", {"source": "data.csv"})
    )
    assert parsed.metadata["csv_row_count"] == 1


def test_execution_logger_sanitizes_sink_and_file_output(tmp_path):
    with pytest.raises(ValueError, match="Choose one log sink"):
        ExecutionLogger(tmp_path / "a.jsonl", sink=lambda record: None)
    assert NullExecutionLogger().emit(event="ignored") is None

    captured = []
    sink_logger = ExecutionLogger(sink=captured.append)
    record = sink_logger.emit(event="stage_started", state="running", prompt="secret",
                              blocked_by=["capacity"], payload_bytes=12, unknown="drop")
    assert "prompt" not in record and "unknown" not in record
    assert record["blocked_by"] == ["capacity"] and record["payload_bytes"] == 12
    assert captured == [record]
    assert "timestamp_utc" in record
    assert "blocked_by" not in ExecutionLogger.sanitize_event({"blocked_by": [1]})

    path = tmp_path / "logs" / "central.jsonl"
    file_logger = ExecutionLogger(path)
    file_logger.emit(event="stage_finished", state="succeeded", duration_seconds=0.25, trace_id="t1")
    line = json.loads(path.read_text(encoding="utf-8").strip())
    assert line["event"] == "stage_finished" and line["trace_id"] == "t1"


def test_multi_file_logger_segments_and_fallback_identifiers(tmp_path):
    logger = MultiFileExecutionLogger(tmp_path / "central.jsonl", tmp_path / "details")
    logger.emit(event="no_ids", state="running")
    logger.emit(event="with_ids", state="running", stage_id="../", method_id="../../method name")
    assert (tmp_path / "details" / "stages" / "unknown.jsonl").is_file()
    central = [json.loads(line) for line in (tmp_path / "central.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(central) == 2
    assert (tmp_path / "details" / "algorithms" / "method_name.jsonl").is_file()
    assert MultiFileExecutionLogger._segment("...", "fallback") == "fallback"
    assert len(MultiFileExecutionLogger._segment("a" * 200, "fallback")) == 96


def test_instrumented_method_logs_success_failure_and_exposes_attributes():
    events = []

    class Target:
        attribute = 5

        def work(self, value):
            if value == "fail":
                raise ValueError("boom")
            return value * 2

        def _private(self):
            return "private"

    logger = ExecutionLogger(sink=events.append)
    wrapped = InstrumentedMethod(Target(), logger=logger, stage_id="stage", method_id="method",
                                 trace_id="trace", user_id="user")
    assert wrapped.attribute == 5
    assert wrapped._private() == "private"
    assert wrapped.work(3) == 6
    with pytest.raises(ValueError, match="boom"):
        wrapped.work("fail")
    assert [event["state"] for event in events] == ["running", "succeeded", "running", "failed"]
    assert events[1]["trace_id"] == "trace" and events[1]["user_id"] == "user"
    assert events[3]["error_type"] == "ValueError"
    assert InstrumentedMethod(Target(), logger=logger, stage_id="s", method_id="m")._trace_id


def test_rotating_logger_rotates_bounds_records_and_validates_options(tmp_path):
    for kwargs in ({"max_bytes": 1023}, {"max_bytes": 2**31 + 1}, {"max_bytes": True},
                   {"backups": -1}, {"backups": 101}, {"backups": True}):
        with pytest.raises(ValueError):
            RotatingExecutionLogger(tmp_path / "log.jsonl", **kwargs)

    logger = RotatingExecutionLogger(tmp_path / "log.jsonl", max_bytes=1024, backups=2)
    for index in range(30):
        logger.emit(event="stage_started", trace_id=f"trace-{index:02d}-" + "x" * 40, state="running")
    assert (tmp_path / "log.jsonl").is_file()
    assert (tmp_path / "log.jsonl.1").is_file()
    assert (tmp_path / "log.jsonl.2").is_file()
    assert not (tmp_path / "log.jsonl.3").exists()

    with pytest.raises(ValueError, match="exceeds max_bytes"):
        logger.emit(event="stage_started", trace_id="x" * 1100)

    no_backups = RotatingExecutionLogger(tmp_path / "single.jsonl", max_bytes=1024, backups=0)
    for index in range(20):
        no_backups.emit(event="stage_started", trace_id=f"trace-{index:02d}-" + "x" * 40, state="running")
    assert not (tmp_path / "single.jsonl.1").exists()

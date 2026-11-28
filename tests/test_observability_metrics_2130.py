import json
import pytest
from rcag.observability import RotatingExecutionLogger
from rcag.observability_metrics import MetricsRegistry


def test_rotating_logger_bounds_files_and_redacts_payload(tmp_path):
    path = tmp_path / "execution.jsonl"
    logger = RotatingExecutionLogger(path, max_bytes=1024, backups=2)
    for i in range(40):
        logger.emit(event="stage_finished", stage_id=f"stage-{i}", state="succeeded", prompt="private prompt", token="secret")
    assert path.exists()
    assert (tmp_path / "execution.jsonl.1").exists()
    assert (tmp_path / "execution.jsonl.2").exists()
    for candidate in tmp_path.glob("execution.jsonl*"):
        assert candidate.stat().st_size <= 1024
        for line in candidate.read_text().splitlines():
            record = json.loads(line)
            assert "prompt" not in record and "token" not in record


def test_rotating_logger_refuses_symlink(tmp_path):
    target = tmp_path / "target"
    target.write_text("safe")
    link = tmp_path / "execution.jsonl"
    try: link.symlink_to(target)
    except (OSError, NotImplementedError): pytest.skip("symlink privilege unavailable")
    with pytest.raises(OSError): RotatingExecutionLogger(link).emit(event="x")


def test_metrics_export_has_no_unbounded_or_unapproved_labels():
    metrics = MetricsRegistry()
    metrics.inc("requests", status="failed", email="person@example.com", request_id="a" * 300)
    output = metrics.render_prometheus()
    assert "email" not in output and "request_id" not in output and "person@example.com" not in output


def test_rotating_logger_rejects_single_record_larger_than_limit(tmp_path):
    logger = RotatingExecutionLogger(tmp_path / "oversize.jsonl", max_bytes=1024, backups=1)
    with pytest.raises(ValueError):
        logger.emit(event="oversized", stage_id="x" * 2000)
    assert not (tmp_path / "oversize.jsonl").exists()

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
import pytest
from rcag.compiler import compile_definition, compile_pipeline
from rcag.core import ConfigurationError
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.runtime.pipeline_runner import PipelineRunner
from rcag.graph import GraphStage, StageGraph

BASE = '''
schema_version: "2"
pipeline: {id: demo, config: {max_workers: 2}}
stages:
- {id: question, type: input, method: external, config: {key: question}}
- {id: left, type: transform, method: normalize}
- {id: right, type: transform, method: prefix, config: {prefix: "Q: "}}
- {id: merge, type: merge, method: concat, config: {separator: " / "}}
connections:
- {from: question.value, to: left.text}
- {from: question.value, to: right.text}
- {from: left.value, to: merge.left}
- {from: right.value, to: merge.right}
outputs: [{from: merge.value, name: result}]
'''

def test_graph_compiler_executes_branches_and_merge():
    c = compile_definition(BASE, from_text=True)
    assert c.schema_version == 2
    assert GraphRuntime(c).run({"question": " hi   there "}).outputs == {"result": "hi there / Q:  hi   there "}
    assert compile_definition(BASE, from_text=True).fingerprint == c.fingerprint

def test_graph_bad_connections_and_cycle():
    for invalid in (BASE.replace("to: merge.left", "to: merge.missing"),
                    BASE.replace("from: left.value, to: merge.left", "from: merge.value, to: merge.left"),
                    BASE.replace("to: merge.right", "to: merge.left")):
        with pytest.raises(ConfigurationError):
            compile_definition(invalid, from_text=True)

def test_graph_contract_missing_input_and_duplicates():
    with pytest.raises(ConfigurationError, match="missing input"):
        compile_definition(BASE.replace("- {from: left.value, to: merge.left}", ""), from_text=True)
    with pytest.raises(ConfigurationError, match="duplicate"):
        compile_definition(BASE.replace("id: right", "id: left"), from_text=True)
    with pytest.raises(ConfigurationError):
        compile_definition(BASE.replace("type: transform, method: prefix", "type: input, method: external"), from_text=True)

def test_artifact_executes_clean_directory(tmp_path):
    result = compile_pipeline(BASE, tmp_path / "compiled", from_text=True)
    assert Path(result["artifact_zip"]).exists()
    runner = PipelineRunner(result["artifact_dir"])
    assert runner.run({"question": " hi  "}).outputs["result"] == "hi / Q:  hi  "
    cli = subprocess.run([sys.executable, str(Path(result["artifact_dir"]) / "pipeline.py"), '{"question":" hello "}'],
                         cwd=tmp_path, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
    assert cli.returncode == 0, cli.stderr
    assert json.loads(cli.stdout)["status"] == "succeeded"
    (Path(result["artifact_dir"]) / "graph_plan.json").write_text("tampered")
    with pytest.raises(ConfigurationError, match="integrity"):
        PipelineRunner(result["artifact_dir"])

def test_dag_artifact_ships_license(tmp_path):
    result = compile_pipeline(BASE, tmp_path / "compiled", from_text=True)
    root = Path(result["artifact_dir"])
    license_bytes = (Path(__file__).resolve().parents[1] / "License.md").read_bytes()
    assert (root / "License.md").read_bytes() == license_bytes
    assert "License.md" in result["manifest"]["hashes"]
    deployment_files = (
        "Dockerfile", ".dockerignore", ".gitignore", ".env.example",
        ".env.production.example", "compose.yaml", "deploy/k8s/deployment.yaml",
        "deploy/k8s/service.yaml", "deploy/k8s/kustomization.yaml",
    )
    with __import__("zipfile").ZipFile(result["artifact_zip"]) as archive:
        assert archive.read("License.md") == license_bytes
        for name in deployment_files:
            assert name in result["manifest"]["hashes"]
            assert (root / name).is_file()
            assert archive.read(name) == (root / name).read_bytes()
    assert "Deployment scaffolding" in (root / "README.md").read_text(encoding="utf-8")

def test_graph_scheduler_status_diagnostics_and_cancellation():
    ev = threading.Event(); ev.set()
    result = StageGraph([GraphStage("a", lambda _: "never")]).run(cancel_event=ev)
    assert result.status == "cancelled"
    assert result.diagnostics["a"]["state"] == "cancelled"
    graph = StageGraph([GraphStage("a", lambda _: 5), GraphStage("b", lambda _: 1 / 0, ("a",)),
                        GraphStage("c", lambda _: "never", ("b",))])
    result = graph.run()
    assert result.status == "failed" and "c" in result.errors
    assert result.diagnostics["a"]["duration_seconds"] >= 0

def test_ready_stages_concurrently():
    barrier = threading.Barrier(2)
    def run(_):
        barrier.wait(timeout=2)
        return "ok"
    result = StageGraph([GraphStage("a", run), GraphStage("b", run)], max_workers=2).run()
    assert result.status == "succeeded"

def test_retry_only_explicit_transient_failures():
    from rcag.core import RetryableComponentError
    count = []
    def flaky(_):
        count.append(1)
        if len(count) < 3:
            raise RetryableComponentError('temporary')
        return 'ok'
    graph = StageGraph([GraphStage('flaky', flaky, max_attempts=3)])
    got = graph.run()
    assert got.status == 'succeeded' and got.outputs['flaky'] == 'ok'
    assert got.diagnostics['flaky']['attempts'] == 3
    count.clear()
    def hard(_):
        count.append(1)
        raise RuntimeError('nontransient')
    got = StageGraph([GraphStage('hard', hard, max_attempts=3)]).run()
    assert got.status == 'failed' and len(count) == 1

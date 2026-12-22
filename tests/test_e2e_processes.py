"""Process-level end-to-end tests for CLI, artifacts, exports, and managed serve.

These tests launch real child processes and local loopback fixtures; they do not
mock the runtime, retrieval, packaging, or HTTP transport under test.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import zipfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rcag.source_export import export_source

REPO = Path(__file__).resolve().parents[1]
EXPECTED_ANSWER = "The sky is blue."


def _env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + pythonpath if pythonpath else "")
    if extra:
        env.update(extra)
    return env


@contextmanager
def _fixture_llm():
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            requests.append(payload)
            prompt = json.dumps(payload, ensure_ascii=False).lower()
            answer = EXPECTED_ANSWER if "sky" in prompt else "I do not know."
            body = json.dumps(
                {
                    "choices": [{"message": {"content": answer}}],
                    "usage": {"prompt_tokens": 14, "completion_tokens": 6},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def _pipeline_yaml(base_url: str) -> str:
    return f"""schema_version: 1
pipeline:
  name: cli_process_e2e
  config:
    database_path: ./data/index.sqlite3
    embedder_path: ./data/legacy.json
    retrieval_mode: hybrid
    llm_base_url: {base_url}
    llm_model: fixture-llm
  stages:
    - id: parse
      type: parsing
      method: default
    - id: clean
      type: cleaning
      method: text-cleaner
    - id: chunk
      type: chunking
      method: recursive
      config:
        chunk_size: 180
        overlap: 20
    - id: embed
      type: embedding
      method: tfidf
    - id: retrieve
      type: retrieval
      method: hybrid
      config:
        top_k: 3
    - id: generate
      type: generation
      method: openai-compatible
      config:
        base_url: {base_url}
        model: fixture-llm
"""


def test_cli_compiled_v1_artifact_runs_index_and_query_in_real_processes(tmp_path):
    with _fixture_llm() as (base_url, requests):
        source = tmp_path / "pipeline.yaml"
        source.write_text(_pipeline_yaml(base_url), encoding="utf-8")
        artifact = tmp_path / "compiled-artifact"
        env = _env()

        compiled = subprocess.run(
            [sys.executable, "-m", "rcag.cli", "compile", str(source), "--output", str(artifact)],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
        )
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        payload = json.loads(compiled.stdout)
        assert Path(payload["artifact_dir"]) == artifact
        assert Path(payload["artifact_zip"]).is_file()

        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "sky.txt").write_text(
            "The sky is blue. The ocean is vast. This sentence makes the document self-contained.",
            encoding="utf-8",
        )
        indexed = subprocess.run(
            [sys.executable, "-m", "rcag.cli", "run-artifact", str(artifact), "index", "--path", str(corpus)],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
        )
        assert indexed.returncode == 0, indexed.stdout + indexed.stderr
        index_payload = json.loads(indexed.stdout)
        assert index_payload["status"] == "succeeded"
        assert index_payload["result"]["documents"] == 1

        queried = subprocess.run(
            [sys.executable, "-m", "rcag.cli", "run-artifact", str(artifact), "query",
             "--query", "What color is the sky?"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
        )
        assert queried.returncode == 0, queried.stdout + queried.stderr
        query_payload = json.loads(queried.stdout)
        assert query_payload["status"] == "succeeded"
        assert query_payload["result"]["answer"] == EXPECTED_ANSWER
        assert query_payload["result"]["sources"]
        assert any("sky" in json.dumps(request, ensure_ascii=False).lower() for request in requests)

        direct = subprocess.run(
            [sys.executable, str(artifact / "pipeline.py"), "query", "What color is the sky?"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
        )
        assert direct.returncode == 0, direct.stdout + direct.stderr
        direct_payload = json.loads(direct.stdout)
        assert direct_payload["status"] == "succeeded"
        assert direct_payload["result"]["answer"] == EXPECTED_ANSWER


def test_exported_source_project_contract_tests_pass_in_extracted_tree(tmp_path):
    archive = tmp_path / "source-export.zip"
    export_source(
        ["input/query", "adapter/retrieval-batch", "indexing/vector-batch", "chunking/recursive"],
        archive,
    )
    exported = tmp_path / "exported"
    with zipfile.ZipFile(archive) as bundle:
        assert "tests/test_export_contracts.py" in bundle.namelist()
        bundle.extractall(exported)

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_export_contracts.py"],
        cwd=exported,
        env=_env({"PYTHONPATH": str(exported)}),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "2 passed" in completed.stdout


def test_managed_api_smoke_script_runs_real_serve_process_end_to_end():
    completed = subprocess.run(
        [sys.executable, str(REPO / "tools" / "smoke_serve.py")],
        cwd=REPO,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    summary = json.loads(completed.stdout.strip().splitlines()[-1])
    assert summary["healthz"] == "ok"
    assert summary["readyz"] == "ready"
    assert summary["auth_rejection"] == 401
    assert summary["indexed"] == "indexed"
    assert summary["answer"] == "Ada Lovelace created notes about the Analytical Engine."
    assert summary["sources"] >= 1
    assert summary["llm_calls"] >= 1
    assert summary["metrics"] == "ok"

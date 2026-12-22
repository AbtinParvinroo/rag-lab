#!/usr/bin/env python3
"""End-to-end managed API smoke test for CI and local verification.

Generates ephemeral URL-safe bearer credentials with the standard library
``secrets`` module, starts a loopback fixture OpenAI-compatible endpoint and
the real ``rcag serve`` process, then exercises health, auth, indexing,
retrieval, query, and metrics. No secret values are persisted or printed.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FACT = "Ada Lovelace created notes about the Analytical Engine."
CORPUS = (
    FACT
    + " The managed corpus contains this verified fact for retrieval."
    + " This sentence makes the document self-contained."
)
QUESTION = "What did Ada Lovelace create?"
EXPECTED = "Ada Lovelace created notes about the Analytical Engine."


class FixtureLLM(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        self.__class__.requests.append(payload)
        prompt = payload["messages"][-1]["content"]
        answer = EXPECTED if "Analytical Engine" in prompt else "I do not know."
        body = json.dumps(
            {
                "choices": [{"message": {"content": answer}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _request(port: int, method: str, path: str, payload=None, token: str | None = None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            raw = response.read()
            content_type = response.headers.get("Content-Type", "")
            return response.status, (json.loads(raw) if "json" in content_type else raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            body = json.loads(raw)
        except Exception:
            body = raw.decode("utf-8", errors="replace")
        return exc.code, body


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    # URL-safe secrets generated at runtime; never hardcode or commit credentials.
    token = secrets.token_urlsafe(48)
    tenant = secrets.token_hex(16)
    _require(len(token) >= 32 and all(char.isalnum() or char in "-_" for char in token),
             "URL-safe bearer token generation failed")
    _require(len(tenant) == 32 and all(char in "0123456789abcdef" for char in tenant),
             "tenant ID generation failed")

    llm = ThreadingHTTPServer(("127.0.0.1", 0), FixtureLLM)
    thread = threading.Thread(target=llm.serve_forever, daemon=True)
    thread.start()
    llm_url = f"http://127.0.0.1:{llm.server_address[1]}/v1"
    port = _free_port()
    root = Path(tempfile.mkdtemp(prefix="rcag-serve-smoke-"))
    log_path = root / "serve.log"
    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH")
    env.update(
        {
            "PYTHONPATH": str(repo) + (os.pathsep + pythonpath if pythonpath else ""),
            "RCAG_ENV": "development",
            "RCAG_SERVE_TOKEN": token,
            "RCAG_SERVE_TENANT": tenant,
            "RCAG_LLM_BASE_URL": llm_url,
            "RCAG_LLM_MODEL": "fixture-llm",
            "RCAG_LLM_PROVIDER": "openai-compatible",
            "RCAG_EMBEDDING_MODEL": "tfidf",
        }
    )
    log_stream = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "rcag.cli", "serve",
            "--root", str(root / "data"), "--host", "127.0.0.1", "--port", str(port),
        ],
        env=env,
        stdout=log_stream,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            if proc.poll() is not None:
                log_stream.flush()
                raise RuntimeError(
                    "server exited early: " + log_path.read_text(encoding="utf-8")[-2000:]
                )
            try:
                status, body = _request(port, "GET", "/healthz")
                if status == 200 and body == {"status": "ok"}:
                    break
            except Exception:
                pass
            time.sleep(0.1)
        else:
            raise RuntimeError("server did not become healthy in time")

        status, body = _request(port, "GET", "/readyz")
        _require(status == 200 and body.get("status") == "ready", f"readyz failed: {status} {body}")
        status, body = _request(port, "GET", "/metrics")
        _require(status == 200 and "rcag_" in body, "metrics endpoint failed")
        status, body = _request(port, "POST", "/v1/knowledge-bases", {})
        _require(status == 401, f"unauthenticated request was not rejected: {status}")
        status, body = _request(
            port, "POST", "/v1/knowledge-bases", {}, token="wrong-" + secrets.token_urlsafe(24)
        )
        _require(status == 401, f"wrong bearer token was not rejected: {status}")

        status, kb = _request(port, "POST", "/v1/knowledge-bases", {}, token=token)
        _require(status == 201 and isinstance(kb.get("id"), str), f"create kb failed: {status} {kb}")
        kb_id = kb["id"]
        status, uploaded = _request(
            port, "POST", f"/v1/knowledge-bases/{kb_id}/documents", {"text": CORPUS}, token=token
        )
        _require(status == 201, f"upload failed: {status} {uploaded}")
        status, indexed = _request(
            port, "POST", f"/v1/knowledge-bases/{kb_id}/index", {}, token=token
        )
        _require(status == 200 and indexed.get("status") == "indexed", f"index failed: {status} {indexed}")
        status, retrieved = _request(
            port, "POST", f"/v1/knowledge-bases/{kb_id}/retrieve", {"query": QUESTION}, token=token
        )
        _require(status == 200 and retrieved.get("results"), f"retrieve failed: {status} {retrieved}")
        _require("Analytical Engine" in json.dumps(retrieved), "retrieved context missing expected fact")
        status, queried = _request(
            port, "POST", f"/v1/knowledge-bases/{kb_id}/query", {"query": QUESTION}, token=token
        )
        _require(status == 200 and queried.get("answer") == EXPECTED, f"query failed: {status} {queried}")
        _require(queried.get("sources"), "query returned no sources")
        _require(FixtureLLM.requests, "LLM endpoint was not called")
        _require(
            any("Analytical Engine" in json.dumps(request) for request in FixtureLLM.requests),
            "LLM request missing retrieved context",
        )
        summary = {
            "healthz": "ok",
            "readyz": "ready",
            "auth_rejection": 401,
            "knowledge_base": kb_id,
            "indexed": indexed.get("status"),
            "retrieved_results": len(retrieved.get("results", [])),
            "answer": queried.get("answer"),
            "sources": len(queried.get("sources", [])),
            "llm_calls": len(FixtureLLM.requests),
            "metrics": "ok",
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_stream.close()
        llm.shutdown()
        llm.server_close()
        thread.join(timeout=3)
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

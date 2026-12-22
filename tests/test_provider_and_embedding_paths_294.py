"""Behavioral validation and transport tests for generation and embedding providers."""
import asyncio
import builtins
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from rcag.core import ComponentError, ConfigurationError
from rcag.stages.embedding.models import (
    OpenAICompatibleEmbedder,
    SentenceTransformerEmbedder,
    TfidfEmbedder,
)
from rcag.stages.generation.providers import (
    ModelConfig,
    ModelProvider,
    OpenAICompatibleGenerator,
    _NoRedirectHandler,
)


class _Server:
    def __init__(self, handler):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _json_handler(status=200, payload=None, raw=None):
    class Handler(BaseHTTPRequestHandler):
        seen = []

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            type(self).seen.append({"path": self.path, "headers": dict(self.headers), "body": body})
            data = raw if raw is not None else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    return Handler


def test_generator_validates_configuration_arguments():
    good = dict(base_url="https://example.org/v1", model="model")
    with pytest.raises(ConfigurationError, match="http:// or https://"):
        OpenAICompatibleGenerator("ftp://example.org", "model")
    with pytest.raises(ConfigurationError, match="model identifier"):
        OpenAICompatibleGenerator("https://example.org", " ")
    for timeout in (0, -1, True, "1"):
        with pytest.raises(ConfigurationError, match="timeout"):
            OpenAICompatibleGenerator(**good, timeout=timeout)
    for max_tokens in (0, True, "5"):
        with pytest.raises(ConfigurationError, match="max_tokens"):
            OpenAICompatibleGenerator(**good, max_tokens=max_tokens)
    for temperature in (-0.1, 2.1, True, "0"):
        with pytest.raises(ConfigurationError, match="temperature"):
            OpenAICompatibleGenerator(**good, temperature=temperature)
    for api_key_env in ("", "   ", 5):
        with pytest.raises(ConfigurationError, match="api_key_env"):
            OpenAICompatibleGenerator(**good, api_key_env=api_key_env)
    with pytest.raises(ConfigurationError, match="allow_private_endpoint"):
        OpenAICompatibleGenerator(**good, allow_private_endpoint="yes")
    for bad_url in ("https://user:pass@example.org", "https://example.org?q=1",
                    "https://example.org#frag", "https://0.0.0.0/v1"):
        with pytest.raises(ConfigurationError):
            OpenAICompatibleGenerator(bad_url, "model")


def test_generator_private_endpoint_guard_and_resolution_errors(monkeypatch):
    with pytest.raises(ConfigurationError, match="Private/local endpoints"):
        OpenAICompatibleGenerator("http://localhost:9000/v1", "model", allow_private_endpoint=False)

    import socket
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [(2, 1, 6, "", ("127.0.0.1", 443))])
    with pytest.raises(ConfigurationError, match="private or non-public"):
        OpenAICompatibleGenerator("https://public.example/v1", "model", allow_private_endpoint=False)

    def failing_resolution(*args, **kwargs):
        raise OSError("dns failure")

    monkeypatch.setattr(socket, "getaddrinfo", failing_resolution)
    with pytest.raises(ConfigurationError, match="could not be resolved"):
        OpenAICompatibleGenerator("https://public.example/v1", "model", allow_private_endpoint=False)

    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [(2, 1, 6, "", ("93.184.216.34", 443))])
    provider = OpenAICompatibleGenerator("https://public.example/v1", "model", allow_private_endpoint=False)
    assert provider.base_url == "https://public.example/v1"


def test_generator_rejects_non_string_inputs_and_blank_prompts():
    provider = OpenAICompatibleGenerator("http://127.0.0.1:9/v1", "model")
    with pytest.raises(ConfigurationError, match="query and context"):
        provider.generate(None, "context")
    with pytest.raises(ConfigurationError, match="query and context"):
        provider.generate("query", 5)
    for prompt in ("", "   ", None):
        with pytest.raises(ConfigurationError, match="non-empty string"):
            provider.generate_prompt(prompt)


def test_generator_chat_success_with_api_key_and_usage(monkeypatch):
    handler = _json_handler(payload={"choices": [{"message": {"content": "  answer  "}}],
                                     "usage": {"total_tokens": 7}})
    monkeypatch.setenv("FIXTURE_LLM_KEY", "secret-token")
    with _Server(handler) as base_url:
        provider = OpenAICompatibleGenerator(base_url + "/chat/completions", "model",
                                             api_key_env="FIXTURE_LLM_KEY", temperature=0.2)
        assert provider.generate("question", "context") == "answer"
        assert provider.last_usage == {"total_tokens": 7}
    request = handler.seen[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer secret-token"
    assert json.loads(request["body"])["model"] == "model"


def test_generator_chat_failure_modes_are_sanitized(monkeypatch):
    monkeypatch.delenv("MISSING_LLM_KEY", raising=False)
    provider = OpenAICompatibleGenerator("http://127.0.0.1:9/v1", "model", api_key_env="MISSING_LLM_KEY")
    with pytest.raises(ConfigurationError, match="MISSING_LLM_KEY"):
        provider.generate_prompt("hello")

    with _Server(_json_handler(status=503, payload={"error": "secret"})) as base_url:
        provider = OpenAICompatibleGenerator(base_url, "model")
        with pytest.raises(ComponentError, match="HTTP 503") as failure:
            provider.generate_prompt("hello")
        assert "secret" not in str(failure.value)

    with _Server(_json_handler(raw=b"\xff\xfe")) as base_url:
        with pytest.raises(ComponentError, match="UnicodeDecodeError"):
            OpenAICompatibleGenerator(base_url, "model").generate_prompt("hello")

    for payload in ({"choices": []}, {"choices": [{"message": {"content": "   "}}]}, []):
        with _Server(_json_handler(payload=payload)) as base_url:
            with pytest.raises(ComponentError, match="schema|empty answer"):
                OpenAICompatibleGenerator(base_url, "model").generate_prompt("hello")


def test_generator_redirect_handler_and_async_wrapper():
    assert _NoRedirectHandler().redirect_request(None, None, 302, "Found", {}, "https://example.org") is None

    class Provider(ModelProvider):
        def generate(self, query, context):
            return f"{query}:{context}"

    assert asyncio.run(Provider().agenerate("q", "c")) == "q:c"
    with pytest.raises(NotImplementedError):
        ModelProvider().generate("q", "c")

    provider = OpenAICompatibleGenerator("http://127.0.0.1:9/v1", "model")
    provider._chat = lambda messages: messages[-1]["content"]
    assert asyncio.run(provider.agenerate("question", "context")) == "Context:\ncontext\n\nQuestion:\nquestion"


def test_model_config_validation_build_and_custom():
    config = ModelConfig.custom("model", "http://127.0.0.1:9/v1")
    assert config.provider == "openai-compatible"
    generator = config.build()
    assert isinstance(generator, OpenAICompatibleGenerator) and generator.model == "model"

    base = dict(provider="openai-compatible", model="model", base_url="http://127.0.0.1:9/v1")
    cases = [
        ({"provider": "other"}, "Unsupported provider"),
        ({"model": " "}, "model identifier"),
        ({"base_url": "ftp://example.org"}, "base_url"),
        ({"base_url": "http://0.0.0.0/v1"}, "base_url"),
        ({"timeout": 0}, "timeout"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"temperature": 2.5}, "temperature"),
        ({"api_key_env": " "}, "api_key_env"),
        ({"allow_private_endpoint": 1}, "allow_private_endpoint"),
    ]
    for overrides, message in cases:
        with pytest.raises(ConfigurationError, match=message):
            ModelConfig(**{**base, **overrides}).validate()


def test_model_config_from_env_requires_explicit_endpoint_and_parses_options():
    with pytest.raises(ConfigurationError, match="RCAG_LLM_BASE_URL"):
        ModelConfig.from_env({})
    with pytest.raises(ConfigurationError, match="RCAG_LLM_MODEL"):
        ModelConfig.from_env({"RCAG_LLM_BASE_URL": "https://example.org/v1"})
    with pytest.raises(ConfigurationError, match="RCAG_LLM_TIMEOUT"):
        ModelConfig.from_env({"RCAG_LLM_BASE_URL": "https://example.org/v1",
                              "RCAG_LLM_MODEL": "m", "RCAG_LLM_TIMEOUT": "fast"})
    with pytest.raises(ConfigurationError, match="RCAG_LLM_MAX_TOKENS"):
        ModelConfig.from_env({"RCAG_LLM_BASE_URL": "https://example.org/v1",
                              "RCAG_LLM_MODEL": "m", "RCAG_LLM_MAX_TOKENS": "many"})
    with pytest.raises(ConfigurationError, match="RCAG_LLM_ALLOW_PRIVATE_ENDPOINT"):
        ModelConfig.from_env({"RCAG_LLM_BASE_URL": "https://example.org/v1",
                              "RCAG_LLM_MODEL": "m", "RCAG_LLM_ALLOW_PRIVATE_ENDPOINT": "sometimes"})
    with pytest.raises(ConfigurationError, match="Private/local endpoints"):
        ModelConfig.from_env({"RCAG_LLM_BASE_URL": "http://localhost:8000/v1",
                              "RCAG_LLM_MODEL": "m",
                              "RCAG_LLM_ALLOW_PRIVATE_ENDPOINT": "false"}).build()

    config = ModelConfig.from_env({
        "RCAG_LLM_BASE_URL": "https://example.org/v1/",
        "RCAG_LLM_MODEL": "prod-model",
        "RCAG_LLM_API_KEY_ENV": "PROVIDER_KEY",
        "RCAG_LLM_TIMEOUT": "12.5",
        "RCAG_LLM_TEMPERATURE": "0.25",
        "RCAG_LLM_MAX_TOKENS": "256",
        "RCAG_LLM_ALLOW_PRIVATE_ENDPOINT": "no",
    })
    assert config.provider == "openai-compatible"
    assert config.model == "prod-model" and config.base_url == "https://example.org/v1/"
    assert config.api_key_env == "PROVIDER_KEY"
    assert config.timeout == 12.5 and config.temperature == 0.25 and config.max_tokens == 256
    assert config.allow_private_endpoint is False
    built = config.build()
    assert isinstance(built, OpenAICompatibleGenerator) and built.model == "prod-model"


def test_tfidf_embedder_validation_and_artifact_roundtrip(tmp_path):
    with pytest.raises(ValueError, match="max_features"):
        TfidfEmbedder(0)
    embedder = TfidfEmbedder(10)
    with pytest.raises(ComponentError, match="not fitted"):
        embedder.embed("alpha")
    for empty in ([], ["   "]):
        with pytest.raises(ComponentError, match="no tokens"):
            TfidfEmbedder(10).fit(empty)
    fitted = TfidfEmbedder(10).fit(["alpha beta", "alpha"])
    assert fitted.embed("unknown") == [0.0] * len(fitted.vocabulary)
    path = tmp_path / "embedder.json"
    fitted.save(path)
    loaded = TfidfEmbedder.load(path)
    assert loaded.embed_batch(["alpha beta"]) == fitted.embed_batch(["alpha beta"])

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"version": 2, "max_features": 10, "vocabulary": {}, "idf": []}), encoding="utf-8")
    with pytest.raises(ComponentError, match="Invalid or incompatible"):
        TfidfEmbedder.load(bad)
    bad.write_text(json.dumps({"version": 1, "max_features": 10, "vocabulary": {"a": 0}, "idf": []}),
                   encoding="utf-8")
    with pytest.raises(ComponentError, match="Invalid or incompatible"):
        TfidfEmbedder.load(bad)


def test_sentence_transformer_embedder_uses_injected_model_and_validates(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="model_name"):
        SentenceTransformerEmbedder(" ")

    real_import = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("simulated missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(ComponentError, match="sentence-transformers"):
        SentenceTransformerEmbedder("offline-model")
    monkeypatch.setattr(builtins, "__import__", real_import)

    class FakeModel:
        def __init__(self, name, device):
            self.name, self.device = name, device
            self.calls = []

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, texts, **kwargs):
            self.calls.append((texts, kwargs))
            return [SimpleNamespace(tolist=lambda: [1.0, 0.0]) for _ in texts]

    fake_module = SimpleNamespace(SentenceTransformer=FakeModel)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    embedder = SentenceTransformerEmbedder("offline-model", device="cpu")
    assert embedder.dimension == 2 and embedder.model.name == "offline-model"
    assert embedder.fit(["alpha"]) is embedder
    with pytest.raises(ComponentError, match="no non-empty text"):
        embedder.fit(["  "])
    assert embedder.embed("alpha") == [1.0, 0.0]
    assert embedder.embed_batch([]) == []
    assert embedder.embed_batch(["alpha", "beta"]) == [[1.0, 0.0], [1.0, 0.0]]
    path = tmp_path / "st.json"
    embedder.save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["provider"] == "sentence-transformers"

    class InvalidDimensionModel(FakeModel):
        def get_sentence_embedding_dimension(self):
            return 0

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=InvalidDimensionModel))
    with pytest.raises(ComponentError, match="invalid dimension"):
        SentenceTransformerEmbedder("offline-model")

    class FailingModel:
        def __init__(self, name, device):
            raise RuntimeError("private path /secret/embedder")

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=FailingModel))
    with pytest.raises(ComponentError, match="Failed to load sentence-transformers model 'offline-model': RuntimeError") as failure:
        SentenceTransformerEmbedder("offline-model")
    assert "private path" not in str(failure.value)
    with pytest.raises(ValueError, match="device"):
        SentenceTransformerEmbedder("offline-model", device=" ")


def test_openai_embedder_validates_configuration_and_inputs(monkeypatch):
    good = dict(base_url="http://127.0.0.1:9/v1", model="model")
    with pytest.raises(ValueError, match="string HTTP"):
        OpenAICompatibleEmbedder(123, "model")
    for url in ("ftp://example.org", "http://0.0.0.0/v1", "https://u:p@example.org", "https://example.org?q=1"):
        with pytest.raises(ValueError, match="valid HTTP"):
            OpenAICompatibleEmbedder(url, "model")
    for kwargs in ({"model": " "}, {"timeout": 0}, {"timeout": True}, {"batch_size": 0}, {"batch_size": True}):
        with pytest.raises(ValueError, match="model, positive timeout"):
            OpenAICompatibleEmbedder(**{**good, **kwargs})
    for api_key_env in ("", "  ", 5):
        with pytest.raises(ValueError, match="api_key_env"):
            OpenAICompatibleEmbedder(**good, api_key_env=api_key_env)

    embedder = OpenAICompatibleEmbedder(**good)
    with pytest.raises(ComponentError, match="empty corpus"):
        embedder.fit(["  "])
    assert embedder.fit(["alpha"]) is embedder
    assert embedder.embed_batch([]) == []
    with pytest.raises(ComponentError, match="all be strings"):
        embedder.embed_batch(["alpha", 5])
    monkeypatch.delenv("MISSING_EMBED_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="MISSING_EMBED_KEY"):
        OpenAICompatibleEmbedder(**good, api_key_env="MISSING_EMBED_KEY").embed_batch(["alpha"])


def test_openai_embedder_success_batching_usage_and_dimension_change(monkeypatch):
    state = {"calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            state["calls"] += 1
            dimension = 3 if state["calls"] == 3 else 2
            data = [{"index": index, "embedding": [1.0] * dimension}
                    for index in range(len(payload["input"]))]
            body = json.dumps({"data": list(reversed(data)), "usage": {"prompt_tokens": len(payload["input"])}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    monkeypatch.setenv("FIXTURE_EMBED_KEY", "embed-token")
    with _Server(Handler) as base_url:
        embedder = OpenAICompatibleEmbedder(base_url + "/embeddings", "model",
                                            api_key_env="FIXTURE_EMBED_KEY", batch_size=2)
        vectors = embedder.embed_batch(["a", "b"])
        assert vectors == [[1.0, 1.0], [1.0, 1.0]]
        assert embedder.dimension == 2 and embedder.last_usage == [{"prompt_tokens": 2}]
        assert embedder.embed("single") == [1.0, 1.0]
        assert embedder.dimension == 2
        with pytest.raises(ComponentError, match="dimension changed"):
            embedder.embed_batch(["a"])


def test_openai_embedder_response_failures_are_sanitized():
    with _Server(_json_handler(status=502, payload={"error": "leak"})) as base_url:
        with pytest.raises(ComponentError, match="HTTP 502") as failure:
            OpenAICompatibleEmbedder(base_url, "model").embed_batch(["a"])
        assert "leak" not in str(failure.value)

    with _Server(_json_handler(raw=b"\xff\xfe")) as base_url:
        with pytest.raises(ComponentError, match="UnicodeDecodeError"):
            OpenAICompatibleEmbedder(base_url, "model").embed_batch(["a"])

    for payload in ({"data": [{"bad": 1}]},
                    {"data": [{"index": 0, "embedding": []}]},
                    {"data": [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [1.0, 2.0]}]},
                    {"data": [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [2.0]}]}):
        with _Server(_json_handler(payload=payload)) as base_url:
            with pytest.raises(ComponentError, match="invalid response schema|invalid count"):
                OpenAICompatibleEmbedder(base_url, "model").embed_batch(["a"])

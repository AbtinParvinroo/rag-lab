import json
import math
import re
from collections import Counter
from pathlib import Path
from rcag.core import ComponentError

_MAX_PROVIDER_RESPONSE_BYTES = 16 * 1024 * 1024

class TfidfEmbedder:
    """Deterministic corpus-fitted TF-IDF embeddings; no model download required."""
    def __init__(self, max_features: int = 20000):
        if max_features < 1:
            raise ValueError("max_features must be positive.")
        self.max_features = max_features
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []
        self.fitted = False

    @staticmethod
    def _tokens(text: str):
        from rcag.stages.retrieval.textnorm import tokenize
        return tokenize(text)

    def fit(self, texts):
        documents = [self._tokens(text) for text in texts]
        if not documents or not any(documents):
            raise ComponentError("Cannot fit embeddings: corpus contains no tokens.")
        frequencies = Counter(token for tokens in documents for token in set(tokens))
        selected = sorted(frequencies, key=lambda token: (-frequencies[token], token))[:self.max_features]
        self.vocabulary = {token: index for index, token in enumerate(selected)}
        total_docs = len(documents)
        self.idf = [0.0] * len(selected)
        for token, index in self.vocabulary.items():
            df = frequencies[token]
            self.idf[index] = math.log((1 + total_docs) / (1 + df)) + 1.0
        self.fitted = True
        return self

    def embed(self, text: str):
        if not self.fitted:
            raise ComponentError("Embedder is not fitted. Call fit() before embedding.")
        counts = Counter(token for token in self._tokens(text) if token in self.vocabulary)
        vector = [0.0] * len(self.vocabulary)
        for token, count in counts.items():
            index = self.vocabulary[token]
            vector[index] = (1 + math.log(count)) * self.idf[index]
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_batch(self, texts):
        return [self.embed(text) for text in texts]

    def save(self, path):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"version": 1, "max_features": self.max_features, "vocabulary": self.vocabulary, "idf": self.idf}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != 1 or len(data["vocabulary"]) != len(data["idf"]):
            raise ComponentError("Invalid or incompatible embedder artifact.")
        result = cls(data["max_features"])
        result.vocabulary = {str(k): int(v) for k, v in data["vocabulary"].items()}
        result.idf = [float(v) for v in data["idf"]]
        result.fitted = True
        return result

class SentenceTransformerEmbedder:
    """Optional neural embedding provider backed by sentence-transformers."""
    def __init__(self, model_name: str, device: str = "cpu"):
        if not model_name or not model_name.strip():
            raise ValueError("model_name is required.")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string.")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ComponentError("SentenceTransformerEmbedder requires the 'sentence-transformers' extra.") from exc
        self.model_name = model_name
        try:
            self.model = SentenceTransformer(model_name, device=device)
            self.dimension = int(self.model.get_sentence_embedding_dimension())
        except Exception as exc:
            raise ComponentError(f"Failed to load sentence-transformers model '{model_name}': {type(exc).__name__}.") from exc
        if self.dimension < 1:
            raise ComponentError("Embedding model returned an invalid dimension.")

    def fit(self, texts):
        if not any(str(text).strip() for text in texts):
            raise ComponentError("Cannot fit embeddings: corpus contains no non-empty text.")
        return self

    def embed(self, text: str):
        return [float(value) for value in self.model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()]

    def embed_batch(self, texts):
        if not texts:
            return []
        vectors = self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return [[float(value) for value in vector.tolist()] for vector in vectors]

    def save(self, path):
        # Model artifacts are managed by the model provider/cache; save only a reference.
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"version": 1, "provider": "sentence-transformers", "model_name": self.model_name, "dimension": self.dimension}), encoding="utf-8")

class _NoRedirectHandler(__import__("urllib.request", fromlist=["HTTPRedirectHandler"]).HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


class OpenAICompatibleEmbedder:
    """Remote embeddings via the OpenAI-compatible /embeddings protocol.

    Batches are sent sequentially with a bounded maximum input count. No automatic
    retries are performed; provider-specific retry semantics remain explicit.
    """
    capabilities = frozenset({"embedding", "batch", "remote_endpoint", "usage_when_reported"})

    def __init__(self, base_url: str, model: str, api_key_env: str | None = None, timeout: float = 30.0, batch_size: int = 64):
        from urllib.parse import urlsplit
        if not isinstance(base_url, str):
            raise ValueError("base_url must be a string HTTP(S) endpoint.")
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.hostname == "0.0.0.0":
            raise ValueError("base_url must be a valid HTTP(S) endpoint without credentials, query, or fragment.")
        if not isinstance(model, str) or not model.strip() or not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0 or not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("model, positive timeout, and positive integer batch_size are required.")
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env.strip()):
            raise ValueError("api_key_env must be a non-empty environment variable name or null.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = float(timeout)
        self.batch_size = int(batch_size)
        self.dimension = None
        self.last_usage = None

    def fit(self, texts):
        if not any(isinstance(text, str) and text.strip() for text in texts):
            raise ComponentError("Cannot embed an empty corpus.")
        return self

    def embed_batch(self, texts):
        self.last_usage = None
        if not texts:
            return []
        if not all(isinstance(text, str) for text in texts):
            raise ComponentError("Embedding inputs must all be strings.")
        all_vectors = []
        expected_dimension = self.dimension
        usages = []
        for offset in range(0, len(texts), self.batch_size):
            vectors, usage = self._request_batch(texts[offset:offset + self.batch_size])
            dimension = len(vectors[0])
            if expected_dimension is not None and dimension != expected_dimension:
                raise ComponentError(f"Embedding model dimension changed from {expected_dimension} to {dimension}.")
            expected_dimension = dimension
            all_vectors.extend(vectors)
            if usage is not None:
                usages.append(usage)
        self.dimension = expected_dimension
        self.last_usage = usages if usages else None
        return all_vectors

    def _request_batch(self, texts):
        import os
        import json
        import urllib.request
        import urllib.error
        from rcag.core import ConfigurationError
        api_key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if self.api_key_env and not api_key:
            raise ConfigurationError(f"Required API key environment variable '{self.api_key_env}' is not set.")
        endpoint = self.base_url if self.base_url.endswith("/embeddings") else self.base_url + "/embeddings"
        body = json.dumps({"model": self.model, "input": list(texts)}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            opener = urllib.request.build_opener(_NoRedirectHandler())
            with opener.open(request, timeout=self.timeout) as response:
                raw = response.read(_MAX_PROVIDER_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            raise ComponentError(f"Embedding endpoint returned HTTP {exc.code}; response body omitted.") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ComponentError(f"Embedding request failed: {type(exc).__name__}") from exc
        if len(raw) > _MAX_PROVIDER_RESPONSE_BYTES:
            raise ComponentError("Embedding endpoint response exceeded the maximum allowed size.")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ComponentError(f"Embedding request failed: {type(exc).__name__}") from exc
        try:
            data = sorted(payload["data"], key=lambda item: item["index"])
            vectors = [[float(value) for value in item["embedding"]] for item in data]
            usage = payload.get("usage")
        except (KeyError, TypeError, ValueError) as exc:
            raise ComponentError("Embedding endpoint returned an invalid response schema.") from exc
        if len(vectors) != len(texts) or not vectors or len({len(vector) for vector in vectors}) != 1 or not vectors[0] or not all(math.isfinite(value) for vector in vectors for value in vector):
            raise ComponentError("Embedding endpoint returned invalid count, dimensions, or non-finite values.")
        return vectors, usage

    def embed(self, text):
        return self.embed_batch([text])[0]


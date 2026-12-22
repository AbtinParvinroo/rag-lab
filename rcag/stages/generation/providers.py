import json
import os
import ipaddress
import socket
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from rcag.core import ComponentError, ConfigurationError

_MAX_PROVIDER_RESPONSE_BYTES = 16 * 1024 * 1024

class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None

class OpenAICompatibleGenerator:
    def __init__(self, base_url: str, model: str, api_key_env: str | None = None, timeout: float = 60.0, temperature: float = 0.0, max_tokens: int = 512, system_prompt: str = "Answer using only the supplied context. If the context does not contain the answer, say you do not know.", allow_private_endpoint: bool = True):
        if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
            raise ConfigurationError("LLM base_url must use http:// or https://.")
        if not isinstance(model, str) or not model.strip():
            raise ConfigurationError("A non-empty model identifier is required.")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise ConfigurationError("LLM timeout must be positive.")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise ConfigurationError("max_tokens must be a positive integer.")
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not 0 <= temperature <= 2:
            raise ConfigurationError("temperature must be between 0 and 2.")
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env.strip()):
            raise ConfigurationError("api_key_env must be a non-empty environment variable name or null.")
        if not isinstance(allow_private_endpoint, bool):
            raise ConfigurationError("allow_private_endpoint must be a boolean.")
        parsed_url = urlsplit(base_url)
        host = (parsed_url.hostname or "").lower()
        if not host or parsed_url.username or parsed_url.password or parsed_url.query or parsed_url.fragment:
            raise ConfigurationError("LLM endpoint URL must have a host and must not contain credentials, query parameters, or fragments.")
        if host == "0.0.0.0":
            raise ConfigurationError("LLM endpoint must not use the unspecified 0.0.0.0 address.")
        if not allow_private_endpoint:
            if host == "localhost":
                raise ConfigurationError("Private/local endpoints are disabled by configuration.")
            try:
                resolved_addresses = {item[4][0] for item in socket.getaddrinfo(host, parsed_url.port or (443 if parsed_url.scheme == "https" else 80), type=socket.SOCK_STREAM)}
            except OSError as exc:
                raise ConfigurationError("LLM endpoint hostname could not be resolved.") from exc
            for address in resolved_addresses:
                parsed_address = ipaddress.ip_address(address)
                if parsed_address.is_private or parsed_address.is_loopback or parsed_address.is_link_local or parsed_address.is_reserved or parsed_address.is_multicast or parsed_address.is_unspecified:
                    raise ConfigurationError("LLM endpoint resolves to a private or non-public address, which is disabled by configuration.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.last_usage = None

    def generate(self, query: str, context: str):
        if not isinstance(query, str) or not isinstance(context, str):
            raise ConfigurationError("Generator query and context must be strings")
        return self._chat([{"role": "system", "content": self.system_prompt},
                           {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{query}"}])

    def generate_prompt(self, prompt: str) -> str:
        """Call the same secured provider transport with an already assembled prompt."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ConfigurationError("Prompt must be a non-empty string")
        return self._chat([{"role": "system", "content": self.system_prompt},
                           {"role": "user", "content": prompt}])

    def _chat(self, messages: list[dict[str, str]]) -> str:
        self.last_usage = None
        api_key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if self.api_key_env and not api_key:
            raise ConfigurationError(f"Required API key environment variable '{self.api_key_env}' is not set.")
        endpoint = self.base_url if self.base_url.endswith("/chat/completions") else self.base_url + "/chat/completions"
        body = json.dumps({"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            opener = urllib.request.build_opener(_NoRedirectHandler())
            with opener.open(request, timeout=self.timeout) as response:
                raw = response.read(_MAX_PROVIDER_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            raise ComponentError(f"LLM endpoint returned HTTP {exc.code}. Response body omitted to avoid leaking provider data.") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ComponentError(f"LLM request failed: {type(exc).__name__}") from exc
        if len(raw) > _MAX_PROVIDER_RESPONSE_BYTES:
            raise ComponentError("LLM endpoint response exceeded the maximum allowed size.")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ComponentError(f"LLM request failed: {type(exc).__name__}") from exc
        self.last_usage = payload.get("usage") if isinstance(payload, dict) else None
        try:
            answer = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ComponentError("LLM endpoint response does not match the OpenAI chat-completions schema.") from exc
        if not isinstance(answer, str) or not answer.strip():
            raise ComponentError("LLM endpoint returned an empty answer.")
        return answer.strip()

    async def agenerate(self, query: str, context: str):
        return await asyncio.to_thread(self.generate, query, context)

from dataclasses import dataclass
import asyncio

@dataclass(frozen=True)
class ModelConfig:
    """Validated, provider-neutral configuration for a model endpoint."""
    provider: str
    model: str
    base_url: str
    api_key_env: str | None = None
    timeout: float = 60.0
    temperature: float = 0.0
    max_tokens: int = 512
    system_prompt: str = "Answer using only the supplied context. If the context does not contain the answer, say you do not know."
    allow_private_endpoint: bool = True

    def validate(self):
        from urllib.parse import urlsplit
        if self.provider != "openai-compatible":
            raise ConfigurationError(f"Unsupported provider protocol '{self.provider}'.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ConfigurationError("A non-empty model identifier is required.")
        parsed = urlsplit(self.base_url) if isinstance(self.base_url, str) else None
        if parsed is None or parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.hostname == "0.0.0.0":
            raise ConfigurationError("base_url must be a valid HTTP(S) endpoint without credentials, query, or fragment.")
        if not isinstance(self.timeout, (int, float)) or isinstance(self.timeout, bool) or self.timeout <= 0:
            raise ConfigurationError("timeout must be positive.")
        if not isinstance(self.max_tokens, int) or isinstance(self.max_tokens, bool) or self.max_tokens < 1:
            raise ConfigurationError("max_tokens must be a positive integer.")
        if not isinstance(self.temperature, (int, float)) or isinstance(self.temperature, bool) or not 0.0 <= self.temperature <= 2.0:
            raise ConfigurationError("temperature must be between 0 and 2.")
        if self.api_key_env is not None and (not isinstance(self.api_key_env, str) or not self.api_key_env.strip()):
            raise ConfigurationError("api_key_env must be a non-empty environment variable name or null.")
        if not isinstance(self.allow_private_endpoint, bool):
            raise ConfigurationError("allow_private_endpoint must be a boolean.")
        return self

    def build(self):
        self.validate()
        return OpenAICompatibleGenerator(self.base_url, self.model, self.api_key_env, self.timeout, self.temperature, self.max_tokens, self.system_prompt, self.allow_private_endpoint)

    @classmethod
    def custom(cls, model: str, base_url: str, api_key_env: str | None = None, **kwargs):
        return cls(provider="openai-compatible", model=model, base_url=base_url, api_key_env=api_key_env, **kwargs).validate()

    @classmethod
    def from_env(cls, environ=None):
        """Build a validated endpoint configuration from RCAG_LLM_* environment variables.

        RCAG_LLM_BASE_URL and RCAG_LLM_MODEL are required so production deployments
        never silently fall back to loopback development defaults.
        """
        source = os.environ if environ is None else environ
        base_url = (source.get("RCAG_LLM_BASE_URL") or "").strip()
        model = (source.get("RCAG_LLM_MODEL") or "").strip()
        if not base_url:
            raise ConfigurationError("RCAG_LLM_BASE_URL is required for environment-based model configuration.")
        if not model:
            raise ConfigurationError("RCAG_LLM_MODEL is required for environment-based model configuration.")
        provider = (source.get("RCAG_LLM_PROVIDER") or "openai-compatible").strip()
        api_key_env = (source.get("RCAG_LLM_API_KEY_ENV") or "").strip() or None
        def number(name, default, cast):
            raw = source.get(name)
            if raw is None or not str(raw).strip():
                return default
            try:
                return cast(str(raw).strip())
            except ValueError as exc:
                raise ConfigurationError(f"{name} must be a valid {cast.__name__}.") from exc
        timeout = number("RCAG_LLM_TIMEOUT", 60.0, float)
        temperature = number("RCAG_LLM_TEMPERATURE", 0.0, float)
        max_tokens = number("RCAG_LLM_MAX_TOKENS", 512, int)
        raw_private = str(source.get("RCAG_LLM_ALLOW_PRIVATE_ENDPOINT", "true")).strip().lower()
        if raw_private in {"1", "true", "yes", "on"}:
            allow_private = True
        elif raw_private in {"0", "false", "no", "off"}:
            allow_private = False
        else:
            raise ConfigurationError("RCAG_LLM_ALLOW_PRIVATE_ENDPOINT must be a boolean value.")
        return cls(provider=provider, model=model, base_url=base_url, api_key_env=api_key_env,
                   timeout=timeout, temperature=temperature, max_tokens=max_tokens,
                   allow_private_endpoint=allow_private).validate()

class ModelProvider:
    """Contract for provider adapters; custom providers implement generate()."""
    capabilities = frozenset({"generation"})

    def generate(self, query: str, context: str) -> str:
        raise NotImplementedError

    async def agenerate(self, query: str, context: str) -> str:
        return await asyncio.to_thread(self.generate, query, context)

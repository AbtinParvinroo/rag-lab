"""Conservative local managed-RAG HTTP API with tenant-bound storage.

Security boundary: authenticates a configured bearer key before every data
operation (/healthz, /readyz, and /metrics are unauthenticated operational
probes), server chooses all paths and RAG configurations, and no user-provided
Python, filesystem path, backend URL or YAML is ever executed. For an exposed
deployment put TLS and request limits in front of this HTTP/1.1 service; no
distributed job queue or process-global rate limiter is implied by this module.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import socket
import threading
import time
from collections import deque
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType
from urllib.parse import urlsplit

from .core import ConfigurationError, RCAGError
from .observability import ExecutionLogger
from .observability_metrics import MetricsRegistry, ObservabilityHub
from .pipeline import RAGConfig, RAGPipeline

_ID = re.compile(r"^[a-f0-9]{32}$")
_MAX_REQUEST = 512 * 1024


class APIProblem(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status, self.code = status, code


@dataclass(frozen=True)
class ManagedSettings:
    root: Path
    tokens: dict[str, str] = field(repr=False)  # bearer token -> opaque tenant ID; never show secrets in repr
    llm_base_url: str = "http://127.0.0.1:8000/v1"
    llm_model: str = "local-model"
    llm_api_key_env: str | None = None
    grounding_mode: str = 'exact_quotes'
    grounding_policy: str = 'report'
    max_documents_per_kb: int = 100
    max_document_chars: int = 100_000
    max_knowledge_bases_per_tenant: int = 50
    requests_per_minute: int = 120
    environment: str = "development"

    def __post_init__(self):
        if self.environment not in {"development", "production"}:
            raise ConfigurationError("environment must be 'development' or 'production'")
        minimum_token_length = 32 if self.environment == "production" else 24
        if not self.tokens or any(not isinstance(k, str) or len(k) < minimum_token_length or not isinstance(v, str)
                                  or not _ID.fullmatch(v) for k, v in self.tokens.items()):
            raise ConfigurationError(
                f"Configure {minimum_token_length}+ character bearer keys and UUID-hex tenant IDs"
                + (" in production mode" if self.environment == "production" else ""))
        limits = (self.max_documents_per_kb, self.max_document_chars,
                  self.max_knowledge_bases_per_tenant, self.requests_per_minute)
        if any(type(v) is not int or v <= 0 for v in limits):
            raise ConfigurationError("Managed resource limits must be positive integers")
        if (self.max_documents_per_kb > 100_000 or self.max_document_chars > 100_000_000 or
                self.max_knowledge_bases_per_tenant > 1_000_000 or self.requests_per_minute > 1_000_000):
            raise ConfigurationError("Managed resource limits exceed the supported safety bounds")
        if len(self.tokens) > 10_000:
            raise ConfigurationError("At most 10000 managed bearer tokens may be configured")
        root = Path(self.root).expanduser()
        if root.is_symlink():
            raise ConfigurationError("Managed data root must not be a symbolic link")
        if root.exists() and not root.is_dir():
            raise ConfigurationError("Managed data root must be a directory")
        # Frozen settings must not expose a mutable secret-to-tenant map after validation.
        object.__setattr__(self, "tokens", MappingProxyType(dict(self.tokens)))


class ManagedRAGService:
    """Single-process authenticated tenant-bound storage and index lifecycle."""
    def __init__(self, settings: ManagedSettings, *, generator_factory=None, logger=None):
        self.settings = settings
        requested_root = Path(settings.root).expanduser()
        if requested_root.is_symlink():
            raise ConfigurationError("Managed data root must not be a symbolic link")
        requested_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if requested_root.is_symlink() or not requested_root.is_dir():
            raise ConfigurationError("Managed data root must be a regular directory")
        self.root = requested_root.resolve(strict=True)
        if os.name != "nt":
            try:
                os.chmod(self.root, 0o700)
            except OSError as exc:
                raise ConfigurationError("Managed data root permissions could not be restricted") from exc
        self._guard = threading.RLock()
        self._kb_locks: dict[tuple[str, str], threading.RLock] = {}
        self._requests: dict[str, deque] = {}
        # Factories are trusted server-side objects, never user-supplied URLs/code.
        self._generator_factory = generator_factory
        self.metrics = MetricsRegistry(namespace="rcag")
        self.logger = ObservabilityHub(logger or ExecutionLogger(self.root / 'executions.jsonl'), self.metrics)
        self.started_at = time.time()
        # Record model identity once per process so /metrics can attribute every
        # measurement to the exact generation and embedding models behind it.
        from . import __version__ as runtime_version
        from .model_manifest import ModelManifest
        self.logger.record_model(ModelManifest(
            provider=os.environ.get('RCAG_LLM_PROVIDER', 'openai-compatible'),
            model_id=self.settings.llm_model,
            model_digest=os.environ.get('RCAG_LLM_MODEL_DIGEST', 'unversioned'),
            embedding_provider='local',
            embedding_model=os.environ.get('RCAG_EMBEDDING_MODEL', 'tfidf'),
            embedding_digest=os.environ.get('RCAG_EMBEDDING_DIGEST', 'unversioned'),
            runtime_version=runtime_version,
        ))

    def authenticate(self, header: str | None) -> str:
        if not header or not header.startswith('Bearer '):
            raise APIProblem(401, 'unauthorized')
        token = header[7:]
        # Compare each configured key in constant time. Do not log or reflect keys.
        matched = None
        for secret, tenant in self.settings.tokens.items():
            if hmac.compare_digest(token, secret):
                matched = tenant
        if matched is None:
            raise APIProblem(401, 'unauthorized')
        return matched

    def throttle(self, tenant: str) -> None:
        """Process-local rolling quota; multi-worker gateways require shared limiter."""
        now = time.monotonic()
        with self._guard:
            hits = self._requests.setdefault(tenant, deque())
            while hits and hits[0] < now - 60:
                hits.popleft()
            if len(hits) >= self.settings.requests_per_minute:
                raise APIProblem(429, 'rate_limit_exceeded')
            hits.append(now)

    def _tenant_dir(self, tenant: str, *, create: bool = False) -> Path:
        if not isinstance(tenant, str) or not _ID.fullmatch(tenant):
            raise APIProblem(401, 'unauthorized')
        home = self.root / tenant
        # Reject symlinks at every tenant boundary before following a path.
        if home.is_symlink():
            raise APIProblem(409, 'unsafe_storage')
        if not home.exists():
            if not create:
                raise APIProblem(404, 'not_found')
            try:
                home.mkdir(mode=0o700)
            except FileExistsError:
                pass
        if home.is_symlink() or not home.is_dir():
            raise APIProblem(409, 'unsafe_storage')
        resolved = home.resolve(strict=True)
        if resolved.parent != self.root:
            raise APIProblem(409, 'unsafe_storage')
        if os.name != "nt":
            try:
                os.chmod(home, 0o700)
            except OSError as exc:
                raise APIProblem(500, 'storage_permissions') from exc
        return home

    def _kb_dir(self, tenant: str, kb: str) -> Path:
        if not isinstance(kb, str) or not _ID.fullmatch(kb):
            raise APIProblem(404, 'not_found')
        home = self._tenant_dir(tenant)
        target = home / kb
        if target.is_symlink() or not target.is_dir():
            raise APIProblem(404, 'not_found')
        if target.resolve(strict=True).parent != home.resolve(strict=True):
            raise APIProblem(409, 'unsafe_storage')
        if os.name != "nt":
            try:
                os.chmod(target, 0o700)
            except OSError as exc:
                raise APIProblem(500, 'storage_permissions') from exc
        return target

    @staticmethod
    def _assert_regular_or_missing(path: Path) -> None:
        if path.is_symlink():
            raise APIProblem(409, 'unsafe_storage')
        if path.exists() and not path.is_file():
            raise APIProblem(409, 'unsafe_storage')

    @staticmethod
    def _assert_directory_or_missing(path: Path, expected_parent: Path) -> None:
        if path.is_symlink():
            raise APIProblem(409, 'unsafe_storage')
        if path.exists():
            if not path.is_dir() or path.resolve(strict=True).parent != expected_parent.resolve(strict=True):
                raise APIProblem(409, 'unsafe_storage')

    def _validate_documents_directory(self, base: Path) -> Path:
        docs = base / 'documents'
        if docs.is_symlink() or not docs.is_dir() or docs.resolve(strict=True).parent != base.resolve(strict=True):
            raise APIProblem(409, 'unsafe_storage')
        if os.name != "nt":
            try:
                os.chmod(docs, 0o700)
            except OSError as exc:
                raise APIProblem(500, 'storage_permissions') from exc
        for entry in docs.iterdir():
            if entry.is_symlink() or not entry.is_file() or entry.suffix.lower() != '.txt':
                raise APIProblem(409, 'unsafe_storage')
            if entry.resolve(strict=True).parent != docs.resolve(strict=True):
                raise APIProblem(409, 'unsafe_storage')
            if os.name != "nt":
                try:
                    os.chmod(entry, 0o600)
                except OSError as exc:
                    raise APIProblem(500, 'storage_permissions') from exc
        return docs

    def _get_lock(self, tenant: str, kb: str):
        with self._guard:
            return self._kb_locks.setdefault((tenant, kb), threading.RLock())

    def create_kb(self, tenant: str) -> dict:
        with self._guard:
            home = self._tenant_dir(tenant, create=True)
            if sum(x.is_dir() and not x.is_symlink() for x in home.iterdir()) >= self.settings.max_knowledge_bases_per_tenant:
                raise APIProblem(429, 'knowledge_base_limit')
            kb = uuid.uuid4().hex
            base = home / kb
            base.mkdir(mode=0o700)
            if base.is_symlink() or base.resolve(strict=True).parent != home.resolve(strict=True):
                raise APIProblem(409, 'unsafe_storage')
            documents = base / 'documents'
            documents.mkdir(mode=0o700)
            if documents.is_symlink() or documents.resolve(strict=True).parent != base.resolve(strict=True):
                raise APIProblem(409, 'unsafe_storage')
            if os.name != "nt":
                os.chmod(base, 0o700)
                os.chmod(documents, 0o700)
        return {'id': kb, 'status': 'created'}

    def upload_document(self, tenant: str, kb: str, text: str) -> dict:
        if not isinstance(text, str) or not text.strip() or len(text) > self.settings.max_document_chars or '\x00' in text:
            raise APIProblem(422, 'invalid_document')
        with self._get_lock(tenant, kb):
            base = self._kb_dir(tenant, kb)
            docs = self._validate_documents_directory(base)
            if len(list(docs.glob('*.txt'))) >= self.settings.max_documents_per_kb:
                raise APIProblem(429, 'document_limit')
            doc_id = uuid.uuid4().hex
            path = docs / (doc_id + '.txt')
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            descriptor = os.open(path, flags, 0o600)
            try:
                with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
                    file.write(text)
            except BaseException:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            return {'id': doc_id, 'characters': len(text)}

    def _config(self, base: Path) -> RAGConfig:
        return RAGConfig(retrieval_mode='hybrid',
                         database_path=str(base / 'index.sqlite3'),
                         embedder_path=str(base / 'tfidf.json'),
                         llm_base_url=self.settings.llm_base_url,
                         llm_model=self.settings.llm_model,
                         llm_api_key_env=self.settings.llm_api_key_env,
                         grounding_mode=self.settings.grounding_mode,
                         grounding_policy=self.settings.grounding_policy)

    def _pipeline(self, tenant: str, base: Path) -> RAGPipeline:
        if base.is_symlink() or not base.is_dir() or not base.resolve(strict=True).is_relative_to(self.root):
            raise APIProblem(409, 'unsafe_storage')
        for name in ('index.sqlite3', 'index.sqlite3.manifest.json',
                     'index.sqlite3.manifest.json.lock', 'index.sqlite3-wal',
                     'index.sqlite3-shm', 'index.sqlite3-journal', 'tfidf.json'):
            self._assert_regular_or_missing(base / name)
        self._assert_directory_or_missing(base / 'index.sqlite3.generations', base)
        config = self._config(base)
        generator = self._generator_factory() if self._generator_factory else None
        return RAGPipeline(config, generator=generator, logger=self.logger, user_id=tenant)

    def index(self, tenant: str, kb: str) -> dict:
        with self._get_lock(tenant, kb):
            base = self._kb_dir(tenant, kb)
            docs = self._validate_documents_directory(base)
            if not any(docs.glob('*.txt')):
                raise APIProblem(409, 'empty_knowledge_base')
            with self._pipeline(tenant, base) as rag:
                result = rag.index(base / 'documents')
            # Existing index() returns a mapping; avoid leaking storage paths.
            return {'status': 'indexed', 'knowledge_base_id': kb,
                    'statistics': {k: v for k, v in result.items() if k in
                                   {'documents', 'chunks', 'vector_dimension', 'generation_id'}}} if isinstance(result, dict) else {'status': 'indexed', 'knowledge_base_id': kb}

    def _with_index(self, tenant, kb, operation):
        with self._get_lock(tenant, kb):
            base = self._kb_dir(tenant, kb)
            with self._pipeline(tenant, base) as rag:
                try:
                    rag.load_index()
                except (ConfigurationError, OSError) as exc:
                    raise APIProblem(409, 'index_not_ready') from exc
                return operation(rag)

    @staticmethod
    def _sources(items):
        return [{'doc_id': v.doc_id, 'chunk_id': v.chunk_id,
                 'source': Path(v.source).name, 'score': v.score, 'text': v.text}
                for v in items]

    def retrieve(self, tenant: str, kb: str, query: str) -> dict:
        self._validate_query(query)
        return self._with_index(tenant, kb, lambda rag: {'results': self._sources(rag.retrieve(query))})

    def query(self, tenant: str, kb: str, query: str) -> dict:
        self._validate_query(query)
        def run(rag):
            result = rag.invoke(query)
            return {'answer': result.answer, 'sources': [
                {**item, 'source': Path(item['source']).name} for item in result.sources],
                'trace_id': result.diagnostics.get('correlation_id'),
                    'grounding': result.diagnostics.get('grounding')}
        return self._with_index(tenant, kb, run)

    @staticmethod
    def _validate_query(query):
        if not isinstance(query, str) or not query.strip() or len(query) > 4096 or '\x00' in query:
            raise APIProblem(422, 'invalid_query')


def make_handler(service: ManagedRAGService):
    class Handler(BaseHTTPRequestHandler):
        server_version = 'RCAG/2'
        sys_version = ''

        def log_message(self, format, *args):
            # Avoid URL/query/body log leakage through standard HTTP logger.
            pass

        def _json(self, status, payload):
            # Central audit record links tenant, request and affected stage,
            # without recording prompts, filenames, document bodies or secrets.
            path_parts = urlsplit(self.path).path.strip('/').split('/')
            stage = path_parts[-1] if path_parts else 'api'
            if stage not in {'query', 'retrieve', 'index', 'documents', 'knowledge-bases', 'healthz'}:
                stage = 'invalid_route'
            try:
                service.logger.emit(event='api_request', trace_id=getattr(self,'_trace_id',None),
                         execution_id=getattr(self,'_trace_id',None),
                         user_id=getattr(self,'_tenant_id',None), stage_id=stage,
                         method_id='http', state='succeeded' if status < 400 else 'failed',
                         error_type=payload.get('error') if status >= 400 else None)
            except Exception:
                # Do not claim success when the configured audit sink is unavailable.
                status, payload = 503, {'error': 'audit_unavailable'}
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Request-ID', getattr(self, '_trace_id', ''))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/metrics':
                body = service.metrics.render_prometheus().encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/plain; version=0.0.4; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)
            elif path == '/healthz':
                self._json(200, {'status': 'ok'})
            elif path == '/readyz':
                try:
                    if not service.root.is_dir() or not os.access(service.root, os.R_OK | os.W_OK):
                        raise OSError('storage_unavailable')
                    service.logger.emit(event='readiness_probe', stage_id='readyz', state='succeeded')
                    self._json(200, {'status': 'ready'})
                except Exception:
                    self._json(503, {'status': 'not_ready'})
            else:
                self._json(404, {'error': 'not_found'})

        def do_POST(self):
            self._trace_id = uuid.uuid4().hex
            try:
                tenant = service.authenticate(self.headers.get('Authorization'))
                self._tenant_id = tenant
                service.throttle(tenant)
                content_type = self.headers.get('Content-Type', '').split(';')[0].strip().lower()
                if content_type != 'application/json':
                    raise APIProblem(415, 'json_required')
                if self.headers.get('Transfer-Encoding'):
                    raise APIProblem(400, 'transfer_encoding_not_supported')
                raw_length = self.headers.get('Content-Length', '')
                if not raw_length.isascii() or not raw_length.isdigit():
                    raise APIProblem(411, 'content_length_required')
                length = int(raw_length)
                if not 0 < length <= _MAX_REQUEST:
                    raise APIProblem(413, 'request_size_invalid')
                try:
                    data = json.loads(self.rfile.read(length))
                except (ValueError, UnicodeDecodeError):
                    raise APIProblem(400, 'invalid_json') from None
                if not isinstance(data, dict):
                    raise APIProblem(422, 'object_required')
                path = urlsplit(self.path).path
                if path == '/v1/knowledge-bases' and not data:
                    result = service.create_kb(tenant)
                    self._json(201, result)
                    return
                parts = path.strip('/').split('/')
                if len(parts) != 4 or parts[:2] != ['v1', 'knowledge-bases']:
                    raise APIProblem(404, 'not_found')
                _, _, kb, action = parts
                if action == 'documents' and set(data) == {'text'}:
                    self._json(201, service.upload_document(tenant, kb, data['text']))
                elif action == 'index' and not data:
                    self._json(200, service.index(tenant, kb))
                elif action in {'retrieve', 'query'} and set(data) == {'query'}:
                    self._json(200, getattr(service, action)(tenant, kb, data['query']))
                else:
                    raise APIProblem(422, 'invalid_request')
            except APIProblem as exc:
                self._json(exc.status, {'error': exc.code})
            except Exception as exc:
                # Never echo exception messages; they can include file paths, provider secrets.
                try:
                    service.logger.emit(event='api_failed', trace_id=getattr(self, '_trace_id', None),
                        execution_id=getattr(self, '_trace_id', None), user_id=getattr(self, '_tenant_id', None),
                        stage_id='api', method_id='http', state='failed', error_type=type(exc).__name__)
                except Exception:
                    # A broken audit sink is a server fault. Do not expose its error
                    # or recurse through the normal response logger indefinitely.
                    pass
                try:
                    self._json(500, {'error': 'internal_error'})
                except Exception:
                    self.close_connection = True

    return Handler


class BoundedThreadingHTTPServer(ThreadingHTTPServer):
    """Loopback server with bounded concurrent request threads and socket timeouts."""
    daemon_threads = True
    block_on_close = True
    request_queue_size = 64

    def __init__(self, server_address, handler_class, *, max_concurrent_requests=32,
                 socket_timeout_seconds=15.0):
        if type(max_concurrent_requests) is not int or not 1 <= max_concurrent_requests <= 256:
            raise ConfigurationError('max_concurrent_requests must be in 1..256')
        if type(socket_timeout_seconds) not in (int, float) or not 0 < socket_timeout_seconds <= 300:
            raise ConfigurationError('socket_timeout_seconds must be in (0, 300]')
        self._request_slots = threading.BoundedSemaphore(max_concurrent_requests)
        self._socket_timeout_seconds = float(socket_timeout_seconds)
        super().__init__(server_address, handler_class)

    def get_request(self):
        request, client_address = super().get_request()
        request.settimeout(self._socket_timeout_seconds)
        return request, client_address

    def process_request(self, request, client_address):
        if not self._request_slots.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\nRetry-After: 1\r\n\r\n")
                # On Windows, closing a TCP socket while unread request bytes
                # remain can produce an RST and hide the 503 from the client.
                # Half-close our write side, then bounded-drain the peer's side
                # before closing. This is capped by bytes and time so overload
                # handling itself cannot block indefinitely.
                try:
                    request.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                request.settimeout(min(self._socket_timeout_seconds, 0.25))
                remaining = 64 * 1024
                while remaining > 0:
                    try:
                        data = request.recv(min(4096, remaining))
                    except (OSError, socket.timeout):
                        break
                    if not data:
                        break
                    remaining -= len(data)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._request_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()


def serve(settings: ManagedSettings, host='127.0.0.1', port=8088, *, allow_remote_bind=False):
    if host not in ('127.0.0.1', '::1', 'localhost') and allow_remote_bind is not True:
        raise ConfigurationError('Non-loopback bind requires explicit allow_remote_bind=True; use a hardened TLS gateway')
    if host not in ('127.0.0.1', '::1', 'localhost') and not isinstance(host, str):
        raise ConfigurationError('host must be a valid address')
    if type(port) is not int or not 1 <= port <= 65535:
        raise ConfigurationError('port must be between 1 and 65535')
    server = BoundedThreadingHTTPServer((host, port), make_handler(ManagedRAGService(settings)))
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        # serve_forever has already exited here; server_close waits for active
        # request threads because block_on_close=True.
        server.server_close()

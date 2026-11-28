"""Optional Redis Streams queue primitives for at-least-once distributed work.

This module accepts a redis-py compatible client by injection, so importing RCAG
never requires Redis. It provides a queue and a small worker loop for whole-job
payloads. It is not a distributed DAG scheduler or a result database; callers
must persist outputs and make handlers idempotent because a worker may process a
message more than once after a crash between side effects and acknowledgement.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import uuid
from typing import Any, Callable, Mapping

from ..core import ComponentError, ConfigurationError


@dataclass(frozen=True)
class QueueMessage:
    message_id: str
    job_id: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class WorkerResult:
    status: str
    message_id: str | None = None
    job_id: str | None = None
    result: Any = None
    error_type: str | None = None


class RedisStreamsQueue:
    """Redis Streams consumer-group queue with bounded JSON payloads."""
    def __init__(self, redis_client, *, stream: str = "rcag:jobs", group: str = "rcag-workers",
                 max_payload_bytes: int = 1_048_576, max_stream_length: int | None = None):
        if redis_client is None or not all(callable(getattr(redis_client, name, None)) for name in ("xadd", "xgroup_create", "xreadgroup", "xack")):
            raise ConfigurationError("redis_client must implement Redis Streams commands")
        for label, value in (("stream", stream), ("group", group)):
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9:_./-]{1,200}", value):
                raise ConfigurationError(f"{label} must be a non-empty safe Redis identifier")
        if type(max_payload_bytes) is not int or not 1 <= max_payload_bytes <= 64 * 1024 * 1024:
            raise ConfigurationError("max_payload_bytes must be between 1 byte and 64 MiB")
        if max_stream_length is not None and (type(max_stream_length) is not int or max_stream_length < 1):
            raise ConfigurationError("max_stream_length must be a positive integer or None")
        self.redis = redis_client
        self.stream = stream
        self.group = group
        self.max_payload_bytes = max_payload_bytes
        self.max_stream_length = max_stream_length
        self._group_ready = False

    def _ensure_group(self):
        if self._group_ready:
            return
        try:
            self.redis.xgroup_create(name=self.stream, groupname=self.group, id="0-0", mkstream=True)
        except Exception as exc:
            # BUSYGROUP means another process has already created the group.
            if "BUSYGROUP" not in str(exc).upper():
                raise ComponentError(f"Cannot initialize Redis consumer group ({type(exc).__name__})") from exc
        self._group_ready = True

    @staticmethod
    def _text(value) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)

    def enqueue(self, payload: Mapping[str, Any], *, job_id: str | None = None) -> str:
        if not isinstance(payload, Mapping):
            raise ConfigurationError("Queue payload must be a mapping")
        identifier = job_id or uuid.uuid4().hex
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", identifier):
            raise ConfigurationError("job_id contains unsupported characters")
        try:
            encoded = json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError("Queue payload must be finite JSON-compatible data") from exc
        raw = encoded.encode("utf-8")
        if len(raw) > self.max_payload_bytes:
            raise ConfigurationError("Queue payload exceeds max_payload_bytes")
        self._ensure_group()
        fields = {"job_id": identifier, "payload": encoded}
        kwargs = {}
        if self.max_stream_length is not None:
            kwargs.update(maxlen=self.max_stream_length, approximate=True)
        try:
            message_id = self.redis.xadd(self.stream, fields, **kwargs)
        except Exception as exc:
            raise ComponentError(f"Cannot enqueue Redis job ({type(exc).__name__})") from exc
        return self._text(message_id)

    def _decode_messages(self, response) -> tuple[QueueMessage, ...]:
        messages = []
        for _stream, entries in response or ():
            for message_id, fields in entries:
                normalized = {self._text(k): self._text(v) for k, v in fields.items()}
                if set(normalized) != {"job_id", "payload"}:
                    raise ComponentError("Redis job message fields are invalid")
                try:
                    payload = json.loads(normalized["payload"], parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
                except (ValueError, json.JSONDecodeError) as exc:
                    raise ComponentError("Redis job payload is not valid finite JSON") from exc
                if not isinstance(payload, dict):
                    raise ComponentError("Redis job payload must decode to an object")
                if len(normalized["payload"].encode("utf-8")) > self.max_payload_bytes:
                    raise ComponentError("Redis job payload exceeds max_payload_bytes")
                messages.append(QueueMessage(self._text(message_id), normalized["job_id"], payload))
        return tuple(messages)

    def claim(self, consumer: str, *, count: int = 1, block_ms: int = 1000) -> tuple[QueueMessage, ...]:
        if not isinstance(consumer, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", consumer):
            raise ConfigurationError("consumer must be a safe identifier")
        if type(count) is not int or not 1 <= count <= 1000:
            raise ConfigurationError("count must be between 1 and 1000")
        if type(block_ms) is not int or not 0 <= block_ms <= 60_000:
            raise ConfigurationError("block_ms must be between 0 and 60000")
        self._ensure_group()
        try:
            kwargs = {"groupname": self.group, "consumername": consumer,
                      "streams": {self.stream: ">"}, "count": count}
            if block_ms:
                kwargs["block"] = block_ms
            response = self.redis.xreadgroup(**kwargs)
        except Exception as exc:
            raise ComponentError(f"Cannot claim Redis jobs ({type(exc).__name__})") from exc
        return self._decode_messages(response)

    def claim_stale(self, consumer: str, *, min_idle_ms: int = 60_000, count: int = 10) -> tuple[QueueMessage, ...]:
        if not isinstance(consumer, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", consumer):
            raise ConfigurationError("consumer must be a safe identifier")
        if type(min_idle_ms) is not int or min_idle_ms < 1:
            raise ConfigurationError("min_idle_ms must be a positive integer")
        if type(count) is not int or not 1 <= count <= 1000:
            raise ConfigurationError("count must be between 1 and 1000")
        self._ensure_group()
        autoclaim = getattr(self.redis, "xautoclaim", None)
        if not callable(autoclaim):
            raise ConfigurationError("Redis client must support XAUTOCLAIM (Redis 6.2+) to reclaim stale jobs")
        try:
            response = autoclaim(self.stream, self.group, consumer, min_idle_ms, "0-0", count=count)
        except Exception as exc:
            raise ComponentError(f"Cannot reclaim stale Redis jobs ({type(exc).__name__})") from exc
        # Redis versions may return (next_id, entries) or (next_id, entries, deleted_ids).
        if not isinstance(response, (tuple, list)) or len(response) < 2:
            raise ComponentError("Redis XAUTOCLAIM response has an unsupported shape")
        entries = response[1]
        return self._decode_messages([(self.stream, entries)])

    def ack(self, message_id: str, *, delete: bool = False) -> bool:
        if not isinstance(message_id, str) or not re.fullmatch(r"[0-9]+-[0-9]+", message_id):
            raise ConfigurationError("message_id must be a Redis Stream ID")
        if type(delete) is not bool:
            raise ConfigurationError("delete must be a boolean")
        try:
            acknowledged = self.redis.xack(self.stream, self.group, message_id)
            if delete and acknowledged:
                self.redis.xdel(self.stream, message_id)
        except Exception as exc:
            raise ComponentError(f"Cannot acknowledge Redis job ({type(exc).__name__})") from exc
        return bool(acknowledged)


class RedisStreamsWorker:
    """Execute one queued job; acknowledge only after the handler returns.

    A handler exception leaves the message pending for explicit stale-claim
    recovery. The caller owns retry limits, dead-letter policy, result storage,
    cancellation and idempotency of side effects.
    """
    def __init__(self, queue: RedisStreamsQueue, handler: Callable[[dict[str, Any]], Any]):
        if not isinstance(queue, RedisStreamsQueue) or not callable(handler):
            raise ConfigurationError("RedisStreamsWorker requires a queue and callable handler")
        self.queue = queue
        self.handler = handler

    def run_once(self, consumer: str, *, block_ms: int = 1000, reclaim_idle_ms: int | None = None) -> WorkerResult | None:
        messages = ()
        if reclaim_idle_ms is not None:
            messages = self.queue.claim_stale(consumer, min_idle_ms=reclaim_idle_ms, count=1)
        if not messages:
            messages = self.queue.claim(consumer, count=1, block_ms=block_ms)
        if not messages:
            return None
        message = messages[0]
        try:
            result = self.handler(message.payload)
        except Exception as exc:
            # Deliberately do not ACK: the job remains pending and can be reclaimed.
            return WorkerResult("failed_pending", message.message_id, message.job_id, error_type=type(exc).__name__)
        self.queue.ack(message.message_id)
        return WorkerResult("succeeded", message.message_id, message.job_id, result=result)

"""Local transfer and opt-in remote Stage transport primitives."""
from .codec import SafeJSONCodec, WIRE_SCHEMA_VERSION
from .idempotency import SQLiteIdempotencyStore
from .manager import ArtifactReference, TransferEnvelope, TransferManager
from .remote_stage import RemoteStageClient, RemoteStageProcessor, create_remote_stage_processor
from .remote_stage_server import make_remote_stage_handler

__all__ = ["SafeJSONCodec", "WIRE_SCHEMA_VERSION", "ArtifactReference", "TransferEnvelope", "TransferManager",
           "RemoteStageClient", "RemoteStageProcessor", "create_remote_stage_processor", "make_remote_stage_handler",
           "SQLiteIdempotencyStore"]

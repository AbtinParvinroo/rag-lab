"""Stable typed IO contracts used by the compiler and local runtime."""
from .stage_io import (
    CONTRACT_VERSION, StageContext, StageInput, StageOutput, DocumentBatch,
    ChunkBatch, VectorBatch, QueryInput, RetrievalBatch, GenerationInput,
    GenerationOutput, ImageRecord, ImageBatch, BlobRecord, BlobBatch, TableBatch,
    validate_stage_input, validate_stage_output,
)

__all__ = [
    "CONTRACT_VERSION", "StageContext", "StageInput", "StageOutput",
    "DocumentBatch", "ChunkBatch", "VectorBatch", "QueryInput",
    "RetrievalBatch", "GenerationInput", "GenerationOutput",
    "ImageRecord", "ImageBatch", "BlobRecord", "BlobBatch", "TableBatch",
    "validate_stage_input", "validate_stage_output",
]

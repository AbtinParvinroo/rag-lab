"""Adapters from existing production algorithms to a uniform stage I/O boundary.

These adapters preserve the public algorithms and exact typed contracts without
requiring the algorithm implementation to know about the pipeline executor.
"""
from __future__ import annotations
from rcag.core import Chunk, ComponentError, ConfigurationError, Document, RetrievedChunk
from rcag.contracts.stage_io import (StageInput, StageOutput, DocumentBatch,
    ChunkBatch, VectorBatch, QueryInput, RetrievalBatch, GenerationInput,
    GenerationOutput)


class ContractProcessor:
    """Run the real component behind one of the established StageInput/Output APIs."""
    SUPPORTED = frozenset({"ingestor", "parser", "cleaner", "metadata_enricher", "chunker",
                           "embedder", "query_transformer", "reranker",
                           "context_assembler", "generator"})

    def __init__(self, component_type: str, instance):
        if component_type not in self.SUPPORTED:
            raise ConfigurationError(f"No uniform typed adapter for component type {component_type!r}")
        self.component_type = component_type
        self.instance = instance

    def process(self, request: StageInput) -> StageOutput:
        if not isinstance(request, StageInput):
            raise ComponentError("Stage processor requires StageInput with execution context")
        obj, value, stage = self.instance, request.value, self.component_type
        if stage == 'ingestor':
            if not isinstance(value, str):
                raise ComponentError('Ingestion expects a filesystem path string')
            result = DocumentBatch(tuple(obj.ingest(value)))
        elif stage in {'parser','cleaner','metadata_enricher','chunker'}:
            if not isinstance(value, DocumentBatch):
                raise ComponentError(f'{stage} expects DocumentBatch')
            op = {'parser': 'parse', 'cleaner': 'clean', 'metadata_enricher': 'enrich', 'chunker': 'chunk'}[stage]
            values = [getattr(obj,op)(doc) for doc in value.documents]
            if stage == 'chunker':
                result = ChunkBatch(tuple(chunk for batch in values for chunk in batch))
            else:
                result = DocumentBatch(tuple(values))
        elif stage == 'embedder':
            if not isinstance(value, ChunkBatch):
                raise ComponentError('Embedding expects ChunkBatch')
            texts = [chunk.text for chunk in value.chunks]
            if hasattr(obj, 'fit') and not getattr(obj, 'fitted', False) and texts:
                obj.fit(texts)
            vectors = obj.embed_batch(texts) if texts else []
            result = VectorBatch(tuple(chunk.chunk_id for chunk in value.chunks),
                  tuple(tuple(float(v) for v in vec) for vec in vectors),
                  tuple({**chunk.metadata, 'doc_id':chunk.doc_id,
                         'source':chunk.metadata.get('source','')}
                        for chunk in value.chunks))
        elif stage == 'query_transformer':
            if not isinstance(value, QueryInput):
                raise ComponentError('Query transformation expects QueryInput')
            result = QueryInput(obj.transform(value.query), value.top_k, value.metadata_filter)
        elif stage == 'reranker':
            if not isinstance(value, RetrievalBatch):
                raise ComponentError('Reranking expects RetrievalBatch')
            result = RetrievalBatch(value.query, tuple(obj.rerank(value.query, value.chunks)))
        elif stage == 'context_assembler':
            if not isinstance(value, RetrievalBatch):
                raise ComponentError('Context Assembly expects RetrievalBatch')
            text, cited = obj.assemble(value.chunks)
            result = GenerationInput(value.query, text, tuple(
                {'chunk_id':chunk.chunk_id,'doc_id':chunk.doc_id,'source':chunk.source}
                for chunk in cited))
        elif stage == 'generator':
            if not isinstance(value, GenerationInput):
                raise ComponentError('Generation expects GenerationInput')
            text = obj.generate(value.query, value.context)
            usage = getattr(obj, 'last_usage', None)
            result = GenerationOutput(text, usage if isinstance(usage, dict) else {})
        else:
            raise AssertionError('Adapter type checked at construction')
        return StageOutput(value=result, context=request.context)

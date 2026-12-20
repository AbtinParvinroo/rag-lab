"""Backward-compatible built-in processor registry.

Implementations live in stage-local processors.py modules next to schema.json.
This module only composes the trusted dispatch table and preserves legacy imports.
"""
from __future__ import annotations
from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter
from rcag.stages.ingestion.processors import _component_local_files, _image_files, _blob_files, _table_files
from rcag.stages.parsing.processors import _component_default_parsers, _blob_text, _image_ocr
from rcag.stages.cleaning.processors import _component_text_cleaner
from rcag.stages.metadata_enrichment.processors import _component_source_metadata
from rcag.stages.chunking.processors import _component_recursive, _component_hierarchical
from rcag.stages.embedding.processors import _component_tfidf, _component_sentence_transformers
from rcag.stages.query_transformation.processors import _component_normalize_query
from rcag.stages.reranking.processors import _component_cross_encoder
from rcag.stages.context_assembly.processors import _component_default_context_assembler
from rcag.stages.generation.processors import _component_openai_compatible_generator

from rcag.stages.input.processors import _external, _query_input, _index_handle_input, _typed_input
from rcag.stages.adapter.processors import _query_text, _retrieval_batch, _generation_text
from rcag.stages.literal.processors import _literal
from rcag.stages.transform.processors import _normalize, _prefix, _table_documents
from rcag.stages.merge.processors import _merge, _json_merge
from rcag.stages.indexing.processors import _register_index, _index_vector_batch
from rcag.stages.retrieval.processors import _retrieve_from_handle, _retrieve, _rrf_fusion, _score_threshold, _bm25_retrieve, _multi_query_retrieval, _hyde_retrieve
from rcag.stages.context_assembly.processors import _assemble, _source_diverse_context
from rcag.stages.generation.processors import _generate, _generate_prompt, _generate_json
from rcag.stages.agent.processors import _agent
from rcag.stages.prompt.processors import _prompt
from rcag.stages.verification.processors import _citation_check, _exact_quote_assess, _lexical_support
from rcag.stages.evolution.processors import _abstain
from rcag.stages.context_window.processors import _budget, _token_budget, _relevance_compression
from rcag.stages.reranking.processors import _mmr, _rerank
from rcag.stages.chunking.processors import _sentence_chunk, _markdown_section_chunk, _semantic_boundary_chunk
from rcag.stages.embedding.processors import _feature_hashing, _openai_embeddings, _contextualized_embedding, _image_clip
from rcag.stages.parsing.processors import _markdown_parse
from rcag.stages.cleaning.processors import _pii_redact
from rcag.stages.metadata_enrichment.processors import _document_stats
from rcag.stages.query_transformation.processors import _expand_synonyms, _keyword_query, _decompose_query
from rcag.stages.evaluation.processors import _retrieval_metrics, _rag_quality_proxies
from rcag.stages.contextual_enrichment.processors import _contextualize_chunks
from rcag.stages.tree.processors import _raptor_tree
from rcag.stages.graph.processors import _graph_extract, _graph_query_paths

BUILTIN_PROCESSORS = {
    ('input', 'external'): _external,
    ('input', 'json'): _external,
    ('input', 'query'): _query_input,
    ('input', 'index-handle'): _index_handle_input,
    ('input', 'typed-evidence'): _typed_input,
    ('input', 'typed-context'): _typed_input,
    ('input', 'typed-agent-result'): _typed_input,
    ('input', 'typed-document-batch'): _typed_input,
    ('input', 'typed-chunk-batch'): _typed_input,
    ('input', 'typed-vector-batch'): _typed_input,
    ('input', 'typed-retrieval-batch'): _typed_input,
    ('input', 'typed-generation-input'): _typed_input,
    ('input', 'typed-generation-output'): _typed_input,
    ('input', 'typed-image-batch'): _typed_input,
    ('input', 'typed-blob-batch'): _typed_input,
    ('input', 'typed-table-batch'): _typed_input,
    ('adapter', 'query-text'): _query_text,
    ('adapter', 'retrieval-batch'): _retrieval_batch,
    ('adapter', 'generation-text'): _generation_text,
    ('literal', 'value'): _literal,
    ('transform', 'normalize'): _normalize,
    ('transform', 'prefix'): _prefix,
    ('merge', 'concat'): _merge,
    ('merge', 'json-objects'): _json_merge,
    ('retrieval', 'rag'): _retrieve,
    ('indexing', 'rag-handle'): _register_index,
    ('indexing', 'vector-batch'): _index_vector_batch,
    ('retrieval', 'index-handle'): _retrieve_from_handle,
    ('context_assembly', 'rag'): _assemble,
    ('generation', 'rag'): _generate,
    ('agent', 'bounded-tools'): _agent,
    ('prompt', 'grounded'): _prompt,
    ('verification', 'citation-membership'): _citation_check,
    ('evolution', 'abstain-on-uncited'): _abstain,
    ('context_window', 'character-budget'): _budget,
    ('reranking', 'lexical'): _rerank,
    ('reranking', 'mmr'): _mmr,
    ('verification', 'exact-quotes'): _exact_quote_assess,
    ('generation', 'prompted'): _generate_prompt,
    ('generation', 'json-object'): _generate_json,
    ('chunking', 'sentence-aware'): _sentence_chunk,
    ('chunking', 'markdown-sections'): _markdown_section_chunk,
    ('embedding', 'feature-hashing'): _feature_hashing,
    ('parsing', 'markdown-text'): _markdown_parse,
    ('cleaning', 'regex-pii-redaction'): _pii_redact,
    ('metadata_enrichment', 'document-stats'): _document_stats,
    ('query_transformation', 'explicit-synonym-expansion'): _expand_synonyms,
    ('query_transformation', 'keyword-extraction'): _keyword_query,
    ('retrieval', 'rrf-fusion'): _rrf_fusion,
    ('retrieval', 'score-threshold'): _score_threshold,
    ('context_assembly', 'source-diverse'): _source_diverse_context,
    ('context_window', 'token-budget'): _token_budget,
    ('verification', 'lexical-support-heuristic'): _lexical_support,
    ('evaluation', 'retrieval-metrics'): _retrieval_metrics,
    ('chunking', 'semantic-boundary'): _semantic_boundary_chunk,
    ('context_window', 'relevance-compression'): _relevance_compression,
    ('embedding', 'openai-compatible'): _openai_embeddings,
    ('retrieval', 'bm25'): _bm25_retrieve,
    ('query_transformation', 'decompose-query'): _decompose_query,
    ('retrieval', 'multi-query-fusion'): _multi_query_retrieval,
    ('contextual_enrichment', 'llm-contextual-prefix'): _contextualize_chunks,
    ('embedding', 'contextualized-text'): _contextualized_embedding,
    ('tree', 'raptor'): _raptor_tree,
    ('graph', 'extract-triples'): _graph_extract,
    ('graph', 'query-paths'): _graph_query_paths,
    ('retrieval', 'hyde'): _hyde_retrieve,
    ('evaluation', 'rag-proxies'): _rag_quality_proxies,
    ('ingestion', 'image-files'): _image_files,
    ('ingestion', 'blob-files'): _blob_files,
    ('ingestion', 'table-files'): _table_files,
    ('parsing', 'blob-text'): _blob_text,
    ('parsing', 'image-ocr'): _image_ocr,
    ('transform', 'table-to-documents'): _table_documents,
    ('embedding', 'image-clip'): _image_clip,
}


# Component-registry methods also have stage-local wrappers.
BUILTIN_PROCESSORS[('ingestion', 'local-files')] = _component_local_files
BUILTIN_PROCESSORS[('parsing', 'default')] = _component_default_parsers
BUILTIN_PROCESSORS[('cleaning', 'text-cleaner')] = _component_text_cleaner
BUILTIN_PROCESSORS[('metadata_enrichment', 'source-metadata')] = _component_source_metadata
BUILTIN_PROCESSORS[('chunking', 'recursive')] = _component_recursive
BUILTIN_PROCESSORS[('chunking', 'hierarchical')] = _component_hierarchical
BUILTIN_PROCESSORS[('embedding', 'tfidf')] = _component_tfidf
BUILTIN_PROCESSORS[('embedding', 'sentence-transformers')] = _component_sentence_transformers
BUILTIN_PROCESSORS[('query_transformation', 'normalize-query')] = _component_normalize_query
BUILTIN_PROCESSORS[('reranking', 'cross-encoder')] = _component_cross_encoder
BUILTIN_PROCESSORS[('context_assembly', 'default')] = _component_default_context_assembler
BUILTIN_PROCESSORS[('generation', 'openai-compatible')] = _component_openai_compatible_generator

__all__ = ["BUILTIN_PROCESSORS"]

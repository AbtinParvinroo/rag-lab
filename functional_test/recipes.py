"""Stage-method recipes and pipeline-line builders for the functional matrix.

The single-stage sweep inserts every catalog method into a fixed, minimal
pipeline for its stage family. Full-line builders combine compatible methods
across families into end-to-end pipelines.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

QUESTION = "What did Ada Lovelace create?"


def _config(**values):
    return values


# method_id -> {"inputs": {port: channel}, "config": {...}}
METHOD_SPECS: dict[str, dict] = {
    # input
    "input/external": {"inputs": {}, "config": {"key": "corpus_path"}},
    "input/index-handle": {"inputs": {}, "config": {"key": "handle"}},
    "input/json": {"inputs": {}, "config": {"key": "metrics_result"}},
    "input/query": {"inputs": {}, "config": {"key": "question", "top_k": 3}},
    "input/typed-agent-result": {"inputs": {}, "config": {"key": "typed_agent_result"}},
    "input/typed-blob-batch": {"inputs": {}, "config": {"key": "typed_blob_batch"}},
    "input/typed-chunk-batch": {"inputs": {}, "config": {"key": "typed_chunk_batch"}},
    "input/typed-context": {"inputs": {}, "config": {"key": "typed_context"}},
    "input/typed-document-batch": {"inputs": {}, "config": {"key": "typed_document_batch"}},
    "input/typed-evidence": {"inputs": {}, "config": {"key": "typed_evidence"}},
    "input/typed-generation-input": {"inputs": {}, "config": {"key": "typed_generation_input"}},
    "input/typed-generation-output": {"inputs": {}, "config": {"key": "typed_generation_output"}},
    "input/typed-image-batch": {"inputs": {}, "config": {"key": "typed_image_batch"}},
    "input/typed-retrieval-batch": {"inputs": {}, "config": {"key": "typed_retrieval_batch"}},
    "input/typed-table-batch": {"inputs": {}, "config": {"key": "typed_table_batch"}},
    "input/typed-vector-batch": {"inputs": {}, "config": {"key": "typed_vector_batch"}},
    # adapter
    "adapter/generation-text": {"inputs": {"result": "generation_output"}, "config": {}},
    "adapter/query-text": {"inputs": {"query": "query_input"}, "config": {}},
    "adapter/retrieval-batch": {"inputs": {"query": "query_input", "evidence": "evidence"}, "config": {}},
    # agent
    "agent/bounded-tools": {"inputs": {"task": "query_text"}, "config": {}},
    # chunking
    "chunking/hierarchical": {"inputs": {"documents": "documents"}, "config": {"parent_chunk_size": 400, "child_chunk_size": 120, "overlap": 20}},
    "chunking/markdown-sections": {"inputs": {"documents": "documents"}, "config": {"chunk_size": 300, "overlap": 0}},
    "chunking/recursive": {"inputs": {"documents": "documents"}, "config": {"chunk_size": 300, "overlap": 0}},
    "chunking/semantic-boundary": {"inputs": {"documents": "documents"}, "config": {"max_chunk_chars": 200, "min_similarity": 0.5, "overlap_sentences": 0}},
    "chunking/sentence-aware": {"inputs": {"documents": "documents"}, "config": {"chunk_size": 200, "overlap_sentences": 0}},
    # cleaning
    "cleaning/regex-pii-redaction": {"inputs": {"documents": "documents"}, "config": {"mask_emails": True, "mask_phones": True, "replacement": "[REDACTED]"}},
    "cleaning/text-cleaner": {"inputs": {"documents": "documents"}, "config": {"unicode_form": "NFKC", "remove_boilerplate": False}},
    # context assembly
    "context_assembly/default": {"inputs": {"items": "retrieval_batch"}, "config": {"max_chars": 2000, "separator": "\n\n"}},
    "context_assembly/rag": {"inputs": {"evidence": "evidence"}, "config": {}},
    "context_assembly/source-diverse": {"inputs": {"evidence": "evidence"}, "config": {"top_k": 3, "max_chars": 2000, "separator": "\n\n"}},
    # context window
    "context_window/character-budget": {"inputs": {"context": "context"}, "config": {"max_chars": 1000}},
    "context_window/relevance-compression": {"inputs": {"query": "query_text", "context": "context"}, "config": {"min_overlap": 0.05, "max_chars": 1000}},
    "context_window/token-budget": {"inputs": {"context": "context"}, "config": {"max_chars": 2000, "max_tokens": 128, "tokenizer_encoding": "cl100k_base"}},
    # contextual enrichment
    "contextual_enrichment/llm-contextual-prefix": {"inputs": {"documents": "documents", "chunks": "chunks"}, "config": {"max_chunks": 32, "max_document_chars": 4000, "max_prefix_chars": 200}},
    # embedding
    "embedding/contextualized-text": {"inputs": {"chunks": "chunks"}, "config": {}},
    "embedding/feature-hashing": {"inputs": {"chunks": "chunks"}, "config": {"dimensions": 64}},
    "embedding/image-clip": {"inputs": {"images": "image_batch"}, "config": {"model_name": "clip-ViT-B-32", "batch_size": 1}},
    "embedding/openai-compatible": {"inputs": {"chunks": "chunks"}, "config": {"base_url": "{llm_url}", "model": "fixture-embed", "timeout": 5.0, "batch_size": 8}},
    "embedding/sentence-transformers": {"inputs": {"chunks": "chunks"}, "config": {"model_name": "sentence-transformers/all-MiniLM-L6-v2", "device": "cpu"}},
    "embedding/tfidf": {"inputs": {"chunks": "chunks"}, "config": {"max_features": 1000}},
    # evaluation
    "evaluation/rag-proxies": {"inputs": {"query": "query_text", "answer": "answer", "context": "prompt"}, "config": {}},
    "evaluation/retrieval-metrics": {"inputs": {"result": "json_result"}, "config": {"k": 3}},
    # evolution
    "evolution/abstain-on-uncited": {"inputs": {"answer": "answer", "assessment": "assessment"}, "config": {"message": "Insufficient verifiable citations to answer reliably."}},
    # generation
    "generation/json-object": {"inputs": {"prompt": "prompt_json"}, "config": {}},
    "generation/openai-compatible": {"inputs": {"input": "generation_input"}, "config": {"base_url": "{llm_url}", "model": "fixture-llm", "timeout": 5.0, "max_tokens": 64, "temperature": 0.0}},
    "generation/prompted": {"inputs": {"prompt": "prompt"}, "config": {}},
    "generation/rag": {"inputs": {"query": "query_text", "context": "context"}, "config": {}},
    # graph
    "graph/extract-triples": {"inputs": {"documents": "documents"}, "config": {"max_documents": 8, "max_document_chars": 4000, "max_triples": 50}},
    "graph/query-paths": {"inputs": {"graph": "graph", "query": "query_text"}, "config": {"max_depth": 2, "max_branching": 25, "max_paths": 20, "direction": "both"}},
    # indexing
    "indexing/rag-handle": {"inputs": {"path": "corpus_path"}, "config": {}},
    "indexing/vector-batch": {"inputs": {"chunks": "chunks", "vectors": "vectors"}, "config": {"path": "{index_path}", "embedding_method": "feature-hashing", "dimensions": 64, "top_k": 3, "min_score": 0.0}},
    # ingestion
    "ingestion/blob-files": {"inputs": {"path": "blob_path"}, "config": {"max_file_bytes": 1_000_000}},
    "ingestion/image-files": {"inputs": {"path": "image_path"}, "config": {"max_file_bytes": 1_000_000}},
    "ingestion/local-files": {"inputs": {"path": "corpus_path"}, "config": {"max_file_bytes": 1_000_000}},
    "ingestion/table-files": {"inputs": {"path": "table_path"}, "config": {"max_file_bytes": 1_000_000, "has_header": True, "max_rows": 1000}},
    # literal
    "literal/value": {"inputs": {}, "config": {"value": "Ada Lovelace"}},
    # merge
    "merge/concat": {"inputs": {"left": "left_text", "right": "right_text"}, "config": {"separator": " "}},
    "merge/json-objects": {"inputs": {"left": "left_json", "right": "right_json"}, "config": {"on_conflict": "error"}},
    # metadata enrichment
    "metadata_enrichment/document-stats": {"inputs": {"documents": "documents"}, "config": {}},
    "metadata_enrichment/source-metadata": {"inputs": {"documents": "documents"}, "config": {}},
    # parsing
    "parsing/blob-text": {"inputs": {"blobs": "blob_batch"}, "config": {"encoding": "utf-8"}},
    "parsing/default": {"inputs": {"documents": "documents"}, "config": {}},
    "parsing/image-ocr": {"inputs": {"images": "image_batch"}, "config": {"lang": "eng"}},
    "parsing/markdown-text": {"inputs": {"documents": "documents"}, "config": {}},
    # prompt
    "prompt/grounded": {"inputs": {"query": "query_text", "context": "context"}, "config": {}},
    # query transformation
    "query_transformation/decompose-query": {"inputs": {"query": "query_text"}, "config": {"max_queries": 4, "max_query_chars": 500}},
    "query_transformation/explicit-synonym-expansion": {"inputs": {"query": "query_input"}, "config": {"rules": "create=build,make", "max_expansions_per_term": 3}},
    "query_transformation/keyword-extraction": {"inputs": {"query": "query_input"}, "config": {"max_terms": 5}},
    "query_transformation/normalize-query": {"inputs": {"query": "query_input"}, "config": {}},
    # reranking
    "reranking/cross-encoder": {"inputs": {"items": "retrieval_batch"}, "config": {"model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2", "device": "cpu", "batch_size": 4}},
    "reranking/lexical": {"inputs": {"query": "query_text", "evidence": "evidence"}, "config": {"query_weight": 1.0, "k1": 1.5, "b": 0.75}},
    "reranking/mmr": {"inputs": {"query": "query_text", "evidence": "evidence"}, "config": {"relevance_weight": 0.7, "top_k": 3}},
    # retrieval
    "retrieval/bm25": {"inputs": {"query": "query_text"}, "config": {"top_k": 3}},
    "retrieval/hyde": {"inputs": {"query": "query_text"}, "config": {"top_k": 3, "rrf_k": 60, "include_original": True, "max_hypothetical_chars": 1000}},
    "retrieval/index-handle": {"inputs": {"query": "query_text", "handle": "index_handle"}, "config": {}},
    "retrieval/multi-query-fusion": {"inputs": {"queries": "decomposed_queries"}, "config": {"top_k": 3, "rrf_k": 60}},
    "retrieval/rag": {"inputs": {"query": "query_text"}, "config": {}},
    "retrieval/rrf-fusion": {"inputs": {"dense": "evidence", "sparse": "bm25_evidence"}, "config": {"rrf_k": 60, "top_k": 3}},
    "retrieval/score-threshold": {"inputs": {"evidence": "evidence"}, "config": {"min_score": 0.0, "top_k": 3}},
    # transform
    "transform/normalize": {"inputs": {"text": "query_text"}, "config": {}},
    "transform/prefix": {"inputs": {"text": "query_text"}, "config": {"prefix": "q: "}},
    "transform/table-to-documents": {"inputs": {"tables": "table_batch"}, "config": {}},
    # tree
    "tree/raptor": {"inputs": {"documents": "documents"}, "config": {"chunk_size": 64, "overlap": 8, "max_cluster_size": 2, "max_depth": 2, "summary_max_chars": 200, "require_abstractive": False}},
    # verification
    "verification/citation-membership": {"inputs": {"answer": "answer", "evidence": "evidence"}, "config": {}},
    "verification/exact-quotes": {"inputs": {"answer": "answer", "evidence": "evidence"}, "config": {}},
    "verification/lexical-support-heuristic": {"inputs": {"answer": "answer", "evidence": "evidence"}, "config": {"min_overlap": 0.25}},
}


def _substitute(value, mapping):
    if isinstance(value, str):
        for key, replacement in mapping.items():
            value = value.replace("{" + key + "}", replacement)
        return value
    if isinstance(value, dict):
        return {key: _substitute(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [_substitute(item, mapping) for item in value]
    return value


class RecipeBuilder:
    """Build one validated DAG line with explicit typed channels."""

    def __init__(self, name: str, env, workdir: Path):
        self.name = name
        self.env = env
        self.workdir = workdir
        self.stages: list[dict] = []
        self.connections: list[dict] = []
        self.channels: dict[str, tuple[str, str]] = {}
        self.external_inputs: dict = dict(env.base_inputs)
        self.outputs: list[dict] = []
        self._ids = Counter()

    def add(self, stage_id, stage_type, method, config=None, connect=None, channels=None):
        if any(stage["id"] == stage_id for stage in self.stages):
            raise ValueError(f"duplicate stage id {stage_id}")
        resolved = _substitute(config or {}, {
            "llm_url": self.env.llm_url,
            "index_path": str(self.workdir / "index.sqlite3"),
        })
        self.stages.append({
            "id": stage_id,
            "type": stage_type,
            "method": method,
            "config": resolved,
        })
        for port, source_channel in (connect or {}).items():
            if source_channel not in self.channels:
                raise KeyError(f"stage {stage_id} port {port} references missing channel {source_channel}")
            src_stage, src_port = self.channels[source_channel]
            self.connections.append({
                "from": f"{src_stage}.{src_port}",
                "to": f"{stage_id}.{port}",
            })
        for channel, port in (channels or {}).items():
            self.channels[channel] = (stage_id, port)
        return stage_id

    def output(self, ref: str, name: str):
        self.outputs.append({"from": ref, "name": name})

    def ensure(self, channel: str):
        if channel in self.channels:
            return self.channels[channel]
        if channel == "corpus_path":
            self.add("c_in_corpus", "input", "external", {"key": "corpus_path"}, channels={"corpus_path": "value"})
        elif channel == "blob_path":
            self.add("c_in_blob", "input", "external", {"key": "blob_path"}, channels={"blob_path": "value"})
        elif channel == "table_path":
            self.add("c_in_table", "input", "external", {"key": "table_path"}, channels={"table_path": "value"})
        elif channel == "image_path":
            self.add("c_in_image", "input", "external", {"key": "image_path"}, channels={"image_path": "value"})
        elif channel == "raw_documents":
            self.ensure("corpus_path")
            self.add("c_ingest_text", "ingestion", "local-files", {"max_file_bytes": 1_000_000},
                     connect={"path": "corpus_path"}, channels={"raw_documents": "documents"})
        elif channel == "documents":
            self.ensure("raw_documents")
            self.add("c_parse_text", "parsing", "default", {},
                     connect={"documents": "raw_documents"}, channels={"documents": "documents"})
        elif channel == "blob_batch":
            self.ensure("blob_path")
            self.add("c_ingest_blob", "ingestion", "blob-files", {"max_file_bytes": 1_000_000},
                     connect={"path": "blob_path"}, channels={"blob_batch": "blobs"})
        elif channel == "blob_documents":
            self.ensure("blob_batch")
            self.add("c_parse_blob", "parsing", "blob-text", {"encoding": "utf-8"},
                     connect={"blobs": "blob_batch"}, channels={"blob_documents": "documents"})
        elif channel == "table_batch":
            self.ensure("table_path")
            self.add("c_ingest_table", "ingestion", "table-files",
                     {"max_file_bytes": 1_000_000, "has_header": True, "max_rows": 1000},
                     connect={"path": "table_path"}, channels={"table_batch": "tables"})
        elif channel == "table_documents":
            self.ensure("table_batch")
            self.add("c_table_docs", "transform", "table-to-documents", {},
                     connect={"tables": "table_batch"}, channels={"table_documents": "documents"})
        elif channel == "image_batch":
            self.ensure("image_path")
            self.add("c_ingest_image", "ingestion", "image-files", {"max_file_bytes": 1_000_000},
                     connect={"path": "image_path"}, channels={"image_batch": "images"})
        elif channel == "image_documents":
            self.ensure("image_batch")
            self.add("c_parse_image", "parsing", "image-ocr", {"lang": "eng"},
                     connect={"images": "image_batch"}, channels={"image_documents": "documents"})
        elif channel == "chunks":
            self.ensure("documents")
            self.add("c_chunk", "chunking", "recursive", {"chunk_size": 300, "overlap": 0},
                     connect={"documents": "documents"}, channels={"chunks": "chunks"})
        elif channel == "vectors":
            self.ensure("chunks")
            self.add("c_embed", "embedding", "feature-hashing", {"dimensions": 64},
                     connect={"chunks": "chunks"}, channels={"vectors": "vectors"})
        elif channel == "index_handle":
            self.ensure("chunks")
            self.ensure("vectors")
            self.add("c_index_vector", "indexing", "vector-batch",
                     {"path": "{index_path}", "embedding_method": "feature-hashing",
                      "dimensions": 64, "top_k": 3, "min_score": 0.0},
                     connect={"chunks": "chunks", "vectors": "vectors"},
                     channels={"index_handle": "handle"})
        elif channel == "rag_handle":
            self.ensure("corpus_path")
            self.add("c_index_rag", "indexing", "rag-handle", {},
                     connect={"path": "corpus_path"}, channels={"rag_handle": "handle"})
        elif channel == "query_input":
            self.add("c_in_query", "input", "query", {"key": "question", "top_k": 3},
                     channels={"query_input": "query"})
        elif channel == "query_text":
            self.ensure("query_input")
            self.add("c_query_text", "adapter", "query-text", {},
                     connect={"query": "query_input"}, channels={"query_text": "value"})
        elif channel == "decomposed_queries":
            self.ensure("query_text")
            self.add("c_decompose", "query_transformation", "decompose-query",
                     {"max_queries": 4, "max_query_chars": 500},
                     connect={"query": "query_text"}, channels={"decomposed_queries": "queries"})
        elif channel == "evidence":
            self.ensure("query_text")
            self.add("c_retrieve", "retrieval", "rag", {},
                     connect={"query": "query_text"}, channels={"evidence": "evidence"})
        elif channel == "bm25_evidence":
            self.ensure("query_text")
            self.add("c_bm25", "retrieval", "bm25", {"top_k": 3},
                     connect={"query": "query_text"}, channels={"bm25_evidence": "evidence"})
        elif channel == "context":
            self.ensure("evidence")
            self.add("c_context", "context_assembly", "rag", {},
                     connect={"evidence": "evidence"}, channels={"context": "context"})
        elif channel == "prompt":
            self.ensure("query_text")
            self.ensure("context")
            self.add("c_prompt", "prompt", "grounded", {},
                     connect={"query": "query_text", "context": "context"},
                     channels={"prompt": "prompt"})
        elif channel == "prompt_json":
            self.ensure("query_text")
            self.ensure("context")
            self.add("c_prompt_json", "prompt", "grounded",
                     {"template": "Use only this evidence:\n{context}\n\nQuestion: {query}\nReturn a JSON object."},
                     connect={"query": "query_text", "context": "context"},
                     channels={"prompt_json": "prompt"})
        elif channel == "answer":
            self.ensure("query_text")
            self.ensure("context")
            self.add("c_generate", "generation", "rag", {},
                     connect={"query": "query_text", "context": "context"},
                     channels={"answer": "answer"})
        elif channel == "retrieval_batch":
            self.ensure("query_input")
            self.ensure("evidence")
            self.add("c_retrieval_batch", "adapter", "retrieval-batch", {},
                     connect={"query": "query_input", "evidence": "evidence"},
                     channels={"retrieval_batch": "items"})
        elif channel == "generation_input":
            self.ensure("retrieval_batch")
            self.add("c_context_default", "context_assembly", "default",
                     {"max_chars": 2000, "separator": "\n\n"},
                     connect={"items": "retrieval_batch"},
                     channels={"generation_input": "input"})
        elif channel == "generation_output":
            self.ensure("generation_input")
            self.add("c_generate_openai", "generation", "openai-compatible",
                     {"base_url": "{llm_url}", "model": "fixture-llm", "timeout": 5.0,
                      "max_tokens": 64, "temperature": 0.0},
                     connect={"input": "generation_input"},
                     channels={"generation_output": "result"})
        elif channel == "graph":
            self.ensure("documents")
            self.add("c_graph_extract", "graph", "extract-triples",
                     {"max_documents": 8, "max_document_chars": 4000, "max_triples": 50},
                     connect={"documents": "documents"}, channels={"graph": "graph"})
        elif channel == "assessment":
            self.ensure("answer")
            self.ensure("evidence")
            self.add("c_verify", "verification", "citation-membership", {},
                     connect={"answer": "answer", "evidence": "evidence"},
                     channels={"assessment": "assessment"})
        elif channel == "json_result":
            self.add("c_in_metrics", "input", "json", {"key": "metrics_result"},
                     channels={"json_result": "value"})
        elif channel == "left_text":
            self.add("c_left_text", "literal", "value", {"value": "Ada"},
                     channels={"left_text": "value"})
        elif channel == "right_text":
            self.add("c_right_text", "literal", "value", {"value": "Lovelace"},
                     channels={"right_text": "value"})
        elif channel == "left_json":
            self.add("c_left_json", "input", "json", {"key": "json_left"},
                     channels={"left_json": "value"})
        elif channel == "right_json":
            self.add("c_right_json", "input", "json", {"key": "json_right"},
                     channels={"right_json": "value"})
        else:
            raise KeyError(f"unknown channel {channel}")
        return self.channels[channel]


def build_sweep_line(builder: RecipeBuilder, method_id: str, catalog_spec) -> None:
    spec = METHOD_SPECS[method_id]
    connect = {}
    for port, channel in spec["inputs"].items():
        builder.ensure(channel)
        connect[port] = channel
    builder.add("candidate", catalog_spec.stage_type, catalog_spec.method,
                spec["config"], connect=connect)
    for port in catalog_spec.outputs:
        builder.output(f"candidate.{port}", f"out_{port}")


def _outputs_for(builder: RecipeBuilder, mapping: dict[str, str]) -> None:
    for name, ref in mapping.items():
        builder.output(ref, name)


def build_baseline_line(b: RecipeBuilder) -> None:
    b.add("corpus", "input", "external", {"key": "corpus_path"}, channels={"corpus_path": "value"})
    b.add("ingest", "ingestion", "local-files", {"max_file_bytes": 1_000_000},
          connect={"path": "corpus_path"}, channels={"raw_docs": "documents"})
    b.add("parse", "parsing", "default", {},
          connect={"documents": "raw_docs"}, channels={"parsed_docs": "documents"})
    b.add("clean", "cleaning", "text-cleaner", {"unicode_form": "NFKC", "remove_boilerplate": False},
          connect={"documents": "parsed_docs"}, channels={"clean_docs": "documents"})
    b.add("meta", "metadata_enrichment", "source-metadata", {},
          connect={"documents": "clean_docs"}, channels={"docs": "documents"})
    b.add("chunk", "chunking", "recursive", {"chunk_size": 300, "overlap": 0},
          connect={"documents": "docs"}, channels={"chunks": "chunks"})
    b.add("embed", "embedding", "feature-hashing", {"dimensions": 64},
          connect={"chunks": "chunks"}, channels={"vectors": "vectors"})
    b.add("index", "indexing", "vector-batch",
          {"path": "{index_path}", "embedding_method": "feature-hashing",
           "dimensions": 64, "top_k": 3, "min_score": 0.0},
          connect={"chunks": "chunks", "vectors": "vectors"}, channels={"handle": "handle"})
    b.add("question", "input", "query", {"key": "question", "top_k": 3},
          channels={"query_input": "query"})
    b.add("normalize", "query_transformation", "normalize-query", {},
          connect={"query": "query_input"}, channels={"normalized": "query"})
    b.add("qtext", "adapter", "query-text", {},
          connect={"query": "normalized"}, channels={"qtext": "value"})
    b.add("retrieve", "retrieval", "index-handle", {},
          connect={"query": "qtext", "handle": "handle"}, channels={"evidence": "evidence"})
    b.add("rerank", "reranking", "lexical", {"query_weight": 1.0, "k1": 1.5, "b": 0.75},
          connect={"query": "qtext", "evidence": "evidence"}, channels={"reranked": "evidence"})
    b.add("context", "context_assembly", "rag", {},
          connect={"evidence": "reranked"}, channels={"context": "context"})
    b.add("prompt", "prompt", "grounded", {},
          connect={"query": "qtext", "context": "context"}, channels={"prompt": "prompt"})
    b.add("generate", "generation", "rag", {},
          connect={"query": "qtext", "context": "context"}, channels={"answer": "answer"})
    b.add("verify", "verification", "citation-membership", {},
          connect={"answer": "answer", "evidence": "reranked"}, channels={"assessment": "assessment"})
    b.add("evolve", "evolution", "abstain-on-uncited",
          {"message": "Insufficient verifiable citations to answer reliably."},
          connect={"answer": "answer", "assessment": "assessment"}, channels={"final_answer": "answer"})
    b.add("proxies", "evaluation", "rag-proxies", {},
          connect={"query": "qtext", "answer": "final_answer", "context": "prompt"},
          channels={"proxies": "metrics"})
    _outputs_for(b, {
        "answer": "generate.answer",
        "final_answer": "evolve.answer",
        "evidence": "rerank.evidence",
        "context": "context.context",
        "assessment": "verify.assessment",
        "proxies": "proxies.metrics",
    })


def build_contextual_prompted_line(b: RecipeBuilder) -> None:
    b.add("corpus", "input", "external", {"key": "corpus_path"}, channels={"corpus_path": "value"})
    b.add("ingest", "ingestion", "local-files", {"max_file_bytes": 1_000_000},
          connect={"path": "corpus_path"}, channels={"raw_docs": "documents"})
    b.add("parse", "parsing", "markdown-text", {},
          connect={"documents": "raw_docs"}, channels={"parsed_docs": "documents"})
    b.add("clean", "cleaning", "regex-pii-redaction",
          {"mask_emails": True, "mask_phones": True, "replacement": "[REDACTED]"},
          connect={"documents": "parsed_docs"}, channels={"clean_docs": "documents"})
    b.add("meta", "metadata_enrichment", "document-stats", {},
          connect={"documents": "clean_docs"}, channels={"docs": "documents"})
    b.add("chunk", "chunking", "markdown-sections", {"chunk_size": 300, "overlap": 0},
          connect={"documents": "docs"}, channels={"chunks": "chunks"})
    b.add("enrich", "contextual_enrichment", "llm-contextual-prefix",
          {"max_chunks": 32, "max_document_chars": 4000, "max_prefix_chars": 200},
          connect={"documents": "docs", "chunks": "chunks"}, channels={"enriched": "chunks"})
    b.add("embed", "embedding", "contextualized-text", {},
          connect={"chunks": "enriched"}, channels={"vectors": "vectors"})
    b.add("index", "indexing", "vector-batch",
          {"path": "{index_path}", "embedding_method": "contextualized-text", "top_k": 3},
          connect={"chunks": "enriched", "vectors": "vectors"}, channels={"handle": "handle"})
    b.add("question", "input", "query", {"key": "question", "top_k": 3},
          channels={"query_input": "query"})
    b.add("normalize", "query_transformation", "normalize-query", {},
          connect={"query": "query_input"}, channels={"normalized": "query"})
    b.add("synonyms", "query_transformation", "explicit-synonym-expansion",
          {"rules": "create=build,make", "max_expansions_per_term": 3},
          connect={"query": "normalized"}, channels={"expanded": "query"})
    b.add("keywords", "query_transformation", "keyword-extraction", {"max_terms": 5},
          connect={"query": "expanded"}, channels={"keywords": "query"})
    b.add("qtext", "adapter", "query-text", {},
          connect={"query": "keywords"}, channels={"qtext": "value"})
    b.add("retrieve", "retrieval", "index-handle", {},
          connect={"query": "qtext", "handle": "handle"}, channels={"evidence": "evidence"})
    b.add("rerank", "reranking", "mmr", {"relevance_weight": 0.7, "top_k": 3},
          connect={"query": "qtext", "evidence": "evidence"}, channels={"reranked": "evidence"})
    b.add("context", "context_assembly", "source-diverse",
          {"top_k": 3, "max_chars": 2000, "separator": "\n\n"},
          connect={"evidence": "reranked"}, channels={"context": "context"})
    b.add("compress", "context_window", "relevance-compression",
          {"min_overlap": 0.05, "max_chars": 1000},
          connect={"query": "qtext", "context": "context"}, channels={"compressed": "context"})
    b.add("budget", "context_window", "character-budget", {"max_chars": 1000},
          connect={"context": "compressed"}, channels={"budgeted": "context"})
    b.add("prompt", "prompt", "grounded", {},
          connect={"query": "qtext", "context": "budgeted"}, channels={"prompt": "prompt"})
    b.add("generate", "generation", "prompted", {},
          connect={"prompt": "prompt"}, channels={"answer": "answer"})
    b.add("verify", "verification", "lexical-support-heuristic", {"min_overlap": 0.25},
          connect={"answer": "answer", "evidence": "reranked"}, channels={"assessment": "assessment"})
    b.add("proxies", "evaluation", "rag-proxies", {},
          connect={"query": "qtext", "answer": "answer", "context": "prompt"},
          channels={"proxies": "metrics"})
    _outputs_for(b, {
        "answer": "generate.answer",
        "evidence": "rerank.evidence",
        "context": "budget.context",
        "assessment": "verify.assessment",
        "proxies": "proxies.metrics",
    })


def build_fusion_graph_line(b: RecipeBuilder) -> None:
    b.add("corpus", "input", "external", {"key": "corpus_path"}, channels={"corpus_path": "value"})
    b.add("ingest", "ingestion", "local-files", {"max_file_bytes": 1_000_000},
          connect={"path": "corpus_path"}, channels={"raw_docs": "documents"})
    b.add("parse", "parsing", "default", {},
          connect={"documents": "raw_docs"}, channels={"docs": "documents"})
    b.add("chunk", "chunking", "sentence-aware", {"chunk_size": 200, "overlap_sentences": 0},
          connect={"documents": "docs"}, channels={"chunks": "chunks"})
    b.add("embed", "embedding", "feature-hashing", {"dimensions": 64},
          connect={"chunks": "chunks"}, channels={"vectors": "vectors"})
    b.add("index", "indexing", "vector-batch",
          {"path": "{index_path}", "embedding_method": "feature-hashing",
           "dimensions": 64, "top_k": 3, "min_score": 0.0},
          connect={"chunks": "chunks", "vectors": "vectors"}, channels={"handle": "handle"})
    b.add("question", "input", "query", {"key": "question", "top_k": 3},
          channels={"query_input": "query"})
    b.add("qtext", "adapter", "query-text", {},
          connect={"query": "query_input"}, channels={"qtext": "value"})
    b.add("decompose", "query_transformation", "decompose-query",
          {"max_queries": 4, "max_query_chars": 500},
          connect={"query": "qtext"}, channels={"queries": "queries"})
    b.add("multi", "retrieval", "multi-query-fusion", {"top_k": 3, "rrf_k": 60},
          connect={"queries": "queries"}, channels={"multi_evidence": "evidence"})
    b.add("hyde", "retrieval", "hyde",
          {"top_k": 3, "rrf_k": 60, "include_original": True, "max_hypothetical_chars": 1000},
          connect={"query": "qtext"}, channels={"hyde_evidence": "evidence"})
    b.add("bm25", "retrieval", "bm25", {"top_k": 3},
          connect={"query": "qtext"}, channels={"bm25_evidence": "evidence"})
    b.add("rrf", "retrieval", "rrf-fusion", {"rrf_k": 60, "top_k": 3},
          connect={"dense": "hyde_evidence", "sparse": "bm25_evidence"},
          channels={"evidence": "evidence"})
    b.add("context", "context_assembly", "rag", {},
          connect={"evidence": "evidence"}, channels={"context": "context"})
    b.add("generate", "generation", "rag", {},
          connect={"query": "qtext", "context": "context"}, channels={"answer": "answer"})
    b.add("verify", "verification", "citation-membership", {},
          connect={"answer": "answer", "evidence": "evidence"}, channels={"assessment": "assessment"})
    b.add("evolve", "evolution", "abstain-on-uncited",
          {"message": "Insufficient verifiable citations to answer reliably."},
          connect={"answer": "answer", "assessment": "assessment"}, channels={"final_answer": "answer"})
    b.add("graph_extract", "graph", "extract-triples",
          {"max_documents": 8, "max_document_chars": 4000, "max_triples": 50},
          connect={"documents": "docs"}, channels={"graph": "graph"})
    b.add("graph_paths", "graph", "query-paths",
          {"max_depth": 2, "max_branching": 25, "max_paths": 20, "direction": "both"},
          connect={"graph": "graph", "query": "qtext"}, channels={"paths": "paths"})
    _outputs_for(b, {
        "answer": "generate.answer",
        "final_answer": "evolve.answer",
        "evidence": "rrf.evidence",
        "multi_evidence": "multi.evidence",
        "paths": "graph_paths.paths",
        "assessment": "verify.assessment",
    })


def build_openai_generation_line(b: RecipeBuilder) -> None:
    b.add("corpus", "input", "external", {"key": "corpus_path"}, channels={"corpus_path": "value"})
    b.add("ingest", "ingestion", "local-files", {"max_file_bytes": 1_000_000},
          connect={"path": "corpus_path"}, channels={"raw_docs": "documents"})
    b.add("parse", "parsing", "default", {},
          connect={"documents": "raw_docs"}, channels={"docs": "documents"})
    b.add("chunk", "chunking", "hierarchical",
          {"parent_chunk_size": 400, "child_chunk_size": 120, "overlap": 20},
          connect={"documents": "docs"}, channels={"chunks": "chunks"})
    b.add("embed", "embedding", "openai-compatible",
          {"base_url": "{llm_url}", "model": "fixture-embed", "timeout": 5.0, "batch_size": 8},
          connect={"chunks": "chunks"}, channels={"vectors": "vectors"})
    b.add("index", "indexing", "vector-batch",
          {"path": "{index_path}", "embedding_method": "openai-compatible",
           "base_url": "{llm_url}", "model_name": "fixture-embed",
           "timeout": 5.0, "batch_size": 8, "top_k": 3},
          connect={"chunks": "chunks", "vectors": "vectors"}, channels={"handle": "handle"})
    b.add("question", "input", "query", {"key": "question", "top_k": 3},
          channels={"query_input": "query"})
    b.add("qtext", "adapter", "query-text", {},
          connect={"query": "query_input"}, channels={"qtext": "value"})
    b.add("retrieve", "retrieval", "index-handle", {},
          connect={"query": "qtext", "handle": "handle"}, channels={"evidence": "evidence"})
    b.add("batch", "adapter", "retrieval-batch", {},
          connect={"query": "query_input", "evidence": "evidence"}, channels={"batch": "items"})
    b.add("rerank", "reranking", "cross-encoder",
          {"model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2", "device": "cpu", "batch_size": 4},
          connect={"items": "batch"}, channels={"reranked": "items"})
    b.add("context", "context_assembly", "default",
          {"max_chars": 2000, "separator": "\n\n"},
          connect={"items": "reranked"}, channels={"generation_input": "input"})
    b.add("generate", "generation", "openai-compatible",
          {"base_url": "{llm_url}", "model": "fixture-llm", "timeout": 5.0,
           "max_tokens": 64, "temperature": 0.0},
          connect={"input": "generation_input"}, channels={"generation_output": "result"})
    b.add("text", "adapter", "generation-text", {},
          connect={"result": "generation_output"}, channels={"text": "text"})
    b.add("prefix", "transform", "prefix", {"prefix": "answer: "},
          connect={"text": "text"}, channels={"prefixed": "value"})
    b.add("normalize", "transform", "normalize", {},
          connect={"text": "prefixed"}, channels={"final_text": "value"})
    _outputs_for(b, {
        "answer": "text.text",
        "final_text": "normalize.value",
        "evidence": "retrieve.evidence",
        "context": "context.input",
        "reranked": "rerank.items",
    })


def build_rag_handle_line(b: RecipeBuilder) -> None:
    b.add("corpus", "input", "external", {"key": "corpus_path"}, channels={"corpus_path": "value"})
    b.add("index_rag", "indexing", "rag-handle", {},
          connect={"path": "corpus_path"}, channels={"handle": "handle"})
    b.add("question", "input", "query", {"key": "question", "top_k": 3},
          channels={"query_input": "query"})
    b.add("qtext", "adapter", "query-text", {},
          connect={"query": "query_input"}, channels={"qtext": "value"})
    b.add("retrieve", "retrieval", "index-handle", {},
          connect={"query": "qtext", "handle": "handle"}, channels={"evidence": "evidence"})
    b.add("rerank", "reranking", "lexical", {"query_weight": 1.0, "k1": 1.5, "b": 0.75},
          connect={"query": "qtext", "evidence": "evidence"}, channels={"reranked": "evidence"})
    b.add("context", "context_assembly", "source-diverse",
          {"top_k": 3, "max_chars": 2000, "separator": "\n\n"},
          connect={"evidence": "reranked"}, channels={"context": "context"})
    b.add("budget", "context_window", "token-budget",
          {"max_chars": 2000, "max_tokens": 128, "tokenizer_encoding": "cl100k_base"},
          connect={"context": "context"}, channels={"budgeted": "context"})
    b.add("generate", "generation", "rag", {},
          connect={"query": "qtext", "context": "budgeted"}, channels={"answer": "answer"})
    b.add("verify", "verification", "citation-membership", {},
          connect={"answer": "answer", "evidence": "reranked"}, channels={"assessment": "assessment"})
    b.add("evolve", "evolution", "abstain-on-uncited",
          {"message": "Insufficient verifiable citations to answer reliably."},
          connect={"answer": "answer", "assessment": "assessment"}, channels={"final_answer": "answer"})
    _outputs_for(b, {
        "answer": "generate.answer",
        "final_answer": "evolve.answer",
        "evidence": "rerank.evidence",
        "context": "budget.context",
        "assessment": "verify.assessment",
    })


def build_raptor_line(b: RecipeBuilder) -> None:
    b.add("corpus", "input", "external", {"key": "corpus_path"}, channels={"corpus_path": "value"})
    b.add("ingest", "ingestion", "local-files", {"max_file_bytes": 1_000_000},
          connect={"path": "corpus_path"}, channels={"raw_docs": "documents"})
    b.add("parse", "parsing", "default", {},
          connect={"documents": "raw_docs"}, channels={"docs": "documents"})
    b.add("tree", "tree", "raptor",
          {"chunk_size": 64, "overlap": 8, "max_cluster_size": 2, "max_depth": 2,
           "summary_max_chars": 200, "require_abstractive": False},
          connect={"documents": "docs"}, channels={"chunks": "chunks"})
    b.add("embed", "embedding", "feature-hashing", {"dimensions": 64},
          connect={"chunks": "chunks"}, channels={"vectors": "vectors"})
    b.add("index", "indexing", "vector-batch",
          {"path": "{index_path}", "embedding_method": "feature-hashing",
           "dimensions": 64, "top_k": 3, "min_score": 0.0},
          connect={"chunks": "chunks", "vectors": "vectors"}, channels={"handle": "handle"})
    b.add("question", "input", "query", {"key": "question", "top_k": 3},
          channels={"query_input": "query"})
    b.add("qtext", "adapter", "query-text", {},
          connect={"query": "query_input"}, channels={"qtext": "value"})
    b.add("retrieve", "retrieval", "index-handle", {},
          connect={"query": "qtext", "handle": "handle"}, channels={"evidence": "evidence"})
    b.add("context", "context_assembly", "rag", {},
          connect={"evidence": "evidence"}, channels={"context": "context"})
    b.add("generate", "generation", "rag", {},
          connect={"query": "qtext", "context": "context"}, channels={"answer": "answer"})
    _outputs_for(b, {
        "chunks": "tree.chunks",
        "evidence": "retrieve.evidence",
        "answer": "generate.answer",
    })


def build_media_table_line(b: RecipeBuilder) -> None:
    b.add("table_path", "input", "external", {"key": "table_path"}, channels={"table_path": "value"})
    b.add("ingest", "ingestion", "table-files",
          {"max_file_bytes": 1_000_000, "has_header": True, "max_rows": 1000},
          connect={"path": "table_path"}, channels={"tables": "tables"})
    b.add("to_docs", "transform", "table-to-documents", {},
          connect={"tables": "tables"}, channels={"documents": "documents"})
    b.add("parse", "parsing", "default", {},
          connect={"documents": "documents"}, channels={"parsed": "documents"})
    b.add("clean", "cleaning", "text-cleaner", {"unicode_form": "NFKC", "remove_boilerplate": False},
          connect={"documents": "parsed"}, channels={"clean": "documents"})
    b.add("chunk", "chunking", "recursive", {"chunk_size": 300, "overlap": 0},
          connect={"documents": "clean"}, channels={"chunks": "chunks"})
    b.add("embed", "embedding", "feature-hashing", {"dimensions": 64},
          connect={"chunks": "chunks"}, channels={"vectors": "vectors"})
    b.add("index", "indexing", "vector-batch",
          {"path": "{index_path}", "embedding_method": "feature-hashing",
           "dimensions": 64, "top_k": 3, "min_score": 0.0},
          connect={"chunks": "chunks", "vectors": "vectors"}, channels={"handle": "handle"})
    b.add("question", "input", "query", {"key": "question", "top_k": 3},
          channels={"query_input": "query"})
    b.add("qtext", "adapter", "query-text", {},
          connect={"query": "query_input"}, channels={"qtext": "value"})
    b.add("retrieve", "retrieval", "index-handle", {},
          connect={"query": "qtext", "handle": "handle"}, channels={"evidence": "evidence"})
    b.add("context", "context_assembly", "rag", {},
          connect={"evidence": "evidence"}, channels={"context": "context"})
    b.add("generate", "generation", "rag", {},
          connect={"query": "qtext", "context": "context"}, channels={"answer": "answer"})
    _outputs_for(b, {
        "documents": "parse.documents",
        "answer": "generate.answer",
        "evidence": "retrieve.evidence",
    })


def build_media_blob_line(b: RecipeBuilder) -> None:
    b.add("blob_path", "input", "external", {"key": "blob_path"}, channels={"blob_path": "value"})
    b.add("ingest", "ingestion", "blob-files", {"max_file_bytes": 1_000_000},
          connect={"path": "blob_path"}, channels={"blobs": "blobs"})
    b.add("parse", "parsing", "blob-text", {"encoding": "utf-8"},
          connect={"blobs": "blobs"}, channels={"documents": "documents"})
    b.add("chunk", "chunking", "recursive", {"chunk_size": 300, "overlap": 0},
          connect={"documents": "documents"}, channels={"chunks": "chunks"})
    b.add("embed", "embedding", "tfidf", {"max_features": 1000},
          connect={"chunks": "chunks"}, channels={"vectors": "vectors"})
    b.add("index", "indexing", "vector-batch",
          {"path": "{index_path}", "embedding_method": "tfidf", "max_features": 1000,
           "top_k": 3, "min_score": 0.0},
          connect={"chunks": "chunks", "vectors": "vectors"}, channels={"handle": "handle"})
    b.add("question", "input", "query", {"key": "question", "top_k": 3},
          channels={"query_input": "query"})
    b.add("qtext", "adapter", "query-text", {},
          connect={"query": "query_input"}, channels={"qtext": "value"})
    b.add("retrieve", "retrieval", "index-handle", {},
          connect={"query": "qtext", "handle": "handle"}, channels={"evidence": "evidence"})
    b.add("context", "context_assembly", "source-diverse",
          {"top_k": 3, "max_chars": 2000, "separator": "\n\n"},
          connect={"evidence": "evidence"}, channels={"context": "context"})
    b.add("prompt", "prompt", "grounded", {},
          connect={"query": "qtext", "context": "context"}, channels={"prompt": "prompt"})
    b.add("generate", "generation", "prompted", {},
          connect={"prompt": "prompt"}, channels={"answer": "answer"})
    _outputs_for(b, {
        "answer": "generate.answer",
        "evidence": "retrieve.evidence",
        "prompt": "prompt.prompt",
    })


def build_utilities_line(b: RecipeBuilder) -> None:
    b.add("left", "literal", "value", {"value": "Ada"}, channels={"left": "value"})
    b.add("right", "literal", "value", {"value": "Lovelace"}, channels={"right": "value"})
    b.add("concat", "merge", "concat", {"separator": " "},
          connect={"left": "left", "right": "right"}, channels={"joined": "value"})
    b.add("prefix", "transform", "prefix", {"prefix": "name: "},
          connect={"text": "joined"}, channels={"prefixed": "value"})
    b.add("normalize", "transform", "normalize", {},
          connect={"text": "prefixed"}, channels={"normalized": "value"})
    b.add("json_left", "input", "json", {"key": "json_left"}, channels={"left_json": "value"})
    b.add("json_right", "input", "json", {"key": "json_right"}, channels={"right_json": "value"})
    b.add("merge_json", "merge", "json-objects", {"on_conflict": "error"},
          connect={"left": "left_json", "right": "right_json"}, channels={"merged": "value"})
    b.add("metrics_in", "input", "json", {"key": "metrics_result"}, channels={"metrics_result": "value"})
    b.add("metrics", "evaluation", "retrieval-metrics", {"k": 3},
          connect={"result": "metrics_result"}, channels={"metrics": "metrics"})
    b.add("question", "input", "query", {"key": "question", "top_k": 3},
          channels={"query_input": "query"})
    b.add("qtext", "adapter", "query-text", {},
          connect={"query": "query_input"}, channels={"qtext": "value"})
    b.add("agent", "agent", "bounded-tools", {},
          connect={"task": "qtext"}, channels={"agent_result": "result"})
    b.add("answer_literal", "literal", "value",
          {"value": "Ada Lovelace created notes about the Analytical Engine."},
          channels={"answer_text": "value"})
    b.add("context_literal", "literal", "value",
          {"value": "Ada Lovelace created notes about the Analytical Engine."},
          channels={"context_text": "value"})
    b.add("proxies", "evaluation", "rag-proxies", {},
          connect={"query": "qtext", "answer": "answer_text", "context": "context_text"},
          channels={"proxies": "metrics"})
    _outputs_for(b, {
        "normalized": "normalize.value",
        "merged": "merge_json.value",
        "metrics": "metrics.metrics",
        "agent": "agent.result",
        "proxies": "proxies.metrics",
    })


def build_json_object_line(b: RecipeBuilder) -> None:
    b.add("corpus", "input", "external", {"key": "corpus_path"}, channels={"corpus_path": "value"})
    b.add("ingest", "ingestion", "local-files", {"max_file_bytes": 1_000_000},
          connect={"path": "corpus_path"}, channels={"raw_docs": "documents"})
    b.add("parse", "parsing", "default", {},
          connect={"documents": "raw_docs"}, channels={"docs": "documents"})
    b.add("chunk", "chunking", "recursive", {"chunk_size": 300, "overlap": 0},
          connect={"documents": "docs"}, channels={"chunks": "chunks"})
    b.add("question", "input", "query", {"key": "question", "top_k": 3},
          channels={"query_input": "query"})
    b.add("qtext", "adapter", "query-text", {},
          connect={"query": "query_input"}, channels={"qtext": "value"})
    b.add("retrieve", "retrieval", "rag", {},
          connect={"query": "qtext"}, channels={"evidence": "evidence"})
    b.add("context", "context_assembly", "rag", {},
          connect={"evidence": "evidence"}, channels={"context": "context"})
    b.add("prompt", "prompt", "grounded",
          {"template": "Use only this evidence:\n{context}\n\nQuestion: {query}\nReturn a JSON object."},
          connect={"query": "qtext", "context": "context"}, channels={"prompt": "prompt"})
    b.add("generate", "generation", "json-object", {},
          connect={"prompt": "prompt"}, channels={"value": "value"})
    _outputs_for(b, {
        "value": "generate.value",
        "evidence": "retrieve.evidence",
    })


FULL_LINES = {
    "baseline_text_rag": build_baseline_line,
    "contextual_prompted": build_contextual_prompted_line,
    "fusion_graph": build_fusion_graph_line,
    "openai_generation": build_openai_generation_line,
    "rag_handle": build_rag_handle_line,
    "raptor_tree": build_raptor_line,
    "media_table": build_media_table_line,
    "media_blob": build_media_blob_line,
    "utilities_agent_eval": build_utilities_line,
    "json_object_generation": build_json_object_line,
}

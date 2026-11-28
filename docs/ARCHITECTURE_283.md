# RCAG Architecture — 2.8.3

## Runtime layers

1. **Public facade and legacy pipeline** — `RAGPipeline`, `RAGConfig`, `RCAG`, and the case-sensitive `RCAG` compatibility package.
2. **Contracts** — `rcag/contracts/` contains typed stage I/O and restricted, versioned port-schema validation.
3. **Catalog and implementations** — trusted methods are registered in `StageCatalog`; pipeline YAML never imports arbitrary Python.
4. **Compiler** — `rcag/compiler/` parses, validates, normalizes, fingerprints and builds runtime-dependent artifacts.
5. **Scheduler and runtime** — `rcag/execution/scheduler.py` contains the DAG scheduler; `rcag/runtime/` contains stage execution, checkpoints, artifact loading, and graph orchestration.
6. **Transport** — `rcag/transport/` owns safe payload encoding, transfer envelopes, checksum validation, and temporary artifact lifecycle.
7. **Observability** — `ExecutionLogger` emits structured stage and transfer events without payload content.
8. **Managed API** — `ManagedRAGService` and the loopback-only bounded HTTP server expose the local runner under server-controlled storage and bearer authentication.

## Stage implementation layout

- `rcag/stages/ingestion/`: local file ingestion and parsing.
- `rcag/stages/processing/`: cleaning and metadata enrichment.
- `rcag/stages/chunking/`: recursive and hierarchical chunking.
- `rcag/stages/embedding/`: TF-IDF, Sentence Transformers, and OpenAI-compatible embedding adapters.
- `rcag/stages/indexing/`: vector-store implementations and local index capabilities.
- `rcag/stages/retrieval/`: dense/hybrid retrieval, sparse search, query transformation, graph evidence, and knowledge graph.
- `rcag/stages/generation/`: OpenAI-compatible model providers.
- `rcag/stages/quality/`: grounding, NLI adapter, and structured output validation.
- `rcag/stages/agent/`: bounded agent, tools, and memory.
- `rcag/stages/catalog.py`, `builtin_processors.py`, and `adapters.py`: wiring from declarative method definitions to trusted processors.
- `rcag/quality/`: evaluation metrics and dataset evaluation.

The original top-level module paths are compatibility shims. The class objects are imported from the organized implementation packages, so legacy and new imports resolve to the same classes. Do not add new implementations to the shim files.

## Execution data ownership

`in_process` shares objects by reference; processors must treat upstream values as read-only. Serialized transport modes create a validated copy. The runtime validates each source output before publication and validates each decoded value at the destination port. Transfer events contain metadata only.

## Compatibility

- Legacy `RAGPipeline` and `RAGConfig` remain available.
- Legacy imports such as `rcag.chunking` remain available.
- Schema-v2 plans without `pipeline.config.transport` keep the old implicit `in_process` behavior.
- New transport config is included in the normalized plan and fingerprint when explicitly provided.

## Security boundary

The DAG runtime executes only trusted registered processors. The transport codec allow-lists dataclass types and never uses pickle or dynamic imports. The managed API accepts no user-supplied paths, arbitrary YAML, processor import paths, or provider URLs. Its built-in HTTP server binds to loopback only; a separately configured TLS gateway, external authentication policy, and deployment monitoring are required before public exposure.

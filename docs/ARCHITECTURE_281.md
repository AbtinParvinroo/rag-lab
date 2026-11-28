# RCAG 2.8.1 — contract refactor and current limitations

## Runtime architecture

- `rcag/contracts/builtin_stage_methods.json` is the declarative description of built-in DAG v2 method ports, configuration keys and concurrency metadata. It is **packaged data**; only trusted Python processors in `rcag/stage_processors.py` can be executed.
- `StageCatalog` registers trusted Python `StageMethod` objects and their versioned `PortContract` objects. The compiler validates connections and independent stage contracts. Custom Python methods must be explicitly registered in application code; YAML cannot load arbitrary code or plugins.
- `GraphRuntime` validates the compiled plan against the active catalog, resolves typed input ports, calls the trusted processor, checks every declared output port and delegates scheduling to existing `StageGraph`. The graph's `fail_fast` and retry behavior is unchanged from 2.8.0.
- A project can declare an `schemas: {inputs: {port: ...}, outputs: {port: ...}}` object on stages to add a validated object schema for `JsonObject` or `Context` ports. Validation supports `type`, `properties`, `required`, `items`, `additionalProperties`. Unknown schema features are rejected. This subset is not full JSON Schema.
- Typed adapters `ContractProcessor` wrap preexisting algorithms for ingestion, parsing, cleaning, metadata, chunking, embedding, query normalization, reranking, context assembly and generation behind `StageInput[T] -> StageOutput[U]` without changing those algorithms' native APIs. They do not expose index persistence as a portable standalone Stage; `RAGPipeline.index` remains the operational indexing path.
- DAG v2 has a real file-to-vector path (including hierarchical chunking), and retains an adapter-based retrieval-to-generation path. These are not yet one fully freely composable indexing+query graph with portable index handles.

## External user products

1. **Managed mode:** existing `RAGPipeline.index/retrieve/invoke`, the local CLI, and RAG adapters remain available. A secured multi-tenant HTTP service, credentials store, production billing, job queues and resource isolation do **not** exist.
2. **Code-only export:** `rcag export-source --methods recursive tfidf lexical --output selected.zip` copies the actual selected Python implementations and their statically discoverable Python dependencies, a `wiring.py` with `create_method` and `create_processor`, a JSONL `ExecutionLogger`, and two JSON contract catalogs. ZIP contains only `.py` and `.json` files. It deliberately does **not** contain README, licenses, test data, models, Docker files, compose files or requirements. Source consumers must provide their own dependencies and security configuration. No arbitrary custom runtime callable is serialized. A method not selected is not callable via the generated wiring.

## Logging

`ExecutionLogger` records timestamp, stage, method, trace and pseudonymous user ID, status, duration, attempt count and exception *type*. It does not log prompts, source texts, API keys or exception messages. Graph runtime emits per-stage start/finish/blocked/cancelled events. Exported processors use the same JSONL logger via `InstrumentedMethod` and allow one `trace_id` to connect adjacent calls. The default exported destination is `./rcag_execution.jsonl` (created when a method is called). In-process locking prevents thread interleaving, **not** interprocess collisions; for multiple workers use a central collector or independent per-worker paths. Log retention and access controls are the deployer's responsibility.

## Reliability and security limitations

- The verification Stage checks only whether cited chunk IDs are in the supplied evidence; it explicitly records `semantic_entailment_verified=false`. The evolution Stage may abstain on unverified citations, but cannot tell whether a validly cited claim is true. No feedback-driven learning, universal hallucination measurement, entailment model, or automatic source-verification engine is available.
- The generated prompt Stage never evaluates expressions in input content. Prompt injection remains a model-level concern and is **not** solved by these templates.
- `OpenAICompatibleGenerator.generate_prompt` sends the compiled prompt to a configured provider using the original provider transport and return checks. API keys are read from an environment variable; deployment must restrict remote endpoints. Optional models/embedders still require their libraries and model files.
- The code-only export is editable source, **not a secure sandbox**. Only select and run trusted methods. The ZIP is not guaranteed to run without a customer-provided model, database, or dependency installation.
- Arbitrary third-party methods can be integrated through trusted `StageCatalog`, but compiled artifacts with custom registrations require those registrations to be available at runtime; the generic compiled artifact loader only verifies built-ins. Source exporter exports vetted built-in factories only.
- Dense/FAISS/Qdrant, model quality, Windows, cloud deployment, Docker and long-running production resource behavior require separate verification. Test success on Linux does not certify them.

## Complexity and performance

- DAG runtime's initial ready-stage scan can reach O(V^2 + E) in long graphs; topological validation is O(V + E) besides sorting. Memory for result maps is at least O(V + E + retained payloads).
- TF-IDF embedder fits locally and creates dense vectors; vector materialization is O(C × D) space for C chunks and vocabulary dimension D. Batch the data for larger corpora. Re-fitting on individual batches is not a safe substitute for one corpus-wide trained vocabulary.
- The current `ContextAssembler` uses repeated joining for candidate checks and optional token counting; worst-case text-copy behavior can be more than linear. Bound context and candidate counts in production.
- JSON schema validation is recursive over the input value and does not cap total object size; untrusted-hosted APIs must enforce request byte and complexity limits before invoking the in-process runtime.

## Product and release gates not claimed complete

Full commercial method matrix (3–5 independently verified, enterprise-proven methods **per stage**), cloud-hosted secure API, distributed job processing, arbitrary custom-code portable artifact compilation, RAPTOR and semantic GraphRAG extraction, fact-entailment verification, automatic feedback-based Evolution, cross-platform and load-test certification are **not implemented or not verified**. See `CAPABILITY_MATRIX_281.md` and release report.

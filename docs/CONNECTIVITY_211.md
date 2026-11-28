# Typed Stage Connectivity — RCAG 2.11.0

## Added typed adapters

- `input/query`: named runtime string → `QueryInput`.
- `input/index-handle`: accepts a typed IndexHandle from runtime inputs.
- `adapter/query-text`: `QueryInput` → `Text` for existing text-based retrievers.
- `adapter/retrieval-batch`: `(QueryInput, Evidence)` → `RetrievalBatch`, preserving query and evidence order.
- `adapter/generation-text`: `GenerationOutput` → `Text` for text-only downstream stages.
- `indexing/vector-batch`: consumes `ChunkBatch` and `VectorBatch`, validates exact unique ID agreement, persists vectors in SQLite, checks the configured query encoder dimension, and returns an owner-bound `IndexHandle`.

## Runnable artifact dependency injection

Generated `pipeline.py` and `PipelineRunner.run()` accept `rag`, `agent`, `index_registry`, `user_id`, `logger`, `transport`, and `transfer_root`. The per-runner default registry supports single-user local workflows; pass a shared registry and explicit owner for handles shared across artifact instances.

## Remote Stage endpoints

The remote protocol uses one authenticated route with a closed `stage_method_id` allow-list. Every method declares typed IO. Source methods (`input/external`, `input/json`, `input/query`, `input/index-handle`) receive named runtime values in the request map while their declared Stage ports remain empty. Methods requiring RAG, Agent, IndexRegistry or provider dependencies need a trusted server-side `context_factory`.

An IndexHandle is a local capability bound to its owner and registry. Remote producer/consumer calls must resolve it through the same trusted service/registry; it is not automatically portable across independent service processes.

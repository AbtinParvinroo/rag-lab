# Classic ordered Stage API (RCAG 2.12.0)

`ClassicMethodPipeline` is a linear authoring facade over the trusted Stage Catalog and the same typed runtime used by explicit DAGs. It is additive; the legacy `RAGPipeline` interface remains available.

## Stage definitions

Each Stage entry accepts `id`, `type`, `method`, and optional `config`. IDs must be unique ASCII identifiers. Method and configuration validation are delegated to the catalog. Output ports are available to later stages in list order.

## Automatic connections

For each input port:
1. An explicit `bindings` entry takes precedence.
2. Otherwise, the latest earlier output with a compatible type/version contract is selected.
3. If no compatible output exists, an input-source Stage is inserted. Its default runtime key is `<stage_id>.<port>`.

The builder never performs implicit casts. Use registered adapters (for example `adapter/query-text`, `adapter/retrieval-batch`, and `adapter/generation-text`) when a deliberate contract conversion is needed. For repeated same-type inputs, distinct upstream outputs are preferred; any missing port receives its own external source.

## Binding syntax

- `bindings={"retriever.query": "question"}` reads `inputs["question"]`.
- `bindings={"generator.input": {"input": "generation_input"}}` reads a named external value.
- `bindings={"consumer.text": {"from": "producer.value"}}` connects a specific earlier output.
- A string matching an existing prior `stage.port` reference is treated as an output reference; use `{"input": "name"}` to disambiguate an external key.

Unknown binding target ports, forward/unknown references, and incompatible contracts fail during compilation.

## Outputs and runtime context

`outputs={"answer": "generator.answer"}` selects named results. By default, all outputs from the last user-authored Stage are returned. `run(inputs, rag=..., agent=..., index_registry=..., user_id=..., logger=..., transport=...)` forwards trusted dependencies to the runtime.

The API can execute a single method by providing typed inputs for its declared ports, or compose compatible methods into a sequential chain. For branches, fan-out, and multi-path merges, use the explicit DAG authoring API.

## Validation evidence

The release validation runs every registered Stage/Method individually through this API with deterministic fixtures. The three optional dependency integrations for `tiktoken` and `sentence_transformers` are exercised using test doubles at the adapter boundary; the report distinguishes those wiring checks from tests against real optional libraries.

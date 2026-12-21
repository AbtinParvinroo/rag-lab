# Schema-2 YAML port graph contract

`rcag.compiler.compile_definition(path)` and `compile_pipeline(path)` validate
schema-2 YAML. The old version-1 schema remains accepted unchanged.

`schema_version: "2"`, `pipeline: {id, config: {max_workers, fail_fast}}`, `stages`,
`connections` and `outputs` are required (connections can be empty).
Each stage has unique `id`, `type`, `method`, optional method-specific `config`
and bounded `retry` policy (`max_attempts` 1..5, `backoff_seconds` 0..10).
Connections use exact `from: stage.output_port` and `to: stage.input_port`;
all inputs must have exactly one provider; output references must exist.
Cycles, duplicates, incompatible port contracts and unknown fields fail at compile time.

Implemented methods/ports:

| Stage / method | Inputs | Outputs | Configuration |
|---|---|---|---|
| input/external | — | value:Text | key:string required |
| literal/value | — | value:Text | value:string required |
| transform/normalize | text:Text | value:Text | — |
| transform/prefix | text:Text | value:Text | prefix:string |
| merge/concat | left:Text,right:Text | value:Text | separator:string |
| retrieval/rag | query:Text | evidence:Evidence | injected indexed RAGPipeline |
| context_assembly/rag | evidence:Evidence | context:Context | injected RAGPipeline |
| generation/rag | query:Text,context:Context | answer:Text | injected RAGPipeline |
| agent/bounded-tools | task:Text | result:AgentResult | injected authorized BoundedAgent |

RAG and Agent stages are restricted to max_workers=1, never automatic
parallel tool/model execution. No arbitrary Python callable can be loaded from
YAML. Only explicit trusted runtime injection enables RAG/Agent methods.

Commands:
```
rcag validate-pipeline examples/graph_v2.yaml
rcag compile examples/graph_v2.yaml --output ./graph.compiled
rcag inspect-artifact ./graph.compiled
rcag run-artifact ./graph.compiled graph --inputs-json '{"question":" hello  world "}'
```

`PipelineRunner(artifact_dir).run({"question": "..."})` returns `GraphExecution`
with status, named outputs and per-stage diagnostics. CLI uses JSON input only.
Compiled v2 artifact is **runtime-dependent**: install its declared RCAG package.
Port schema is deliberately limited. Version-2 plan hashes detect modifications,
not adversarial Python execution (generated Python is executable code).


## `fail_fast` and merge policy (2.8.0)

`pipeline.config.fail_fast` is a boolean, defaults to `true`, and is passed to
`StageGraph` at execution time. With `true` a required failure (including a
blocked required downstream) prevents *not-yet-started* independent stages
from starting once observed. Already-running synchronous stages are drained
and their outputs/diagnostics retained; no threads are killed. With `false`
ready independent stages continue, but stages whose required upstream output
is unavailable are marked `blocked` and never run. Explicit cancellation marks
unstarted stages `cancelled`. Any required failure yields overall `failed`;
a `partial` result is not reported as success.

Multiple upstream values must connect to **distinct** named input ports.
`merge/concat` is the only currently supported two-string merge operation.
Two upstream outputs to the same target port are a compilation error; no
implicit merge, list aggregation, or arbitrary joining is supported.

There are no optional input ports in the current v2 allowlist. A stage may
request bounded retries only for `RetryableComponentError`. Retries of model
and Agent stages are rejected by compiler. `GraphExecution.causes` retains
original Python exceptions in-process and is not JSON serialized.

## Transport and payload ownership (2.8.3)

The DAG runtime now publishes each output through a `TransferEnvelope` and validates it at the consuming port. Configure `pipeline.config.transport` to select `in_process`, `json`, `artifact`, or `auto`. In-process values are shared by reference and should be treated as immutable; serialized modes enforce a safe allow-list and reject unsupported custom objects rather than silently falling back. See [INTERSTAGE_TRANSPORT.md](INTERSTAGE_TRANSPORT.md).

## Media and tabular data contracts (2.15.0)

Typed IO now covers all supported data classes, not only text:

- `ImageBatch` (validated `ImageRecord` with content-sniffed MIME and parsed
  width/height for PNG, JPEG, GIF, BMP and WebP),
- `BlobBatch` (content-addressed `BlobRecord` with sniffed MIME and SHA-256),
- `TableBatch` (rectangular typed cells with inferred `int`/`float`/`bool`/`str`/`null` columns),
- plus existing `DocumentBatch`, `ChunkBatch`, `VectorBatch`, `RetrievalBatch` and generation contracts.

Media ingestion and bridges compose with the same typed ports:

| Stage / method | Inputs | Outputs | Optional dependency |
|---|---|---|---|
| ingestion/image-files | path:Text | images:ImageBatch | none |
| ingestion/blob-files | path:Text | blobs:BlobBatch | none |
| ingestion/table-files | path:Text | tables:TableBatch | none |
| parsing/blob-text | blobs:BlobBatch | documents:DocumentBatch | none |
| parsing/image-ocr | images:ImageBatch | documents:DocumentBatch | `pytesseract` + Pillow |
| transform/table-to-documents | tables:TableBatch | documents:DocumentBatch | none |
| embedding/image-clip | images:ImageBatch | vectors:VectorBatch | `sentence-transformers` + Pillow |

File ingress uses bounded reads, rejects symlinked entries inside input
directories, and fails on malformed headers, invalid UTF-8 tables, ragged rows
or empty inputs. Optional-dependency stages are rejected at compile time unless
the dependency is discoverable, and their runtime failures are explicit stage
errors. Table-to-document output rows are citation-ready documents that feed the
existing cleaning, chunking, embedding, retrieval and generation stages.

## Opt-in supervised modeling (2.15.0)

`rcag.stages.modeling` adds three dependency-free, standard-library-only
supervised tabular methods. They are **not** part of the built-in 86-method
catalog; a deployment opts in explicitly:

```python
from rcag.stage_catalog import standard_catalog
from rcag.stages.modeling import register_modeling_methods

catalog = register_modeling_methods(standard_catalog())
compiled = compile_graph_definition(plan, stage_catalog=catalog)
result = GraphRuntime(compiled, stage_catalog=catalog, transport=transfer).run({})
```

| Stage / method | Inputs | Outputs |
|---|---|---|
| modeling/linear-regression-fit | train:TableBatch | model:TableBatch |
| modeling/mean-baseline-fit | train:TableBatch | model:TableBatch |
| modeling/linear-regression-predict | model:TableBatch, test:TableBatch | predictions:TableBatch |

`linear-regression-fit` solves the normal equations for ordinary least squares
(optionally ridge-penalized with `ridge_lambda`), with deterministic
seeded hashing of an `id_column` for the fit/validation split, mean imputation
of missing cells, optional feature standardization, and automatic exclusion of
all-missing or zero-variance columns. `mean-baseline-fit` predicts the training
target mean on the same split and exists so the Oracle can compare a measured
baseline against the fitted model. `linear-regression-predict` re-applies the
stored imputation and scaling, optionally clips predictions to a probability
range, and reports imputed/clipped counts in its metadata.

The fitted model is itself a `TableBatch` (one row per term plus provenance
metadata: feature list, imputation values, scales, intercept, split sizes,
metrics, dataset and config fingerprints), so it crosses `json`, `artifact` and
`endpoint` transports like any other validated payload. The target column is
numeric; a 0/1 target yields a linear probability model, which is a valid
baseline but not a calibrated classifier.

Because the family is opt-in, the source exporter must be told which trusted
registrar reproduces it in the exported project; proprietary `oracle*` files
are still stripped from the archive:

```bash
rcag export-source --methods ingestion/table-files modeling/linear-regression-fit \
  --output build/modeling.zip \
  --stage-registrar modeling=rcag.stages.modeling:register_modeling_methods
```

The exported `wiring.export_stage_catalog()` returns the standard catalog plus
the declared extension families; `export_manifest.json` records the registrar
references.


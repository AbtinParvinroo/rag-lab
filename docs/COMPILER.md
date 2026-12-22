# RCAG pipeline compiler and local runtime

## Workflow

1. Write a versioned YAML pipeline using `examples/pipeline.yaml` as a starting point.
2. Validate it without indexing or calling a model:

   ```bash
   python -m rcag.cli validate-pipeline examples/pipeline.yaml
   ```
3. Compile to a portable runtime-dependent artifact:

   ```bash
   python -m rcag.cli compile examples/pipeline.yaml --output ./build/local_knowledge
   ```

4. Review `pipeline.py`, `pipeline.yaml`, `manifest.json`, `requirements.lock`, and `README.md`.
5. Install the declared runtime dependencies and execute separately:

   ```bash
   python -m pip install -r ./build/local_knowledge/requirements.lock
   python ./build/local_knowledge/pipeline.py index ./knowledge
   python ./build/local_knowledge/pipeline.py query "What does the knowledge base say?"
   python -m rcag.cli inspect-artifact ./build/local_knowledge
   ```

The compiler does not index data or call the generation endpoint. `index` and `query` are separate runtime operations. Querying loads the active generation created by indexing.

## Python API

```python
import RCAG

compiler = RCAG()
compiled = compiler.Pipeline("examples/pipeline.yaml", output_dir="./build/knowledge")
print(compiled.artifact_dir)
print(compiled.inspect()["pipeline_name"])
# Execution remains explicit:
print(compiled.index("./knowledge"))
print(compiled.query("What does the knowledge base say?"))
```

Lowercase API remains supported:

```python
from rcag import RAGConfig, RAGPipeline, compile_pipeline, validate_pipeline
```

The facade `RCAG().Pipeline(path)` compiles only by default. `execute=True` is available when the caller explicitly provides `source_path` or `query`; it is not the recommended default because compilation must not trigger expensive work unexpectedly.

## YAML schema version 1

- Root keys: `schema_version`, `pipeline`.
- Pipeline keys: `name`, optional `config`, `stages`.
- Stage keys: `id`, `type`, `method`, optional `config`, optional `depends_on`.
- Unknown keys, duplicate YAML mapping keys, duplicate stage IDs, duplicate stage types, unknown methods, invalid types, invalid dependencies, and incompatible direct-edge contracts are rejected.
- Only JSON-compatible YAML values are accepted. Use environment-variable names such as `api_key_env`; never put credentials in YAML.
- Stage types follow canonical order: ingestion, parsing, cleaning, metadata_enrichment, chunking, embedding, indexing, query_transformation, retrieval, reranking, context_assembly, generation.
- Required core stages omitted from YAML are inserted with the same defaults used by `RAGConfig`/`RAGPipeline`. Query transformation and reranking are optional. The compiler uses the existing RAG engine; it does not create a second vector store or index manager.
- The `pipeline.config` object accepts existing `RAGConfig` fields. Explicit stage method/config selections override the corresponding stage fields.

## Contract extension

`ComponentRegistry.register` remains backward compatible and accepts optional metadata:

```python
registry.register(
    "my-chunker", "chunker", MyChunker,
    capabilities={"offsets"},
    config_schema={"chunk_size": int, "overlap": int},
    stage_id="chunking",
    input_contract="DocumentBatch",
    output_contract="ChunkBatch",
    version="1.0.0",
)
```

Trusted custom implementations can be selected by YAML and run with `build_pipeline(compiled, component_registry=my_registry)` when registered in the process. Artifact generation currently rejects third-party component IDs because RCAG does not yet have a complete plugin distribution/entry-point dependency contract. It will not copy arbitrary Python files or dynamically import a class named by YAML.

`StageExecutor` provides a typed `StageInput` / `StageOutput` boundary for extension authors. Built-in RAG runtime calls also validate actual return types at ingestion, parsing, cleaning, metadata, chunking, retrieval, reranking, context, and generation boundaries.

## Artifact format

- `pipeline.py`: generated readable Python, including explicit stage selections and `index`/`query` functions.
- `pipeline.yaml`: normalized, expanded pipeline definition.
- `manifest.json`: RCAG/schema versions, effective config, selected component IDs/versions, contracts, declared dependencies, and SHA-256 hashes for artifact files.
- `requirements.lock`: direct RCAG distribution/extras declaration (not a full transitive hash lock).
- `README.md`: target-system execution notes.
- `License.md`: proprietary license shipped with the generated artifact.
- `Dockerfile`, `.dockerignore`, `.gitignore`, `.env.example`, `.env.production.example`, `compose.yaml`, and `deploy/k8s/*`: deployment scaffolding with a non-root runtime, read-only container defaults, development/production environment templates, and Kubernetes manifests. They are templates, not a verified deployment.
- A deterministic ZIP archive of the same files is generated next to the artifact directory.

Schema-v2 DAG artifacts include `License.md` and the same deployment templates in addition to `graph_plan.json`, `pipeline.py`, `README.md`, and `requirements.lock`.

Artifacts depend on the installed RCAG runtime and any declared extras. They do not include model weights, provider services, or external data. Relative index paths are resolved from the artifact directory. Absolute database/embedder paths are rejected for portable artifact generation.

Artifact hashes are integrity checks, not a security sandbox or proof of trusted origin. Review generated Python before executing it.

## RCAG 2.6.1 validation

The generated script and `PipelineRunner` refuse RCAG runtime-version mismatches.
Recompile artifacts generated with an earlier RCAG version. Direct script execution
validates the artifact manifest's SHA-256 entries; the manifest is not signed and
does not establish the publisher's identity. Tokenizer extras are inferred from
the *effective* context settings (both pipeline-level and stage-level).

## Version 2: explicit DAG

For explicit branch/merge graphs, see [V2_PIPELINES](V2_PIPELINES.md). Version 1 behavior is preserved; its canonical RAG runtime has not been replaced with graph scheduling.

## Inter-stage transport (2.8.3)

Schema-v2 pipelines may set `pipeline.config.transport` to `in_process`, `json`, `artifact`, or `auto`. The compiler validates mode and byte limits and includes explicit settings in the normalized plan fingerprint. Older plans that omit this field retain their original normalized config and in-process behavior. See [INTERSTAGE_TRANSPORT.md](INTERSTAGE_TRANSPORT.md) for wire contracts, checksum validation, supported values, cleanup, and limitations.

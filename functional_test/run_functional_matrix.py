"""Run the practical functional matrix for every RAG stage method.

Usage (from the repository root, with a Python environment that can import rcag):

    python functional_test/run_functional_matrix.py

The script executes real local pipelines (fixture loopback OpenAI-compatible
server, SQLite RAGPipeline/IndexRegistry, BoundedAgent), writes
``functional_test/results.json`` and ``functional_test/REPORT.md``, and prints a
short summary. Failures are reported with their exact measured error; nothing
is stubbed or mocked at the stage boundary.
"""
from __future__ import annotations

import json
import platform
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rcag.agent import AgentResult  # noqa: E402
from rcag.compiler.dag_v2 import compile_graph_definition  # noqa: E402
from rcag.contracts.stage_io import (  # noqa: E402
    BlobBatch, ChunkBatch, DocumentBatch, GenerationInput, GenerationOutput,
    ImageBatch, QueryInput, RetrievalBatch, TableBatch, VectorBatch,
)
from rcag.core import Chunk, Document, RetrievedChunk  # noqa: E402
from rcag.index_handles import IndexRegistry  # noqa: E402
from rcag.runtime.graph_runtime import GraphRuntime  # noqa: E402
from rcag.stage_catalog import standard_catalog  # noqa: E402

from fixtures import (  # noqa: E402
    FACT, QUESTION, FixtureAccessor, build_agent, build_rag, build_typed_inputs,
    create_corpora, start_fixture_server, stop_fixture_server,
)
from recipes import (  # noqa: E402
    FULL_LINES, METHOD_SPECS, RecipeBuilder, build_sweep_line,
)

OWNER = "functional-test-owner"


def _truncate(value: str, limit: int = 240) -> str:
    return value if len(value) <= limit else value[: limit - 1] + "…"


def summarize_value(value, depth: int = 0):
    """Convert a stage output into a compact JSON-safe measured summary."""
    if isinstance(value, str):
        return _truncate(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        if isinstance(value.get("text"), str) and isinstance(value.get("evidence"), (list, tuple)):
            evidence = value["evidence"]
            return {
                "text": _truncate(value["text"]),
                "evidence_count": len(evidence),
                "evidence_ids": [getattr(item, "chunk_id", None) for item in evidence[:5]],
            }
        return {str(key): summarize_value(item, depth + 1) for key, item in list(value.items())[:12]}
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, str) for item in value):
            return [_truncate(item) for item in value[:5]]
        return {"count": len(value), "items": [summarize_value(item, depth + 1) for item in value[:3]]}
    if isinstance(value, DocumentBatch):
        return {
            "count": len(value.documents),
            "documents": [
                {"doc_id": item.doc_id, "source": item.source, "text": _truncate(item.text)}
                for item in value.documents[:3]
            ],
        }
    if isinstance(value, ChunkBatch):
        return {
            "count": len(value.chunks),
            "chunks": [
                {"chunk_id": item.chunk_id, "text": _truncate(item.text)}
                for item in value.chunks[:3]
            ],
        }
    if isinstance(value, VectorBatch):
        return {
            "count": len(value.vectors),
            "ids": list(value.ids[:5]),
            "dimension": len(value.vectors[0]) if value.vectors else 0,
        }
    if isinstance(value, ImageBatch):
        return {
            "count": len(value.images),
            "images": [
                {"image_id": item.image_id, "mime": item.mime, "width": item.width, "height": item.height}
                for item in value.images[:3]
            ],
        }
    if isinstance(value, BlobBatch):
        return {
            "count": len(value.blobs),
            "blobs": [
                {"blob_id": item.blob_id, "filename": item.filename, "mime": item.mime, "bytes": len(item.data)}
                for item in value.blobs[:3]
            ],
        }
    if isinstance(value, TableBatch):
        return {
            "columns": list(value.columns),
            "row_count": len(value.rows),
            "first_row": list(value.rows[0]) if value.rows else None,
        }
    if isinstance(value, QueryInput):
        return {"query": value.query, "top_k": value.top_k}
    if isinstance(value, GenerationInput):
        return {"query": value.query, "context": _truncate(value.context), "sources": len(value.sources)}
    if isinstance(value, GenerationOutput):
        return {"text": _truncate(value.text), "usage": value.usage}
    if isinstance(value, RetrievalBatch):
        return {
            "query": value.query,
            "chunks": [
                {"chunk_id": item.chunk_id, "score": item.score, "text": _truncate(item.text)}
                for item in value.chunks[:3]
            ],
        }
    if isinstance(value, AgentResult):
        return {
            "status": value.status,
            "answer": _truncate(value.answer or ""),
            "steps": value.steps,
            "observations": len(value.observations),
        }
    if isinstance(value, RetrievedChunk):
        return {"chunk_id": value.chunk_id, "score": value.score, "text": _truncate(value.text)}
    if isinstance(value, Chunk):
        return {"chunk_id": value.chunk_id, "text": _truncate(value.text)}
    if hasattr(value, "identifier") and hasattr(value, "backend") and hasattr(value, "generation"):
        return {"backend": value.backend, "generation": value.generation}
    return _truncate(repr(value))


def classify_failure(error_type: str, message: str) -> str:
    lowered = message.casefold()
    if "tesseract" in lowered or "ocr failed" in lowered:
        return "environment_gap:tesseract"
    if any(token in lowered for token in (
        "we couldn't connect", "connectionerror", "localentrynotfound",
        "offline mode", "max retries", "timed out", "timeout",
    )):
        return "environment_gap:model_or_network"
    if "requires optional dependency" in lowered or "optional" in lowered and "dependency" in lowered:
        return "environment_gap:optional_dependency"
    if "incompatible contracts" in lowered or "missing input port" in lowered:
        return "contract_incompatibility"
    return "runtime_error"


class RunEnv:
    def __init__(self, root: Path, llm_url: str):
        self.root = root
        self.llm_url = llm_url
        self.corpora = create_corpora(root / "corpora")
        self.image_bytes = (self.corpora["image"] / "diagram.png").read_bytes()
        self.base_inputs = build_typed_inputs(self.corpora, self.image_bytes)
        self.lines_dir = root / "lines"
        self.lines_dir.mkdir(parents=True, exist_ok=True)
        self.line_counter = 0


def execute_line(env: RunEnv, name: str, build) -> dict:
    """Compile and execute one real DAG line, returning a measured record."""
    env.line_counter += 1
    workdir = env.lines_dir / f"{env.line_counter:04d}_{name}"
    workdir.mkdir(parents=True, exist_ok=True)
    builder = RecipeBuilder(name, env, workdir)
    started = time.perf_counter()
    record = {
        "name": name,
        "status": "failed",
        "phase": None,
        "error_type": None,
        "error_message": None,
        "errors": {},
        "classification": None,
        "outputs": {},
        "duration_seconds": 0.0,
    }
    try:
        build(builder)
    except Exception as exc:
        record.update({
            "phase": "recipe_build",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "classification": "harness_error",
            "duration_seconds": time.perf_counter() - started,
        })
        return record

    registry = IndexRegistry()
    rag = None
    try:
        rag = build_rag(workdir / "rag", env.llm_url, env.corpora["text"])
        registry_inputs = dict(builder.external_inputs)
        registry_inputs["handle"] = registry.register(
            owner=OWNER, backend="fixture", generation="fixture-generation",
            accessor=FixtureAccessor(),
        )
        raw = {
            "schema_version": "2",
            "pipeline": {
                "id": name,
                "config": {"max_workers": 1, "fail_fast": True},
            },
            "stages": builder.stages,
            "connections": builder.connections,
            "outputs": builder.outputs,
        }
        try:
            compiled = compile_graph_definition(raw)
        except Exception as exc:
            record.update({
                "phase": "compile",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "classification": "contract_incompatibility" if "contract" in str(exc).casefold() else "compile_error",
                "duration_seconds": time.perf_counter() - started,
            })
            return record

        try:
            execution = GraphRuntime(
                compiled,
                rag=rag,
                agent=env.agent,
                index_registry=registry,
                user_id=OWNER,
            ).run(registry_inputs)
        except Exception as exc:
            record.update({
                "phase": "run_exception",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "classification": classify_failure(type(exc).__name__, str(exc)),
                "duration_seconds": time.perf_counter() - started,
            })
            return record

        record["stage_order"] = execution.diagnostics.get("stage_order", [])
        if execution.status == "succeeded":
            record["status"] = "passed"
            record["outputs"] = {
                key: summarize_value(value) for key, value in execution.outputs.items()
            }
        else:
            errors = dict(execution.diagnostics.get("errors", {}))
            record["phase"] = "run"
            record["errors"] = errors
            record["failed_stages"] = execution.diagnostics.get("failed_stages", [])
            causes = execution.causes
            first_stage = next(iter(errors), None)
            cause = causes.get(first_stage) if first_stage else None
            if cause is not None:
                record["error_type"] = type(cause).__name__
                record["error_message"] = str(cause)
                record["classification"] = classify_failure(type(cause).__name__, str(cause))
            elif errors:
                message = next(iter(errors.values()))
                record["error_type"] = "StageFailure"
                record["error_message"] = message
                record["classification"] = classify_failure("StageFailure", message)
            else:
                record["error_type"] = "PipelineFailure"
                record["error_message"] = f"pipeline status {execution.status}"
                record["classification"] = "runtime_error"
    finally:
        try:
            if rag is not None:
                rag.close()
        finally:
            registry.close()
        record["duration_seconds"] = round(time.perf_counter() - started, 3)
    return record


# ---------------------------------------------------------------------------
# Combination matrix builders
# ---------------------------------------------------------------------------

TEXT_EMBEDDERS = [
    "embedding/feature-hashing",
    "embedding/tfidf",
    "embedding/openai-compatible",
    "embedding/contextualized-text",
    "embedding/sentence-transformers",
]
RETRIEVAL_EVIDENCE_METHODS = [
    "retrieval/rag",
    "retrieval/bm25",
    "retrieval/hyde",
    "retrieval/index-handle",
    "retrieval/score-threshold",
    "retrieval/rrf-fusion",
    "retrieval/multi-query-fusion",
]


def _add_evidence_source(b: RecipeBuilder, method_id: str, channel: str = "m_evidence") -> None:
    method = method_id.split("/", 1)[1]
    spec = METHOD_SPECS[method_id]
    if method_id in ("retrieval/rag", "retrieval/bm25", "retrieval/hyde"):
        b.ensure("query_text")
        b.add("ret", "retrieval", method, spec["config"],
              connect={"query": "query_text"}, channels={channel: "evidence"})
    elif method_id == "retrieval/index-handle":
        b.ensure("query_text")
        b.ensure("index_handle")
        b.add("ret", "retrieval", method, spec["config"],
              connect={"query": "query_text", "handle": "index_handle"},
              channels={channel: "evidence"})
    elif method_id == "retrieval/score-threshold":
        b.ensure("query_text")
        b.add("ret_base", "retrieval", "rag", {},
              connect={"query": "query_text"}, channels={"raw_evidence": "evidence"})
        b.add("ret", "retrieval", method, spec["config"],
              connect={"evidence": "raw_evidence"}, channels={channel: "evidence"})
    elif method_id == "retrieval/rrf-fusion":
        b.ensure("evidence")
        b.ensure("bm25_evidence")
        b.add("ret", "retrieval", method, spec["config"],
              connect={"dense": "evidence", "sparse": "bm25_evidence"},
              channels={channel: "evidence"})
    elif method_id == "retrieval/multi-query-fusion":
        b.ensure("decomposed_queries")
        b.add("ret", "retrieval", method, spec["config"],
              connect={"queries": "decomposed_queries"}, channels={channel: "evidence"})
    else:
        raise KeyError(method_id)


def _safe(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text)


def run_matrix(env: RunEnv, group: str, cases: list[tuple[str, object]], results: list[dict]) -> None:
    for label, build in cases:
        record = execute_line(env, f"combo_{group}_{_safe(label)}", build)
        record["kind"] = "combination"
        record["group"] = group
        record["case"] = label
        results.append(record)


def build_combination_cases() -> dict[str, list[tuple[str, object]]]:
    catalog = standard_catalog()
    cases: dict[str, list[tuple[str, object]]] = {}

    chunkers = [m for m in catalog.methods("chunking")]
    chunk_embed = []
    for chunker in chunkers:
        for embedder_id in TEXT_EMBEDDERS:
            _, embedder = embedder_id.split("/", 1)

            def build(b, chunker=chunker, embedder_id=embedder_id, embedder=embedder):
                b.ensure("documents")
                cspec = METHOD_SPECS[f"chunking/{chunker.method}"]
                es = METHOD_SPECS[embedder_id]
                b.add("chunk", "chunking", chunker.method, cspec["config"],
                      connect={"documents": "documents"}, channels={"m_chunks": "chunks"})
                b.add("embed", "embedding", embedder, es["config"],
                      connect={"chunks": "m_chunks"}, channels={"m_vectors": "vectors"})
                b.output("chunk.chunks", "chunks")
                b.output("embed.vectors", "vectors")

            chunk_embed.append((f"{chunker.method}__{embedder}", build))
    cases["chunking_x_embedding"] = chunk_embed

    retrieval_rerank = []
    for retrieval_id in RETRIEVAL_EVIDENCE_METHODS:
        for reranker in ("lexical", "mmr"):
            def build(b, retrieval_id=retrieval_id, reranker=reranker):
                _add_evidence_source(b, retrieval_id)
                b.ensure("query_text")
                rspec = METHOD_SPECS[f"reranking/{reranker}"]
                b.add("rerank", "reranking", reranker, rspec["config"],
                      connect={"query": "query_text", "evidence": "m_evidence"},
                      channels={"out_evidence": "evidence"})
                b.output("rerank.evidence", "evidence")
            retrieval_rerank.append((f"{retrieval_id.split('/')[1]}__{reranker}", build))
        def build_cross(b, retrieval_id=retrieval_id):
            _add_evidence_source(b, retrieval_id)
            b.ensure("query_input")
            b.add("batch", "adapter", "retrieval-batch", {},
                  connect={"query": "query_input", "evidence": "m_evidence"},
                  channels={"m_batch": "items"})
            spec = METHOD_SPECS["reranking/cross-encoder"]
            b.add("rerank", "reranking", "cross-encoder", spec["config"],
                  connect={"items": "m_batch"}, channels={"out_items": "items"})
            b.output("rerank.items", "items")
        retrieval_rerank.append((f"{retrieval_id.split('/')[1]}__cross-encoder", build_cross))
    cases["retrieval_x_reranking"] = retrieval_rerank

    retrieval_context = []
    for retrieval_id in RETRIEVAL_EVIDENCE_METHODS:
        for assembly in ("rag", "source-diverse"):
            def build(b, retrieval_id=retrieval_id, assembly=assembly):
                _add_evidence_source(b, retrieval_id)
                spec = METHOD_SPECS[f"context_assembly/{assembly}"]
                b.add("context", "context_assembly", assembly, spec["config"],
                      connect={"evidence": "m_evidence"}, channels={"m_context": "context"})
                b.output("context.context", "context")
            retrieval_context.append((f"{retrieval_id.split('/')[1]}__{assembly}", build))
    cases["retrieval_x_context_assembly"] = retrieval_context

    window_generation = []
    for window in ("character-budget", "token-budget", "relevance-compression"):
        for generation in ("rag", "prompted"):
            def build(b, window=window, generation=generation):
                b.ensure("query_text")
                b.ensure("context")
                wspec = METHOD_SPECS[f"context_window/{window}"]
                connect = {"context": "context"}
                if window == "relevance-compression":
                    connect["query"] = "query_text"
                b.add("window", "context_window", window, wspec["config"],
                      connect=connect, channels={"m_context": "context"})
                if generation == "rag":
                    b.add("generate", "generation", "rag", {},
                          connect={"query": "query_text", "context": "m_context"},
                          channels={"answer": "answer"})
                    b.output("generate.answer", "answer")
                else:
                    b.add("prompt", "prompt", "grounded", {},
                          connect={"query": "query_text", "context": "m_context"},
                          channels={"prompt": "prompt"})
                    b.add("generate", "generation", "prompted", {},
                          connect={"prompt": "prompt"}, channels={"answer": "answer"})
                    b.output("generate.answer", "answer")
                b.output("window.context", "context")
            window_generation.append((f"{window}__{generation}", build))
    cases["context_window_x_generation"] = window_generation
    return cases


def main() -> int:
    started = time.perf_counter()
    catalog = standard_catalog()
    catalog_methods = {f"{spec.stage_type}/{spec.method}": spec for spec in catalog.methods()}
    missing_specs = sorted(set(catalog_methods) - set(METHOD_SPECS))
    extra_specs = sorted(set(METHOD_SPECS) - set(catalog_methods))
    if missing_specs or extra_specs:
        print(f"recipe/spec mismatch: missing={missing_specs} extra={extra_specs}")
        return 2

    temp_base = Path(tempfile.gettempdir()) / "opencode"
    temp_base.mkdir(parents=True, exist_ok=True)
    server, llm_url, server_thread = start_fixture_server()
    executor, agent = build_agent()
    results: list[dict] = []
    sweep_records: list[dict] = []
    full_records: list[dict] = []
    combination_records: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="rcag-functional-", dir=str(temp_base)) as temp_dir:
        env = RunEnv(Path(temp_dir), llm_url)
        env.agent = agent
        try:
            # 1) Single-stage method sweep: every catalog method in a fixed
            #    family line, with kind-compatible surrounding wiring.
            for method_id in sorted(catalog_methods):
                spec = catalog_methods[method_id]
                name = f"sweep_{_safe(method_id)}"
                record = execute_line(
                    env, name,
                    lambda b, method_id=method_id, spec=spec: build_sweep_line(b, method_id, spec),
                )
                record["kind"] = "sweep"
                record["method"] = method_id
                record["stage_type"] = spec.stage_type
                record["optional_dependency"] = spec.optional_dependency
                sweep_records.append(record)

            # 2) Full multi-stage lines combining compatible methods.
            for line_name, builder_fn in FULL_LINES.items():
                record = execute_line(env, f"full_{_safe(line_name)}", builder_fn)
                record["kind"] = "full_line"
                record["line"] = line_name
                full_records.append(record)

            # 3) Bounded pairwise/adjacent-stage combination matrices.
            for group, cases in build_combination_cases().items():
                run_matrix(env, group, cases, combination_records)
        finally:
            executor.close()
            stop_fixture_server(server, server_thread)

    results = sweep_records + full_records + combination_records
    sweep_passed = sum(1 for r in sweep_records if r["status"] == "passed")
    full_passed = sum(1 for r in full_records if r["status"] == "passed")
    combo_passed = sum(1 for r in combination_records if r["status"] == "passed")

    try:
        import rcag
        version = getattr(rcag, "__version__", "unknown")
    except Exception:
        version = "unknown"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "rcag_version": version,
            "fixture_llm_url": llm_url,
            "fixture_http_hits": len(getattr(__import__("fixtures"), "FixtureHandler").hits),
        },
        "summary": {
            "catalog_methods": len(catalog_methods),
            "sweep": {"total": len(sweep_records), "passed": sweep_passed, "failed": len(sweep_records) - sweep_passed},
            "full_lines": {"total": len(full_records), "passed": full_passed, "failed": len(full_records) - full_passed},
            "combinations": {"total": len(combination_records), "passed": combo_passed, "failed": len(combination_records) - combo_passed},
            "total_seconds": round(time.perf_counter() - started, 2),
        },
        "sweep": sweep_records,
        "full_lines": full_records,
        "combinations": combination_records,
    }
    results_path = HERE / "results.json"
    results_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(payload, HERE / "REPORT.md")
    print(json.dumps(payload["summary"], indent=2))
    print(f"wrote {results_path}")
    return 0


def write_report(payload: dict, path: Path) -> None:
    lines: list[str] = []
    summary = payload["summary"]
    lines.append("# Functional stage-method matrix report")
    lines.append("")
    lines.append(f"Generated: {payload['generated_at']}")
    lines.append(f"Environment: Python {payload['environment']['python']} on {payload['environment']['platform']}, rcag {payload['environment']['rcag_version']}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Catalog methods exercised in single-stage sweep: **{summary['sweep']['total']}** (passed **{summary['sweep']['passed']}**, failed **{summary['sweep']['failed']}**)")
    lines.append(f"- Full multi-stage lines: **{summary['full_lines']['total']}** (passed **{summary['full_lines']['passed']}**, failed **{summary['full_lines']['failed']}**)")
    lines.append(f"- Bounded combination cases: **{summary['combinations']['total']}** (passed **{summary['combinations']['passed']}**, failed **{summary['combinations']['failed']}**)")
    lines.append(f"- Total wall time: {summary['total_seconds']}s")
    lines.append("")

    lines.append("## Single-stage sweep failures")
    lines.append("")
    failures = [r for r in payload["sweep"] if r["status"] != "passed"]
    if not failures:
        lines.append("All 86 catalog methods executed successfully in their family sweep line.")
    else:
        lines.append("| Method | Phase | Error | Classification |")
        lines.append("|---|---|---|---|")
        for r in failures:
            message = (r.get("error_message") or "").replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{r['method']}` | {r.get('phase')} | {r.get('error_type')}: {message} | {r.get('classification')} |")
    lines.append("")

    lines.append("## Full-line results")
    lines.append("")
    lines.append("| Line | Status | Key measured output |")
    lines.append("|---|---|---|")
    for r in payload["full_lines"]:
        outputs = r.get("outputs", {})
        key_bits = []
        for key in ("answer", "final_answer", "assessment", "proxies", "evidence", "paths"):
            if key in outputs:
                key_bits.append(f"{key}={json.dumps(outputs[key], ensure_ascii=False)[:160]}")
        if not key_bits and outputs:
            key_bits.append(f"{next(iter(outputs))}={json.dumps(outputs[next(iter(outputs))], ensure_ascii=False)[:160]}")
        detail = "; ".join(key_bits) if r["status"] == "passed" else f"{r.get('error_type')}: {r.get('error_message')}"
        detail = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{r['line']}` | {r['status']} | {detail[:320]} |")
    lines.append("")

    lines.append("## Combination matrices")
    lines.append("")
    groups: dict[str, list[dict]] = {}
    for r in payload["combinations"]:
        groups.setdefault(r["group"], []).append(r)
    for group, records in groups.items():
        passed = sum(1 for r in records if r["status"] == "passed")
        lines.append(f"### {group}: {passed}/{len(records)} passed")
        lines.append("")
        failed = [r for r in records if r["status"] != "passed"]
        if failed:
            lines.append("| Case | Phase | Error | Classification |")
            lines.append("|---|---|---|---|")
            for r in failed:
                message = (r.get("error_message") or "").replace("|", "\\|").replace("\n", " ")
                lines.append(f"| `{r['case']}` | {r.get('phase')} | {r.get('error_type')}: {message} | {r.get('classification')} |")
            lines.append("")
        else:
            lines.append("All cases in this matrix passed.")
            lines.append("")

    lines.append("## Interpretation notes")
    lines.append("")
    lines.append("- A sweep/full-line/combination status of `passed` means the compiled DAG executed and all declared stage outputs passed contract validation. It does not by itself assert semantic answer quality.")
    lines.append("- `assessment` statuses such as `unverified` or proxy metrics with `semantic_judgment_performed: false` are method outputs, not execution failures.")
    lines.append("- Optional dependency or external-binary gaps (for example Tesseract OCR or model downloads) are reported with their exact measured exception.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

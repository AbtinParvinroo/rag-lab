from __future__ import annotations
"""Run a connected text-RAG pilot with minimal dependencies and deterministic generation.

Real components: local file ingestion, parsing, cleaning, recursive chunking,
feature-hashing embeddings, SQLite vector indexing/retrieval, context assembly,
DAG/classic orchestration, and four payload transport modes.
Mocked component: final answer generator only. No external model/network is used.
"""
import argparse
import json
import tempfile
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rcag.classic_methods import ClassicMethodPipeline
from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.index_handles import IndexRegistry
from rcag.runtime.graph_runtime import GraphRuntime

FACT = "Ada Lovelace created notes about the Analytical Engine."
CORPUS_TEXT = FACT + " The pilot corpus contains this verified fact for retrieval. This sentence makes the document self-contained."
QUESTION = "What did Ada Lovelace create?"

class DeterministicGenerator:
    def generate(self, query: str, context: str) -> str:
        if not query.strip() or not context.strip():
            raise ValueError("pilot generator requires non-empty query and context")
        return f"ANSWER: {context}"

class DeterministicContextAssembler:
    def assemble(self, evidence):
        items = list(evidence)
        return "\n\n".join(item.text for item in items), items

class PilotRagContext:
    def __init__(self):
        self.generator = DeterministicGenerator()
        self.context_assembler = DeterministicContextAssembler()
        self.config = SimpleNamespace(vector_store_id="sqlite", metadata_filter=None)
        self.embedder = None
        self._active_generation = "text-rag-pilot"
    def index(self, path):
        self._active_generation = "text-rag-pilot"
    def retrieve(self, query):
        raise AssertionError("Expected real retrieval from the SQLite index handle")


def stages(index_path: Path):
    return [
        {"id":"corpus", "type":"input", "method":"external", "config":{"key":"corpus_path"}},
        {"id":"ingest", "type":"ingestion", "method":"local-files", "config":{"max_file_bytes":100000}},
        {"id":"parse", "type":"parsing", "method":"default"},
        {"id":"clean", "type":"cleaning", "method":"text-cleaner", "config":{"unicode_form":"NFKC", "remove_boilerplate":False}},
        {"id":"chunk", "type":"chunking", "method":"recursive", "config":{"chunk_size":300, "overlap":0}},
        {"id":"embed", "type":"embedding", "method":"feature-hashing", "config":{"dimensions":128}},
        {"id":"index", "type":"indexing", "method":"vector-batch", "config":{"path":str(index_path), "embedding_method":"feature-hashing", "dimensions":128, "top_k":3}},
        {"id":"question", "type":"input", "method":"query", "config":{"key":"question", "top_k":3}},
        {"id":"normalize_query", "type":"query_transformation", "method":"normalize-query"},
        {"id":"query_text", "type":"adapter", "method":"query-text"},
        {"id":"retrieve", "type":"retrieval", "method":"index-handle"},
        {"id":"context", "type":"context_assembly", "method":"rag"},
        {"id":"generate", "type":"generation", "method":"rag"},
    ]

CONNECTIONS = [
    {"from":"corpus.value", "to":"ingest.path"},
    {"from":"ingest.documents", "to":"parse.documents"},
    {"from":"parse.documents", "to":"clean.documents"},
    {"from":"clean.documents", "to":"chunk.documents"},
    {"from":"chunk.chunks", "to":"embed.chunks"},
    {"from":"chunk.chunks", "to":"index.chunks"},
    {"from":"embed.vectors", "to":"index.vectors"},
    {"from":"question.query", "to":"normalize_query.query"},
    {"from":"normalize_query.query", "to":"query_text.query"},
    {"from":"query_text.value", "to":"retrieve.query"},
    {"from":"index.handle", "to":"retrieve.handle"},
    {"from":"retrieve.evidence", "to":"context.evidence"},
    {"from":"query_text.value", "to":"generate.query"},
    {"from":"context.context", "to":"generate.context"},
]

def check_outputs(result):
    assert result.status == "succeeded", getattr(result, "diagnostics", None)
    assert result.diagnostics.get("errors") == {}, result.diagnostics
    evidence = result.outputs["evidence"]
    context = result.outputs["context"]
    answer = result.outputs["answer"]
    evidence_text = "\n".join(item.text for item in evidence)
    assert evidence, "retrieval produced no evidence"
    assert "Analytical Engine" in evidence_text, evidence_text
    assert context["text"].strip(), context
    assert "Analytical Engine" in answer, answer
    assert answer.startswith("ANSWER:"), answer
    return {"status":"PASS", "evidence_count":len(evidence), "evidence_contains_target_fact":"Analytical Engine" in evidence_text,
            "context_chars":len(context["text"]), "answer":answer, "answer_contains_target_fact":"Analytical Engine" in answer}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="pilot-results/text_rag_connected_runs.json")
    args = ap.parse_args()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for api in ("dag", "classic"):
        for transport in ("in_process", "json", "artifact", "auto"):
            with tempfile.TemporaryDirectory(prefix=f"rcag-pilot-{api}-{transport}-") as td:
                root = Path(td)
                corpus = root / "corpus"
                corpus.mkdir()
                (corpus / "facts.txt").write_text(CORPUS_TEXT, encoding="utf-8")
                index_path = root / "index.sqlite3"
                registry = IndexRegistry()
                try:
                    rag = PilotRagContext()
                    if api == "dag":
                        graph = {
                            "schema_version": "2",
                            "pipeline": {"id": "text_rag_pilot", "config": {
                                "max_workers": 1, "fail_fast": True,
                                "transport": {"mode": transport, "inline_threshold_bytes": 128, "max_payload_bytes": 2000000},
                            }},
                            "stages": stages(index_path),
                            "connections": CONNECTIONS,
                            "outputs": [
                                {"from": "retrieve.evidence", "name": "evidence"},
                                {"from": "context.context", "name": "context"},
                                {"from": "generate.answer", "name": "answer"},
                            ],
                        }
                        compiled = compile_graph_definition(graph)
                        result = GraphRuntime(compiled, rag=rag, index_registry=registry, user_id="pilot-user",
                                              transfer_root=str(root / "transfers")).run({"corpus_path":str(corpus),"question":QUESTION})
                    else:
                        classic_stages = [s for s in stages(index_path) if s["id"] != "corpus"]
                        pipeline = ClassicMethodPipeline(classic_stages, bindings={"ingest.path":"corpus_path"},
                            outputs={"evidence":"retrieve.evidence","context":"context.context","answer":"generate.answer"},
                            transport={"mode":transport,"inline_threshold_bytes":128,"max_payload_bytes":2000000})
                        result = pipeline.run({"corpus_path":str(corpus),"question":QUESTION}, rag=rag, index_registry=registry,
                                              user_id="pilot-user", transfer_root=str(root / "transfers"))
                    check = check_outputs(result)
                    if not index_path.exists():
                        raise AssertionError("index SQLite file was not materialized")
                    rows.append({"api":api,"transport":transport,**check,"index_file_created":True})
                    print(f"PASS api={api} transport={transport} evidence={check['evidence_count']} answer_fact={check['answer_contains_target_fact']}")
                except Exception as exc:
                    rows.append({"api":api,"transport":transport,"status":"FAIL","error":f"{type(exc).__name__}: {exc}"})
                    print(f"FAIL api={api} transport={transport}: {type(exc).__name__}: {exc}")
                finally:
                    registry.close()
    report = {"project":"RCAG", "version":"2.13.0", "pilot":"connected text RAG", "generator":"deterministic test double",
              "real_components":["local-files ingestion","default parsing","text-cleaner","recursive chunking","feature-hashing embedding",
                "SQLite vector indexing","index-handle retrieval","context assembly","DAG/classic orchestration","transport"],
              "external_network_used":False,"runs":rows,"passed":sum(r["status"]=="PASS" for r in rows),
              "failed":sum(r["status"]!="PASS" for r in rows)}
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(f"SUMMARY passed={report['passed']} failed={report['failed']}")
    print(f"REPORT {output}")
    if report["failed"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()

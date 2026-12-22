import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rcag.core import ComponentError, ConfigurationError, Document
from rcag.contracts import DocumentBatch, StageContext, StageInput, StageOutput, VectorBatch
from rcag.runtime import StageExecutor, PipelineRunner
from rcag.compiler import compile_pipeline, validate_pipeline, inspect_artifact, build_pipeline
from rcag.registry import ComponentRegistry
from rcag.stages.base import BaseStageProcessor, ProcessorMetadata
from rcag.chunking import RecursiveChunker

try:
    import yaml  # noqa: F401
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

PIPELINE_YAML = '''schema_version: 1
pipeline:
  name: test_knowledge
  config:
    database_path: ./data/test.sqlite3
    retrieval_mode: hybrid
    llm_base_url: http://127.0.0.1:18881/v1
    llm_model: local-fixture
  stages:
    - id: parse
      type: parsing
      method: default
    - id: clean
      type: cleaning
      method: text-cleaner
    - id: chunk
      type: chunking
      method: recursive
      config:
        chunk_size: 180
        overlap: 20
    - id: embed
      type: embedding
      method: tfidf
    - id: retrieve
      type: retrieval
      method: hybrid
      config:
        top_k: 3
    - id: generate
      type: generation
      method: openai-compatible
      config:
        base_url: http://127.0.0.1:18881/v1
        model: local-fixture
'''

class _LLMHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(size))
        answer = "Fixture answer based on indexed context."
        body = json.dumps({"choices": [{"message": {"content": answer}}], "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *_args):
        pass

class _CountingRetrievalStrategy:
    calls = 0
    def combine(self, dense, sparse=(), *, top_k=5, candidate_k=10, rrf_k=60, reranker_enabled=False):
        type(self).calls += 1
        return list(dense if reranker_enabled else dense[:top_k])

class _CountingChunker(RecursiveChunker):
    calls = 0
    def chunk(self, document):
        type(self).calls += 1
        return super().chunk(document)

class _EchoProcessor(BaseStageProcessor):
    metadata = ProcessorMetadata("test-echo", "cleaning", "DocumentBatch", "DocumentBatch", "1")
    allowed_config = frozenset({"suffix"})
    def process(self, stage_input):
        docs = tuple(Document(d.doc_id, d.text + self.config.get("suffix", ""), d.source, dict(d.metadata)) for d in stage_input.value.documents)
        return StageOutput(DocumentBatch(docs), stage_input.context, {"documents": len(docs)})

@unittest.skipUnless(HAS_YAML, "PyYAML optional dependency is not installed")
class CompilerTests(unittest.TestCase):
    def test_valid_yaml_compiles_to_graph_and_config(self):
        compiled = validate_pipeline(PIPELINE_YAML, from_text=True)
        self.assertEqual(compiled.name, "test_knowledge")
        self.assertEqual(compiled.config.retrieval_mode, "hybrid")
        self.assertEqual(compiled.config.chunk_size, 180)
        self.assertEqual(compiled.config.embedder_id, "tfidf")
        self.assertEqual([stage.stage_type for stage in compiled.stages], ["ingestion", "parsing", "cleaning", "metadata_enrichment", "chunking", "embedding", "indexing", "retrieval", "context_assembly", "generation"])
        retrieval = next(stage for stage in compiled.stages if stage.stage_type == "retrieval")
        self.assertIn("embed", retrieval.depends_on)
        self.assertIn("__rcag_default_indexing", retrieval.depends_on)

    def test_yaml_strict_schema_and_secret_rejection(self):
        with self.assertRaises(ConfigurationError):
            validate_pipeline(PIPELINE_YAML + "unknown: true\n", from_text=True)
        malformed = PIPELINE_YAML.replace("name: test_knowledge", "name: test_knowledge\n  bad_field: true")
        with self.assertRaises(ConfigurationError):
            validate_pipeline(malformed, from_text=True)
        secret = PIPELINE_YAML.replace("model: local-fixture", "model: local-fixture\n        api_key: plaintext-secret")
        with self.assertRaises(ConfigurationError):
            validate_pipeline(secret, from_text=True)

    def test_duplicate_stage_and_incompatible_contract_rejected(self):
        duplicate = PIPELINE_YAML.replace("    - id: clean\n", "    - id: parse\n      type: cleaning\n      method: text-cleaner\n    - id: clean\n")
        with self.assertRaises(ConfigurationError):
            validate_pipeline(duplicate, from_text=True)
        mismatch = PIPELINE_YAML.replace("      method: tfidf\n", "      method: tfidf\n      depends_on: [parse]\n")
        with self.assertRaises(ConfigurationError):
            validate_pipeline(mismatch, from_text=True)

    def test_duplicate_yaml_keys_are_rejected(self):
        duplicate_key = PIPELINE_YAML.replace("  name: test_knowledge\n", "  name: test_knowledge\n  name: overridden\n")
        with self.assertRaises(ConfigurationError):
            validate_pipeline(duplicate_key, from_text=True)

    def test_custom_processor_is_used_by_compiled_runtime_path(self):
        from rcag.registry import registry as builtin_registry
        custom_registry = ComponentRegistry()
        for spec in builtin_registry._components.values():
            custom_registry.register(spec.component_id, spec.component_type, spec.factory, spec.capabilities,
                                    spec.optional_dependency, spec.config_schema, stage_id=spec.stage_id,
                                    input_contract=spec.input_contract, output_contract=spec.output_contract,
                                    version=spec.version, built_in=spec.built_in)
        custom_registry.register("test-counting-chunker", "chunker", _CountingChunker,
                                 config_schema={"chunk_size": int, "overlap": int},
                                 stage_id="chunking", input_contract="DocumentBatch", output_contract="ChunkBatch", version="1")
        custom_yaml = """schema_version: 1
pipeline:
  name: custom_runtime
  config:
    database_path: ./data/custom.sqlite3
  stages:
    - id: custom_chunks
      type: chunking
      method: test-counting-chunker
      config:
        chunk_size: 80
        overlap: 10
"""
        compiled = validate_pipeline(custom_yaml, from_text=True, component_registry=custom_registry)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "docs"
            source.mkdir()
            (source / "a.txt").write_text("A compiled custom processor must actually execute and create multiple chunks. " * 4, encoding="utf-8")
            compiled.config.database_path = str(Path(temp) / "custom.sqlite3")
            compiled.config.embedder_path = str(Path(temp) / "embedder.json")
            _CountingChunker.calls = 0
            with build_pipeline(compiled, component_registry=custom_registry, generator=object()) as pipeline:
                indexed = pipeline.index(source)
            self.assertGreater(_CountingChunker.calls, 0)
            self.assertGreater(indexed["chunks"], 1)

    def test_custom_retrieval_strategy_is_selected_and_executed(self):
        from rcag.registry import registry as builtin_registry
        custom_registry = ComponentRegistry()
        for spec in builtin_registry._components.values():
            custom_registry.register(spec.component_id, spec.component_type, spec.factory, spec.capabilities,
                                    spec.optional_dependency, spec.config_schema, stage_id=spec.stage_id,
                                    input_contract=spec.input_contract, output_contract=spec.output_contract,
                                    version=spec.version, built_in=spec.built_in)
        custom_registry.register("test-retrieval", "retrieval_strategy", _CountingRetrievalStrategy,
                                 stage_id="retrieval", input_contract="DenseCandidates|SparseCandidates",
                                 output_contract="RetrievalBatch", version="3")
        definition = """schema_version: 1
pipeline:
  name: custom_retrieval
  config:
    retrieval_mode: dense
    database_path: ./data/custom-retrieval.sqlite3
  stages:
    - id: custom_retrieval
      type: retrieval
      method: test-retrieval
"""
        compiled = validate_pipeline(definition, from_text=True, component_registry=custom_registry)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "docs"
            source.mkdir()
            (source / "a.txt").write_text("Custom retrieval strategies must be executed by the pipeline registry.", encoding="utf-8")
            compiled.config.database_path = str(Path(temp) / "retrieval.sqlite3")
            compiled.config.embedder_path = str(Path(temp) / "embedder.json")
            _CountingRetrievalStrategy.calls = 0
            with build_pipeline(compiled, component_registry=custom_registry, generator=object()) as pipeline:
                pipeline.index(source)
                self.assertTrue(pipeline.retrieve("retrieval strategies"))
            self.assertGreater(_CountingRetrievalStrategy.calls, 0)

    def test_custom_registered_stage_method_resolves_without_core_edits(self):
        from rcag.registry import registry as builtin_registry
        custom_registry = ComponentRegistry()
        for spec in builtin_registry._components.values():
            custom_registry.register(spec.component_id, spec.component_type, spec.factory, spec.capabilities,
                                    spec.optional_dependency, spec.config_schema, stage_id=spec.stage_id,
                                    input_contract=spec.input_contract, output_contract=spec.output_contract,
                                    version=spec.version, built_in=spec.built_in)
        custom_registry.register("test-echo", "cleaner", _EchoProcessor, config_schema={"suffix": str}, stage_id="cleaning", input_contract="DocumentBatch", output_contract="DocumentBatch", version="2")
        # Compiler resolution and contract metadata are driven by the supplied registry.
        custom_yaml = '''schema_version: 1
pipeline:
  name: custom
  config: {}
  stages:
    - id: clean
      type: cleaning
      method: test-echo
      config:
        suffix: "!"
'''
        compiled = validate_pipeline(custom_yaml, from_text=True, component_registry=custom_registry)
        custom_stage = next(stage for stage in compiled.stages if stage.stage_id == "clean")
        self.assertEqual(custom_stage.component_id, "test-echo")
        self.assertEqual(custom_stage.component_version, "2")

    def test_custom_plugin_artifact_is_rejected_instead_of_claiming_portability(self):
        from rcag.registry import registry as builtin_registry
        custom_registry = ComponentRegistry()
        for spec in builtin_registry._components.values():
            custom_registry.register(spec.component_id, spec.component_type, spec.factory, spec.capabilities,
                                    spec.optional_dependency, spec.config_schema, stage_id=spec.stage_id,
                                    input_contract=spec.input_contract, output_contract=spec.output_contract,
                                    version=spec.version, built_in=spec.built_in)
        custom_registry.register("test-echo-artifact", "cleaner", _EchoProcessor,
                                 config_schema={"suffix": str}, stage_id="cleaning",
                                 input_contract="DocumentBatch", output_contract="DocumentBatch", version="1")
        definition = """schema_version: 1
pipeline:
  name: custom_artifact
  config: {}
  stages:
    - id: custom_clean
      type: cleaning
      method: test-echo-artifact
      config:
        suffix: "!"
"""
        compiled = validate_pipeline(definition, from_text=True, component_registry=custom_registry)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ConfigurationError, "custom processor"):
                from rcag.compiler import build_artifact
                build_artifact(compiled, Path(temp) / "artifact")

    def test_stage_executor_enforces_io_and_returns_diagnostics(self):
        processor = _EchoProcessor(suffix="!")
        executor = StageExecutor(processor, pipeline_name="test", execution_id="exec-1")
        batch = DocumentBatch((Document("d1", "hello", "a.txt", {}),))
        output, diagnostics = executor.execute("clean", batch, input_type=DocumentBatch, output_type=DocumentBatch, config={"suffix": "!"})
        self.assertEqual(output.documents[0].text, "hello!")
        self.assertEqual(diagnostics["documents"], 1)
        with self.assertRaises(ComponentError):
            executor.execute("clean", "not a batch", input_type=DocumentBatch, output_type=DocumentBatch)

    def test_uppercase_module_callable_facade(self):
        import RCAG
        compiler = RCAG()
        self.assertTrue(callable(getattr(compiler, "Pipeline", None)))
        self.assertEqual(RCAG.__version__, __import__("rcag").__version__)

    def test_package_module_callable_fallback(self):
        import rcag
        compiler = rcag()
        self.assertTrue(callable(getattr(compiler, "Pipeline", None)))
        self.assertEqual(rcag.__version__, __import__("RCAG").__version__)

    def test_vector_contract_rejects_bad_dimensions(self):
        with self.assertRaises(ConfigurationError):
            VectorBatch(ids=("a", "b"), vectors=((1.0, 2.0), (1.0,)))

    def test_artifact_is_atomic_inspectable_and_reproducible(self):
        with tempfile.TemporaryDirectory() as temp:
            yaml_path = Path(temp) / "pipeline.yaml"
            yaml_path.write_text(PIPELINE_YAML, encoding="utf-8")
            first = compile_pipeline(yaml_path, output_dir=Path(temp) / "artifact")
            first_hash = hashlib.sha256(Path(first["artifact_zip"]).read_bytes()).hexdigest()
            manifest = inspect_artifact(first["artifact_dir"])
            self.assertFalse(manifest["self_contained"])
            self.assertTrue((Path(first["artifact_dir"]) / "pipeline.py").is_file())
            second = compile_pipeline(yaml_path, output_dir=Path(temp) / "artifact")
            second_hash = hashlib.sha256(Path(second["artifact_zip"]).read_bytes()).hexdigest()
            self.assertEqual(first_hash, second_hash)
            self.assertEqual(first["integrity"], second["integrity"])

    def test_artifact_ships_license_and_install_notes(self):
        with tempfile.TemporaryDirectory() as temp:
            yaml_path = Path(temp) / "pipeline.yaml"
            yaml_path.write_text(PIPELINE_YAML, encoding="utf-8")
            artifact = compile_pipeline(yaml_path, output_dir=Path(temp) / "artifact")
            root = Path(artifact["artifact_dir"])
            license_bytes = (Path(__file__).resolve().parents[1] / "License.md").read_bytes()
            self.assertEqual((root / "License.md").read_bytes(), license_bytes)
            self.assertIn("License.md", artifact["files"])
            self.assertIn("License.md", artifact["integrity"])
            self.assertIn("pip install -e .", (root / "README.md").read_text(encoding="utf-8"))
            self.assertIn("Deployment scaffolding", (root / "README.md").read_text(encoding="utf-8"))
            deployment_files = (
                "Dockerfile", ".dockerignore", ".gitignore", ".env.example",
                ".env.production.example", "compose.yaml", "deploy/k8s/deployment.yaml",
                "deploy/k8s/service.yaml", "deploy/k8s/kustomization.yaml",
            )
            import zipfile
            with zipfile.ZipFile(artifact["artifact_zip"]) as archive:
                self.assertEqual(archive.read("License.md"), license_bytes)
                for name in deployment_files:
                    self.assertIn(name, artifact["integrity"])
                    self.assertTrue((root / name).is_file())
                    self.assertEqual(archive.read(name), (root / name).read_bytes())

    def test_artifact_end_to_end_from_clean_working_directory(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _LLMHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yaml_text = PIPELINE_YAML.replace("18881", str(port))
            with tempfile.TemporaryDirectory() as temp:
                temp_path = Path(temp)
                yaml_path = temp_path / "pipeline.yaml"
                yaml_path.write_text(yaml_text, encoding="utf-8")
                artifact = compile_pipeline(yaml_path, output_dir=temp_path / "portable")
                docs = temp_path / "docs"
                docs.mkdir()
                (docs / "knowledge.txt").write_text("Quasars are distant astronomical objects powered by active galactic nuclei. The observatory studies radio signals.", encoding="utf-8")
                clean_cwd = temp_path / "elsewhere"
                clean_cwd.mkdir()
                original_cwd = Path.cwd()
                try:
                    os.chdir(clean_cwd)
                    runner = PipelineRunner(artifact["artifact_dir"])
                    index_result = runner.index(docs)
                    self.assertEqual(index_result["status"], "succeeded")
                    stage_seconds = index_result["result"]["stage_seconds"]
                    self.assertIn("parsing_seconds", stage_seconds)
                    self.assertIn("metadata_enrichment_seconds", stage_seconds)
                    query_result = runner.query("What are quasars?")
                    self.assertEqual(query_result["status"], "succeeded")
                    self.assertIn("Fixture answer", query_result["result"]["answer"])
                    self.assertIn("retrieval_stage_seconds", query_result["result"]["diagnostics"])
                finally:
                    os.chdir(original_cwd)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_artifact_integrity_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            yaml_path = Path(temp) / "pipeline.yaml"
            yaml_path.write_text(PIPELINE_YAML, encoding="utf-8")
            artifact = compile_pipeline(yaml_path, output_dir=Path(temp) / "artifact")
            pipeline_file = Path(artifact["artifact_dir"]) / "pipeline.py"
            pipeline_file.write_text(pipeline_file.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                inspect_artifact(artifact["artifact_dir"])

if __name__ == "__main__":
    unittest.main()

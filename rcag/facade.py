"""Convenience facade for the documented ``RCAG().Pipeline(...)`` workflow."""
from __future__ import annotations
from pathlib import Path
from typing import Any
from .compiler import compile_pipeline, validate_pipeline
from .runtime import PipelineRunner

class CompiledPipeline:
    def __init__(self, artifact_result: dict[str, Any]):
        self.artifact_result = artifact_result
        self.artifact_dir = Path(artifact_result["artifact_dir"])
        self.artifact_zip = Path(artifact_result["artifact_zip"])

    def inspect(self):
        return PipelineRunner(self.artifact_dir).manifest

    def index(self, source_path):
        return PipelineRunner(self.artifact_dir).index(source_path)

    def run(self, inputs=None, *, rag=None, agent=None):
        return PipelineRunner(self.artifact_dir).run(inputs, rag=rag, agent=agent)

    def query(self, question):
        return PipelineRunner(self.artifact_dir).query(question)

class RCAG:
    """Compiler facade. Compilation is the default; execution is always explicit."""
    def Pipeline(self, definition, *, output_dir=None, execute=False, source_path=None, query=None):
        result = compile_pipeline(definition, output_dir=output_dir)
        compiled = CompiledPipeline(result)
        if execute:
            if source_path is not None:
                return {"artifact": result, "execution": compiled.index(source_path)}
            if query is not None:
                return {"artifact": result, "execution": compiled.query(query)}
            raise ValueError("execute=True requires source_path for indexing or query for querying.")
        return compiled

    def validate(self, definition):
        compiled = validate_pipeline(definition)
        if compiled.schema_version == 2:
            return {"valid": True, "name": compiled.name, "schema_version": 2, "fingerprint": compiled.fingerprint,
                    "stages": [stage["id"] for stage in compiled.normalized["stages"]]}
        return {"valid": True, "name": compiled.name, "stages": [stage.stage_id for stage in compiled.stages], "config": compiled.config.to_dict()}

    def compile(self, definition, *, output_dir=None):
        return compile_pipeline(definition, output_dir=output_dir)

    def run(self, artifact_dir, *, operation, path=None, query=None):
        runner = PipelineRunner(artifact_dir)
        if operation == "index" and path is not None:
            return runner.index(path)
        if operation == "query" and query is not None:
            return runner.query(query)
        raise ValueError("operation must be 'index' with path or 'query' with query.")

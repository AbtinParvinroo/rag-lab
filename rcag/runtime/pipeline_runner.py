"""Local runtime loader for generated RCAG artifacts."""
from __future__ import annotations
import importlib.util
from pathlib import Path
from typing import Any
from ..core import ConfigurationError
from ..compiler.execution_plan import PLAN_SCHEMA_VERSION
import rcag
from ..compiler.artifact_builder import inspect_artifact

class PipelineRunner:
    """Execute a reviewed compiled artifact in the current Python process.

    Generated artifacts are executable code. Integrity checking detects accidental
    changes; it is not a sandbox and does not make untrusted code safe.
    """
    def __init__(self, artifact_dir: str | Path, *, verify_integrity: bool = True):
        self.artifact_dir = Path(artifact_dir).expanduser().resolve()
        manifest_path = self.artifact_dir / "manifest.json"
        try:
            preliminary = __import__("json").loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            preliminary = {}
        self._graph_v2 = preliminary.get("artifact_schema_version") == 2
        if self._graph_v2:
            from ..compiler.dag_artifact import verify_graph_artifact
            # No opting out of graph-plan integrity validation.
            self.manifest = verify_graph_artifact(self.artifact_dir)
        else:
            self.manifest = inspect_artifact(self.artifact_dir, verify_integrity=verify_integrity)
        # Fail closed before importing or executing any generated Python code.
        if self.manifest.get("rcag_version") != rcag.__version__:
            raise ConfigurationError(
                f"Artifact requires RCAG {self.manifest.get('rcag_version')!r}; "
                f"installed runtime is {rcag.__version__!r}."
            )
        if not self._graph_v2 and self.manifest.get("plan_schema_version") != PLAN_SCHEMA_VERSION:
            raise ConfigurationError("Artifact execution-plan schema is incompatible with this runtime.")
        pipeline_path = (self.artifact_dir / "pipeline.py").resolve()
        if pipeline_path.parent != self.artifact_dir or not pipeline_path.is_file():
            raise ConfigurationError("Artifact is missing pipeline.py or its path is invalid.")
        spec = importlib.util.spec_from_file_location(f"rcag_compiled_{self.manifest['pipeline_name']}", pipeline_path)
        if spec is None or spec.loader is None:
            raise ConfigurationError("Cannot load generated pipeline module.")
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise ConfigurationError(f"Generated pipeline import failed ({type(exc).__name__}).") from exc
        self.module = module
        # Per-runner local handle registry. Pass an explicit shared registry when
        # handles must cross artifact instances or user/tenant boundaries.
        from ..index_handles import IndexRegistry
        self._local_index_registry = IndexRegistry()

    def run(self, inputs=None, *, rag=None, agent=None, cancel_event=None, index_registry=None, user_id=None, logger=None, transport=None, transfer_root=None):
        if not self._graph_v2:
            raise ConfigurationError("run(inputs) requires a schema-2 graph artifact")
        from ..compiler.dag_v2 import GraphCompiledDefinition
        from ..runtime.graph_runtime import GraphRuntime
        import json
        compiled = GraphCompiledDefinition.from_dict(json.loads((self.artifact_dir / "graph_plan.json").read_text()))
        # Runnable artifacts are convenient for single-user local execution by default.
        # Reuse an explicit registry/owner when handles must survive across calls or
        # when running in a multi-user service; the implicit registry is per invocation.
        if index_registry is None:
            index_registry = self._local_index_registry
        effective_user_id = user_id or "local-user"
        return GraphRuntime(compiled, rag=rag, agent=agent, index_registry=index_registry,
            user_id=effective_user_id, logger=logger, transport=transport,
            transfer_root=str(transfer_root) if transfer_root is not None else None).run(inputs, cancel_event=cancel_event)

    def index(self, path: str | Path) -> dict[str, Any]:
        if self._graph_v2:
            raise ConfigurationError("Graph artifact uses run(inputs) rather than index")
        source = Path(path).expanduser().resolve()
        if not source.exists():
            raise ConfigurationError(f"Index source path does not exist: '{source}'.")
        return self.module.run_index(str(source))

    def query(self, query: str) -> dict[str, Any]:
        if self._graph_v2:
            raise ConfigurationError("Graph artifact uses run(inputs) rather than query")
        if not isinstance(query, str) or not query.strip():
            raise ConfigurationError("Query must be a non-empty string.")
        return self.module.run_query(query)

    def close(self):
        """Release resources owned by this runner's local index registry."""
        registry = getattr(self, "_local_index_registry", None)
        if registry is not None:
            registry.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

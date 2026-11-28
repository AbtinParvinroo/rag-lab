"""Pipeline compiler public API."""
from .pipeline_builder import CompiledDefinition, ResolvedStage, compile_definition
from .execution_plan import ExecutionPlan, PlanStage
from .artifact_builder import build_artifact, inspect_artifact


def validate_pipeline(source, *, from_text=False, component_registry=None):
    return compile_definition(source, from_text=from_text, component_registry=component_registry)


def build_pipeline(compiled, *, component_registry=None, generator=None):
    """Build the existing RAG runtime from a compiled definition.

    A supplied registry enables trusted in-process custom processors. Portable
    artifacts require built-in components until a plugin distribution/entry-point
    contract is declared.
    """
    if compiled.schema_version == 2:
        from ..runtime.graph_runtime import GraphRuntime
        return GraphRuntime(compiled, rag=generator, stage_catalog=component_registry)
    from ..pipeline import RAGPipeline
    return RAGPipeline(compiled.config, component_registry=component_registry, generator=generator)


def compile_pipeline(source, output_dir=None, *, from_text=False, component_registry=None):
    compiled = compile_definition(source, from_text=from_text, component_registry=component_registry)
    if output_dir is None:
        from pathlib import Path
        if from_text:
            output_dir = Path.cwd() / f"{compiled.name}.compiled"
        else:
            output_dir = Path(source).expanduser().resolve().with_suffix(".compiled")
    if compiled.schema_version == 2:
        from .dag_artifact import build_graph_artifact
        return build_graph_artifact(compiled, output_dir)
    return build_artifact(compiled, output_dir)

__all__ = ["ExecutionPlan", "PlanStage", "CompiledDefinition", "ResolvedStage", "compile_definition", "validate_pipeline", "compile_pipeline", "build_pipeline", "build_artifact", "inspect_artifact"]

from .dag_v2 import GraphCompiledDefinition, compile_graph_definition
__all__ += ["GraphCompiledDefinition", "compile_graph_definition"]

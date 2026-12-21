"""RCAG: modular retrieval-augmented generation primitives."""
from .core import Document, Chunk, PipelineResult, RCAGError
from .pipeline import RAGPipeline, RAGConfig
from .registry import ComponentRegistry, registry
from .generation import ModelConfig
from .sparse import BM25Index
from .vector_store import QdrantVectorStore
from .evaluation import run_retrieval_experiment
from .graph import GraphStage, GraphResult, StageGraph
from .knowledge_graph import KnowledgeGraph, GraphNode, GraphEdge, GraphPath
from .agent import AgentAction, AgentObservation, AgentResult, BoundedAgent
from .evaluation_suite import run_dataset_evaluation, compare_experiments, evaluate_evidence

__all__ = ["Document", "Chunk", "PipelineResult", "RCAGError", "RAGPipeline", "RAGConfig", "ComponentRegistry", "registry", "ModelConfig", "BM25Index", "QdrantVectorStore", "run_retrieval_experiment", "GraphStage", "GraphResult", "StageGraph", "KnowledgeGraph", "GraphNode", "GraphEdge", "GraphPath"]
__version__ = "2.15.0"
from .facade import RCAG, CompiledPipeline
from .compiler import compile_pipeline, validate_pipeline, build_pipeline, inspect_artifact
from .runtime import PipelineRunner, StageExecutor
__all__ += ["RCAG", "CompiledPipeline", "compile_pipeline", "validate_pipeline", "build_pipeline", "inspect_artifact", "PipelineRunner", "StageExecutor"]

__all__ += ["AgentAction", "AgentObservation", "AgentResult", "BoundedAgent", "run_dataset_evaluation", "compare_experiments", "evaluate_evidence"]

from .stage_catalog import StageCatalog, StageMethod, standard_catalog
from .contracts.dynamic import PortContract
from .observability import ExecutionLogger, RotatingExecutionLogger
__all__ += ["StageCatalog", "StageMethod", "standard_catalog", "PortContract", "ExecutionLogger", "RotatingExecutionLogger"]

from .source_export import export_source
__all__.append("export_source")

from .stage_adapters import ContractProcessor
__all__.append("ContractProcessor")

from .grounding import EvidenceVerifier, BoundedAnswerRepair
from .index_handles import IndexHandle, IndexRegistry
from .managed_api import ManagedRAGService, ManagedSettings, BoundedThreadingHTTPServer
__all__ += ["EvidenceVerifier", "BoundedAnswerRepair", "IndexHandle", "IndexRegistry", "ManagedRAGService", "ManagedSettings", "BoundedThreadingHTTPServer"]

from .nli_adapters import LocalTransformersNLI
__all__.append("LocalTransformersNLI")

from .transport import SafeJSONCodec, TransferEnvelope, ArtifactReference, TransferManager
__all__ += ["SafeJSONCodec", "TransferEnvelope", "ArtifactReference", "TransferManager"]

from .oracle import (StageOracle, InputProfile, ConstraintRule, BenchmarkObservation, OracleWeights, OracleReport, CandidateDecision, OracleCandidate, load_constraint_rules)
__all__ += ["StageOracle", "InputProfile", "ConstraintRule", "BenchmarkObservation", "OracleWeights", "OracleReport", "CandidateDecision", "OracleCandidate", "load_constraint_rules"]

from .oracle_benchmark import StageBenchmarkHarness, BenchmarkCase, BenchmarkRunReport, CandidateBenchmarkResult
__all__ += ["StageBenchmarkHarness", "BenchmarkCase", "BenchmarkRunReport", "CandidateBenchmarkResult"]

from .oracle_pipeline import (PipelineStageSlot, PipelineEdge, PipelineBlueprint, PipelineBenchmarkObservation, PipelineCombinationOracle, PipelineOracle, PipelineOracleReport)
__all__ += ["PipelineStageSlot", "PipelineEdge", "PipelineBlueprint", "PipelineBenchmarkObservation", "PipelineCombinationOracle", "PipelineOracle", "PipelineOracleReport"]

from .oracle_pipeline_benchmark import PipelineBenchmarkHarness, PipelineBenchmarkCase, PipelineCandidateBenchmarkResult, PipelineBenchmarkRunReport
__all__ += ["PipelineBenchmarkHarness", "PipelineBenchmarkCase", "PipelineCandidateBenchmarkResult", "PipelineBenchmarkRunReport"]

from .oracle_pipeline_runner import CatalogPipelineRunner
__all__.append("CatalogPipelineRunner")

from .transport.remote_stage import RemoteStageClient, RemoteStageProcessor, create_remote_stage_processor
from .transport.remote_stage_server import make_remote_stage_handler
__all__ += ["RemoteStageClient", "RemoteStageProcessor", "create_remote_stage_processor", "make_remote_stage_handler"]
from .observability_otlp import OTLPHTTPSpanLogger
__all__.append("OTLPHTTPSpanLogger")
from .execution.redis_streams import QueueMessage, RedisStreamsQueue, RedisStreamsWorker, WorkerResult
__all__ += ["QueueMessage", "RedisStreamsQueue", "RedisStreamsWorker", "WorkerResult"]


from .classic_methods import ClassicMethodPipeline, ClassicPlan
__all__ += ["ClassicMethodPipeline", "ClassicPlan"]

from .observability_metrics import MetricsRegistry, ObservabilityHub, trace_context, current_trace_id, measure
__all__ += ["MetricsRegistry", "ObservabilityHub", "trace_context", "current_trace_id", "measure"]
from .model_manifest import ModelManifest, ModelTracker
__all__ += ["ModelManifest", "ModelTracker"]
from .execution.job_store import SQLiteJobStore, JobRecord, DurableJobWorker, JobCancelled
__all__ += ["SQLiteJobStore", "JobRecord", "DurableJobWorker", "JobCancelled"]

# Setuptools' editable finder maps the uppercase ``RCAG`` facade module to this
# package directory on case-insensitive filesystems. Keep ``import RCAG; RCAG()``
# working in that in-place install mode as well as with the wheel's RCAG.py.
import sys as _sys
import types as _types

class _CallablePackageModule(_types.ModuleType):
    def __call__(self, *args, **kwargs):
        return RCAG(*args, **kwargs)

_sys.modules[__name__].__class__ = _CallablePackageModule

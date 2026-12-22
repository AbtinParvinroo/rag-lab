"""Command-line interface for RCAG configuration, compilation and local execution."""
import argparse
import json
from pathlib import Path
from .pipeline import RAGConfig, RAGPipeline
from .core import RCAGError
from .compiler import compile_pipeline, validate_pipeline, inspect_artifact
from .runtime import PipelineRunner


from .serialization import to_json_safe as _json_safe


def _print(value):
    print(json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False))


def _decode_oracle_benchmark_value(contract_kind, value):
    """Decode only known contract types from JSON; never import types from input."""
    from .core import Chunk, Document, RetrievedChunk
    from .contracts.stage_io import (DocumentBatch, ChunkBatch, VectorBatch, QueryInput,
        RetrievalBatch, GenerationInput, GenerationOutput)
    if contract_kind in {"Text", "JsonObject", "Any"}:
        return value
    if contract_kind == "DocumentBatch":
        if not isinstance(value, dict) or not isinstance(value.get("documents"), list):
            raise ValueError("DocumentBatch JSON must be {documents: [...]}")
        return DocumentBatch(tuple(Document(**item) for item in value["documents"]))
    if contract_kind == "ChunkBatch":
        if not isinstance(value, dict) or not isinstance(value.get("chunks"), list):
            raise ValueError("ChunkBatch JSON must be {chunks: [...]}")
        return ChunkBatch(tuple(Chunk(**item) for item in value["chunks"]))
    if contract_kind == "Evidence":
        if not isinstance(value, list):
            raise ValueError("Evidence JSON must be an array of RetrievedChunk objects")
        return tuple(RetrievedChunk(**item) for item in value)
    if contract_kind == "Context":
        if not isinstance(value, dict) or not isinstance(value.get("text"), str) or not isinstance(value.get("evidence"), list):
            raise ValueError("Context JSON must contain text and evidence array")
        return {"text": value["text"], "evidence": [RetrievedChunk(**item) for item in value["evidence"]]}
    if contract_kind == "QueryInput":
        if not isinstance(value, dict): raise ValueError("QueryInput JSON must be an object")
        return QueryInput(**value)
    if contract_kind == "RetrievalBatch":
        if not isinstance(value, dict) or not isinstance(value.get("chunks"), list):
            raise ValueError("RetrievalBatch JSON must contain query and chunks array")
        return RetrievalBatch(value["query"], tuple(RetrievedChunk(**item) for item in value["chunks"]))
    if contract_kind == "GenerationInput":
        if not isinstance(value, dict): raise ValueError("GenerationInput JSON must be an object")
        payload = dict(value)
        if "sources" in payload:
            sources = payload["sources"]
            if not isinstance(sources, list) or any(not isinstance(item, dict) for item in sources):
                raise ValueError("GenerationInput sources JSON must be an array of objects")
            payload["sources"] = tuple(sources)
        return GenerationInput(**payload)
    if contract_kind == "GenerationOutput":
        if not isinstance(value, dict): raise ValueError("GenerationOutput JSON must be an object")
        return GenerationOutput(**value)
    if contract_kind == "VectorBatch":
        if not isinstance(value, dict): raise ValueError("VectorBatch JSON must be an object")
        return VectorBatch(tuple(value["ids"]), tuple(tuple(vector) for vector in value["vectors"]), tuple(value.get("metadata", ())))
    if contract_kind == "IndexHandle":
        raise ValueError("IndexHandle cannot be created from untrusted JSON; use StageBenchmarkHarness with a trusted context factory")
    if contract_kind == "AgentResult":
        raise ValueError("AgentResult cannot be created from JSON; use a trusted Python benchmark context")
    raise ValueError(f"Unsupported benchmark input contract '{contract_kind}'")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rcag", description="RCAG local RAG and pipeline compiler tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_config_parser = subparsers.add_parser("validate-config", help="validate legacy RAGConfig JSON")
    validate_config_parser.add_argument("config")
    index_parser = subparsers.add_parser("index", help="index a corpus using RAGConfig")
    index_parser.add_argument("path")
    index_parser.add_argument("--config", default=None)
    subparsers.add_parser("components", help="list registered components and contracts")
    export_parser = subparsers.add_parser("export-source", help="export selected methods as an editable Python source project ZIP")
    export_parser.add_argument("--methods", nargs="+", default=[], help="trusted component IDs; e.g. recursive tfidf lexical")
    export_parser.add_argument("--output", required=True, help="destination ZIP file")
    export_parser.add_argument("--custom-root", default=None, help="trusted folder of customer-owned Python modules")
    export_parser.add_argument("--custom-manifest", default=None, help="JSON of custom method IDs, source files and contracts")
    export_parser.add_argument("--stage-registrar", action="append", default=[], metavar="STAGE_TYPE=rcag.module:function",
                               help="register an opt-in trusted stage family in the exported project; repeatable")
    serve_parser = subparsers.add_parser("serve", help="start loopback managed API with env-configured bearer authentication")
    serve_parser.add_argument("--root", required=True, help="server-controlled storage root")
    serve_parser.add_argument("--port", type=int, default=8088)
    serve_parser.add_argument("--host", default="127.0.0.1", help="bind address; non-loopback requires --allow-remote-bind")
    serve_parser.add_argument("--allow-remote-bind", action="store_true", help="explicitly permit non-loopback bind; only behind a hardened TLS gateway/private network")

    oracle_parser = subparsers.add_parser("oracle", help="prune Stage methods by contracts and rank measured candidates")
    oracle_parser.add_argument("stage_type", help="stage type, e.g. chunking or embedding")
    oracle_parser.add_argument("--profile-json", required=True, help="JSON file describing input/deployment constraints")
    oracle_parser.add_argument("--constraints", default=None, help="JSON file of reviewed deterministic exclusion rules")
    oracle_parser.add_argument("--benchmarks", default=None, help="JSON array of real benchmark observations; never synthesized")
    oracle_parser.add_argument("--output", default=None, help="optional JSON report path")

    oracle_pipeline_parser = subparsers.add_parser("oracle-pipeline", help="enumerate compatible whole-pipeline Stage combinations and rank measured observations")
    oracle_pipeline_parser.add_argument("blueprint_json", help="JSON pipeline blueprint with explicit port contracts")
    oracle_pipeline_parser.add_argument("--observations-json", default=None, help="JSON array of measured end-to-end combination observations")
    oracle_pipeline_parser.add_argument("--max-combinations", type=int, default=5000)
    oracle_pipeline_parser.add_argument("--max-search-nodes", type=int, default=100000)
    oracle_pipeline_parser.add_argument("--output", default=None)

    oracle_catalog_parser = subparsers.add_parser("oracle-catalog", help="list Stage Oracle methods and declared capabilities")
    oracle_catalog_parser.add_argument("--stage-type", default=None, help="optional Stage type filter")
    oracle_catalog_parser.add_argument("--output", default=None, help="optional JSON output path")

    oracle_bench_parser = subparsers.add_parser("oracle-benchmark", help="execute trusted Stage processors against a reproducible JSON fixture")
    oracle_bench_parser.add_argument("stage_type")
    oracle_bench_parser.add_argument("--profile-json", required=True)
    oracle_bench_parser.add_argument("--cases-json", required=True, help="object with dataset_fingerprint and cases array")
    oracle_bench_parser.add_argument("--candidate", action="append", default=None, help="candidate ID; may be repeated")
    oracle_bench_parser.add_argument("--configs-json", default=None, help="candidate-ID to config object mapping")
    oracle_bench_parser.add_argument("--repeats", type=int, default=3)
    oracle_bench_parser.add_argument("--warmups", type=int, default=1)
    oracle_bench_parser.add_argument("--allow-remote", action="store_true", help="explicitly permit remote candidates; provider context may still be required")
    oracle_bench_parser.add_argument("--allow-side-effects", action="store_true", help="explicitly permit side-effecting candidates")
    oracle_bench_parser.add_argument("--output", default=None, help="optional JSON report path")

    validate_pipeline_parser = subparsers.add_parser("validate-pipeline", help="validate a versioned YAML pipeline")
    validate_pipeline_parser.add_argument("pipeline")
    compile_parser = subparsers.add_parser("compile", help="compile YAML into a portable runtime-dependent artifact")
    compile_parser.add_argument("pipeline")
    compile_parser.add_argument("--output", default=None)
    inspect_parser = subparsers.add_parser("inspect-artifact", help="inspect and integrity-check a compiled artifact")
    inspect_parser.add_argument("artifact")
    run_parser = subparsers.add_parser("run-artifact", help="execute an artifact locally")
    run_parser.add_argument("artifact")
    run_parser.add_argument("operation", choices=("index", "query", "graph"))
    run_parser.add_argument("--path", default=None)
    run_parser.add_argument("--query", default=None)
    run_parser.add_argument("--inputs-json", default="{}")
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-config":
            config = RAGConfig.from_json(args.config)
            _print({"valid": True, "config": config.to_dict()})
        elif args.command == "index":
            config = RAGConfig.from_json(args.config) if args.config else RAGConfig()
            with RAGPipeline(config) as pipeline:
                _print(pipeline.index(args.path))
        elif args.command == "serve":
            import os
            from .managed_api import ManagedSettings, serve
            mode = os.environ.get('RCAG_ENV', 'development').strip().lower()
            if mode not in {'development', 'production'}:
                raise ValueError('RCAG_ENV must be development or production')
            token = os.environ.get('RCAG_SERVE_TOKEN')
            tenant = os.environ.get('RCAG_SERVE_TENANT')
            minimum_token_length = 32 if mode == 'production' else 24
            if not token or not tenant:
                raise ValueError(f'Set RCAG_SERVE_TOKEN ({minimum_token_length}+ chars) and RCAG_SERVE_TENANT (UUID hex)')
            if mode == 'production' and (not os.environ.get('RCAG_LLM_BASE_URL', '').strip()
                                         or not os.environ.get('RCAG_LLM_MODEL', '').strip()):
                raise ValueError('Production mode requires explicit RCAG_LLM_BASE_URL and RCAG_LLM_MODEL')
            serve(ManagedSettings(root=Path(args.root), tokens={token: tenant},
                 llm_base_url=os.environ.get('RCAG_LLM_BASE_URL', 'http://127.0.0.1:8000/v1'),
                 llm_model=os.environ.get('RCAG_LLM_MODEL', 'local-model'),
                 llm_api_key_env=os.environ.get('RCAG_LLM_API_KEY_ENV'),
                 environment=mode),
                 host=args.host, port=args.port, allow_remote_bind=args.allow_remote_bind)
        elif args.command == "export-source":
            from .source_export import export_source
            if bool(args.custom_root) != bool(args.custom_manifest):
                raise ValueError('Custom export requires both --custom-root and --custom-manifest')
            custom = json.loads(Path(args.custom_manifest).read_text('utf-8')) if args.custom_manifest else None
            stage_registrars = {}
            for item in args.stage_registrar:
                if item.count('=') != 1:
                    raise ValueError('--stage-registrar must use STAGE_TYPE=rcag.module:function')
                stage_type, reference = item.split('=', 1)
                stage_registrars[stage_type.strip()] = reference.strip()
            _print(export_source(args.methods, args.output,
                   custom_root=args.custom_root, custom_sources=custom,
                   stage_registrars=stage_registrars or None))
        elif args.command == "oracle":
            from .oracle import StageOracle, InputProfile, OracleWeights, BenchmarkObservation, load_constraint_rules
            profile_data = json.loads(Path(args.profile_json).read_text(encoding="utf-8"))
            if not isinstance(profile_data, dict):
                raise ValueError("Oracle profile JSON must be an object")
            if "required_capabilities" in profile_data:
                profile_data["required_capabilities"] = frozenset(profile_data["required_capabilities"])
            if "available_dependencies" in profile_data and profile_data["available_dependencies"] is not None:
                profile_data["available_dependencies"] = frozenset(profile_data["available_dependencies"])
            profile = InputProfile(**profile_data)
            rules = load_constraint_rules(args.constraints) if args.constraints else None
            raw_benchmarks = json.loads(Path(args.benchmarks).read_text(encoding="utf-8")) if args.benchmarks else []
            if not isinstance(raw_benchmarks, list):
                raise ValueError("Oracle benchmark JSON must be an array")
            observations = [BenchmarkObservation(**item) for item in raw_benchmarks]
            report = StageOracle(rules=rules).evaluate(args.stage_type, profile, benchmark_observations=observations).to_dict()
            if args.output:
                Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            _print(report)
        elif args.command == "oracle-benchmark":
            from .oracle import InputProfile, StageOracle
            from .oracle_benchmark import BenchmarkCase, StageBenchmarkHarness
            from .stage_catalog import standard_catalog
            profile_data = json.loads(Path(args.profile_json).read_text(encoding="utf-8"))
            if not isinstance(profile_data, dict):
                raise ValueError("Oracle profile JSON must be an object")
            if "required_capabilities" in profile_data:
                profile_data["required_capabilities"] = frozenset(profile_data["required_capabilities"])
            if "available_dependencies" in profile_data and profile_data["available_dependencies"] is not None:
                profile_data["available_dependencies"] = frozenset(profile_data["available_dependencies"])
            profile = InputProfile(**profile_data)
            raw_cases = json.loads(Path(args.cases_json).read_text(encoding="utf-8"))
            if not isinstance(raw_cases, dict) or not isinstance(raw_cases.get("cases"), list):
                raise ValueError("Benchmark cases JSON must contain a cases array")
            dataset_fingerprint = raw_cases.get("dataset_fingerprint")
            if not isinstance(dataset_fingerprint, str) or not dataset_fingerprint.strip():
                raise ValueError("Benchmark cases JSON requires dataset_fingerprint")
            catalog = standard_catalog()
            candidates = [spec for spec in catalog.methods(args.stage_type)
                          if profile.input_ports is not None and {k: v.kind for k, v in spec.inputs.items()} == dict(profile.input_ports)
                          or profile.input_ports is None and len(spec.inputs) == 1 and next(iter(spec.inputs.values())).kind == profile.contract]
            if args.candidate:
                selected_ids = set(args.candidate)
                candidates = [spec for spec in candidates if f"{spec.stage_type}/{spec.method}" in selected_ids]
            if not candidates:
                raise ValueError("No catalog candidates match the profile; use oracle-catalog to inspect signatures")
            contract_by_port = {k: v.kind for k, v in candidates[0].inputs.items()}
            cases = []
            for index, item in enumerate(raw_cases["cases"]):
                if not isinstance(item, dict) or not isinstance(item.get("input_ports"), dict):
                    raise ValueError(f"cases[{index}] must contain input_ports object")
                ports = {name: _decode_oracle_benchmark_value(contract_by_port[name], value)
                         for name, value in item["input_ports"].items() if name in contract_by_port}
                if set(ports) != set(item["input_ports"]):
                    raise ValueError(f"cases[{index}] contains unknown input port(s)")
                cases.append(BenchmarkCase(item.get("case_id", f"case-{index+1}"), ports,
                    item.get("dataset_fingerprint", dataset_fingerprint), item.get("expected_output")))
            config_map = json.loads(Path(args.configs_json).read_text(encoding="utf-8")) if args.configs_json else {}
            if not isinstance(config_map, dict):
                raise ValueError("configs JSON must map candidate IDs to config objects")
            harness = StageBenchmarkHarness(StageOracle(catalog=catalog), repeats=args.repeats,
                warmups=args.warmups, allow_remote=args.allow_remote, allow_side_effects=args.allow_side_effects)
            result = harness.run(args.stage_type, profile, cases, configs=config_map, candidate_ids=args.candidate).to_dict()
            if args.output:
                Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            _print(result)
        elif args.command == "oracle-pipeline":
            from .oracle import InputProfile, OracleWeights
            from .oracle_pipeline import (PipelineBenchmarkObservation, PipelineBlueprint,
                PipelineCombinationOracle, PipelineEdge, PipelineStageSlot)
            from .contracts.dynamic import PortContract
            raw = json.loads(Path(args.blueprint_json).read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or set(raw) - {"pipeline_id", "slots", "edges", "weights"} or not {"pipeline_id", "slots", "edges"} <= set(raw):
                raise ValueError("Pipeline blueprint must contain pipeline_id, slots, and edges")
            if not isinstance(raw["slots"], list) or not isinstance(raw["edges"], list):
                raise ValueError("Pipeline blueprint slots and edges must be arrays")
            slots = []
            for index, item in enumerate(raw["slots"]):
                if not isinstance(item, dict) or set(item) - {"slot_id", "stage_type", "profile", "external_inputs"} or not {"slot_id", "stage_type", "profile"} <= set(item):
                    raise ValueError(f"slots[{index}] has invalid keys or missing required fields")
                profile_data = dict(item["profile"])
                if "required_capabilities" in profile_data:
                    profile_data["required_capabilities"] = frozenset(profile_data["required_capabilities"])
                if "available_dependencies" in profile_data and profile_data["available_dependencies"] is not None:
                    profile_data["available_dependencies"] = frozenset(profile_data["available_dependencies"])
                profile = InputProfile(**profile_data)
                ext = {name: PortContract(**contract) if isinstance(contract, dict) else contract
                       for name, contract in item.get("external_inputs", {}).items()}
                slots.append(PipelineStageSlot(item["slot_id"], item["stage_type"], profile, ext))
            edges = []
            for index, item in enumerate(raw["edges"]):
                if not isinstance(item, dict) or set(item) != {"source_stage", "source_port", "target_stage", "target_port"}:
                    raise ValueError(f"edges[{index}] must contain source_stage, source_port, target_stage, target_port")
                edges.append(PipelineEdge(**item))
            weights = OracleWeights(**raw["weights"]) if "weights" in raw else OracleWeights()
            observations_raw = json.loads(Path(args.observations_json).read_text(encoding="utf-8")) if args.observations_json else []
            if not isinstance(observations_raw, list):
                raise ValueError("Pipeline observations must be a JSON array")
            observations = [PipelineBenchmarkObservation(**item) for item in observations_raw]
            planner = PipelineCombinationOracle(weights=weights, max_combinations=args.max_combinations,
                                               max_search_nodes=args.max_search_nodes)
            report = planner.plan(PipelineBlueprint(raw["pipeline_id"], tuple(slots), tuple(edges)), observations=observations).to_dict()
            if args.output:
                Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            _print(report)
        elif args.command == "oracle-catalog":
            from .stage_catalog import standard_catalog
            catalog = standard_catalog()
            methods = []
            for spec in catalog.methods(args.stage_type):
                methods.append({
                    "candidate_id": f"{spec.stage_type}/{spec.method}",
                    "stage_type": spec.stage_type,
                    "method": spec.method,
                    "version": spec.version,
                    "built_in": spec.built_in,
                    "inputs": {k: {"kind": v.kind, "version": v.version} for k, v in spec.inputs.items()},
                    "outputs": {k: {"kind": v.kind, "version": v.version} for k, v in spec.outputs.items()},
                    "capabilities": sorted(spec.capabilities),
                    "complexity_class": spec.complexity_class,
                    "cost_model": spec.cost_model,
                    "data_kinds": sorted(spec.data_kinds),
                    "quality_metrics": sorted(spec.quality_metrics),
                    "optional_dependency": spec.optional_dependency,
                    "safe_concurrent": spec.safe_concurrent,
                })
            payload = {"catalog_schema_version": "1", "count": len(methods), "methods": methods}
            if args.output:
                Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            _print(payload)
        elif args.command == "components":
            from .registry import registry
            _print(registry.describe())
        elif args.command == "validate-pipeline":
            compiled = validate_pipeline(args.pipeline)
            if compiled.schema_version == 2:
                _print({"valid": True, "pipeline": compiled.name, "schema_version": 2,
                        "fingerprint": compiled.fingerprint, "stages": compiled.normalized["stages"]})
                return 0
            _print({"valid": True, "pipeline": compiled.name, "schema_version": compiled.schema_version,
                    "stages": [{"id": item.stage_id, "type": item.stage_type, "method": item.method,
                                "depends_on": list(item.depends_on), "input_contract": item.input_contract,
                                "output_contract": item.output_contract} for item in compiled.stages]})
        elif args.command == "compile":
            _print(compile_pipeline(args.pipeline, output_dir=args.output))
        elif args.command == "inspect-artifact":
            _print(PipelineRunner(args.artifact).manifest)
        elif args.command == "run-artifact":
            runner = PipelineRunner(args.artifact)
            if args.operation == "graph":
                result = runner.run(json.loads(args.inputs_json))
                _print({"status": result.status, "outputs": result.outputs, "diagnostics": result.diagnostics})
                return 0 if result.status == "succeeded" else 2
            if args.operation == "index":
                if not args.path:
                    parser.error("run-artifact index requires --path")
                _print(runner.index(args.path))
            else:
                if not args.query:
                    parser.error("run-artifact query requires --query")
                _print(runner.query(args.query))
        return 0
    except (RCAGError, OSError, ValueError, TypeError, KeyError) as exc:
        _print({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

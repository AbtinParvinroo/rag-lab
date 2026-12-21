#!/usr/bin/env python3
"""Practical RCAG protocol verification on the Home Credit train/test CSVs.

What this script proves, end to end:

1. The real CSVs are ingested by the trusted ``ingestion/table-files`` stage into
   a validated ``TableBatch``.
2. An opt-in ``modeling`` stage family (registered explicitly, not part of the
   built-in 86-method catalog) fits a simple linear regression and a mean
   baseline on the real target column.
3. The fitted model is itself a ``TableBatch`` and is handed to the predict stage
   through the real interstage transport (``json`` and ``artifact``).
4. The Oracle is activated on the same catalog: deterministic pruning first,
   then ranking of measured candidates only.
5. The remote Stage protocol is exercised with an authenticated loopback HTTP
   server for the literal, ingestion, fit and predict stages.

The script is dependency-free beyond RCAG itself (standard library only). It
writes a reproducible manifest, model tables, predictions, Oracle reports and a
machine-readable summary into the output directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rcag import __version__
from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.observability import ExecutionLogger
from rcag.oracle import BenchmarkObservation, InputProfile, StageOracle
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.stage_catalog import standard_catalog
from rcag.stages.modeling import register_modeling_methods
from rcag.transport import TransferManager
from rcag.transport.codec import SafeJSONCodec
from rcag.transport.remote_stage_server import make_remote_stage_handler

FEATURES = [
    "CNT_CHILDREN",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "REGION_POPULATION_RELATIVE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "CNT_FAM_MEMBERS",
    "REGION_RATING_CLIENT",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
]
TOKEN_ENV = "RCAG_EVAL_STAGE_TOKEN"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reservoir_sample(path: Path, sample_rows: int, seed: int,
                     target_column: str | None) -> tuple[list[str], list[list[str]],
                                                          dict]:
    """Read a CSV once, keep a uniform reservoir and count real statistics."""
    rng = random.Random(seed)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        target_index = header.index(target_column) if target_column in header else None
        reservoir: list[list[str]] = []
        seen = 0
        positives = 0
        for row in reader:
            seen += 1
            if target_index is not None:
                positives += 1 if row[target_index] == "1" else 0
            if len(reservoir) < sample_rows:
                reservoir.append(row)
            else:
                slot = rng.randrange(seen)
                if slot < sample_rows:
                    reservoir[slot] = row
    stats = {
        "rows": seen,
        "target_column": target_column,
        "target_positive": positives if target_index is not None else None,
        "target_rate": (positives / seen) if target_index is not None and seen else None,
        "sample_rows": len(reservoir),
        "sample_target_positive": (
            sum(1 for row in reservoir if row[target_index] == "1")
            if target_index is not None else None
        ),
        "sample_target_rate": (
            sum(1 for row in reservoir if row[target_index] == "1") / len(reservoir)
            if target_index is not None and reservoir else None
        ),
    }
    return header, reservoir, stats


def _clean_cell(column: str, value: str) -> str:
    # Home Credit encodes "not employed" as 365243 days. Treating that sentinel
    # as a real number would dominate any linear model, so it becomes missing.
    if column == "DAYS_EMPLOYED" and value.strip() in {"365243", "365243.0"}:
        return ""
    return value


def write_sample(path: Path, header: list[str], rows: list[list[str]],
                 columns: list[str]) -> None:
    index = {name: position for position, name in enumerate(header)}
    missing = [name for name in columns if name not in index]
    if missing:
        raise SystemExit(f"Sample columns missing from source header: {missing}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_clean_cell(name, row[index[name]]) for name in columns])


def _endpoint(url: str) -> dict:
    return {
        "url": url,
        "token_env": TOKEN_ENV,
        "timeout_seconds": 30.0,
        "max_request_bytes": 4 * 1024 * 1024,
        "max_response_bytes": 4 * 1024 * 1024,
        "allow_insecure_local": True,
    }


def build_local_plan(train_path: Path, test_path: Path, train_rows: int,
                     test_rows: int, train_fingerprint: str, seed: int,
                     transport_mode: str) -> dict:
    fit_config = {
        "target_column": "TARGET",
        "id_column": "SK_ID_CURR",
        "feature_columns": ",".join(FEATURES),
        "fit_intercept": True,
        "standardize": True,
        "ridge_lambda": 0.0,
        "validation_fraction": 0.2,
        "seed": seed,
        "dataset_fingerprint": train_fingerprint,
    }
    baseline_config = {
        "target_column": "TARGET",
        "id_column": "SK_ID_CURR",
        "validation_fraction": 0.2,
        "seed": seed,
        "dataset_fingerprint": train_fingerprint,
    }
    predict_config = {"clip_lower": 0.0, "clip_upper": 1.0}
    return {
        "schema_version": "2",
        "pipeline": {
            "id": f"linear_regression_{transport_mode}",
            "config": {
                "max_workers": 1,
                "fail_fast": True,
                "transport": {
                    "mode": transport_mode,
                    "inline_threshold_bytes": 256 * 1024,
                    "max_payload_bytes": 128 * 1024 * 1024,
                },
            },
        },
        "stages": [
            {"id": "train_path", "type": "literal", "method": "value",
             "config": {"value": str(train_path)}},
            {"id": "train_ingest", "type": "ingestion", "method": "table-files",
             "config": {"max_rows": train_rows + 100}},
            {"id": "fit_linear", "type": "modeling", "method": "linear-regression-fit",
             "config": fit_config},
            {"id": "fit_baseline", "type": "modeling", "method": "mean-baseline-fit",
             "config": baseline_config},
            {"id": "test_path", "type": "literal", "method": "value",
             "config": {"value": str(test_path)}},
            {"id": "test_ingest", "type": "ingestion", "method": "table-files",
             "config": {"max_rows": test_rows + 100}},
            {"id": "predict_linear", "type": "modeling",
             "method": "linear-regression-predict", "config": predict_config},
            {"id": "predict_baseline", "type": "modeling",
             "method": "linear-regression-predict", "config": predict_config},
        ],
        "connections": [
            {"from": "train_path.value", "to": "train_ingest.path"},
            {"from": "train_ingest.tables", "to": "fit_linear.train"},
            {"from": "train_ingest.tables", "to": "fit_baseline.train"},
            {"from": "test_path.value", "to": "test_ingest.path"},
            {"from": "test_ingest.tables", "to": "predict_linear.test"},
            {"from": "test_ingest.tables", "to": "predict_baseline.test"},
            {"from": "fit_linear.model", "to": "predict_linear.model"},
            {"from": "fit_baseline.model", "to": "predict_baseline.model"},
        ],
        "outputs": [
            {"from": "fit_linear.model", "name": "linear_model"},
            {"from": "fit_baseline.model", "name": "baseline_model"},
            {"from": "predict_linear.predictions", "name": "linear_predictions"},
            {"from": "predict_baseline.predictions", "name": "baseline_predictions"},
        ],
    }


def build_remote_plan(train_path: Path, test_path: Path, train_rows: int,
                      test_rows: int, train_fingerprint: str, seed: int,
                      url: str) -> dict:
    endpoint = _endpoint(url)
    fit_config = {
        "target_column": "TARGET",
        "id_column": "SK_ID_CURR",
        "feature_columns": ",".join(FEATURES),
        "fit_intercept": True,
        "standardize": True,
        "ridge_lambda": 0.0,
        "validation_fraction": 0.2,
        "seed": seed,
        "dataset_fingerprint": train_fingerprint,
    }
    return {
        "schema_version": "2",
        "pipeline": {
            "id": "linear_regression_endpoint",
            "config": {"max_workers": 1, "fail_fast": True,
                       "transport": {"mode": "endpoint"}},
        },
        "stages": [
            {"id": "train_path", "type": "literal", "method": "value",
             "config": {"value": str(train_path)}, "endpoint": endpoint},
            {"id": "train_ingest", "type": "ingestion", "method": "table-files",
             "config": {"max_rows": train_rows + 100}, "endpoint": endpoint},
            {"id": "fit_linear", "type": "modeling", "method": "linear-regression-fit",
             "config": fit_config, "endpoint": endpoint},
            {"id": "test_path", "type": "literal", "method": "value",
             "config": {"value": str(test_path)}, "endpoint": endpoint},
            {"id": "test_ingest", "type": "ingestion", "method": "table-files",
             "config": {"max_rows": test_rows + 100}, "endpoint": endpoint},
            {"id": "predict_linear", "type": "modeling",
             "method": "linear-regression-predict",
             "config": {"clip_lower": 0.0, "clip_upper": 1.0}, "endpoint": endpoint},
        ],
        "connections": [
            {"from": "train_path.value", "to": "train_ingest.path"},
            {"from": "train_ingest.tables", "to": "fit_linear.train"},
            {"from": "test_path.value", "to": "test_ingest.path"},
            {"from": "test_ingest.tables", "to": "predict_linear.test"},
            {"from": "fit_linear.model", "to": "predict_linear.model"},
        ],
        "outputs": [
            {"from": "fit_linear.model", "name": "model"},
            {"from": "predict_linear.predictions", "name": "predictions"},
        ],
    }


def write_model(path: Path, model) -> None:
    path.write_text(json.dumps({
        "columns": list(model.columns),
        "rows": [list(row) for row in model.rows],
        "source": model.source,
        "metadata": model.metadata,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def write_predictions(path: Path, predictions) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(predictions.columns)
        for row in predictions.rows:
            writer.writerow(row)


def summarize_execution(result) -> dict:
    stages = result.diagnostics.get("stages", {})
    return {
        "status": result.status,
        "duration_seconds": result.diagnostics.get("duration_seconds"),
        "plan_fingerprint": result.diagnostics.get("plan_fingerprint"),
        "stage_order": result.diagnostics.get("stage_order"),
        "stage_states": {name: data.get("state") for name, data in stages.items()},
        "stage_durations_seconds": {
            name: data.get("duration_seconds") for name, data in stages.items()
        },
        "transfer": result.diagnostics.get("transfer"),
        "errors": result.diagnostics.get("errors"),
    }


def oracle_profiles(train_rows: int, test_rows: int) -> tuple[InputProfile, InputProfile]:
    fit_profile = InputProfile(
        contract="TableBatch",
        data_kind="table",
        item_count=train_rows,
        structured=True,
        sensitive=True,
        requires_local=True,
        available_dependencies=frozenset(),
        input_ports={"train": "TableBatch"},
    )
    predict_profile = InputProfile(
        contract="TableBatch",
        data_kind="table",
        item_count=test_rows,
        structured=True,
        sensitive=True,
        requires_local=True,
        available_dependencies=frozenset(),
        input_ports={"model": "TableBatch", "test": "TableBatch"},
    )
    return fit_profile, predict_profile


def run_local(catalog, plan: dict, output_dir: Path, mode: str):
    compiled = compile_graph_definition(plan, stage_catalog=catalog)
    codec = SafeJSONCodec(max_nodes=2_000_000)
    transfer = TransferManager(
        mode=mode,
        inline_threshold_bytes=256 * 1024,
        max_payload_bytes=128 * 1024 * 1024,
        artifact_root=output_dir / f"transfer-{mode}",
        codec=codec,
    )
    runtime = GraphRuntime(compiled, stage_catalog=catalog, transport=transfer,
                           transfer_root=str(output_dir / f"transfer-{mode}"))
    result = runtime.run({})
    if result.status != "succeeded":
        raise SystemExit(f"Local {mode} run failed: {result.diagnostics.get('errors')}")
    write_model(output_dir / f"model_linear_{mode}.json", result.outputs["linear_model"])
    write_model(output_dir / f"model_baseline_{mode}.json", result.outputs["baseline_model"])
    write_predictions(output_dir / f"predictions_linear_{mode}.csv",
                      result.outputs["linear_predictions"])
    write_predictions(output_dir / f"predictions_baseline_{mode}.csv",
                      result.outputs["baseline_predictions"])
    summary = summarize_execution(result)
    summary["models"] = {
        "linear": result.outputs["linear_model"].metadata["metrics"],
        "baseline": result.outputs["baseline_model"].metadata["metrics"],
    }
    summary["predictions"] = {
        "linear": result.outputs["linear_predictions"].metadata,
        "baseline": result.outputs["baseline_predictions"].metadata,
    }
    return result, summary


def oracle_rank(catalog, result, fit_profile: InputProfile) -> dict:
    linear_meta = result.outputs["linear_model"].metadata
    baseline_meta = result.outputs["baseline_model"].metadata
    linear_metrics = linear_meta["metrics"]["validation"]
    baseline_metrics = baseline_meta["metrics"]["validation"]
    if not linear_metrics["n"]:
        linear_metrics = linear_meta["metrics"]["fit"]
    if not baseline_metrics["n"]:
        baseline_metrics = baseline_meta["metrics"]["fit"]
    stages = result.diagnostics["stages"]
    linear_latency = stages["fit_linear"]["duration_seconds"] * 1000.0
    baseline_latency = stages["fit_baseline"]["duration_seconds"] * 1000.0
    environment = (f"Python {platform.python_version()}; {platform.platform()}; "
                   f"RCAG {__version__}; local CPU")
    metric_sources = {
        "quality": "measured:validation_rmse -> 1/(1+rmse)",
        "latency_ms": "measured:fit_stage_duration",
        "cost_per_1k": "declared:local_compute_zero_marginal_cost",
        "complexity_score": "declared:stage_complexity_class",
        "evolution_score": "declared:version_stability_neutral",
    }
    observations = [
        BenchmarkObservation(
            candidate_id="modeling/linear-regression-fit",
            quality=1.0 / (1.0 + float(linear_metrics["rmse"])),
            latency_ms=max(0.0, linear_latency),
            cost_per_1k=0.0,
            complexity_score=0.35,
            evolution_score=0.5,
            sample_count=max(1, int(linear_metrics["n"])),
            dataset_fingerprint=linear_meta["dataset_fingerprint"],
            config_fingerprint=linear_meta["config_fingerprint"],
            notes="Measured on the held-out split of the real training sample.",
            latency_p95_ms=max(0.0, linear_latency),
            metric_sources=metric_sources,
            runtime_environment=environment,
        ),
        BenchmarkObservation(
            candidate_id="modeling/mean-baseline-fit",
            quality=1.0 / (1.0 + float(baseline_metrics["rmse"])),
            latency_ms=max(0.0, baseline_latency),
            cost_per_1k=0.0,
            complexity_score=0.05,
            evolution_score=0.5,
            sample_count=max(1, int(baseline_metrics["n"])),
            dataset_fingerprint=baseline_meta["dataset_fingerprint"],
            config_fingerprint=baseline_meta["config_fingerprint"],
            notes="Measured on the same held-out split; predicts the training mean.",
            latency_p95_ms=max(0.0, baseline_latency),
            metric_sources=metric_sources,
            runtime_environment=environment,
        ),
    ]
    report = StageOracle(catalog).evaluate(
        "modeling", fit_profile, benchmark_observations=observations)
    payload = report.to_dict()
    payload["measured"] = {
        "linear_validation_rmse": linear_metrics["rmse"],
        "baseline_validation_rmse": baseline_metrics["rmse"],
        "linear_validation_r2": linear_metrics["r2"],
        "baseline_validation_r2": baseline_metrics["r2"],
        "linear_fit_latency_ms": linear_latency,
        "baseline_fit_latency_ms": baseline_latency,
    }
    return payload


def run_remote(catalog, train_path: Path, test_path: Path, train_rows: int,
               test_rows: int, train_fingerprint: str, seed: int,
               output_dir: Path) -> dict:
    token = hashlib.sha256(f"rcag-eval-{seed}-{time.time_ns()}".encode()).hexdigest()
    os.environ[TOKEN_ENV] = token
    allowed = [
        "literal/value",
        "ingestion/table-files",
        "modeling/linear-regression-fit",
        "modeling/linear-regression-predict",
    ]
    handler = make_remote_stage_handler(
        catalog, stage_method_ids=allowed, token_env=TOKEN_ENV,
        max_request_bytes=4 * 1024 * 1024, max_response_bytes=4 * 1024 * 1024)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/stages/invoke"
    try:
        plan = build_remote_plan(train_path, test_path, train_rows, test_rows,
                                 train_fingerprint, seed, url)
        compiled = compile_graph_definition(plan, stage_catalog=catalog)
        events: list[dict] = []
        result = GraphRuntime(compiled, stage_catalog=catalog,
                              logger=ExecutionLogger(sink=events.append)).run({})
        if result.status != "succeeded":
            raise SystemExit(f"Remote endpoint run failed: {result.diagnostics.get('errors')}")
        write_model(output_dir / "model_remote_endpoint.json", result.outputs["model"])
        write_predictions(output_dir / "predictions_remote_endpoint.csv",
                          result.outputs["predictions"])
        summary = summarize_execution(result)
        summary["remote_events"] = {
            "started": sum(1 for event in events if event.get("event") == "remote_stage_started"),
            "finished": sum(1 for event in events if event.get("event") == "remote_stage_finished"),
            "failed": sum(1 for event in events if event.get("event") == "remote_stage_failed"),
            "transports": sorted({event.get("transport") for event in events
                                  if event.get("event") == "remote_stage_finished"}),
            "trace_ids_present": all(event.get("trace_id") for event in events
                                     if event.get("event") in {"remote_stage_started",
                                                               "remote_stage_finished"}),
        }
        summary["model"] = result.outputs["model"].metadata["metrics"]
        summary["predictions"] = result.outputs["predictions"].metadata
        return summary
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        os.environ.pop(TOKEN_ENV, None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-rows", type=int, default=20_000)
    parser.add_argument("--test-rows", type=int, default=8_000)
    parser.add_argument("--remote-rows", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--transport", choices=("json", "artifact", "both"), default="both")
    parser.add_argument("--skip-remote", action="store_true")
    args = parser.parse_args()
    if not args.train.is_file() or not args.test.is_file():
        raise SystemExit("Both --train and --test must point to existing CSV files")
    if args.train_rows < 100 or args.test_rows < 50:
        raise SystemExit("Use at least 100 training rows and 50 test rows")
    if args.remote_rows < 20:
        raise SystemExit("Use at least 20 remote rows")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    train_fingerprint = sha256_file(args.train)
    test_fingerprint = sha256_file(args.test)
    train_header, train_sample, train_stats = reservoir_sample(
        args.train, args.train_rows, args.seed, "TARGET")
    test_header, test_sample, test_stats = reservoir_sample(
        args.test, args.test_rows, args.seed + 1, None)
    missing_features = [name for name in FEATURES
                        if name not in train_header or name not in test_header]
    if missing_features:
        raise SystemExit(f"Required feature columns are missing: {missing_features}")

    train_sample_path = args.output / "train_sample.csv"
    test_sample_path = args.output / "test_sample.csv"
    write_sample(train_sample_path, train_header, train_sample,
                 ["SK_ID_CURR", "TARGET", *FEATURES])
    write_sample(test_sample_path, test_header, test_sample,
                 ["SK_ID_CURR", *FEATURES])
    train_sample_fingerprint = sha256_file(train_sample_path)
    test_sample_fingerprint = sha256_file(test_sample_path)

    manifest = {
        "rcag_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": args.seed,
        "features": FEATURES,
        "train": {
            "path": str(args.train.resolve()),
            "sha256": train_fingerprint,
            **train_stats,
            "sample_path": str(train_sample_path),
            "sample_sha256": train_sample_fingerprint,
        },
        "test": {
            "path": str(args.test.resolve()),
            "sha256": test_fingerprint,
            **test_stats,
            "sample_path": str(test_sample_path),
            "sample_sha256": test_sample_fingerprint,
        },
        "cleaning": {"DAYS_EMPLOYED": "365243 sentinel treated as missing"},
    }
    (args.output / "sample_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    catalog = register_modeling_methods(standard_catalog())
    fit_profile, predict_profile = oracle_profiles(len(train_sample), len(test_sample))
    oracle = StageOracle(catalog)
    dry_fit = oracle.evaluate("modeling", fit_profile)
    dry_predict = oracle.evaluate("modeling", predict_profile)
    oracle_dry = {
        "fit": dry_fit.to_dict(),
        "predict": dry_predict.to_dict(),
    }
    (args.output / "oracle_dry_run.json").write_text(
        json.dumps(oracle_dry, indent=2, ensure_ascii=False), encoding="utf-8")

    modes = ("json", "artifact") if args.transport == "both" else (args.transport,)
    local_runs: dict[str, dict] = {}
    primary_result = None
    for mode in modes:
        plan = build_local_plan(train_sample_path, test_sample_path,
                                len(train_sample), len(test_sample),
                                train_sample_fingerprint, args.seed, mode)
        result, summary = run_local(catalog, plan, args.output, mode)
        local_runs[mode] = summary
        (args.output / f"run_{mode}.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        if primary_result is None:
            primary_result = result

    oracle_ranked = oracle_rank(catalog, primary_result, fit_profile)
    (args.output / "oracle_ranked.json").write_text(
        json.dumps(oracle_ranked, indent=2, ensure_ascii=False), encoding="utf-8")

    remote_summary = None
    if not args.skip_remote:
        remote_dir = args.output / "remote"
        remote_dir.mkdir(exist_ok=True)
        remote_train = remote_dir / "train_remote.csv"
        remote_test = remote_dir / "test_remote.csv"
        remote_train_rows = min(args.remote_rows, len(train_sample))
        remote_test_rows = min(args.remote_rows, len(test_sample))
        with train_sample_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            rows = [next(reader) for _ in range(remote_train_rows)]
        write_sample(remote_train, header, rows, header)
        with test_sample_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            rows = [next(reader) for _ in range(remote_test_rows)]
        write_sample(remote_test, header, rows, header)
        remote_summary = run_remote(
            catalog, remote_train, remote_test, remote_train_rows, remote_test_rows,
            sha256_file(remote_train), args.seed, remote_dir)
        (args.output / "run_remote_endpoint.json").write_text(
            json.dumps(remote_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    ranked_ids = oracle_ranked.get("ranked_candidate_ids", [])
    summary = {
        "status": "ok",
        "elapsed_seconds": time.perf_counter() - started,
        "manifest": str(args.output / "sample_manifest.json"),
        "train_sample": {"rows": len(train_sample), **{
            key: train_stats[key] for key in ("sample_target_positive", "sample_target_rate")}},
        "test_sample": {"rows": len(test_sample)},
        "local_runs": local_runs,
        "oracle_dry_run": {
            "fit_eligible": [decision["candidate_id"] for decision in
                             oracle_dry["fit"]["decisions"] if decision["eligible"]],
            "fit_excluded": [decision["candidate_id"] for decision in
                             oracle_dry["fit"]["decisions"] if not decision["eligible"]],
            "predict_eligible": [decision["candidate_id"] for decision in
                                 oracle_dry["predict"]["decisions"] if decision["eligible"]],
        },
        "oracle_ranked": {
            "ranked_candidate_ids": ranked_ids,
            "measured": oracle_ranked.get("measured"),
        },
        "remote": remote_summary,
        "outputs": sorted(str(path.relative_to(args.output))
                          for path in args.output.rglob("*") if path.is_file()),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

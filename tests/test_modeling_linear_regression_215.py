"""Opt-in linear-regression stages: contracts, transport, Oracle and remote protocol."""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import threading
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.contracts.dynamic import PortContract
from rcag.contracts.stage_io import TableBatch
from rcag.core import ComponentError, ConfigurationError
from rcag.oracle import BenchmarkObservation, InputProfile, StageOracle
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.stage_catalog import standard_catalog
from rcag.stages.modeling import register_modeling_methods
from rcag.transport import RemoteStageClient, TransferManager
from rcag.transport.codec import SafeJSONCodec
from rcag.transport.remote_stage_server import make_remote_stage_handler

TOKEN_ENV = "RCAG_MODELING_TEST_TOKEN"
METHODS = {
    "modeling/linear-regression-fit",
    "modeling/linear-regression-predict",
    "modeling/mean-baseline-fit",
}


def _write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _synthetic(tmp_path, rows=400):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    _write_csv(train, ["id", "x1", "x2", "y"], [
        [index, (index % 17) / 17.0, (index % 13) / 13.0,
         2.0 + 3.0 * ((index % 17) / 17.0) - 1.5 * ((index % 13) / 13.0)]
        for index in range(rows)
    ])
    _write_csv(test, ["id", "x1", "x2"], [
        [10_000 + index, (index % 17) / 17.0, (index % 13) / 13.0]
        for index in range(60)
    ])
    return train, test


def _plan(train, test, mode):
    return {
        "schema_version": "2",
        "pipeline": {"id": f"modeling_{mode}", "config": {
            "max_workers": 1, "fail_fast": True,
            "transport": {"mode": mode, "inline_threshold_bytes": 1024,
                          "max_payload_bytes": 2_000_000}}},
        "stages": [
            {"id": "train_path", "type": "literal", "method": "value",
             "config": {"value": str(train)}},
            {"id": "train_ingest", "type": "ingestion", "method": "table-files",
             "config": {"max_rows": 1000}},
            {"id": "fit", "type": "modeling", "method": "linear-regression-fit",
             "config": {"target_column": "y", "id_column": "id",
                        "feature_columns": "x1,x2", "validation_fraction": 0.2,
                        "seed": 5}},
            {"id": "test_path", "type": "literal", "method": "value",
             "config": {"value": str(test)}},
            {"id": "test_ingest", "type": "ingestion", "method": "table-files",
             "config": {"max_rows": 1000}},
            {"id": "predict", "type": "modeling", "method": "linear-regression-predict",
             "config": {"clip_lower": -1e9, "clip_upper": 1e9}},
        ],
        "connections": [
            {"from": "train_path.value", "to": "train_ingest.path"},
            {"from": "train_ingest.tables", "to": "fit.train"},
            {"from": "test_path.value", "to": "test_ingest.path"},
            {"from": "test_ingest.tables", "to": "predict.test"},
            {"from": "fit.model", "to": "predict.model"},
        ],
        "outputs": [{"from": "fit.model", "name": "model"},
                    {"from": "predict.predictions", "name": "predictions"}],
    }


def test_modeling_methods_are_opt_in_and_leave_the_builtin_catalog_unchanged():
    builtin = standard_catalog()
    assert len(builtin.methods()) == 86
    assert not builtin.methods("modeling")
    catalog = register_modeling_methods(standard_catalog())
    assert {f"{spec.stage_type}/{spec.method}" for spec in catalog.methods("modeling")} == METHODS
    assert len(catalog.methods()) == 89


@pytest.mark.parametrize("mode", ["json", "artifact"])
def test_linear_regression_fit_and_predict_cross_real_transport(tmp_path, mode):
    train, test = _synthetic(tmp_path)
    catalog = register_modeling_methods(standard_catalog())
    compiled = compile_graph_definition(_plan(train, test, mode), stage_catalog=catalog)
    transfer = TransferManager(
        mode=mode, inline_threshold_bytes=1024, max_payload_bytes=2_000_000,
        artifact_root=tmp_path / "transfer", codec=SafeJSONCodec(max_nodes=1_000_000))
    result = GraphRuntime(compiled, stage_catalog=catalog, transport=transfer,
                          transfer_root=str(tmp_path / "transfer")).run({})
    assert result.status == "succeeded", result.diagnostics
    model = result.outputs["model"]
    predictions = result.outputs["predictions"]
    assert isinstance(model, TableBatch) and isinstance(predictions, TableBatch)
    assert model.columns == ("term", "role", "coefficient", "impute_value", "scale")
    assert {row[0] for row in model.rows} == {"intercept", "x1", "x2"}
    assert model.metadata["metrics"]["validation"]["rmse"] < 1e-6
    assert predictions.columns == ("id", "prediction")
    assert len(predictions.rows) == 60
    for identifier, prediction in predictions.rows:
        index = identifier - 10_000
        expected = 2.0 + 3.0 * ((index % 17) / 17.0) - 1.5 * ((index % 13) / 13.0)
        assert math.isclose(prediction, expected, rel_tol=0.0, abs_tol=1e-6)
    assert not list((tmp_path / "transfer").glob("*/"))


def test_missing_values_are_imputed_and_probability_clipping_is_reported(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    _write_csv(train, ["id", "x1", "x2", "y"], [
        [index, "" if index % 5 == 0 else (index % 17) / 17.0,
         "" if index % 7 == 0 else (index % 13) / 13.0,
         1 if (index % 17) / 17.0 > 0.5 else 0]
        for index in range(500)
    ])
    _write_csv(test, ["id", "x1", "x2"], [
        [index, "" if index % 4 == 0 else 5.0, "" if index % 6 == 0 else -5.0]
        for index in range(100)
    ])
    catalog = register_modeling_methods(standard_catalog())
    plan = _plan(train, test, "json")
    for stage in plan["stages"]:
        if stage["id"] == "fit":
            stage["config"].update({"target_column": "y", "feature_columns": "x1,x2"})
        if stage["id"] == "predict":
            stage["config"].update({"clip_lower": 0.0, "clip_upper": 1.0})
    result = GraphRuntime(compile_graph_definition(plan, stage_catalog=catalog),
                          stage_catalog=catalog).run({})
    assert result.status == "succeeded", result.diagnostics
    summary = result.outputs["predictions"].metadata
    assert summary["missing_imputed"] > 0
    assert summary["clipped"] > 0
    assert all(0.0 <= row[1] <= 1.0 for row in result.outputs["predictions"].rows)


def test_incompatible_port_contract_is_rejected_before_execution(tmp_path):
    source = tmp_path / "notes"
    source.mkdir()
    (source / "a.txt").write_text("hello", encoding="utf-8")
    plan = {
        "schema_version": "2",
        "pipeline": {"id": "bad_contract", "config": {"max_workers": 1}},
        "stages": [
            {"id": "path", "type": "literal", "method": "value",
             "config": {"value": str(source)}},
            {"id": "ingest", "type": "ingestion", "method": "local-files",
             "config": {"max_file_bytes": 10_000}},
            {"id": "fit", "type": "modeling", "method": "linear-regression-fit",
             "config": {"target_column": "y"}},
        ],
        "connections": [
            {"from": "path.value", "to": "ingest.path"},
            {"from": "ingest.documents", "to": "fit.train"},
        ],
        "outputs": [{"from": "fit.model", "name": "model"}],
    }
    with pytest.raises(ConfigurationError, match="incompatible contracts"):
        compile_graph_definition(
            plan, stage_catalog=register_modeling_methods(standard_catalog()))


def test_oracle_prunes_by_ports_and_ranks_only_measured_candidates():
    catalog = register_modeling_methods(standard_catalog())
    fit_profile = InputProfile(
        contract="TableBatch", data_kind="table", structured=True,
        requires_local=True, available_dependencies=frozenset(),
        input_ports={"train": "TableBatch"})
    predict_profile = InputProfile(
        contract="TableBatch", data_kind="table", structured=True,
        requires_local=True, available_dependencies=frozenset(),
        input_ports={"model": "TableBatch", "test": "TableBatch"})
    oracle = StageOracle(catalog)
    dry = oracle.evaluate("modeling", fit_profile)
    assert {decision.candidate.candidate_id for decision in dry.eligible} == {
        "modeling/linear-regression-fit", "modeling/mean-baseline-fit"}
    assert any("do not match required ports" in reason
               for decision in dry.decisions
               if decision.candidate.method == "linear-regression-predict"
               for reason in decision.excluded_reasons)
    assert [decision.candidate.method for decision in
            oracle.evaluate("modeling", predict_profile).eligible] == ["linear-regression-predict"]

    sources = {"quality": "test:rmse", "latency_ms": "test:duration",
               "cost_per_1k": "test:local", "complexity_score": "test:class",
               "evolution_score": "test:stable"}
    observations = [
        BenchmarkObservation("modeling/linear-regression-fit", quality=0.9,
                             latency_ms=10.0, cost_per_1k=0.0, complexity_score=0.4,
                             evolution_score=0.5, sample_count=100,
                             dataset_fingerprint="dataset", config_fingerprint="cfg",
                             metric_sources=sources, runtime_environment="test"),
        BenchmarkObservation("modeling/mean-baseline-fit", quality=0.7,
                             latency_ms=5.0, cost_per_1k=0.0, complexity_score=0.1,
                             evolution_score=0.5, sample_count=100,
                             dataset_fingerprint="dataset", config_fingerprint="cfg2",
                             metric_sources=sources, runtime_environment="test"),
    ]
    ranked = oracle.evaluate("modeling", fit_profile, benchmark_observations=observations)
    assert [decision.candidate.method for decision in ranked.ranked] == [
        "linear-regression-fit", "mean-baseline-fit"]


def test_remote_stage_protocol_executes_fit_and_predict(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, "modeling-secret")
    catalog = register_modeling_methods(standard_catalog())
    handler = make_remote_stage_handler(
        catalog, stage_method_ids=["modeling/linear-regression-fit",
                                   "modeling/linear-regression-predict"],
        token_env=TOKEN_ENV, max_request_bytes=2_000_000, max_response_bytes=2_000_000)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/stages/invoke"
    train = TableBatch(
        columns=("id", "x1", "x2", "y"),
        rows=tuple((index, (index % 17) / 17.0, (index % 13) / 13.0,
                    2.0 + 3.0 * ((index % 17) / 17.0) - 1.5 * ((index % 13) / 13.0))
                   for index in range(120)),
        source="remote-train", metadata={})
    test = TableBatch(
        columns=("id", "x1", "x2"),
        rows=tuple((1000 + index, (index % 17) / 17.0, (index % 13) / 13.0)
                   for index in range(20)),
        source="remote-test", metadata={})
    try:
        fit_client = RemoteStageClient(
            url, expected_outputs={"model": PortContract("TableBatch")},
            token_env=TOKEN_ENV, allow_insecure_local=True)
        model = fit_client.invoke(
            "modeling/linear-regression-fit", inputs={"train": train},
            config={"target_column": "y", "id_column": "id",
                    "feature_columns": "x1,x2", "validation_fraction": 0.2, "seed": 2},
            trace_id="model-fit")["model"]
        predict_client = RemoteStageClient(
            url, expected_outputs={"predictions": PortContract("TableBatch")},
            token_env=TOKEN_ENV, allow_insecure_local=True)
        predictions = predict_client.invoke(
            "modeling/linear-regression-predict",
            inputs={"model": model, "test": test},
            config={"clip_lower": -1e9, "clip_upper": 1e9},
            trace_id="model-predict")["predictions"]
        assert len(predictions.rows) == 20
        for identifier, prediction in predictions.rows:
            index = identifier - 1000
            expected = 2.0 + 3.0 * ((index % 17) / 17.0) - 1.5 * ((index % 13) / 13.0)
            assert math.isclose(prediction, expected, abs_tol=1e-6)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_table_ingestion_converts_each_column_once(tmp_path, monkeypatch):
    import rcag.stages.ingestion.media as media

    path = tmp_path / "people.csv"
    _write_csv(path, ["name", "age"], [[f"p{index}", index] for index in range(500)])
    calls = []
    original = media._convert_column

    def counting(values, kind):
        calls.append(len(values))
        return original(values, kind)

    monkeypatch.setattr(media, "_convert_column", counting)
    batch = media.table_files(path, max_rows=1000)
    assert len(batch.rows) == 500
    assert len(calls) == 2
    assert batch.rows[0] == ("p0", 0)

# ---------------------------------------------------------------------------
# Opt-in stage family source export
# ---------------------------------------------------------------------------

EXPORT_METHODS = [
    "ingestion/table-files",
    "literal/value",
    "modeling/linear-regression-fit",
    "modeling/linear-regression-predict",
    "modeling/mean-baseline-fit",
]
MODELING_REGISTRAR = {"modeling": "rcag.stages.modeling:register_modeling_methods"}


def _exported_script(train, test):
    return f"""
import sys
sys.path.insert(0, {str(train.parent / 'project')!r})
import wiring
import rcag
catalog = wiring.export_stage_catalog()
assert [m.method for m in catalog.methods("modeling")] == [
    "linear-regression-fit", "linear-regression-predict", "mean-baseline-fit"]
from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.runtime.graph_runtime import GraphRuntime
plan = {{
 "schema_version": "2",
 "pipeline": {{"id": "exported_modeling", "config": {{"max_workers": 1, "fail_fast": True,
   "transport": {{"mode": "json", "inline_threshold_bytes": 1024, "max_payload_bytes": 2000000}}}}}},
 "stages": [
   {{"id": "train_path", "type": "literal", "method": "value", "config": {{"value": {str(train)!r}}}}},
   {{"id": "train_ingest", "type": "ingestion", "method": "table-files", "config": {{"max_rows": 1000}}}},
   {{"id": "fit", "type": "modeling", "method": "linear-regression-fit",
     "config": {{"target_column": "y", "id_column": "id", "feature_columns": "x1,x2",
                 "validation_fraction": 0.2, "seed": 5}}}},
   {{"id": "test_path", "type": "literal", "method": "value", "config": {{"value": {str(test)!r}}}}},
   {{"id": "test_ingest", "type": "ingestion", "method": "table-files", "config": {{"max_rows": 1000}}}},
   {{"id": "predict", "type": "modeling", "method": "linear-regression-predict",
     "config": {{"clip_lower": -1e9, "clip_upper": 1e9}}}},
 ],
 "connections": [
   {{"from": "train_path.value", "to": "train_ingest.path"}},
   {{"from": "train_ingest.tables", "to": "fit.train"}},
   {{"from": "test_path.value", "to": "test_ingest.path"}},
   {{"from": "test_ingest.tables", "to": "predict.test"}},
   {{"from": "fit.model", "to": "predict.model"}},
 ],
 "outputs": [{{"from": "fit.model", "name": "model"}},
             {{"from": "predict.predictions", "name": "predictions"}}],
}}
result = GraphRuntime(compile_graph_definition(plan, stage_catalog=catalog), stage_catalog=catalog).run({{}})
assert result.status == "succeeded", result.diagnostics
model = result.outputs["model"]
assert model.metadata["metrics"]["validation"]["rmse"] < 1e-6
assert len(result.outputs["predictions"].rows) == 25
print("EXPORT_OK", rcag.__file__, model.metadata["row_count"])
"""


def test_source_export_bundles_optin_modeling_without_proprietary_oracle(tmp_path):
    from rcag.source_export import export_source

    archive = tmp_path / "modeling_export.zip"
    result = export_source(EXPORT_METHODS, archive, stage_registrars=MODELING_REGISTRAR)
    assert archive.is_file()
    assert set(result["method_ids"]) == set(EXPORT_METHODS)
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        manifest = json.loads(bundle.read("export_manifest.json"))
        wiring = bundle.read("wiring.py").decode("utf-8")
        readme = bundle.read("README.md").decode("utf-8")
        ports = json.loads(bundle.read("schemas/available_stage_ports.json"))
        contracts = json.loads(bundle.read("schemas/stage_contracts.json"))
        bundle.extractall(tmp_path / "project")
    assert sorted(manifest["stage_methods"]) == sorted(EXPORT_METHODS)
    assert manifest["stage_registrars"] == MODELING_REGISTRAR
    assert "rcag/stages/modeling/linear_regression.py" in names
    assert "export_stage_catalog" in wiring
    assert "from rcag.stages.modeling import register_modeling_methods" in wiring
    assert "Opt-in stage extensions" in readme
    assert "modeling/linear-regression-fit" in ports
    assert "modeling/linear-regression-predict" in contracts["methods"]
    assert "License.md" in names
    assert not any("oracle" in part.lower() for name in names for part in Path(name).parts)
    assert "rcag/oracle.py" not in names

    project = tmp_path / "project"
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    _write_csv(train, ["id", "x1", "x2", "y"], [
        [index, (index % 17) / 17.0, (index % 13) / 13.0,
         2.0 + 3.0 * ((index % 17) / 17.0) - 1.5 * ((index % 13) / 13.0)]
        for index in range(240)
    ])
    _write_csv(test, ["id", "x1", "x2"], [
        [1000 + index, (index % 17) / 17.0, (index % 13) / 13.0]
        for index in range(25)
    ])
    script = tmp_path / "run_exported.py"
    script.write_text(_exported_script(train, test), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-I", str(script), str(project)],
                          capture_output=True, text=True, cwd=str(project))
    assert proc.returncode == 0, proc.stderr
    assert "EXPORT_OK" in proc.stdout
    assert str(project).replace("\\", "/") in proc.stdout.replace("\\", "/")


def test_export_source_rejects_optin_stage_without_registrar(tmp_path):
    from rcag.source_export import export_source

    with pytest.raises(ConfigurationError, match="Unsupported type/method"):
        export_source(["modeling/linear-regression-fit"], tmp_path / "missing.zip")


@pytest.mark.parametrize("reference, message", [
    ("os:system", "trusted rcag module"),
    ("rcag.oracle:register", "proprietary code"),
    ("rcag.stages.missing:register", "missing from the source tree"),
])
def test_export_source_rejects_untrusted_stage_registrar(tmp_path, reference, message):
    from rcag.source_export import export_source

    with pytest.raises(ConfigurationError, match=message):
        export_source(EXPORT_METHODS, tmp_path / "bad.zip",
                      stage_registrars={"modeling": reference})


def test_export_source_rejects_missing_registrar_function(tmp_path):
    from rcag.source_export import export_source

    with pytest.raises(ConfigurationError, match="not callable"):
        export_source(EXPORT_METHODS, tmp_path / "bad.zip",
                      stage_registrars={"modeling": "rcag.stages.modeling:missing_registrar"})


def test_cli_export_source_registers_optin_modeling_family(tmp_path):
    archive = tmp_path / "cli_modeling.zip"
    proc = subprocess.run(
        [sys.executable, "-m", "rcag.cli", "export-source",
         "--methods", "modeling/mean-baseline-fit", "modeling/linear-regression-predict",
         "--output", str(archive),
         "--stage-registrar", "modeling=rcag.stages.modeling:register_modeling_methods"],
        capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[1]))
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert archive.is_file()
    assert payload["method_ids"] == ["modeling/linear-regression-predict", "modeling/mean-baseline-fit"]
    with zipfile.ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("export_manifest.json"))
    assert manifest["stage_registrars"] == MODELING_REGISTRAR

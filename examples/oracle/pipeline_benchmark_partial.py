"""Runnable end-to-end Oracle benchmark with honest partial metrics.

This example deliberately omits cost, complexity, and evolution evaluators.
Consequently, it produces measurements but does not claim a complete ranking.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rcag.oracle import InputProfile
from rcag.oracle_pipeline import PipelineBlueprint, PipelineCombinationOracle, PipelineEdge, PipelineStageSlot
from rcag.oracle_pipeline_benchmark import PipelineBenchmarkCase, PipelineBenchmarkHarness
from rcag.oracle_pipeline_runner import CatalogPipelineRunner
from rcag.stages.catalog import standard_catalog


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="oracle-benchmark-report.json")
    args = parser.parse_args()

    catalog = standard_catalog()
    blueprint = PipelineBlueprint("oracle-benchmark-example", (
        PipelineStageSlot("literal", "literal", InputProfile(contract="Any")),
        PipelineStageSlot("normalize", "transform", InputProfile(contract="Any")),
    ), (PipelineEdge("literal", "value", "normalize", "text"),))
    stage_configs = {"literal": {"value": "  RCAG   Oracle benchmark  "}}
    runner = CatalogPipelineRunner(blueprint, catalog=catalog, stage_configs=stage_configs)
    case = PipelineBenchmarkCase("normalization-1", {}, "sha256:rcag-example-dataset-v1",
                                 expected_output="RCAG Oracle benchmark", units=3)

    harness = PipelineBenchmarkHarness(
        oracle=PipelineCombinationOracle(catalog, rules=()),
        repeats=3,
        warmups=1,
        quality_evaluator=lambda combination, sample, output: 1.0 if output.get("normalize.value") == sample.expected_output else 0.0,
        metric_sources={"quality": "exact-match-normalization-v1", "latency_ms": "python-perf-counter-v1"},
        runtime_environment="local-example-not-production-benchmark",
    )
    report = harness.run(blueprint, [case], runner=runner,
        runner_config={"stage_configs": stage_configs, "runner": "CatalogPipelineRunner"})
    destination = Path(args.output)
    destination.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report.to_dict()["summary"], indent=2))
    print(f"Report written to {destination.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

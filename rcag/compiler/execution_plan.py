"""Deterministic, immutable execution-plan representation for compiled pipelines.

The plan records the exact resolved component/version/configuration decisions made by
validation. It deliberately serializes config payloads to canonical JSON strings so a
frozen plan cannot be mutated through nested dict/list references.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping

from ..core import ConfigurationError

PLAN_SCHEMA_VERSION = 1


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"Execution plan contains non-JSON or non-finite data ({type(exc).__name__}).") from exc


@dataclass(frozen=True)
class PlanStage:
    stage_id: str
    stage_type: str
    method: str
    component_id: str
    component_type: str
    component_version: str
    contract_version: str
    input_contract: str
    output_contract: str
    depends_on: tuple[str, ...]
    config_json: str

    @property
    def config(self) -> dict[str, Any]:
        """Return a defensive copy of the stage configuration."""
        return json.loads(self.config_json)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id, "stage_type": self.stage_type, "method": self.method,
            "component_id": self.component_id, "component_type": self.component_type,
            "component_version": self.component_version, "contract_version": self.contract_version,
            "input_contract": self.input_contract, "output_contract": self.output_contract,
            "depends_on": list(self.depends_on), "config": self.config,
        }


@dataclass(frozen=True)
class ExecutionPlan:
    """Immutable, fingerprinted plan; config and stage payloads are stored canonically."""
    pipeline_name: str
    schema_version: int
    config_json: str
    stages: tuple[PlanStage, ...]
    required_extras: tuple[str, ...] = ()
    plan_schema_version: int = PLAN_SCHEMA_VERSION

    @property
    def config(self) -> dict[str, Any]:
        return json.loads(self.config_json)

    def _payload(self) -> dict[str, Any]:
        return {
            "plan_schema_version": self.plan_schema_version,
            "pipeline_name": self.pipeline_name,
            "schema_version": self.schema_version,
            "config": self.config,
            "stages": [stage.to_dict() for stage in self.stages],
            "required_extras": list(self.required_extras),
        }

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(_canonical(self._payload()).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["fingerprint"] = self.fingerprint
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExecutionPlan":
        if not isinstance(data, Mapping):
            raise ConfigurationError("Execution plan must be a mapping.")
        if data.get("plan_schema_version") != PLAN_SCHEMA_VERSION:
            raise ConfigurationError("Unsupported execution-plan schema version.")
        name = data.get("pipeline_name")
        schema_version = data.get("schema_version")
        config = data.get("config")
        raw_stages = data.get("stages")
        extras = data.get("required_extras", [])
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError("Execution plan pipeline_name must be a non-empty string.")
        if not isinstance(schema_version, int) or isinstance(schema_version, bool) or schema_version < 1:
            raise ConfigurationError("Execution plan schema_version must be a positive integer.")
        if not isinstance(config, dict) or not isinstance(raw_stages, list) or not raw_stages:
            raise ConfigurationError("Execution plan requires a config mapping and at least one stage.")
        if not isinstance(extras, list) or not all(isinstance(x, str) and x for x in extras):
            raise ConfigurationError("Execution plan required_extras must be a list of non-empty strings.")
        stages = []
        seen: dict[str, PlanStage] = {}
        for index, raw in enumerate(raw_stages):
            where = f"execution plan stages[{index}]"
            if not isinstance(raw, dict):
                raise ConfigurationError(f"{where} must be a mapping.")
            string_fields = ("stage_id", "stage_type", "method", "component_id", "component_type", "component_version", "contract_version", "input_contract", "output_contract")
            if any(not isinstance(raw.get(key), str) or not raw[key].strip() for key in string_fields):
                raise ConfigurationError(f"{where} has a missing or invalid identity/contract field.")
            deps = raw.get("depends_on", [])
            stage_config = raw.get("config", {})
            if not isinstance(deps, list) or not all(isinstance(x, str) and x for x in deps):
                raise ConfigurationError(f"{where}.depends_on must be a list of stage IDs.")
            if len(deps) != len(set(deps)):
                raise ConfigurationError(f"{where} has duplicate dependencies.")
            if not isinstance(stage_config, dict):
                raise ConfigurationError(f"{where}.config must be a mapping.")
            stage = PlanStage(*(raw[key] for key in string_fields), tuple(deps), _canonical(stage_config))
            if stage.stage_id in seen:
                raise ConfigurationError(f"Execution plan contains duplicate stage ID '{stage.stage_id}'.")
            for dep in stage.depends_on:
                if dep not in seen:
                    raise ConfigurationError(f"{where} references unknown or forward dependency '{dep}'.")
            accepted = set(stage.input_contract.split("|"))
            for dep in stage.depends_on:
                output = seen[dep].output_contract
                if output not in accepted:
                    raise ConfigurationError(f"Execution plan contract mismatch on '{dep}' -> '{stage.stage_id}'.")
            seen[stage.stage_id] = stage
            stages.append(stage)
        plan = cls(name, schema_version, _canonical(config), tuple(stages), tuple(sorted(set(extras))), PLAN_SCHEMA_VERSION)
        supplied_fingerprint = data.get("fingerprint")
        if not isinstance(supplied_fingerprint, str) or supplied_fingerprint != plan.fingerprint:
            raise ConfigurationError("Execution plan fingerprint is missing or does not match its contents.")
        return plan


def make_execution_plan(compiled: Any, required_extras: tuple[str, ...] | list[str] = ()) -> ExecutionPlan:
    stages = []
    for stage in compiled.stages:
        stages.append(PlanStage(
            stage.stage_id, stage.stage_type, stage.method, stage.component_id,
            stage.component_type, stage.component_version, "1", stage.input_contract,
            stage.output_contract, tuple(stage.depends_on), _canonical(dict(stage.config)),
        ))
    return ExecutionPlan(
        compiled.name, compiled.schema_version, _canonical(compiled.config.to_dict()),
        tuple(stages), tuple(sorted(set(required_extras))), PLAN_SCHEMA_VERSION,
    )

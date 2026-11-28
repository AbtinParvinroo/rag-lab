"""Trusted, explicit processor injection. YAML never loads Python code."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Any
from rcag.core import ConfigurationError
from rcag.contracts.dynamic import PortContract


@dataclass(frozen=True)
class StageMethod:
    stage_type: str
    method: str
    inputs: dict[str, PortContract]
    outputs: dict[str, PortContract]
    config_schema: dict[str, type] = field(default_factory=dict)
    required_config: frozenset[str] = frozenset()
    processor: Callable | None = None
    safe_concurrent: bool = False
    version: str = "1"
    optional_dependency: str | None = None
    capabilities: frozenset[str] = frozenset()
    complexity_class: str = "unknown"
    cost_model: str = "unknown"
    data_kinds: frozenset[str] = frozenset()
    quality_metrics: frozenset[str] = frozenset()
    built_in: bool = False

    def __post_init__(self):
        if not isinstance(self.stage_type, str) or not self.stage_type.strip() or not isinstance(self.method, str) or not self.method.strip() or not self.outputs:
            raise ConfigurationError("Stage/method identifiers and outputs are required")
        if not isinstance(self.inputs, dict) or not isinstance(self.outputs, dict):
            raise ConfigurationError("Stage input and output ports must be mappings")
        if any(not isinstance(k, str) or not k.isidentifier() or not isinstance(v, PortContract) for d in (self.inputs, self.outputs) for k, v in d.items()):
            raise ConfigurationError("Ports must have valid identifiers and port contracts")
        if self.processor is not None and not callable(self.processor):
            raise ConfigurationError("Stage processor must be callable")
        if not self.required_config <= self.config_schema.keys():
            raise ConfigurationError("Required config must be part of config schema")
        for name, values in (("capabilities", self.capabilities), ("data_kinds", self.data_kinds), ("quality_metrics", self.quality_metrics)):
            if not isinstance(values, (set, frozenset, tuple, list)) or any(not isinstance(v, str) or not v.strip() for v in values):
                raise ConfigurationError(f"Stage metadata {name} must contain non-empty strings")
            object.__setattr__(self, name, frozenset(values))
        if not isinstance(self.complexity_class, str) or not self.complexity_class.strip():
            raise ConfigurationError("Stage metadata complexity_class is required")
        if not isinstance(self.cost_model, str) or not self.cost_model.strip():
            raise ConfigurationError("Stage metadata cost_model is required")
        if type(self.built_in) is not bool:
            raise ConfigurationError("Stage metadata built_in must be boolean")


class StageCatalog:
    def __init__(self):
        self._methods: dict[tuple[str, str], StageMethod] = {}

    def register(self, spec: StageMethod) -> None:
        key = (spec.stage_type, spec.method)
        if key in self._methods:
            raise ConfigurationError(f"Duplicate stage method {key!r}")
        self._methods[key] = spec

    def get(self, key: tuple[str, str]) -> StageMethod:
        if key not in self._methods:
            raise ConfigurationError(f"Unsupported type/method {key!r}; register a trusted processor before compilation")
        return self._methods[key]

    def methods(self, stage_type: str | None = None) -> tuple[StageMethod, ...]:
        """Return an immutable, deterministically ordered view of registered methods."""
        return tuple(spec for (registered_stage, _), spec in sorted(self._methods.items())
                     if stage_type is None or registered_stage == stage_type)

    def validate_config(self, spec: StageMethod, config: dict, stage_id: str) -> None:
        if not isinstance(config, dict):
            raise ConfigurationError(f"Stage '{stage_id}' config must be an object")
        unknown = set(config) - spec.config_schema.keys()
        if unknown:
            raise ConfigurationError(f"Stage '{stage_id}' unknown config: {sorted(unknown)}")
        missing = spec.required_config - config.keys()
        if missing:
            raise ConfigurationError(f"Stage '{stage_id}' requires config {sorted(missing)}")
        if spec.optional_dependency:
            from importlib.util import find_spec
            if find_spec(spec.optional_dependency) is None:
                raise ConfigurationError(f"Stage '{stage_id}' requires optional dependency {spec.optional_dependency}")
        for key, value in config.items():
            typ = spec.config_schema[key]
            if not isinstance(value, typ) or (type(value) is bool and (typ in (int, float) or isinstance(typ, tuple))):
                label = typ.__name__ if isinstance(typ, type) else "number"
                raise ConfigurationError(f"Stage '{stage_id}' config.{key} must be {label}")


def load_builtin_definitions() -> dict:
    """Load per-stage declarative schemas and verify the legacy schema snapshot.

    Each ``rcag/stages/<stage_type>/schema.json`` is the authoritative contract
    for that stage family. ``contracts/builtin_stage_methods.json`` remains a
    generated compatibility snapshot for older tooling and source exporters;
    drift between the two representations is rejected at startup.
    No executable code is loaded from JSON.
    """
    import json
    from pathlib import Path

    package_root = Path(__file__).resolve().parent.parent
    stages_root = package_root / "stages"
    definitions: dict[str, dict] = {}
    schema_files = sorted(stages_root.glob("*/schema.json"))
    if not schema_files:
        # Compatibility fallback for source trees predating stage-local schemas.
        definitions = json.loads((package_root / "contracts" / "builtin_stage_methods.json").read_text(encoding="utf-8"))
        if not isinstance(definitions, dict):
            raise ConfigurationError("Built-in stage specifications must be a mapping")
        return definitions

    for schema_path in schema_files:
        try:
            payload = json.loads(schema_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"Cannot read stage schema '{schema_path.relative_to(package_root)}'") from exc
        stage_type = schema_path.parent.name
        if not isinstance(payload, dict) or set(payload) != {"schema_version", "stage_type", "methods"}:
            raise ConfigurationError(f"Invalid stage schema envelope in '{schema_path.relative_to(package_root)}'")
        if payload["schema_version"] != "1" or payload["stage_type"] != stage_type or not isinstance(payload["methods"], dict):
            raise ConfigurationError(f"Stage schema identity/version mismatch in '{schema_path.relative_to(package_root)}'")
        for method, definition in payload["methods"].items():
            if not isinstance(method, str) or not method.strip() or "/" in method:
                raise ConfigurationError(f"Invalid method ID in '{schema_path.relative_to(package_root)}'")
            key = f"{stage_type}/{method}"
            if key in definitions:
                raise ConfigurationError(f"Duplicate stage schema definition '{key}'")
            definitions[key] = definition

    snapshot_path = package_root / "contracts" / "builtin_stage_methods.json"
    try:
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError("Cannot read legacy built-in stage schema snapshot") from exc
    if not isinstance(snapshot, dict) or snapshot != definitions:
        raise ConfigurationError("Stage-local schemas and builtin_stage_methods.json compatibility snapshot are out of sync")
    return dict(sorted(definitions.items()))


def standard_catalog() -> StageCatalog:
    """Build a trusted catalog from declarative contracts and vetted adapters."""
    from rcag.stage_processors import BUILTIN_PROCESSORS
    definitions = load_builtin_definitions()
    catalog = StageCatalog()
    for key, definition in definitions.items():
        if key.count("/") != 1:
            raise ConfigurationError("Stage specification key must be type/method")
        stage_type, method = key.split("/")
        allowed_keys = {"inputs", "outputs", "config", "required", "concurrent", "optional_dependency", "metadata"}
        if not isinstance(definition, dict) or set(definition) != allowed_keys:
            raise ConfigurationError(f"Invalid stage definition for {key}")
        classes = {"str": str, "int": int, "float": float, "bool": bool, "number": (int, float)}
        if any(v not in classes for v in definition["config"].values()):
            raise ConfigurationError(f"Unsupported config value type for {key}")
        metadata = definition["metadata"]
        metadata_keys = {"capabilities", "complexity_class", "cost_model", "data_kinds", "quality_metrics"}
        if not isinstance(metadata, dict) or set(metadata) != metadata_keys:
            raise ConfigurationError(f"Invalid capability metadata for {key}")
        for list_key in ("capabilities", "data_kinds", "quality_metrics"):
            values = metadata[list_key]
            if not isinstance(values, list) or len(values) != len(set(values)) or any(not isinstance(v, str) or not v.strip() for v in values):
                raise ConfigurationError(f"{key}.metadata.{list_key} must be a unique list of non-empty strings")
        if not isinstance(metadata["complexity_class"], str) or not metadata["complexity_class"].strip():
            raise ConfigurationError(f"{key}.metadata.complexity_class is required")
        if not isinstance(metadata["cost_model"], str) or not metadata["cost_model"].strip():
            raise ConfigurationError(f"{key}.metadata.cost_model is required")
        spec = StageMethod(stage_type, method,
                {k: PortContract(v) for k, v in definition["inputs"].items()},
                {k: PortContract(v) for k, v in definition["outputs"].items()},
                {k: classes[v] for k, v in definition["config"].items()},
                frozenset(definition["required"]), BUILTIN_PROCESSORS.get((stage_type, method)),
                safe_concurrent=definition["concurrent"],
                optional_dependency=definition["optional_dependency"],
                capabilities=frozenset(metadata["capabilities"]),
                complexity_class=metadata["complexity_class"],
                cost_model=metadata["cost_model"],
                data_kinds=frozenset(metadata["data_kinds"]),
                quality_metrics=frozenset(metadata["quality_metrics"]),
                built_in=True)
        if spec.processor is None:
            raise ConfigurationError(f"Missing trusted implementation for {key}")
        catalog.register(spec)
    if set(BUILTIN_PROCESSORS) != set(catalog._methods):
        raise ConfigurationError("Built-in contracts and processors are out of sync")
    return catalog

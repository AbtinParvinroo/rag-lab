"""Safe, strict YAML loading for versioned pipeline definitions."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from ..core import ConfigurationError

ROOT_KEYS = {"schema_version", "pipeline"}
PIPELINE_KEYS = {"name", "config", "stages"}
STAGE_KEYS = {"id", "type", "method", "config", "depends_on"}


def _mapping(value: Any, where: str) -> dict:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ConfigurationError(f"{where} must be a mapping with string keys.")
    return value


def _validate_json_compatible(value: Any, where: str = "pipeline") -> None:
    import math
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigurationError(f"{where} contains a non-finite number.")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_compatible(item, f"{where}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ConfigurationError(f"{where} contains a non-string mapping key.")
            _validate_json_compatible(item, f"{where}.{key}")
        return
    raise ConfigurationError(f"{where} contains unsupported YAML value type '{type(value).__name__}'. Use JSON-compatible scalar, list, and mapping values.")


def load_pipeline_definition(path_or_text: str | Path, *, from_text: bool = False, stage_catalog=None) -> dict:
    if from_text:
        raw_text = str(path_or_text)
        source_label = "pipeline YAML"
    else:
        path = Path(path_or_text).expanduser()
        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigurationError(f"Cannot read pipeline definition '{path}': {exc.strerror or type(exc).__name__}.") from exc
        source_label = str(path)
    try:
        import yaml
    except ImportError as exc:
        raise ConfigurationError("YAML pipeline support requires PyYAML. Install 'rcag[yaml]'.") from exc
    class UniqueKeySafeLoader(yaml.SafeLoader):
        pass

    def construct_mapping(loader, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            try:
                duplicate = key in mapping
            except TypeError as exc:
                raise yaml.constructor.ConstructorError("while constructing a mapping", node.start_mark,
                                                        "unhashable mapping key", key_node.start_mark) from exc
            if duplicate:
                raise yaml.constructor.ConstructorError("while constructing a mapping", node.start_mark,
                                                        f"duplicate key {key!r}", key_node.start_mark)
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    UniqueKeySafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)
    try:
        data = yaml.load(raw_text, Loader=UniqueKeySafeLoader)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Malformed YAML in {source_label}: {exc.__class__.__name__}.") from exc
    _validate_json_compatible(data)
    data = _mapping(data, "Pipeline root")
    if data.get("schema_version") in ("2", 2):
        from .dag_v2 import compile_graph_definition
        return compile_graph_definition(data, stage_catalog=stage_catalog).normalized
    unknown = set(data) - ROOT_KEYS
    if unknown:
        raise ConfigurationError(f"Unknown root field(s): {', '.join(sorted(unknown))}.")
    if set(data) != ROOT_KEYS:
        raise ConfigurationError("Pipeline YAML requires 'schema_version' and 'pipeline'.")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ConfigurationError("schema_version must be integer 1; unsupported versions require an explicit migration.")
    pipeline = _mapping(data["pipeline"], "pipeline")
    unknown = set(pipeline) - PIPELINE_KEYS
    if unknown:
        raise ConfigurationError(f"Unknown pipeline field(s): {', '.join(sorted(unknown))}.")
    if not isinstance(pipeline.get("name"), str) or not pipeline["name"].strip():
        raise ConfigurationError("pipeline.name must be a non-empty string.")
    if "config" not in pipeline:
        pipeline["config"] = {}
    _mapping(pipeline["config"], "pipeline.config")
    stages = pipeline.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ConfigurationError("pipeline.stages must be a non-empty list.")
    normalized_stages = []
    for index, raw_stage in enumerate(stages):
        where = f"pipeline.stages[{index}]"
        stage = _mapping(raw_stage, where)
        unknown = set(stage) - STAGE_KEYS
        if unknown:
            raise ConfigurationError(f"Unknown field(s) in {where}: {', '.join(sorted(unknown))}.")
        for key in ("id", "type", "method"):
            if not isinstance(stage.get(key), str) or not stage[key].strip():
                raise ConfigurationError(f"{where}.{key} must be a non-empty string.")
        config = stage.get("config", {})
        _mapping(config, f"{where}.config")
        dependencies = stage.get("depends_on", [])
        if isinstance(dependencies, str):
            dependencies = [dependencies]
        if not isinstance(dependencies, list) or not all(isinstance(item, str) and item.strip() for item in dependencies):
            raise ConfigurationError(f"{where}.depends_on must be a list of non-empty stage IDs.")
        # Prevent secret values from entering normalized YAML or generated artifacts.
        for key, value in config.items():
            lowered = key.lower()
            if any(word in lowered for word in ("password", "secret", "credential", "api_key", "access_token")) and not lowered.endswith("_env"):
                raise ConfigurationError(f"{where}.config.{key}: provide an environment-variable name, never a secret value.")
        normalized_stages.append({"id": stage["id"].strip(), "type": stage["type"].strip().lower(), "method": stage["method"].strip().lower(), "config": dict(config), "depends_on": list(dependencies)})
    return {"schema_version": 1, "pipeline": {"name": pipeline["name"].strip(), "config": dict(pipeline["config"]), "stages": normalized_stages}}


def dump_normalized_yaml(definition: dict) -> str:
    try:
        import yaml
        return yaml.safe_dump(definition, sort_keys=False, allow_unicode=True)
    except ImportError:
        return json.dumps(definition, ensure_ascii=False, indent=2) + "\n"

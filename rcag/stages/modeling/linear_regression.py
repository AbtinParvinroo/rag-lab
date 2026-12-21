"""Dependency-free linear-regression stages for typed ``TableBatch`` pipelines.

The implementation deliberately uses only the Python standard library so the
core RCAG package keeps its zero-runtime-dependency contract. The model is an
ordinary least-squares linear model (optionally ridge-penalized and
standardized) fitted on a deterministic split of the input table. A model is
itself a small ``TableBatch``: one row per term plus provenance metadata, which
means it crosses the same validated transport boundary as any other payload.

The three methods are opt-in. They are not registered in the built-in catalog;
call :func:`register_modeling_methods` explicitly before compiling or running a
graph that uses them.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from rcag.contracts.dynamic import PortContract
from rcag.contracts.stage_io import TableBatch
from rcag.core import ComponentError, ConfigurationError
from rcag.stages.catalog import StageCatalog, StageMethod, standard_catalog

MODEL_VERSION = "1"
_MODEL_COLUMNS = ("term", "role", "coefficient", "impute_value", "scale")
_FLOAT = (int, float)
_EMPTY_METRICS = {"n": 0, "rmse": 0.0, "mae": 0.0, "r2": 0.0, "pearson_r": 0.0}


def _require_table(value: Any, *, stage: str, port: str) -> TableBatch:
    if not isinstance(value, TableBatch):
        raise ComponentError(
            f"Stage '{stage}' port '{port}' requires TableBatch; "
            f"received {type(value).__name__}"
        )
    return value


def _config_str(config: dict, key: str, *, default: str | None = None,
                required: bool = False) -> str:
    value = config.get(key, default)
    if value is None and required:
        raise ConfigurationError(f"Stage configuration '{key}' is required")
    if not isinstance(value, str):
        raise ConfigurationError(f"Stage configuration '{key}' must be a string")
    if required and not value.strip():
        raise ConfigurationError(f"Stage configuration '{key}' must be non-empty")
    return value


def _config_bool(config: dict, key: str, default: bool) -> bool:
    value = config.get(key, default)
    if type(value) is not bool:
        raise ConfigurationError(f"Stage configuration '{key}' must be boolean")
    return value


def _config_int(config: dict, key: str, default: int, *, minimum: int = 0) -> int:
    value = config.get(key, default)
    if type(value) is not int or value < minimum:
        raise ConfigurationError(
            f"Stage configuration '{key}' must be an integer >= {minimum}"
        )
    return value


def _config_number(config: dict, key: str, default: float, *,
                   minimum: float | None = None,
                   maximum: float | None = None) -> float:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, _FLOAT):
        raise ConfigurationError(f"Stage configuration '{key}' must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigurationError(f"Stage configuration '{key}' must be finite")
    if minimum is not None and number < minimum:
        raise ConfigurationError(f"Stage configuration '{key}' must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ConfigurationError(f"Stage configuration '{key}' must be <= {maximum}")
    return number


def _cell_float(cell: Any, *, stage: str, column: str, row: int) -> float | None:
    if cell is None:
        return None
    if type(cell) is bool:
        return 1.0 if cell else 0.0
    if type(cell) in (int, float):
        value = float(cell)
    elif isinstance(cell, str):
        text = cell.strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError as exc:
            raise ComponentError(
                f"Stage '{stage}' row {row} column '{column}' is not numeric: {cell!r}"
            ) from exc
    else:
        raise ComponentError(
            f"Stage '{stage}' row {row} column '{column}' has unsupported cell type "
            f"{type(cell).__name__}"
        )
    if not math.isfinite(value):
        raise ComponentError(
            f"Stage '{stage}' row {row} column '{column}' is not finite"
        )
    return value


def _column_is_numeric(table: TableBatch, index: int) -> bool:
    seen = False
    for row in table.rows:
        cell = row[index]
        if cell is None:
            continue
        if type(cell) not in (bool, int, float):
            return False
        seen = True
    return seen


def _resolve_features(table: TableBatch, config: dict, target: str,
                      id_column: str, stage: str) -> tuple[list[str], list[str]]:
    index = {name: position for position, name in enumerate(table.columns)}
    raw = _config_str(config, "feature_columns", default="").strip()
    excluded: list[str] = []
    if raw:
        names = [part.strip() for part in raw.split(",") if part.strip()]
        if not names:
            raise ConfigurationError("feature_columns must contain at least one name")
        if len(set(names)) != len(names):
            raise ConfigurationError("feature_columns must not contain duplicates")
        for name in names:
            if name not in index:
                raise ComponentError(f"Stage '{stage}' feature column '{name}' is missing")
            if name == target:
                raise ConfigurationError("feature_columns must not contain the target column")
            if id_column and name == id_column:
                raise ConfigurationError("feature_columns must not contain the id column")
        return names, excluded
    names = [
        name for name in table.columns
        if name != target and (not id_column or name != id_column)
        and _column_is_numeric(table, index[name])
    ]
    if not names:
        raise ComponentError(
            f"Stage '{stage}' found no numeric feature columns; set feature_columns explicitly"
        )
    return names, excluded


def _target_values(table: TableBatch, index: int, target: str, stage: str) -> list[float]:
    values: list[float] = []
    for row_number, row in enumerate(table.rows):
        value = _cell_float(row[index], stage=stage, column=target, row=row_number)
        if value is None:
            raise ComponentError(
                f"Stage '{stage}' target column '{target}' has a missing value at row {row_number}"
            )
        values.append(value)
    return values


def _split_rows(table: TableBatch, id_index: int | None, seed: int,
                validation_fraction: float, stage: str) -> tuple[list[int], list[int]]:
    if not 0.0 <= validation_fraction < 1.0:
        raise ConfigurationError("validation_fraction must be in [0, 1)")
    if validation_fraction == 0.0:
        return list(range(len(table.rows))), []
    fit: list[int] = []
    validation: list[int] = []
    scale = float(1 << 64)
    for row_number, row in enumerate(table.rows):
        key = (str(row[id_index]) if id_index is not None and row[id_index] is not None
               else str(row_number))
        digest = hashlib.sha256(f"{seed}\0{key}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") / scale
        (validation if bucket < validation_fraction else fit).append(row_number)
    if not fit:
        raise ComponentError(f"Stage '{stage}' produced no fitting rows; lower validation_fraction")
    if not validation:
        raise ComponentError(
            f"Stage '{stage}' produced no validation rows; lower validation_fraction "
            "or set it to 0"
        )
    return fit, validation


def _design_matrix(table: TableBatch, rows: list[int], features: list[str],
                   index: dict[str, int], impute: dict[str, float],
                   scales: dict[str, float], center: bool, stage: str) -> list[list[float]]:
    matrix: list[list[float]] = []
    for row_number in rows:
        row = table.rows[row_number]
        vector: list[float] = []
        for name in features:
            value = _cell_float(row[index[name]], stage=stage, column=name, row=row_number)
            if value is None:
                value = impute[name]
            vector.append((value - impute[name]) / scales[name] if center else value / scales[name])
        matrix.append(vector)
    return matrix


def _gaussian_solve(matrix: list[list[float]], vector: list[float], stage: str) -> list[float]:
    size = len(vector)
    augmented = [list(matrix[row]) + [vector[row]] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ComponentError(
                f"Stage '{stage}' design matrix is singular; set ridge_lambda > 0 "
                "or remove collinear features"
            )
        if pivot != column:
            augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        for row in range(column + 1, size):
            factor = augmented[row][column] / divisor
            if factor == 0.0:
                continue
            for item in range(column, size + 1):
                augmented[row][item] -= factor * augmented[column][item]
    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        remainder = math.fsum(augmented[row][item] * solution[item]
                              for item in range(row + 1, size))
        solution[row] = (augmented[row][size] - remainder) / augmented[row][row]
    if any(not math.isfinite(value) for value in solution):
        raise ComponentError(f"Stage '{stage}' produced non-finite coefficients")
    return solution


def _solve_normal_equations(design: list[list[float]], target: list[float],
                            ridge_lambda: float, stage: str) -> list[float]:
    width = len(design[0]) if design else 0
    if width == 0:
        raise ComponentError(f"Stage '{stage}' requires at least one feature")
    xtx = [[0.0] * width for _ in range(width)]
    xty = [0.0] * width
    for row, value in zip(design, target):
        for left in range(width):
            left_value = row[left]
            if left_value == 0.0:
                continue
            xty[left] += left_value * value
            for right in range(left, width):
                xtx[left][right] += left_value * row[right]
    for left in range(width):
        for right in range(left):
            xtx[left][right] = xtx[right][left]
        xtx[left][left] += ridge_lambda
    return _gaussian_solve(xtx, xty, stage)


def _linear_combination(vector: list[float], coefficients: list[float],
                        intercept: float) -> float:
    return intercept + math.fsum(coefficient * value
                                 for coefficient, value in zip(coefficients, vector))


def _regression_metrics(actual: list[float], predicted: list[float]) -> dict[str, float | int]:
    count = len(actual)
    if count == 0:
        return dict(_EMPTY_METRICS)
    errors = [guess - truth for guess, truth in zip(predicted, actual)]
    mse = math.fsum(error * error for error in errors) / count
    rmse = math.sqrt(mse)
    mae = math.fsum(abs(error) for error in errors) / count
    actual_mean = math.fsum(actual) / count
    predicted_mean = math.fsum(predicted) / count
    sst = math.fsum((value - actual_mean) ** 2 for value in actual)
    r2 = 0.0 if sst <= 0.0 else min(1.0, 1.0 - (mse * count) / sst)
    actual_variance = math.fsum((value - actual_mean) ** 2 for value in actual)
    predicted_variance = math.fsum((value - predicted_mean) ** 2 for value in predicted)
    if actual_variance <= 0.0 or predicted_variance <= 0.0:
        pearson = 0.0
    else:
        covariance = math.fsum((truth - actual_mean) * (guess - predicted_mean)
                               for truth, guess in zip(actual, predicted))
        pearson = max(-1.0, min(1.0, covariance / math.sqrt(actual_variance * predicted_variance)))
    metrics = {"n": count, "rmse": rmse, "mae": mae, "r2": r2, "pearson_r": pearson}
    if any(not math.isfinite(value) for value in metrics.values()):
        raise ComponentError("Regression metrics are not finite")
    return metrics


def _config_fingerprint(method: str, config: dict) -> str:
    payload = json.dumps({"method": method, "config": config}, sort_keys=True,
                         separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _dataset_fingerprint(table: TableBatch, provided: str) -> str:
    if provided.strip():
        return provided.strip()
    payload = {
        "source": table.source,
        "columns": list(table.columns),
        "rows": len(table.rows),
        "first_row": [str(cell) for cell in table.rows[0]] if table.rows else [],
        "last_row": [str(cell) for cell in table.rows[-1]] if table.rows else [],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def _positive_rate(values: list[float]) -> float | None:
    if values and all(value in (0.0, 1.0) for value in values):
        return math.fsum(values) / len(values)
    return None


def _model_table(table: TableBatch, method: str, rows: list[tuple],
                 metadata: dict) -> TableBatch:
    return TableBatch(columns=_MODEL_COLUMNS, rows=tuple(rows),
                      source=f"{table.source or 'table'}:{method}", metadata=metadata)


def _fit_linear(ports: dict, config: dict, ctx) -> dict:
    stage = getattr(ctx, "stage_id", "modeling")
    table = _require_table(ports.get("train"), stage=stage, port="train")
    target = _config_str(config, "target_column", required=True)
    id_column = _config_str(config, "id_column", default="")
    fit_intercept = _config_bool(config, "fit_intercept", True)
    standardize = _config_bool(config, "standardize", True)
    ridge_lambda = _config_number(config, "ridge_lambda", 0.0, minimum=0.0)
    validation_fraction = _config_number(config, "validation_fraction", 0.2,
                                         minimum=0.0, maximum=0.999999)
    seed = _config_int(config, "seed", 0)
    dataset_fingerprint = _config_str(config, "dataset_fingerprint", default="")
    if standardize and not fit_intercept:
        raise ConfigurationError("standardize requires fit_intercept=True")
    index = {name: position for position, name in enumerate(table.columns)}
    if target not in index:
        raise ComponentError(f"Stage '{stage}' target column '{target}' is missing")
    if id_column and id_column not in index:
        raise ComponentError(f"Stage '{stage}' id column '{id_column}' is missing")
    targets = _target_values(table, index[target], target, stage)
    features, excluded = _resolve_features(table, config, target, id_column, stage)
    fit_rows, validation_rows = _split_rows(
        table, index[id_column] if id_column else None, seed, validation_fraction, stage)
    impute: dict[str, float] = {}
    scales: dict[str, float] = {}
    kept: list[str] = []
    for name in features:
        observed = [
            value for value in (
                _cell_float(table.rows[row][index[name]], stage=stage, column=name, row=row)
                for row in fit_rows
            ) if value is not None
        ]
        if not observed:
            excluded.append(f"{name}:all_missing")
            continue
        mean = math.fsum(observed) / len(observed)
        if standardize:
            variance = math.fsum((value - mean) ** 2 for value in observed) / len(observed)
            deviation = math.sqrt(variance)
            if deviation <= 1e-12:
                excluded.append(f"{name}:zero_variance")
                continue
            scale = deviation
        else:
            scale = 1.0
        impute[name] = mean
        scales[name] = scale
        kept.append(name)
    features = kept
    if not features:
        raise ComponentError(
            f"Stage '{stage}' found no usable numeric feature columns after validation"
        )
    center = fit_intercept or standardize
    design = _design_matrix(table, fit_rows, features, index, impute, scales, center, stage)
    fit_targets = [targets[row] for row in fit_rows]
    target_mean = math.fsum(fit_targets) / len(fit_targets)
    centered_targets = ([value - target_mean for value in fit_targets]
                        if fit_intercept else fit_targets)
    coefficients = _solve_normal_equations(design, centered_targets, ridge_lambda, stage)
    intercept = target_mean if fit_intercept else 0.0
    fit_predictions = [_linear_combination(row, coefficients, intercept) for row in design]
    if validation_rows:
        validation_design = _design_matrix(
            table, validation_rows, features, index, impute, scales, center, stage)
        validation_predictions = [
            _linear_combination(row, coefficients, intercept) for row in validation_design
        ]
        validation_metrics = _regression_metrics(
            [targets[row] for row in validation_rows], validation_predictions)
    else:
        validation_metrics = dict(_EMPTY_METRICS)
    rows: list[tuple] = [("intercept", "intercept", float(intercept), 0.0, 1.0)]
    rows.extend((name, "feature", float(coefficient), float(impute[name]),
                 float(scales[name])) for name, coefficient in zip(features, coefficients))
    metadata = {
        "model_version": MODEL_VERSION,
        "method": "linear-regression",
        "target_column": target,
        "id_column": id_column,
        "feature_columns": features,
        "impute_values": impute,
        "scales": scales,
        "intercept": float(intercept),
        "center": center,
        "fit_intercept": fit_intercept,
        "standardize": standardize,
        "ridge_lambda": ridge_lambda,
        "metrics": {"fit": _regression_metrics(fit_targets, fit_predictions),
                    "validation": validation_metrics},
        "fit_rows": len(fit_rows),
        "validation_rows": len(validation_rows),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "dataset_fingerprint": _dataset_fingerprint(table, dataset_fingerprint),
        "config_fingerprint": _config_fingerprint("linear-regression-fit", config),
        "target_mean": float(target_mean),
        "target_positive_rate": _positive_rate(fit_targets),
        "excluded_columns": excluded,
        "source": table.source,
        "row_count": len(table.rows),
    }
    return {"model": _model_table(table, "linear-regression", rows, metadata)}


def _fit_baseline(ports: dict, config: dict, ctx) -> dict:
    stage = getattr(ctx, "stage_id", "modeling")
    table = _require_table(ports.get("train"), stage=stage, port="train")
    target = _config_str(config, "target_column", required=True)
    id_column = _config_str(config, "id_column", default="")
    validation_fraction = _config_number(config, "validation_fraction", 0.2,
                                         minimum=0.0, maximum=0.999999)
    seed = _config_int(config, "seed", 0)
    dataset_fingerprint = _config_str(config, "dataset_fingerprint", default="")
    index = {name: position for position, name in enumerate(table.columns)}
    if target not in index:
        raise ComponentError(f"Stage '{stage}' target column '{target}' is missing")
    if id_column and id_column not in index:
        raise ComponentError(f"Stage '{stage}' id column '{id_column}' is missing")
    targets = _target_values(table, index[target], target, stage)
    fit_rows, validation_rows = _split_rows(
        table, index[id_column] if id_column else None, seed, validation_fraction, stage)
    fit_targets = [targets[row] for row in fit_rows]
    mean = math.fsum(fit_targets) / len(fit_targets)
    fit_predictions = [mean] * len(fit_targets)
    validation_metrics = (
        _regression_metrics([targets[row] for row in validation_rows],
                            [mean] * len(validation_rows))
        if validation_rows else dict(_EMPTY_METRICS)
    )
    metadata = {
        "model_version": MODEL_VERSION,
        "method": "mean-baseline",
        "target_column": target,
        "id_column": id_column,
        "feature_columns": [],
        "impute_values": {},
        "scales": {},
        "intercept": float(mean),
        "center": False,
        "fit_intercept": True,
        "standardize": False,
        "ridge_lambda": 0.0,
        "metrics": {"fit": _regression_metrics(fit_targets, fit_predictions),
                    "validation": validation_metrics},
        "fit_rows": len(fit_rows),
        "validation_rows": len(validation_rows),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "dataset_fingerprint": _dataset_fingerprint(table, dataset_fingerprint),
        "config_fingerprint": _config_fingerprint("mean-baseline-fit", config),
        "target_mean": float(mean),
        "target_positive_rate": _positive_rate(fit_targets),
        "excluded_columns": [],
        "source": table.source,
        "row_count": len(table.rows),
    }
    return {"model": _model_table(table, "mean-baseline",
                                  [("intercept", "intercept", float(mean), 0.0, 1.0)],
                                  metadata)}


def _linear_predict(ports: dict, config: dict, ctx) -> dict:
    stage = getattr(ctx, "stage_id", "modeling")
    model = _require_table(ports.get("model"), stage=stage, port="model")
    test = _require_table(ports.get("test"), stage=stage, port="test")
    metadata = model.metadata
    if metadata.get("model_version") != MODEL_VERSION:
        raise ComponentError(f"Stage '{stage}' model has an unsupported model_version")
    for key in ("target_column", "id_column", "feature_columns", "impute_values",
                "scales", "intercept", "center"):
        if key not in metadata:
            raise ComponentError(f"Stage '{stage}' model metadata is missing '{key}'")
    features = metadata["feature_columns"]
    impute = metadata["impute_values"]
    scales = metadata["scales"]
    if not isinstance(features, list) or any(not isinstance(name, str) for name in features):
        raise ComponentError(f"Stage '{stage}' model feature_columns is invalid")
    if not isinstance(impute, dict) or not isinstance(scales, dict):
        raise ComponentError(f"Stage '{stage}' model imputation metadata is invalid")
    center = metadata["center"]
    if type(center) is not bool:
        raise ComponentError(f"Stage '{stage}' model center flag is invalid")
    intercept = metadata["intercept"]
    if isinstance(intercept, bool) or not isinstance(intercept, _FLOAT) or not math.isfinite(intercept):
        raise ComponentError(f"Stage '{stage}' model intercept is invalid")
    columns = {name: position for position, name in enumerate(model.columns)}
    if not set(_MODEL_COLUMNS) <= set(columns):
        raise ComponentError(f"Stage '{stage}' model table has an invalid schema")
    coefficients: dict[str, float] = {}
    model_intercept = float(intercept)
    for row in model.rows:
        term = row[columns["term"]]
        role = row[columns["role"]]
        coefficient = row[columns["coefficient"]]
        if not isinstance(term, str) or isinstance(coefficient, bool) or not isinstance(coefficient, _FLOAT):
            raise ComponentError(f"Stage '{stage}' model row is invalid")
        if role == "intercept":
            model_intercept = float(coefficient)
        elif role == "feature":
            coefficients[term] = float(coefficient)
        else:
            raise ComponentError(f"Stage '{stage}' model row role '{role}' is invalid")
    if any(name not in coefficients for name in features):
        raise ComponentError(f"Stage '{stage}' model is missing a coefficient for a feature")
    test_index = {name: position for position, name in enumerate(test.columns)}
    missing_features = [name for name in features if name not in test_index]
    if missing_features:
        raise ComponentError(
            f"Stage '{stage}' test table is missing model features {missing_features}"
        )
    id_column = metadata.get("id_column") or ""
    id_index = test_index.get(id_column) if id_column else None
    output_id = id_column if id_index is not None else "row_index"
    clip_lower = _config_number(config, "clip_lower", -1e308)
    clip_upper = _config_number(config, "clip_upper", 1e308)
    if clip_lower > clip_upper:
        raise ConfigurationError("clip_lower must be <= clip_upper")
    predictions: list[tuple] = []
    values: list[float] = []
    imputed = 0
    clipped = 0
    for row_number, row in enumerate(test.rows):
        prediction = model_intercept
        for name in features:
            value = _cell_float(row[test_index[name]], stage=stage, column=name, row=row_number)
            if value is None:
                value = impute[name]
                imputed += 1
            scale = scales[name]
            if isinstance(scale, bool) or not isinstance(scale, _FLOAT) or not math.isfinite(scale) or scale == 0.0:
                raise ComponentError(f"Stage '{stage}' model scale for '{name}' is invalid")
            transformed = ((value - impute[name]) / scale) if center else (value / scale)
            prediction += coefficients[name] * transformed
        if not math.isfinite(prediction):
            raise ComponentError(f"Stage '{stage}' produced a non-finite prediction at row {row_number}")
        if prediction < clip_lower:
            prediction = clip_lower
            clipped += 1
        elif prediction > clip_upper:
            prediction = clip_upper
            clipped += 1
        identifier = row[id_index] if id_index is not None else row_number
        if identifier is None:
            identifier = row_number
        predictions.append((identifier, float(prediction)))
        values.append(float(prediction))
    summary = {
        "row_count": len(predictions),
        "missing_imputed": imputed,
        "clipped": clipped,
        "prediction_mean": (math.fsum(values) / len(values)) if values else 0.0,
        "prediction_min": min(values) if values else 0.0,
        "prediction_max": max(values) if values else 0.0,
        "target_column": metadata["target_column"],
        "id_column": id_column,
        "feature_columns": list(features),
        "model_dataset_fingerprint": metadata.get("dataset_fingerprint", ""),
        "model_config_fingerprint": metadata.get("config_fingerprint", ""),
        "model_method": metadata.get("method", ""),
        "source": test.source,
    }
    return {"predictions": TableBatch(columns=(output_id, "prediction"),
                                      rows=tuple(predictions),
                                      source=f"{test.source or 'table'}:predictions",
                                      metadata=summary)}


_LINEAR_FIT = StageMethod(
    "modeling", "linear-regression-fit",
    {"train": PortContract("TableBatch")},
    {"model": PortContract("TableBatch")},
    config_schema={
        "target_column": str,
        "id_column": str,
        "feature_columns": str,
        "fit_intercept": bool,
        "standardize": bool,
        "ridge_lambda": _FLOAT,
        "validation_fraction": _FLOAT,
        "seed": int,
        "dataset_fingerprint": str,
    },
    required_config=frozenset({"target_column"}),
    processor=_fit_linear,
    safe_concurrent=True,
    capabilities=frozenset({"local", "deterministic", "tabular",
                            "supervised_modeling", "numeric"}),
    complexity_class="O(rows*features^2)",
    cost_model="local_compute",
    data_kinds=frozenset({"table", "numeric"}),
    quality_metrics=frozenset({"rmse", "mae", "r2", "latency"}),
    built_in=False,
)

_BASELINE_FIT = StageMethod(
    "modeling", "mean-baseline-fit",
    {"train": PortContract("TableBatch")},
    {"model": PortContract("TableBatch")},
    config_schema={
        "target_column": str,
        "id_column": str,
        "validation_fraction": _FLOAT,
        "seed": int,
        "dataset_fingerprint": str,
    },
    required_config=frozenset({"target_column"}),
    processor=_fit_baseline,
    safe_concurrent=True,
    capabilities=frozenset({"local", "deterministic", "tabular",
                            "baseline_model", "numeric"}),
    complexity_class="O(rows)",
    cost_model="local_compute",
    data_kinds=frozenset({"table", "numeric"}),
    quality_metrics=frozenset({"rmse", "mae", "r2", "latency"}),
    built_in=False,
)

_LINEAR_PREDICT = StageMethod(
    "modeling", "linear-regression-predict",
    {"model": PortContract("TableBatch"), "test": PortContract("TableBatch")},
    {"predictions": PortContract("TableBatch")},
    config_schema={"clip_lower": _FLOAT, "clip_upper": _FLOAT},
    processor=_linear_predict,
    safe_concurrent=True,
    capabilities=frozenset({"local", "deterministic", "tabular",
                            "inference", "numeric"}),
    complexity_class="O(rows*features)",
    cost_model="local_compute",
    data_kinds=frozenset({"table", "numeric"}),
    quality_metrics=frozenset({"contract_compliance", "latency"}),
    built_in=False,
)

_SPECS = (_LINEAR_FIT, _BASELINE_FIT, _LINEAR_PREDICT)


def register_modeling_methods(catalog: StageCatalog | None = None) -> StageCatalog:
    """Register the opt-in modeling methods on ``catalog`` and return it.

    Registration is idempotent: an already-registered method is left untouched.
    The standard catalog is never mutated implicitly; callers pass the returned
    catalog to both ``compile_graph_definition`` and ``GraphRuntime``.
    """
    catalog = catalog or standard_catalog()
    for spec in _SPECS:
        try:
            catalog.get((spec.stage_type, spec.method))
        except ConfigurationError:
            catalog.register(spec)
    return catalog

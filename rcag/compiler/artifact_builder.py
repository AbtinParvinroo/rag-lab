"""Atomic, integrity-manifested artifact assembly for compiled pipelines."""
from __future__ import annotations
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from .. import __version__
from ..core import ConfigurationError, ComponentError
from .code_generator import generate_python
from .pipeline_builder import CompiledDefinition
from .execution_plan import ExecutionPlan, make_execution_plan
from .yaml_parser import dump_normalized_yaml
from ..deploy_assets import deployment_assets, deployment_readme_section

_DEPLOYMENT_ASSETS = tuple(sorted(deployment_assets("compiled-v1", __version__)))
ARTIFACT_FILES = ("pipeline.py", "pipeline.yaml", "execution_plan.json", "requirements.lock", "README.md", "License.md", *_DEPLOYMENT_ASSETS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _license_bytes() -> bytes:
    """Load the proprietary license text for inclusion in generated artifacts."""
    for candidate in (Path(__file__).resolve().parents[2] / "License.md",
                      Path(__file__).resolve().parents[1] / "License.md"):
        if candidate.is_file():
            return candidate.read_bytes()
    try:
        from importlib.metadata import distribution
        installed = distribution("rcag")
        for item in installed.files or ():
            if item.name.lower() == "license.md":
                candidate = Path(installed.locate_file(item))
                if candidate.is_file():
                    return candidate.read_bytes()
    except Exception:
        pass
    raise ConfigurationError("An intact RCAG distribution requires License.md for artifact generation")


def _required_extras(compiled: CompiledDefinition) -> list[str]:
    extras = set()
    for stage in compiled.stages:
        if stage.method in {"sentence-transformers", "cross-encoder"}:
            extras.add("neural")
        if stage.method == "faiss":
            extras.add("faiss")
        if stage.method == "qdrant":
            extras.add("qdrant")
        if stage.stage_type in {"parsing", "ingestion"}:
            # PDF/DOCX and enhanced HTML are optional; declaring the extra is safe
            # even when a particular corpus only contains plain text.
            extras.add("documents")
    # Stage-specific overrides have already been resolved into compiled.config.
    # The effective assembler can also be configured entirely in pipeline.config.
    effective_context = {
        "max_tokens": compiled.config.context_max_tokens,
        "tokenizer_encoding": compiled.config.context_tokenizer_encoding,
    } | compiled.config.context_assembler_config
    if effective_context.get("max_tokens") is not None and effective_context.get("tokenizer_encoding") is not None:
        extras.add("tokenizer")
    return sorted(extras)


def _write_deterministic_zip(source_dir: Path, zip_path: Path) -> None:
    temporary = zip_path.with_name(zip_path.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path in sorted(item for item in source_dir.rglob("*") if item.is_file()):
                relative = path.relative_to(source_dir).as_posix()
                info = zipfile.ZipInfo(relative, date_time=(2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, path.read_bytes())
        os.replace(temporary, zip_path)
    finally:
        temporary.unlink(missing_ok=True)


def build_artifact(compiled: CompiledDefinition, output_dir: str | Path) -> dict[str, Any]:
    from ..registry import registry as builtin_registry
    builtin_ids = {item["component_id"] for item in builtin_registry.describe() if item["built_in"]}
    component_stage_types = {"ingestor", "parser", "cleaner", "metadata_enricher", "chunker", "embedder", "vector_store", "sparse_index", "query_transformer", "reranker", "generator"}
    external = sorted({stage.component_id for stage in compiled.stages if stage.component_type in component_stage_types and stage.component_id not in builtin_ids})
    if external:
        raise ConfigurationError(
            "Cannot create a portable runtime artifact for custom processor(s) without an explicit distributable plugin dependency: "
            + ", ".join(external) + ". Registering trusted Python components works in-process, but their code is not copied into artifacts."
        )
    from pathlib import PureWindowsPath
    for key in ("database_path", "embedder_path"):
        value = getattr(compiled.config, key)
        if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
            raise ConfigurationError(f"Portable artifacts require relative '{key}' values; absolute paths are tied to the compiling machine.")
    target = Path(output_dir).expanduser()
    if not target.name or target.name in {".", ".."}:
        raise ConfigurationError("Artifact output must be a named directory path.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target_parent = target.parent.resolve()
    target = target_parent / target.name
    if target.exists() and not target.is_dir():
        raise ConfigurationError(f"Artifact output '{target}' exists and is not a directory.")
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target_parent))
    backup_dir = None
    zip_target = target.with_suffix(".zip")
    try:
        code = generate_python(compiled)
        compile(code, "pipeline.py", "exec")
        (temp_dir / "pipeline.py").write_text(code, encoding="utf-8", newline="\n")
        (temp_dir / "pipeline.yaml").write_text(dump_normalized_yaml(compiled.normalized), encoding="utf-8", newline="\n")
        plan = make_execution_plan(compiled, required_extras=_required_extras(compiled))
        plan_data = plan.to_dict()
        (temp_dir / "execution_plan.json").write_text(json.dumps(plan_data, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
        extras = _required_extras(compiled)
        requirement = f"rcag[{','.join(extras)}]=={__version__}" if extras else f"rcag=={__version__}"
        requirements_text = "# Runtime dependency declaration; resolve and pin transitive dependencies for your target platform before production deployment.\n" + requirement + "\n"
        (temp_dir / "requirements.lock").write_text(requirements_text, encoding="utf-8", newline="\n")
        readme = f"""# Compiled RCAG pipeline: {compiled.name}

This is a portable **runtime-dependent** artifact generated by RCAG {__version__}.

## Install

```bash
python -m pip install -r requirements.lock
```

## Execute

```bash
python pipeline.py index ./knowledge
python pipeline.py query \"question to answer\"
```

Indexing and querying are separate operations. Query execution opens the active index from the paths in the compiled configuration. The configured LLM/embedding endpoints and model files must be available on the target machine. This artifact is not a self-contained offline model bundle or a sandbox. If you run from the RCAG source checkout instead of installing `requirements.lock`, install the checkout with `python -m pip install -e .` (plus any required extras).

`pipeline.py` is generated, readable Python. Review it before execution. Trusted custom Python components are not bundled automatically; install their distributions separately and register compatible component implementations on the target before compiling an artifact for them.

## License

This artifact is governed by `License.md` (LicenseRef-Proprietary). It is not a grant of additional rights beyond that license.
"""
        readme = readme.replace("\n## License\n", deployment_readme_section("compiled-v1") + "\n## License\n", 1)
        (temp_dir / "README.md").write_text(readme, encoding="utf-8", newline="\n")
        (temp_dir / "License.md").write_bytes(_license_bytes())
        for relative, payload in deployment_assets("compiled-v1", __version__).items():
            destination = temp_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
        file_hashes = {name: _sha256(temp_dir / name) for name in ARTIFACT_FILES}
        manifest = {
            "artifact_schema_version": 1,
            "artifact_type": "rcag-compiled-pipeline",
            "rcag_version": __version__,
            "pipeline_name": compiled.name,
            "pipeline_schema_version": compiled.schema_version,
            "execution_plan_fingerprint": plan.fingerprint,
            "plan_schema_version": plan.plan_schema_version,
            "stages": [
                {"id": stage.stage_id, "type": stage.stage_type, "method": stage.method,
                 "component_id": stage.component_id, "component_type": stage.component_type,
                 "component_version": stage.component_version,
                 "input_contract": stage.input_contract, "output_contract": stage.output_contract,
                 "depends_on": list(stage.depends_on), "config": stage.config}
                for stage in compiled.stages
            ],
            "effective_config": compiled.config.to_dict(),
            "runtime_dependency": requirement,
            "optional_extras": extras,
            "portable": True,
            "self_contained": False,
            "integrity": file_hashes,
        }
        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
        (temp_dir / "manifest.json").write_bytes(manifest_bytes)
        # Validate every required file and the generated module before publication.
        for name, digest in file_hashes.items():
            if _sha256(temp_dir / name) != digest:
                raise ComponentError(f"Artifact integrity validation failed for '{name}'.")
        json.loads((temp_dir / "manifest.json").read_text(encoding="utf-8"))
        if target.exists():
            backup_dir = target.with_name(target.name + ".previous")
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            os.replace(target, backup_dir)
        try:
            os.replace(temp_dir, target)
        except Exception:
            if backup_dir and backup_dir.exists() and not target.exists():
                os.replace(backup_dir, target)
            raise
        if backup_dir and backup_dir.exists():
            shutil.rmtree(backup_dir)
        _write_deterministic_zip(target, zip_target)
        return {"status": "succeeded", "artifact_dir": str(target), "artifact_zip": str(zip_target), "manifest": str(target / "manifest.json"), "files": sorted(path.name for path in target.iterdir() if path.is_file()), "integrity": file_hashes}
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def inspect_artifact(artifact_dir: str | Path, *, verify_integrity: bool = True) -> dict[str, Any]:
    root = Path(artifact_dir).expanduser().resolve()
    manifest_path = root / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Cannot read artifact manifest: {type(exc).__name__}.") from exc
    if manifest.get("artifact_type") != "rcag-compiled-pipeline" or manifest.get("artifact_schema_version") != 1:
        raise ConfigurationError("Unsupported artifact type or schema version.")
    plan_path = root / "execution_plan.json"
    try:
        plan = ExecutionPlan.from_dict(json.loads(plan_path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Cannot read compiled execution plan: {type(exc).__name__}.") from exc
    if plan.fingerprint != manifest.get("execution_plan_fingerprint"):
        raise ConfigurationError("Execution-plan fingerprint does not match the artifact manifest.")
    if plan.pipeline_name != manifest.get("pipeline_name"):
        raise ConfigurationError("Execution-plan pipeline name does not match the artifact manifest.")
    integrity = manifest.get("integrity")
    if not isinstance(integrity, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in integrity.items()):
        raise ConfigurationError("Artifact integrity manifest is malformed.")
    if verify_integrity:
        for name, expected in integrity.items():
            candidate = (root / name).resolve()
            if not candidate.is_relative_to(root) or not candidate.is_file():
                raise ConfigurationError(f"Artifact file '{name}' is missing or escapes the artifact directory.")
            if _sha256(candidate) != expected:
                raise ConfigurationError(f"Artifact integrity mismatch for '{name}'.")
    return manifest

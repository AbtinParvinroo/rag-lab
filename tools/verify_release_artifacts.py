#!/usr/bin/env python3
"""Validate RCAG release artifacts and emit a SHA-256 manifest.

This is a packaging integrity check, not a production-readiness certification.
Run from a source checkout using Python 3.11+.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import tarfile
import zipfile
from pathlib import Path


def _project_version_from_toml_text(text: str) -> str:
    """Read [project].version without requiring tomllib on Python 3.10."""
    try:
        import tomllib
    except ModuleNotFoundError:
        section = re.search(r"(?ms)^\[project\]\s*$(.*?)(?=^\[|\Z)", text)
        if not section:
            raise ValueError("pyproject.toml has no [project] section")
        match = re.search(r'(?m)^version\s*=\s*["\']([^"\']+)["\']', section.group(1))
        if not match:
            raise ValueError("pyproject.toml has no [project].version")
        return match.group(1)
    return tomllib.loads(text)["project"]["version"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_project_version(root: Path) -> str:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    version = _project_version_from_toml_text(text)
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(f"Unsupported project version: {version!r}")
    init_text = (root / "rcag" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*[\'\"]([^\'\"]+)[\'\"]', init_text, re.MULTILINE)
    if not match or match.group(1) != version:
        raise ValueError(f"pyproject version {version!r} does not match rcag.__version__")
    return version


def validate_wheel(path: Path, version: str) -> None:
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"Wheel CRC failure: {bad_member}")
        metadata_paths = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1:
            raise ValueError(f"Expected one wheel METADATA file, got {metadata_paths!r}")
        metadata = archive.read(metadata_paths[0]).decode("utf-8", errors="replace")
        # Core Metadata may use CRLF line endings; normalize before matching headers.
        metadata = metadata.replace("\r\n", "\n").replace("\r", "\n")
        if f"\nVersion: {version}\n" not in f"\n{metadata}\n":
            raise ValueError(f"Wheel metadata version does not match {version}")
        init_paths = [name for name in archive.namelist() if name == "rcag/__init__.py"]
        if len(init_paths) != 1:
            raise ValueError("Wheel does not contain exactly one rcag/__init__.py")
        init_text = archive.read(init_paths[0]).decode("utf-8")
        if not re.search(rf'^__version__\s*=\s*[\'\"]{re.escape(version)}[\'\"]', init_text, re.MULTILINE):
            raise ValueError("Wheel package version does not match release version")


def validate_sdist(path: Path, version: str) -> None:
    with tarfile.open(path, "r:gz") as archive:
        members = {member.name for member in archive.getmembers() if member.isfile()}
        roots = {name.split("/", 1)[0] for name in members}
        if len(roots) != 1:
            raise ValueError(f"Source distribution has unexpected top-level roots: {sorted(roots)}")
        root = next(iter(roots))
        pyproject_member = archive.extractfile(f"{root}/pyproject.toml")
        init_member = archive.extractfile(f"{root}/rcag/__init__.py")
        if pyproject_member is None or init_member is None:
            raise ValueError("Source distribution is missing pyproject.toml or rcag/__init__.py")
        sdist_version = _project_version_from_toml_text(pyproject_member.read().decode("utf-8"))
        init_text = init_member.read().decode("utf-8")
        if sdist_version != version:
            raise ValueError(f"sdist version {sdist_version!r} does not match {version!r}")
        if not re.search(rf'^__version__\s*=\s*[\'\"]{re.escape(version)}[\'\"]', init_text, re.MULTILINE):
            raise ValueError("sdist package version does not match release version")


def validate_source_zip(path: Path, version: str) -> dict:
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"Source ZIP CRC failure: {bad_member}")
        names = set(archive.namelist())
        required = {"README.md", "pyproject.toml", "requirements.txt", "wiring.py", "export_manifest.json", "schemas/stage_contracts.json", "schemas/monitoring_policy.json"}
        missing = required - names
        if missing:
            raise ValueError(f"Source ZIP missing required files: {sorted(missing)}")
        manifest = json.loads(archive.read("export_manifest.json"))
        if manifest.get("package_version") != version:
            raise ValueError("Source ZIP version does not match the package version")
        if manifest.get("monitoring_enabled_by_default") is not False:
            raise ValueError("Source ZIP monitoring must remain opt-in by default")
        declared = manifest.get("files")
        if not isinstance(declared, dict) or not declared:
            raise ValueError("Source ZIP manifest has no file hashes")
        for name, expected in declared.items():
            if name not in names:
                raise ValueError(f"Manifest references missing source ZIP member: {name}")
            actual = hashlib.sha256(archive.read(name)).hexdigest()
            if actual != expected:
                raise ValueError(f"Source ZIP SHA-256 mismatch for {name}")
        return {"path": path.name, "sha256": sha256(path), "size_bytes": path.stat().st_size,
                "selected_methods": manifest.get("selected_methods", []),
                "monitoring_enabled_by_default": manifest["monitoring_enabled_by_default"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--source-zip", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    version = read_project_version(root)
    wheel = args.dist / f"rcag-{version}-py3-none-any.whl"
    sdist = args.dist / f"rcag-{version}.tar.gz"
    if not wheel.is_file() or not sdist.is_file():
        raise SystemExit(f"Expected release artifacts missing for {version}: {wheel}, {sdist}")
    validate_wheel(wheel, version)
    validate_sdist(sdist, version)
    artifacts = []
    for path, kind in ((wheel, "wheel"), (sdist, "sdist")):
        artifacts.append({"kind": kind, "path": path.name, "sha256": sha256(path), "size_bytes": path.stat().st_size})
    source_zip = None
    if args.source_zip:
        if not args.source_zip.is_file():
            raise SystemExit(f"Source ZIP not found: {args.source_zip}")
        source_zip = validate_source_zip(args.source_zip, version)
        artifacts.append({"kind": "standalone-source-export", **source_zip})
    manifest = {
        "schema_version": "1",
        "product": "RCAG",
        "version": version,
        "git_commit": os.environ.get("GITHUB_SHA") or os.environ.get("CI_COMMIT_SHA"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "validation": {
            "wheel_metadata_and_contents": "PASS",
            "sdist_metadata_and_contents": "PASS",
            "source_zip_integrity": "PASS" if source_zip else "NOT_RUN",
            "source_zip_monitoring_default": "opt-in" if source_zip else "NOT_RUN",
            "production_readiness": "NOT_CERTIFIED",
        },
        "artifacts": artifacts,
    }
    rendered = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

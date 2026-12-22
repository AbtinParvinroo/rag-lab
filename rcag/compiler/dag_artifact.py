"""Integrity-manifested, runtime-dependent compiled v2 DAG artifact."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile
from .. import __version__
from ..core import ConfigurationError
from ..deploy_assets import deployment_assets, deployment_readme_section
from .artifact_builder import _license_bytes
from .dag_v2 import GraphCompiledDefinition

_DEPLOYMENT_ASSETS = tuple(sorted(deployment_assets("compiled-v2", __version__)))
FILES = ("graph_plan.json", "pipeline.py", "README.md", "requirements.lock", "License.md", *_DEPLOYMENT_ASSETS)

def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def build_graph_artifact(compiled: GraphCompiledDefinition, output_dir):
    target = Path(output_dir).expanduser().absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".rcag-dag-", dir=target.parent))
    try:
        (staging / "graph_plan.json").write_text(json.dumps(compiled.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        (staging / "requirements.lock").write_text(f"rcag[yaml]=={__version__}\n")
        (staging / "README.md").write_text(
            "# RCAG schema-2 DAG artifact\n\nRequires installed RCAG. Index handles use a per-invocation local registry by default; pass index_registry and user_id to preserve handles across calls. Methods requiring RAG, Agent or external providers need those trusted dependencies injected. Generated Python is executable and MUST be trusted.\n"
            + deployment_readme_section("compiled-v2")
            + "\nThis artifact is governed by `License.md` (LicenseRef-Proprietary).\n",
            encoding="utf-8",
        )
        (staging / "License.md").write_bytes(_license_bytes())
        for relative, payload in deployment_assets("compiled-v2", __version__).items():
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
        (staging / "pipeline.py").write_text('''"""Validated schema-2 RCAG execution entry point."""\nimport json\nimport sys\nfrom pathlib import Path\nfrom rcag.compiler.dag_artifact import verify_graph_artifact\nfrom rcag.compiler.dag_v2 import GraphCompiledDefinition\nfrom rcag.runtime.graph_runtime import GraphRuntime\nfrom rcag.serialization import to_json_safe\n\ndef run(inputs=None, *, rag=None, agent=None):\n    root = Path(__file__).resolve().parent\n    verify_graph_artifact(root)\n    compiled = GraphCompiledDefinition.from_dict(json.loads((root / "graph_plan.json").read_text()))\n    return GraphRuntime(compiled, rag=rag, agent=agent).run(inputs)\n\nif __name__ == "__main__":\n    outcome = run(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})\n    print(json.dumps(to_json_safe({"status": outcome.status, "outputs": outcome.outputs, "diagnostics": outcome.diagnostics}), ensure_ascii=False, allow_nan=False))\n    sys.exit(0 if outcome.status == "succeeded" else 1)\n''')
        manifest = {"artifact_schema_version": 2, "rcag_version": __version__, "pipeline_name": compiled.name,
                    "fingerprint": compiled.fingerprint, "hashes": {name: hash_file(staging / name) for name in FILES}}
        (staging / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        verify_graph_artifact(staging)
        if target.exists():
            if not target.is_dir():
                raise ConfigurationError("Artifact output exists and is not a directory")
            shutil.rmtree(target)
        os.replace(staging, target)
        # Keep the entire directory name, including dotted release versions.
        # Path.with_suffix('.zip') would truncate e.g. RCAG_2.8.0_DAG to RCAG_2.8.zip.
        zip_path = target.parent / (target.name + ".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(item for item in target.rglob("*") if item.is_file()):
                z.write(f, f.relative_to(target).as_posix())
        return {"artifact_dir": str(target), "artifact_zip": str(zip_path), "manifest": manifest}
    finally:
        if staging.exists():
            shutil.rmtree(staging)

def verify_graph_artifact(directory):
    root = Path(directory).resolve()
    try:
        manifest = json.loads((root / "manifest.json").read_text())
    except (OSError, ValueError) as exc:
        raise ConfigurationError("DAG manifest missing or invalid") from exc
    if manifest.get("artifact_schema_version") != 2 or manifest.get("rcag_version") != __version__:
        raise ConfigurationError("DAG artifact version mismatch")
    if set(manifest.get("hashes", {})) != set(FILES):
        raise ConfigurationError("DAG artifact files do not match expected file set")
    for name, expected in manifest["hashes"].items():
        p = root / name
        if not p.is_file() or p.is_symlink() or hash_file(p) != expected:
            raise ConfigurationError(f"DAG artifact integrity check failed: {name}")
    try:
        compiled = GraphCompiledDefinition.from_dict(json.loads((root / "graph_plan.json").read_text()))
    except Exception as exc:
        raise ConfigurationError("DAG plan invalid") from exc
    if compiled.fingerprint != manifest.get("fingerprint") or compiled.name != manifest.get("pipeline_name"):
        raise ConfigurationError("DAG plan identity invalid")
    return manifest

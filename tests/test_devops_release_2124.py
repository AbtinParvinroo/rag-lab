"""Regression guards for the 2.12.4 DevOps/release contract."""
from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_release_versions_are_consistent_across_package_and_root_manifests():
    import rcag
    import RCAG

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*[\'\"]([^\'\"]+)[\'\"]', pyproject, re.MULTILINE)
    assert match
    version = match.group(1)
    assert rcag.__version__ == RCAG.__version__ == version
    assert json.loads((ROOT / "VERSION.json").read_text(encoding="utf-8"))["version"] == version
    assert json.loads((ROOT / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))["package_version"] == version
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(rf"^ARG RCAG_VERSION={re.escape(version)}$", dockerfile, re.MULTILINE)
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert f'RCAG_VERSION: "{version}"' in compose
    assert f"image: rcag:{version}" in compose


def test_active_workflows_do_not_pin_the_obsolete_290_version():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "2.9.0" not in ci
    assert "2.9.0" not in release
    assert '\n  artifact-validation:' in ci
    assert 'needs: [test, docker-gate]' in release
    assert '--build-arg RCAG_VERSION=' in release
    assert 'tools/verify_release_artifacts.py' in release
    assert 'python-version: "3.10"' in ci and 'python-version: "3.13"' in ci
    assert 'windows-latest' in ci and 'windows-latest' in release


def test_workflows_run_live_serve_smoke_and_publish_releases():
    import yaml

    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    release = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
    assert ci["permissions"] == {"contents": "read"}
    assert release["permissions"] == {"contents": "read"}
    assert "serve-smoke" in ci["jobs"]
    assert ci["jobs"]["serve-smoke"]["needs"] == ["test"]
    ci_steps = ci["jobs"]["serve-smoke"]["steps"]
    assert any("tools/smoke_serve.py" in step.get("run", "") for step in ci_steps)
    assert "publish" in release["jobs"]
    assert release["jobs"]["publish"]["needs"] == ["package"]
    assert release["jobs"]["publish"]["permissions"] == {"contents": "write"}
    publish_steps = release["jobs"]["publish"]["steps"]
    publish_runs = "\n".join(step.get("run", "") for step in publish_steps)
    assert "gh release create" in publish_runs and "gh release upload" in publish_runs
    smoke = (ROOT / "tools" / "smoke_serve.py").read_text(encoding="utf-8")
    assert "secrets.token_urlsafe(48)" in smoke
    assert "secrets.token_hex(16)" in smoke


def test_release_artifact_validator_accepts_crlf_wheel_metadata(tmp_path):
    import importlib.util
    import zipfile
    import rcag

    version = rcag.__version__
    module_path = ROOT / "tools" / "verify_release_artifacts.py"
    spec = importlib.util.spec_from_file_location("verify_release_artifacts", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wheel = tmp_path / f"rcag-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            f"rcag-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.4\r\nName: rcag\r\nVersion: {version}\r\n",
        )
        archive.writestr("rcag/__init__.py", f'__version__ = "{version}"\n')
    module.validate_wheel(wheel, version)


def test_dockerfile_copy_sources_exist_in_the_actual_source_tree():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copy_sources = []
    for line in dockerfile.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0].upper() == "COPY":
            copy_sources.extend(parts[1:-1])
    missing = [source for source in copy_sources if not (ROOT / source).exists()]
    assert not missing, f"Dockerfile COPY sources do not exist: {missing}"
    assert "COPY RCAG.py ./RCAG.py" in dockerfile
    assert "COPY RCAG ./RCAG" not in dockerfile


def test_managed_runtime_container_has_safe_defaults():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "USER 10001:10001" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "VOLUME [\"/data\"]" in dockerfile
    assert "read_only: true" in compose
    assert "no-new-privileges:true" in compose
    assert '"127.0.0.1:8088:8088"' in compose
    assert "RCAG_SERVE_TOKEN" in compose and "RCAG_SERVE_TENANT" in compose
    assert "RCAG_ENV" in compose
    assert "RCAG_ENV=development" in (ROOT / ".env.example").read_text(encoding="utf-8")
    production_env = (ROOT / ".env.production.example").read_text(encoding="utf-8")
    assert "RCAG_ENV=production" in production_env
    assert "RCAG_LLM_BASE_URL=https://" in production_env
    assert "RCAG_LLM_MODEL=" in production_env
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "!.env.production.example" in gitignore


def test_kubernetes_manifests_are_parseable_and_hardened():
    import yaml

    k8s = ROOT / "deploy" / "k8s"
    for relative in (
        "configmap.yaml", "secret.example.yaml", "pvc.yaml", "deployment.yaml",
        "service.yaml", "kustomization.yaml",
    ):
        with (k8s / relative).open(encoding="utf-8") as stream:
            assert isinstance(yaml.safe_load(stream), dict)

    deployment = yaml.safe_load((k8s / "deployment.yaml").read_text(encoding="utf-8"))
    pod = deployment["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["securityContext"]["runAsUser"] == 10001
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["securityContext"]["capabilities"]["drop"] == ["ALL"]
    assert container["image"].startswith("rcag:")
    assert "--allow-remote-bind" in container["command"]
    assert any(mount["mountPath"] == "/data" for mount in container["volumeMounts"])
    assert container["readinessProbe"]["httpGet"]["path"] == "/readyz"
    assert container["livenessProbe"]["httpGet"]["path"] == "/healthz"
    assert container["envFrom"][0]["configMapRef"]["name"] == "rcag-config"
    assert container["envFrom"][1]["secretRef"]["name"] == "rcag-secrets"

    service = yaml.safe_load((k8s / "service.yaml").read_text(encoding="utf-8"))
    assert service["spec"]["type"] == "ClusterIP"
    assert service["spec"]["ports"][0]["port"] == 8088

    config = yaml.safe_load((k8s / "configmap.yaml").read_text(encoding="utf-8"))
    assert config["data"]["RCAG_ENV"] == "production"
    assert "RCAG_LLM_BASE_URL" in config["data"] and "RCAG_LLM_MODEL" in config["data"]

    kustomization = yaml.safe_load((k8s / "kustomization.yaml").read_text(encoding="utf-8"))
    assert "secret.example.yaml" not in kustomization["resources"]
    assert {"configmap.yaml", "pvc.yaml", "deployment.yaml", "service.yaml"}.issubset(kustomization["resources"])


def test_observability_deployment_configs_are_parseable_and_provisioned():
    import json
    import yaml
    for relative in (
        "deploy/prometheus.yml", "deploy/alert_rules.yml", "deploy/otel-collector-config.yaml",
        "deploy/grafana/provisioning/datasources/datasource.yml",
        "deploy/grafana/provisioning/dashboards/provider.yml", "compose.yaml",
    ):
        with (ROOT / relative).open(encoding="utf-8") as stream:
            assert isinstance(yaml.safe_load(stream), dict)
    dashboard = json.loads((ROOT / "deploy/grafana/dashboards/rcag-overview.json").read_text(encoding="utf-8"))
    assert dashboard["uid"] == "rcag-ops-overview"
    assert any("rcag_api_requests_total" in str(panel) for panel in dashboard["panels"])
    alerts = yaml.safe_load((ROOT / "deploy/alert_rules.yml").read_text(encoding="utf-8"))
    assert len(alerts["groups"][0]["rules"]) >= 2

import importlib.util
import pathlib
import re


def test_canonical_and_legacy_imports_are_discoverable():
    assert importlib.util.find_spec("rcag") is not None
    assert importlib.util.find_spec("RCAG") is not None
    assert pathlib.Path(importlib.util.find_spec("RCAG").origin).name == "RCAG.py"


def test_version_matches_package_metadata():
    import rcag

    root = pathlib.Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*[\'\"]([^\'\"]+)[\'\"]', pyproject, re.MULTILINE)
    assert match, "pyproject.toml must define the package version"
    assert rcag.__version__ == match.group(1)

    import RCAG
    assert RCAG.__version__ == rcag.__version__

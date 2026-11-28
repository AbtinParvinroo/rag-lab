"""Backward-compatible import shim. Implementation lives in ``rcag.stages.generation.providers``."""
from rcag.stages.generation.providers import *  # noqa: F401,F403

from rcag.stages.generation.providers import __dict__ as _implementation_dict

def __getattr__(name):
    try:
        return _implementation_dict[name]
    except KeyError as exc:
        raise AttributeError(name) from exc

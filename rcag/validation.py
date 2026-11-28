"""Backward-compatible import shim. Implementation lives in ``rcag.stages.quality.validation``."""
from rcag.stages.quality.validation import *  # noqa: F401,F403

from rcag.stages.quality.validation import __dict__ as _implementation_dict

def __getattr__(name):
    try:
        return _implementation_dict[name]
    except KeyError as exc:
        raise AttributeError(name) from exc

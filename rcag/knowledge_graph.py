"""Backward-compatible import shim. Implementation lives in ``rcag.stages.retrieval.knowledge_graph``."""
from rcag.stages.retrieval.knowledge_graph import *  # noqa: F401,F403

from rcag.stages.retrieval.knowledge_graph import __dict__ as _implementation_dict

def __getattr__(name):
    try:
        return _implementation_dict[name]
    except KeyError as exc:
        raise AttributeError(name) from exc

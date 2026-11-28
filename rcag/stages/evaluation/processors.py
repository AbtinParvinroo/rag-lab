"""Stage-local Processing Units for the evaluation family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _retrieval_metrics(ports, config, ctx):
    from rcag.stages.evaluation.retrieval_metrics import retrieval_metrics
    return {"metrics": retrieval_metrics(ports["result"], k=config.get("k", 10))}

def _rag_quality_proxies(ports, config, ctx):
    from rcag.stages.evaluation.rag_proxies import rag_quality_proxies
    return {"metrics": rag_quality_proxies(ports["query"], ports["answer"], ports["context"])}

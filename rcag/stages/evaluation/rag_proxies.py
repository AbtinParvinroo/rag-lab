"""Dependency-free lexical proxy metrics for early RAG diagnostics.

These metrics are deliberately named proxies: they are not semantic judgments,
RAGAS replacements, or evidence of factual correctness.
"""
from __future__ import annotations
import re
from rcag.core import ConfigurationError

_TOKEN = re.compile(r"\w+", flags=re.UNICODE)


def rag_quality_proxies(query: str, answer: str, context: str) -> dict:
    if any(not isinstance(value, str) for value in (query, answer, context)):
        raise ConfigurationError("RAG proxy evaluation requires query, answer and context strings")
    query_terms = {token.casefold() for token in _TOKEN.findall(query) if len(token) > 1}
    answer_terms = {token.casefold() for token in _TOKEN.findall(answer) if len(token) > 1}
    context_terms = {token.casefold() for token in _TOKEN.findall(context) if len(token) > 1}
    query_context = len(query_terms & context_terms) / len(query_terms) if query_terms else 0.0
    query_answer = len(query_terms & answer_terms) / len(query_terms) if query_terms else 0.0
    answer_context = len(answer_terms & context_terms) / len(answer_terms) if answer_terms else 0.0
    return {
        "context_relevance_lexical_proxy": query_context,
        "answer_relevance_lexical_proxy": query_answer,
        "answer_context_overlap_proxy": answer_context,
        "query_unique_terms": len(query_terms),
        "answer_unique_terms": len(answer_terms),
        "context_unique_terms": len(context_terms),
        "metric_semantics": "deterministic lexical overlap proxies only; not semantic relevance, entailment, faithfulness or factual correctness",
        "semantic_judgment_performed": False,
    }

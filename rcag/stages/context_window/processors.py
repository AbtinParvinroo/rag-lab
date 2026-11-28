"""Stage-local Processing Units for the context_window family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _budget(ports, config, ctx):
    """Rebuild bounded context from provenance chunks, preserving exact IDs."""
    from rcag.retrieval import ContextAssembler
    max_chars = config.get("max_chars", 24000)
    assembler = ContextAssembler(max_chars=max_chars)
    text, evidence = assembler.assemble(ports["context"]["evidence"])
    return {"context": {"text": text, "evidence": evidence}}

def _token_budget(ports, config, ctx):
    from rcag.retrieval import ContextAssembler
    max_tokens = config.get("max_tokens")
    encoding = config.get("tokenizer_encoding")
    if type(max_tokens) is not int or max_tokens < 1 or not isinstance(encoding, str) or not encoding:
        raise ConfigurationError("token-budget requires positive max_tokens and tokenizer_encoding")
    assembler = ContextAssembler(max_chars=config.get("max_chars", 24000), max_tokens=max_tokens, tokenizer_encoding=encoding)
    text, evidence = assembler.assemble(ports["context"]["evidence"])
    return {"context": {"text": text, "evidence": evidence}}

def _relevance_compression(ports, config, ctx):
    import re
    from rcag.retrieval import ContextAssembler
    query_terms = {x for x in re.findall(r"\w+", ports["query"].casefold()) if len(x) > 1}
    threshold = config.get("min_overlap", 0.05)
    if isinstance(threshold, bool) or not isinstance(threshold, (int,float)) or not 0 <= threshold <= 1:
        raise ConfigurationError("min_overlap must be between 0 and 1")
    selected = []
    for item in ports["context"]["evidence"]:
        terms = {x for x in re.findall(r"\w+", item.text.casefold()) if len(x) > 1}
        overlap = len(query_terms & terms) / len(query_terms) if query_terms else 0.0
        if overlap >= threshold:
            selected.append(item)
    text, evidence = ContextAssembler(max_chars=config.get("max_chars", 12000)).assemble(selected)
    return {"context": {"text": text, "evidence": evidence}}

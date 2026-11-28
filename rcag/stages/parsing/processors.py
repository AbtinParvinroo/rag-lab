"""Stage-local Processing Units for the parsing family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _markdown_parse(ports, config, ctx):
    import re
    from rcag.core import Document
    from rcag.contracts.stage_io import DocumentBatch
    batch = ports["documents"]
    output = []
    for doc in batch.documents:
        text = doc.text
        text = re.sub(r"```[^\n]*\n(.*?)```", r"\1", text, flags=re.S)
        text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)
        text = re.sub(r"(?m)^\s*(?:[-*+] |\d+\. )", "", text)
        text = re.sub(r"(?m)^\s*>\s?", "", text)
        text = re.sub(r"(?<!\\)[*_~]{1,3}([^*_~]+)[*_~]{1,3}", r"\1", text)
        text = re.sub(r"`([^`]+)`", r"\1", text)
        text = re.sub(r"(?m)^\s*(?:---+|___+|\*\*\*+)\s*$", "", text)
        meta = dict(doc.metadata); meta["parsing_method"] = "markdown_text_regex"; meta["structure_loss_possible"] = True
        output.append(Document(doc.doc_id, text, doc.source, meta))
    return {"documents": DocumentBatch(tuple(output))}


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_default_parsers_impl = _make_component_adapter('default-parsers', 'parser', 'documents', 'documents')
def _component_default_parsers(ports, config, ctx):
    """Stage-local wrapper around the trusted default-parsers component adapter."""
    return _component_default_parsers_impl(ports, config, ctx)

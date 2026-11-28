"""Stage-local Processing Units for the generation family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _generate(ports, config, ctx):
    if ctx.rag is None:
        raise ConfigurationError("Generation stage requires an injected RAGPipeline")
    return {"answer": ctx.rag.generator.generate(ports["query"], ports["context"]["text"])}

def _generate_prompt(ports, config, ctx):
    if ctx.rag is None or not hasattr(ctx.rag, "generator"):
        raise ConfigurationError("Prompted generation requires an injected model provider")
    generate_prompt = getattr(ctx.rag.generator, "generate_prompt", None)
    if not callable(generate_prompt):
        raise ConfigurationError("Provider must implement generate_prompt for prompt-based generation")
    return {"answer": generate_prompt(ports["prompt"])}

def _generate_json(ports, config, ctx):
    import json
    answer = _generate_prompt(ports, config, ctx)["answer"]
    try:
        data = json.loads(answer)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ComponentError("Model output is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ComponentError("Structured generation requires a JSON object")
    return {"value": data}


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_openai_compatible_generator_impl = _make_component_adapter('openai-compatible', 'generator', 'input', 'result')
def _component_openai_compatible_generator(ports, config, ctx):
    """Stage-local wrapper around the trusted openai-compatible component adapter."""
    return _component_openai_compatible_generator_impl(ports, config, ctx)

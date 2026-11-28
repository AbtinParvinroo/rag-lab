"""Stage-local Processing Units for the verification family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _citation_check(ports, config, ctx):
    """Reference membership, NOT semantic entailment or hallucination detection."""
    answer, items = ports["answer"], ports["evidence"]
    found = set(re.findall(r"\[cite:([a-zA-Z0-9_.:-]+)\]", answer))
    available = {item.chunk_id for item in items}
    unknown = sorted(found - available)
    valid = sorted(found & available)
    return {"assessment": {"status": "supported_reference_ids" if valid and not unknown else "unverified",
                           "cited_ids": valid, "unknown_ids": unknown, "has_citations": bool(found),
                           "evidence_count": len(available), "semantic_entailment_verified": False}}

def _exact_quote_assess(ports, config, ctx):
    from rcag.grounding import EvidenceVerifier
    report = EvidenceVerifier(mode='exact_quotes').assess(ports['answer'],ports['evidence'])
    return {'assessment': {'status':report.status,'unknown_citations':list(report.unknown_citations),
                           'claim_count':len(report.claims),'method':report.method}}

def _lexical_support(ports, config, ctx):
    from rcag.stages.quality.lexical_support import assess_lexical_support
    return {"assessment": assess_lexical_support(ports["answer"], ports["evidence"], min_overlap=config.get("min_overlap", 0.25))}

"""Transparent lexical-overlap heuristic; never represented as factual entailment."""
from __future__ import annotations
import re
from rcag.core import ConfigurationError, RetrievedChunk

_STOP = frozenset("a an the and or but if then of to in on at for from by is are was were be with as this that it its".split())
def assess_lexical_support(answer: str, evidence, *, min_overlap: float = 0.25):
    if not isinstance(answer, str): raise ConfigurationError("answer must be text")
    if isinstance(min_overlap, bool) or not isinstance(min_overlap, (int, float)) or not 0 <= min_overlap <= 1:
        raise ConfigurationError("min_overlap must be between 0 and 1")
    if not isinstance(evidence, (list, tuple)) or not all(isinstance(x, RetrievedChunk) for x in evidence):
        raise ConfigurationError("evidence must contain RetrievedChunk objects")
    evidence_terms = set()
    for item in evidence: evidence_terms.update(t for t in re.findall(r"\w+", item.text.casefold()) if t not in _STOP and len(t) > 1)
    claims = [part.strip() for part in re.split(r"(?<=[.!?])\s+", answer) if part.strip()]
    assessments = []
    for claim in claims:
        terms = {t for t in re.findall(r"\w+", claim.casefold()) if t not in _STOP and len(t) > 1}
        overlap = len(terms & evidence_terms) / len(terms) if terms else 0.0
        assessments.append({"claim": claim, "overlap_ratio": round(overlap, 4), "heuristically_overlapping": overlap >= min_overlap})
    return {"method": "lexical_overlap_heuristic", "threshold": float(min_overlap),
            "claims": assessments, "claim_count": len(assessments),
            "heuristic_coverage": round(sum(x["heuristically_overlapping"] for x in assessments) / len(assessments), 4) if assessments else 0.0,
            "semantic_entailment_verified": False, "limitations": ["lexical overlap is not proof of factual support", "negation and paraphrase are not reliably modeled"]}

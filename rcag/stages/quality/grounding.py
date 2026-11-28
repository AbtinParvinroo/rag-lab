"""Evidence-bound answer inspection and bounded correction.

Citation membership is an integrity check, not semantic entailment. The stricter
exact-quote check establishes only that an attributed quotation occurs in a
retrieved source. An optional trusted entailment adapter can make an explicitly
qualified probabilistic claim-level assessment; it is never run implicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable

from rcag.core import ConfigurationError, RetrievedChunk

_CITE = re.compile(r"\[cite:([a-zA-Z0-9_.:-]{1,128})\]")
_QUOTE = re.compile(r'"([^"\n]{8,1000})"\s*\[cite:([a-zA-Z0-9_.:-]{1,128})\]')


def _normal(text: str) -> str:
    return ' '.join(text.casefold().split())


@dataclass(frozen=True)
class ClaimAssessment:
    text: str
    citation_ids: tuple[str, ...]
    status: str
    reason: str


@dataclass(frozen=True)
class GroundingReport:
    status: str   # attributed / unverified / unsupported / grounded_quotes
    claims: tuple[ClaimAssessment, ...]
    unknown_citations: tuple[str, ...]
    evidence_count: int
    method: str


class EvidenceVerifier:
    """Conservative citation and quote checks; optional registered entailment adapter.

    An entailment adapter must return one of 'entails', 'contradicts', 'unknown'
    and is expected to expose method and model identity for reproducibility.
    Adapters/models supplied here must be trusted by the host application.
    """
    def __init__(self, *, mode='citations', entailment=None):
        if mode not in {'citations', 'exact_quotes', 'entailment'}:
            raise ConfigurationError('Verification mode must be citations, exact_quotes or entailment')
        if mode == 'entailment' and not callable(entailment):
            raise ConfigurationError('Entailment mode requires a configured trusted adapter')
        self.mode = mode
        self.entailment = entailment

    def assess(self, answer: str, evidence: list[RetrievedChunk] | tuple[RetrievedChunk, ...]) -> GroundingReport:
        if not isinstance(answer, str) or not isinstance(evidence, (tuple, list)) or not all(isinstance(e, RetrievedChunk) for e in evidence):
            raise ConfigurationError('Answer must be text and evidence must be RetrievedChunk objects')
        source = {e.chunk_id: e for e in evidence if e.text and e.doc_id and e.source}
        found = set(_CITE.findall(answer))
        unknown = tuple(sorted(found - source.keys()))
        # One claim per non-empty line/sentence group, with citations local to it.
        sentences = [part.strip() for part in re.split(r'(?<=[.!?؟])\s+|\n+', answer) if part.strip()]
        assessments = []
        for statement in sentences:
            cites = tuple(dict.fromkeys(_CITE.findall(statement)))
            valid = [source[c] for c in cites if c in source]
            if not cites:
                status, reason = 'unverified', 'no_citation'
            elif len(valid) != len(cites):
                status, reason = 'unsupported', 'unknown_or_noninspectable_citation'
            elif self.mode == 'citations':
                status, reason = 'attributed', 'citation_id_and_provenance_exist_not_entailment'
            elif self.mode == 'exact_quotes':
                quoted = _QUOTE.findall(statement)
                if quoted and all(c in source and _normal(quote) in _normal(source[c].text) for quote, c in quoted):
                    status, reason = 'grounded_quote', 'verbatim_quote_present_not_full_claim_entailment'
                else:
                    status, reason = 'unverified', 'no_matching_quoted_span'
            else:
                labels = [self.entailment(e.text, statement) for e in valid]
                if any(label not in {'entails', 'contradicts', 'unknown'} for label in labels):
                    raise ConfigurationError('Entailment adapter returned unknown label')
                if 'contradicts' in labels:
                    status, reason = 'contradicted', 'adapter_detected_contradiction'
                elif 'entails' in labels:
                    status, reason = 'model_supported', 'probabilistic_adapter_judgment_not_proof'
                else:
                    status, reason = 'unverified', 'adapter_uncertain'
            assessments.append(ClaimAssessment(statement, cites, status, reason))
        statuses = {a.status for a in assessments}
        if not assessments or 'unsupported' in statuses or 'contradicted' in statuses:
            overall = 'unsupported'
        elif 'unverified' in statuses:
            overall = 'unverified'
        elif self.mode == 'citations':
            overall = 'attributed'
        elif self.mode == 'exact_quotes':
            overall = 'grounded_quotes'
        else:
            overall = 'model_supported'
        return GroundingReport(overall, tuple(assessments), unknown, len(source),
                               'citation membership only; no entailment' if self.mode == 'citations' else
                               'verbatim source spans; no full claim entailment' if self.mode == 'exact_quotes'
                               else 'optional trusted entailment adapter; probabilistic and model-dependent')


@dataclass(frozen=True)
class RepairResult:
    answer: str
    status: str
    report: GroundingReport
    attempts: int


class BoundedAnswerRepair:
    """Try a generator once or twice, using fixed evidence; otherwise abstain.

    This is a bounded inference-time quality control loop, not online learning.
    No network access occurs unless the supplied generator makes it.
    """
    def __init__(self, verifier: EvidenceVerifier, *, max_attempts=2,
                 abstention='I cannot verify an answer from the available evidence.'):
        if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
            raise ConfigurationError('Answer repair max_attempts must be 1..3')
        self.verifier, self.max_attempts, self.abstention = verifier, max_attempts, abstention

    def run(self, query: str, evidence: list[RetrievedChunk], generate: Callable[[str, str], str],
            *, cancel_event=None) -> RepairResult:
        if not isinstance(query, str) or not query.strip() or not callable(generate):
            raise ConfigurationError('A query and generator callable are required')
        if not evidence:
            report = self.verifier.assess('', [])
            return RepairResult(self.abstention, 'abstained', report, 0)
        context = '\n\n'.join(f'[Source {item.chunk_id}]\n{item.text}' for item in evidence)
        for attempt in range(1, self.max_attempts + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise ConfigurationError('Answer repair cancelled')
            prompt = query if attempt == 1 else (
                query + '\nYour previous response did not satisfy the evidence policy. '
                'Use only exact quoted spans with matching [cite:CHUNK_ID] citations, '
                'or say that you cannot verify the answer.')
            answer = generate(prompt, context)
            report = self.verifier.assess(answer, evidence)
            accepted = report.status in {'grounded_quotes', 'model_supported'}
            if self.verifier.mode == 'citations':
                # Citation membership alone is insufficient to declare factual accuracy.
                accepted = report.status == 'attributed'
            if accepted:
                return RepairResult(answer, 'attributed_only' if self.verifier.mode == 'citations'
                                    else 'verified_with_limitations', report, attempt)
        return RepairResult(self.abstention, 'abstained', report, self.max_attempts)

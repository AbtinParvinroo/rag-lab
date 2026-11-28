"""Optional local transformer NLI judgment adapter for EvidenceVerifier.

This adapter reports model judgments, not truth. Model weights must already be
available locally (local_files_only=True); no silent model download or API call.
"""
from __future__ import annotations
from rcag.core import ConfigurationError, ComponentError


class LocalTransformersNLI:
    def __init__(self, model_path: str, *, threshold: float = .80, max_length: int = 384):
        if not isinstance(model_path, str) or not model_path.strip():
            raise ConfigurationError('A locally installed NLI model path is required')
        if isinstance(threshold, bool) or not isinstance(threshold, (int,float)) or not 0.5 <= threshold <= 1:
            raise ConfigurationError('NLI confidence threshold must be between 0.5 and 1')
        if type(max_length) is not int or not 16 <= max_length <= 4096:
            raise ConfigurationError('NLI max_length must be an integer in 16..4096')
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
        except ImportError as exc:
            raise ComponentError('NLI requires optional transformers and torch dependencies') from exc
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True).eval()
        self.max_length, self.threshold = max_length, float(threshold)
        self.model_path = model_path
        id2label = getattr(self.model.config, 'id2label', {})
        self.labels = {int(k): str(v).casefold() for k,v in id2label.items()}
        if not any('entail' in v for v in self.labels.values()) or not any('contradict' in v for v in self.labels.values()):
            raise ConfigurationError('NLI model must expose entailment and contradiction label IDs')

    def __call__(self, evidence: str, claim: str) -> str:
        if not isinstance(evidence,str) or not isinstance(claim,str):
            raise ConfigurationError('NLI inputs must be strings')
        encoded = self.tokenizer(evidence, claim, return_tensors='pt', truncation=True,
                                 max_length=self.max_length)
        try:
            with self.torch.no_grad():
                logits = self.model(**encoded).logits[0]
            probs = self.torch.softmax(logits, dim=-1).tolist()
        except (RuntimeError, IndexError, ValueError) as exc:
            raise ComponentError('NLI model inference failed') from exc
        if len(probs) != len(self.labels):
            raise ComponentError('NLI probabilities do not match model labels')
        ranked = sorted(enumerate(probs), key=lambda pair:pair[1], reverse=True)
        best, confidence = ranked[0]
        if confidence < self.threshold:
            return 'unknown'
        label = self.labels.get(best, '')
        if 'entail' in label:
            return 'entails'
        if 'contradict' in label:
            return 'contradicts'
        return 'unknown'

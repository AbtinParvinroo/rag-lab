"""Conservative regex-based PII masking. This is not a complete PII detector."""
from __future__ import annotations
import re
from rcag.core import Document, ConfigurationError

_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ().-]{7,}\d)(?!\w)")

class RegexPIIRedactor:
    def __init__(self, mask_emails: bool = True, mask_phones: bool = True, replacement: str = "[REDACTED]"):
        if type(mask_emails) is not bool or type(mask_phones) is not bool:
            raise ConfigurationError("mask_emails and mask_phones must be booleans")
        if not isinstance(replacement, str) or not replacement or len(replacement) > 40:
            raise ConfigurationError("replacement must be a non-empty string of at most 40 characters")
        self.mask_emails, self.mask_phones, self.replacement = mask_emails, mask_phones, replacement

    def redact(self, document: Document) -> Document:
        text = document.text
        if self.mask_emails: text = _EMAIL.sub(self.replacement, text)
        if self.mask_phones: text = _PHONE.sub(self.replacement, text)
        metadata = dict(document.metadata)
        metadata.update({"pii_redaction": "regex_heuristic", "pii_detection_complete": False})
        return Document(document.doc_id, text, document.source, metadata)

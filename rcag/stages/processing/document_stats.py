"""Deterministic, local document metadata enrichment."""
from __future__ import annotations
import hashlib
import re
from rcag.core import Document

class DocumentStatsEnricher:
    def enrich(self, document: Document) -> Document:
        text = document.text
        metadata = dict(document.metadata)
        metadata["rcag_document_stats"] = {
            "character_count": len(text),
            "word_count": len(re.findall(r"\w+", text, flags=re.UNICODE)),
            "line_count": 0 if not text else text.count("\n") + 1,
            "sha256_utf8": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        return Document(document.doc_id, text, document.source, metadata)

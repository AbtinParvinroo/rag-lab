import re
import unicodedata
from rcag.core import Document

class TextCleaner:
    def __init__(self, unicode_form: str = "NFC", remove_boilerplate: bool = False):
        if unicode_form not in {"NFC", "NFKC", "NFD", "NFKD"}:
            raise ValueError("Unsupported Unicode normalization form.")
        self.unicode_form = unicode_form
        self.remove_boilerplate = remove_boilerplate

    def clean(self, document: Document) -> Document:
        text = unicodedata.normalize(self.unicode_form, document.text)
        text = text.replace("\x00", "")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if self.remove_boilerplate:
            text = re.sub(r"(?im)^\s*(?:page\s+\d+|confidential)\s*$", "", text).strip()
        metadata = dict(document.metadata)
        metadata["cleaned"] = True
        return Document(document.doc_id, text, document.source, metadata)

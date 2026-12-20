"""Unicode-aware text normalization and tokenization shared by retrieval and embeddings.

Persian/Arabic orthographic variants (Arabic Yeh/Kaf, alef forms, diacritics,
tatweel, zero-width joiners and Arabic-Indic digits) are folded so the same
word matches regardless of keyboard or rendering style. Other scripts are only
NFKC-normalized and casefolded, preserving accented Latin characters.
"""
from __future__ import annotations

import re
import unicodedata

from rcag.core import ConfigurationError

_TRANSLATION = str.maketrans({
    "\u064a": "\u06cc",  # ARABIC LETTER YEH -> FARSI YEH
    "\u0649": "\u06cc",  # ARABIC LETTER ALEF MAKSURA -> FARSI YEH
    "\u0643": "\u06a9",  # ARABIC LETTER KAF -> KEHEH
    "\u0629": "\u0647",  # TEH MARBUTA -> HEH
    "\u06c0": "\u0647",  # HEH WITH YEH ABOVE -> HEH
    "\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627",
    "\u0624": "\u0648",  # WAW WITH HAMZA -> WAW
    "\u0626": "\u06cc",  # YEH WITH HAMZA -> FARSI YEH
    "\u06be": "\u0647",  # HEH DOACHASHMEE -> HEH
    **{chr(0x0660 + digit): str(digit) for digit in range(10)},
    **{chr(0x06F0 + digit): str(digit) for digit in range(10)},
})
_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_TATWEEL = "\u0640"
_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Return a canonical, comparison-stable form of ``text``."""
    if not isinstance(text, str):
        raise ConfigurationError("text normalization requires a string")
    value = unicodedata.normalize("NFKC", text).casefold()
    value = value.translate(_TRANSLATION)
    value = _INVISIBLE.sub("", value)
    value = _DIACRITICS.sub("", value).replace(_TATWEEL, "")
    return unicodedata.normalize("NFC", value)


def tokenize(text: str) -> list[str]:
    """Split normalized text into Unicode word tokens."""
    if not isinstance(text, str):
        raise ConfigurationError("tokenization requires a string")
    return _TOKEN_RE.findall(normalize_text(text))

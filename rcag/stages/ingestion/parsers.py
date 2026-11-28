"""Text parsers for supported structured formats."""
from pathlib import Path
import csv
import html
import io
import json
import re
from rcag.core import Document, ComponentError

class ParserRegistry:
    def __init__(self):
        self._parsers = {}

    def register(self, suffix: str, parser):
        key = suffix.lower() if suffix.startswith(".") else "." + suffix.lower()
        if key in self._parsers:
            raise ValueError(f"Parser already registered for {key}.")
        if not callable(parser):
            raise ValueError("Parser must be callable.")
        self._parsers[key] = parser

    def parse(self, document: Document) -> Document:
        suffix = Path(document.source).suffix.lower()
        parser = self._parsers.get(suffix)
        if parser is None:
            return document
        try:
            result = parser(document.text)
        except Exception as exc:
            raise ComponentError(f"Parser failed for '{document.source}' ({suffix}): {type(exc).__name__}.") from exc
        metadata = dict(document.metadata)
        if isinstance(result, tuple) and len(result) == 2:
            text, parser_metadata = result
            if not isinstance(parser_metadata, dict):
                raise ComponentError(f"Parser for '{document.source}' returned invalid metadata.")
            metadata.update(parser_metadata)
        else:
            text = result
        if not isinstance(text, str) or not text.strip():
            raise ComponentError(f"Parser produced empty content for '{document.source}'.")
        return Document(document.doc_id, text, document.source, metadata)


def _html_text(value):
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(value, "html.parser")
        for node in soup(["script", "style", "noscript", "template"]):
            node.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
        return (f"Title: {title}\n{text}" if title and not text.startswith(title) else text, {"html_title": title, "html_extractor": "beautifulsoup4"})
    except ImportError:
        # Keep the metadata contract consistent when BeautifulSoup is optional.
        title_match = re.search(r"(?is)<title\b[^>]*>(.*?)</title\s*>", value)
        title_markup = title_match.group(1) if title_match else ""
        title = re.sub(r"(?s)<[^>]*>", " ", title_markup)
        title = re.sub(r"\s+", " ", html.unescape(title)).strip()
        # stdlib fallback is intentionally less sophisticated but removes active
        # content, decodes entities, and preserves the title metadata contract.
        cleaned = re.sub(r"(?is)<(script|style|noscript|template)\b.*?</\1\s*>", " ", value)
        text = re.sub(r"(?s)<[^>]*>", " ", cleaned)
        text = re.sub(r"\s+", " ", html.unescape(text)).strip()
        if title and not text.startswith(title):
            text = f"Title: {title}\n{text}"
        return (text, {"html_title": title, "html_extractor": "stdlib-fallback"})


def _csv_text(value):
    reader = csv.DictReader(io.StringIO(value))
    if not reader.fieldnames:
        raise ValueError("CSV is missing a header row.")
    rows = []
    count = 0
    for row_number, row in enumerate(reader, start=1):
        count += 1
        rows.append(f"Row {row_number}: " + "; ".join(f"{key}: {val or ''}" for key, val in row.items() if key is not None))
    if not rows:
        raise ValueError("CSV contains no data rows.")
    return ("Columns: " + ", ".join(reader.fieldnames) + "\n" + "\n".join(rows),
            {"csv_columns": reader.fieldnames, "csv_row_count": count})


def _json_text(value):
    payload = json.loads(value)
    if isinstance(payload, dict):
        structure = {"json_type": "object", "json_keys": sorted(str(key) for key in payload.keys())}
    elif isinstance(payload, list):
        structure = {"json_type": "array", "json_item_count": len(payload)}
    else:
        structure = {"json_type": type(payload).__name__}
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), structure


def default_parser_registry():
    parsers = ParserRegistry()
    parsers.register(".html", _html_text)
    parsers.register(".htm", _html_text)
    parsers.register(".csv", _csv_text)
    parsers.register(".json", _json_text)
    return parsers

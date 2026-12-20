"""Stage-local Processing Units for the parsing family.

Functions are trusted adapters selected by the central Catalog; schemas live in
schema.json and processors never load executable code from pipeline definitions.
"""
from __future__ import annotations
import re
from rcag.core import ComponentError, ConfigurationError

def _markdown_parse(ports, config, ctx):
    import re
    from rcag.core import Document
    from rcag.contracts.stage_io import DocumentBatch
    batch = ports["documents"]
    output = []
    for doc in batch.documents:
        text = doc.text
        text = re.sub(r"```[^\n]*\n(.*?)```", r"\1", text, flags=re.S)
        text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)
        text = re.sub(r"(?m)^\s*(?:[-*+] |\d+\. )", "", text)
        text = re.sub(r"(?m)^\s*>\s?", "", text)
        text = re.sub(r"(?<!\\)[*_~]{1,3}([^*_~]+)[*_~]{1,3}", r"\1", text)
        text = re.sub(r"`([^`]+)`", r"\1", text)
        text = re.sub(r"(?m)^\s*(?:---+|___+|\*\*\*+)\s*$", "", text)
        meta = dict(doc.metadata); meta["parsing_method"] = "markdown_text_regex"; meta["structure_loss_possible"] = True
        output.append(Document(doc.doc_id, text, doc.source, meta))
    return {"documents": DocumentBatch(tuple(output))}


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_default_parsers_impl = _make_component_adapter('default-parsers', 'parser', 'documents', 'documents')
def _component_default_parsers(ports, config, ctx):
    """Stage-local wrapper around the trusted default-parsers component adapter."""
    return _component_default_parsers_impl(ports, config, ctx)


def _blob_text(ports, config, ctx):
    """Decode text-like binary blobs into documents using a strict encoding."""
    from rcag.core import Document
    from rcag.contracts.stage_io import DocumentBatch
    encoding = config.get("encoding", "utf-8")
    if not isinstance(encoding, str) or not encoding.strip():
        raise ConfigurationError("blob-text encoding must be a non-empty codec name")
    documents = []
    for blob in ports["blobs"].blobs:
        try:
            text = blob.data.decode(encoding)
        except (LookupError, UnicodeDecodeError) as exc:
            raise ComponentError(f"Blob '{blob.filename}' cannot be decoded as {encoding}: {type(exc).__name__}.") from exc
        if not text.strip():
            continue
        documents.append(Document(blob.blob_id, text, blob.source, {
            **blob.metadata, "blob_id": blob.blob_id, "filename": blob.filename,
            "mime": blob.mime, "parsed_from": "blob", "encoding": encoding,
        }))
    return {"documents": DocumentBatch(tuple(documents))}


def _image_ocr(ports, config, ctx):
    """Extract text from image batches with Tesseract OCR (optional dependency)."""
    import io
    from rcag.core import Document
    from rcag.contracts.stage_io import DocumentBatch
    documents = []
    if not ports["images"].images:
        return {"documents": DocumentBatch(())}
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise ComponentError("image-ocr requires the optional 'pytesseract' and Pillow dependencies.") from exc
    lang = config.get("lang", "eng")
    if not isinstance(lang, str) or not lang.strip():
        raise ConfigurationError("image-ocr lang must be a non-empty Tesseract language code")
    for image in ports["images"].images:
        try:
            with Image.open(io.BytesIO(image.data)) as handle:
                text = pytesseract.image_to_string(handle, lang=lang) or ""
        except Exception as exc:
            raise ComponentError(f"OCR failed for '{image.source}': {type(exc).__name__}.") from exc
        if not text.strip():
            continue
        documents.append(Document(image.doc_id, text.strip(), image.source, {
            **image.metadata, "image_id": image.image_id, "width": image.width,
            "height": image.height, "mime": image.mime, "ocr": True,
            "ocr_lang": lang, "parsed_from": "image",
        }))
    return {"documents": DocumentBatch(tuple(documents))}

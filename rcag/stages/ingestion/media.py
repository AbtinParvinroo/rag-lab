"""Bounded, symlink-safe ingestion for image, binary-blob and tabular data.

These processors complete the typed media surface beyond text: every record is
validated at the contract boundary, content is read through the same scoped
file opener used for documents, and all outputs are deterministic and
JSON-serializable (bytes cross the wire through the safe base64 codec tag).
"""
from __future__ import annotations

import csv
import hashlib
import math
import mimetypes
import os
import re
from pathlib import Path

from rcag.core import ComponentError, ConfigurationError
from rcag.contracts.stage_io import (
    BlobBatch, BlobRecord, ImageBatch, ImageRecord, TableBatch,
)
from rcag.stages.ingestion.local_files import LocalFileIngestor

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"})
TABLE_SUFFIXES = frozenset({".csv", ".tsv"})
_MIME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9!#$&^_.+-]{0,63}/[a-z0-9][a-z0-9!#$&^_.+-]{0,63}$")
_INT_PATTERN = re.compile(r"^[+-]?(?:0|[1-9]\d*)$")
_FLOAT_PATTERN = re.compile(r"^[+-]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)$")


def _validate_max_file_bytes(max_file_bytes: int) -> int:
    if type(max_file_bytes) is not int or max_file_bytes < 1 or max_file_bytes > 1_000_000_000:
        raise ConfigurationError("max_file_bytes must be an integer in 1..1000000000")
    return max_file_bytes


def _source_entries(path: str | Path) -> tuple[Path, bool, list[Path]]:
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ConfigurationError("A non-empty filesystem path is required")
    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise ComponentError(f"Input path does not exist: {source}")
    directory_input = source.is_dir()
    if not directory_input and not source.is_file():
        raise ComponentError(f"Input path must be a regular file or directory: {source}")
    entries = sorted(source.rglob("*")) if directory_input else [source]
    return source, directory_input, entries


def _read_entry(source: Path, directory_input: bool, item_path: Path, max_file_bytes: int) -> bytes:
    if directory_input and item_path.is_symlink():
        raise ComponentError(f"Symlink ingestion entry is not permitted: {item_path.name}")
    if not item_path.is_file():
        raise ComponentError(f"Input is not a regular file: {item_path.name}")
    try:
        stream, size = LocalFileIngestor._open_scoped_file(source, item_path, directory_input=directory_input)
        with stream:
            size = os.fstat(stream.fileno()).st_size
            if size > max_file_bytes:
                raise ComponentError(f"File exceeds configured size limit ({size} > {max_file_bytes}): {item_path.name}")
            data = stream.read(max_file_bytes + 1)
    except ComponentError:
        raise
    except OSError as exc:
        raise ComponentError(f"Unable to safely read '{item_path.name}': {type(exc).__name__}.") from exc
    if len(data) > max_file_bytes:
        raise ComponentError(f"File exceeds configured size limit during read: {item_path.name}")
    if not data:
        raise ComponentError(f"Input file is empty: {item_path.name}")
    return data


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    offset, length = 2, len(data)
    while offset + 4 <= length:
        if data[offset] != 0xFF:
            return None
        marker = data[offset + 1]
        if marker == 0xFF:
            offset += 1
            continue
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            offset += 2
            continue
        segment_length = int.from_bytes(data[offset + 2:offset + 4], "big")
        if segment_length < 2 or offset + 2 + segment_length > length:
            return None
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if segment_length < 7 or offset + 9 > length:
                return None
            height = int.from_bytes(data[offset + 5:offset + 7], "big")
            width = int.from_bytes(data[offset + 7:offset + 9], "big")
            return (width, height) if width > 0 and height > 0 else None
        offset += 2 + segment_length
    return None


def sniff_image(data: bytes) -> tuple[str, int, int] | None:
    """Return ``(mime, width, height)`` from content bytes, or ``None``."""
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        width = int.from_bytes(data[16:20], "big")
        height = int.from_bytes(data[20:24], "big")
        return ("image/png", width, height) if width > 0 and height > 0 else None
    if len(data) >= 10 and data[:6] in (b"GIF87a", b"GIF89a"):
        width = int.from_bytes(data[6:8], "little")
        height = int.from_bytes(data[8:10], "little")
        return ("image/gif", width, height) if width > 0 and height > 0 else None
    if len(data) >= 2 and data[:2] == b"\xff\xd8":
        dimensions = _jpeg_dimensions(data)
        return ("image/jpeg", *dimensions) if dimensions else None
    if len(data) >= 26 and data[:2] == b"BM" and int.from_bytes(data[14:18], "little") >= 40:
        width = abs(int.from_bytes(data[18:22], "little", signed=True))
        height = abs(int.from_bytes(data[22:26], "little", signed=True))
        return ("image/bmp", width, height) if width > 0 and height > 0 else None
    if len(data) >= 30 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        kind = data[12:16]
        if kind == b"VP8X":
            width = 1 + int.from_bytes(data[24:27], "little")
            height = 1 + int.from_bytes(data[27:30], "little")
            return ("image/webp", width, height)
        if kind == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
            width = int.from_bytes(data[26:28], "little") & 0x3FFF
            height = int.from_bytes(data[28:30], "little") & 0x3FFF
            return ("image/webp", width, height) if width > 0 and height > 0 else None
        if kind == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
            bits = int.from_bytes(data[21:25], "little")
            width = (bits & 0x3FFF) + 1
            height = ((bits >> 14) & 0x3FFF) + 1
            return ("image/webp", width, height)
    return None


def _sniff_binary_mime(data: bytes, filename: str) -> str:
    image = sniff_image(data)
    if image is not None:
        return image[0]
    if data[:5] == b"%PDF-":
        return "application/pdf"
    if data[:4] == b"PK\x03\x04":
        return "application/zip"
    if data[:2] == b"\x1f\x8b":
        return "application/gzip"
    guessed = (mimetypes.guess_type(filename)[0] or "").lower()
    if _MIME_PATTERN.match(guessed):
        return guessed
    return "application/octet-stream"


def image_files(path: str | Path, *, max_file_bytes: int = 20_000_000) -> ImageBatch:
    """Ingest image files into a validated :class:`ImageBatch`.

    Dimensions are parsed from native headers (PNG, JPEG, GIF, BMP, WebP) so
    metadata extraction requires no third-party imaging dependency.
    """
    max_file_bytes = _validate_max_file_bytes(max_file_bytes)
    source, directory_input, entries = _source_entries(path)
    records: list[ImageRecord] = []
    for item_path in entries:
        if item_path.is_dir() or item_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        data = _read_entry(source, directory_input, item_path, max_file_bytes)
        sniffed = sniff_image(data)
        if sniffed is None:
            raise ComponentError(f"Unrecognized or malformed image content: {item_path.name}")
        mime, width, height = sniffed
        digest = hashlib.sha256(data).hexdigest()
        image_id = hashlib.sha256(f"{item_path}\0{digest}".encode("utf-8")).hexdigest()
        records.append(ImageRecord(
            image_id=image_id, doc_id=image_id, source=str(item_path), data=data,
            mime=mime, width=width, height=height,
            metadata={"filename": item_path.name, "suffix": item_path.suffix.lower(),
                      "size_bytes": len(data), "sha256": digest, "media_type": "image"},
        ))
    return ImageBatch(tuple(records))


def blob_files(path: str | Path, *, max_file_bytes: int = 20_000_000) -> BlobBatch:
    """Ingest any regular files into a validated :class:`BlobBatch`."""
    max_file_bytes = _validate_max_file_bytes(max_file_bytes)
    source, directory_input, entries = _source_entries(path)
    records: list[BlobRecord] = []
    for item_path in entries:
        if item_path.is_dir():
            continue
        data = _read_entry(source, directory_input, item_path, max_file_bytes)
        digest = hashlib.sha256(data).hexdigest()
        blob_id = hashlib.sha256(f"{item_path}\0{digest}".encode("utf-8")).hexdigest()
        records.append(BlobRecord(
            blob_id=blob_id, source=str(item_path), filename=item_path.name,
            mime=_sniff_binary_mime(data, item_path.name), data=data,
            metadata={"suffix": item_path.suffix.lower(), "size_bytes": len(data), "sha256": digest},
        ))
    return BlobBatch(tuple(records))


def _infer_column_kind(values: list[str]) -> str:
    nonempty = [value.strip() for value in values if value.strip() != ""]
    if not nonempty:
        return "null"
    if all(value.lower() in {"true", "false"} for value in nonempty):
        return "bool"
    if all(_INT_PATTERN.match(value) for value in nonempty):
        return "int"
    if all(_INT_PATTERN.match(value) or _FLOAT_PATTERN.match(value) for value in nonempty):
        try:
            if all(math.isfinite(float(value)) for value in nonempty):
                return "float"
        except ValueError:
            return "str"
    return "str"


def _convert_column(values: list[str], kind: str) -> tuple:
    if kind == "str":
        return tuple(value for value in values)
    converted = []
    for raw in values:
        stripped = raw.strip()
        if stripped == "":
            converted.append(None)
        elif kind == "bool":
            converted.append(stripped.lower() == "true")
        elif kind in {"int", "float"}:
            converted.append(int(stripped) if kind == "int" else float(stripped))
        else:
            converted.append(stripped)
    return tuple(converted)


def _read_table_file(item_path: Path, source: Path, directory_input: bool, *,
                     max_file_bytes: int, delimiter: str, has_header: bool) -> tuple[tuple[str, ...] | None, list[list[str]]]:
    data = _read_entry(source, directory_input, item_path, max_file_bytes)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ComponentError(f"Table file is not valid UTF-8: {item_path.name}") from exc
    separator = delimiter or ("\t" if item_path.suffix.lower() == ".tsv" else ",")
    if len(separator) != 1 or separator in "\r\n\"":
        raise ConfigurationError("delimiter must be a single character that is not a quote or newline")
    rows: list[list[str]] = []
    try:
        for row in csv.reader(text.splitlines(), delimiter=separator):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            rows.append(row)
    except csv.Error as exc:
        raise ComponentError(f"Malformed table file '{item_path.name}': {type(exc).__name__}.") from exc
    if not rows:
        raise ComponentError(f"Table file contains no rows: {item_path.name}")
    header: tuple[str, ...] | None = None
    if has_header:
        header = tuple(cell.strip() for cell in rows[0])
        if any(not name for name in header):
            raise ComponentError(f"Table header contains an empty column name: {item_path.name}")
        rows = rows[1:]
    return header, rows


def table_files(path: str | Path, *, max_file_bytes: int = 20_000_000, delimiter: str = "",
                has_header: bool = True, max_rows: int = 100_000) -> TableBatch:
    """Ingest CSV/TSV files into a typed, schema-bearing :class:`TableBatch`.

    Column types (``int``, ``float``, ``bool``, ``str``, ``null``) are inferred
    across the full column so identifiers such as zero-padded ZIP codes remain
    strings instead of being silently coerced to numbers.
    """
    max_file_bytes = _validate_max_file_bytes(max_file_bytes)
    if type(max_rows) is not int or not 1 <= max_rows <= 100_000_000:
        raise ConfigurationError("max_rows must be an integer in 1..100000000")
    if type(has_header) is not bool:
        raise ConfigurationError("has_header must be boolean")
    if not isinstance(delimiter, str) or len(delimiter) > 1:
        raise ConfigurationError("delimiter must be empty or a single character")
    source, directory_input, entries = _source_entries(path)
    selected = [item for item in entries if not item.is_dir() and item.suffix.lower() in TABLE_SUFFIXES]
    if not selected:
        raise ComponentError("No supported table files (.csv, .tsv) were found at the input path")
    columns: tuple[str, ...] | None = None
    raw_rows: list[tuple[str, ...]] = []
    files: list[str] = []
    for item_path in selected:
        header, file_rows = _read_table_file(
            item_path, source, directory_input, max_file_bytes=max_file_bytes,
            delimiter=delimiter, has_header=has_header,
        )
        materialized = [tuple(row) for row in file_rows]
        if not materialized:
            continue
        width = len(header) if header is not None else len(materialized[0])
        if header is not None and columns is None:
            columns = header
        elif header is not None and header != columns:
            raise ComponentError(f"Table header mismatch across files: {item_path.name}")
        for row in materialized:
            if len(row) != width:
                raise ComponentError(f"Ragged table row in '{item_path.name}': expected {width} cells, received {len(row)}")
        if has_header is False and columns is None:
            columns = tuple(f"column_{index + 1}" for index in range(width))
        if header is None and len(materialized[0]) != len(columns):
            raise ComponentError(f"Table column count mismatch across files: {item_path.name}")
        raw_rows.extend(materialized)
        files.append(item_path.name)
        if len(raw_rows) > max_rows:
            raise ComponentError(f"Table row count exceeds configured max_rows={max_rows}")
    if columns is None or not raw_rows:
        raise ComponentError("Table sources contain no data rows")
    kinds = {name: _infer_column_kind([row[index] for row in raw_rows]) for index, name in enumerate(columns)}
    converted_columns = [
        _convert_column([row[index] for row in raw_rows], kinds[name])
        for index, name in enumerate(columns)
    ]
    converted = [
        tuple(converted_columns[index][row_index] for index in range(len(columns)))
        for row_index in range(len(raw_rows))
    ]
    return TableBatch(
        columns=columns, rows=tuple(converted), source=str(source),
        metadata={"files": files, "row_count": len(converted), "column_types": kinds,
                  "has_header": has_header, "media_type": "table"},
    )

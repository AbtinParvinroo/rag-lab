import hashlib
import os
import stat
from pathlib import Path
from rcag.core import Document, ComponentError

class LocalFileIngestor:
    supported_suffixes = {".txt", ".md", ".markdown", ".html", ".htm", ".csv", ".json", ".xml", ".pdf", ".docx"}

    def __init__(self, max_file_bytes: int = 20_000_000, encoding: str = "utf-8"):
        if max_file_bytes < 1:
            raise ValueError("max_file_bytes must be positive.")
        self.max_file_bytes = max_file_bytes
        self.encoding = encoding

    @staticmethod
    def _open_scoped_file(root: Path, item_path: Path, *, directory_input: bool):
        """Open a regular file without following symlinks, anchored at input root.

        On POSIX, dir_fd + O_NOFOLLOW enforces the boundary even if a directory
        entry is swapped between enumeration and opening (avoids a TOCTOU gap).
        Other platforms use resolve validation and O_NOFOLLOW when available.
        """
        if directory_input:
            relative = item_path.relative_to(root)
            if not relative.parts or ".." in relative.parts:
                raise ComponentError(f"Input file escapes the allowed directory: {item_path.name}")
        else:
            relative = None
        descriptor = None
        parent_descriptor = None
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        try:
            if directory_input and os.open in os.supports_dir_fd and nofollow:
                directory_flags = flags | nofollow | getattr(os, "O_DIRECTORY", 0)
                parent_descriptor = os.open(root, directory_flags)
                for part in relative.parts[:-1]:
                    new_parent = os.open(part, directory_flags, dir_fd=parent_descriptor)
                    os.close(parent_descriptor)
                    parent_descriptor = new_parent
                descriptor = os.open(relative.name, flags | nofollow, dir_fd=parent_descriptor)
            else:
                if item_path.is_symlink() or (directory_input and not item_path.resolve(strict=True).is_relative_to(root)):
                    raise ComponentError(f"Symlink or out-of-root ingestion path is not allowed: {item_path.name}")
                descriptor = os.open(item_path, flags | nofollow)
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise ComponentError(f"Input is not a regular file: {item_path.name}")
            stream = os.fdopen(descriptor, "rb")
            descriptor = None
            return stream, info.st_size
        except OSError as exc:
            raise ComponentError(f"Unable to safely open '{item_path.name}': {type(exc).__name__}.") from exc
        finally:
            if parent_descriptor is not None:
                os.close(parent_descriptor)
            if descriptor is not None:
                os.close(descriptor)

    def ingest(self, path: str | Path):
        source_path = Path(path).expanduser().resolve()
        if not source_path.exists():
            raise ComponentError(f"Input path does not exist: {source_path}")
        directory_input = source_path.is_dir()
        if not directory_input and not source_path.is_file():
            raise ComponentError(f"Input path must be a regular file or directory: {source_path}")
        paths = sorted(source_path.rglob("*")) if directory_input else [source_path]
        for item_path in paths:
            if directory_input and item_path.is_symlink():
                raise ComponentError(f"Symlink ingestion entry is not permitted: {item_path.name}")
            if not item_path.is_file() or item_path.suffix.lower() not in self.supported_suffixes:
                continue
            suffix = item_path.suffix.lower()
            try:
                stream, size = self._open_scoped_file(source_path, item_path, directory_input=directory_input)
                with stream:
                    size = os.fstat(stream.fileno()).st_size
                    if size > self.max_file_bytes:
                        raise ComponentError(f"File exceeds configured size limit ({size} > {self.max_file_bytes}): {item_path.name}")
                    metadata = {"filename": item_path.name, "suffix": suffix, "size_bytes": size}
                    raw_text, metadata = self._read_document(stream, suffix, item_path, metadata)
            except ComponentError:
                raise
            except Exception as exc:
                raise ComponentError(f"Failed to parse '{item_path.name}' ({suffix}): {type(exc).__name__}.") from exc
            if not raw_text.strip():
                if suffix in {".pdf", ".docx"}:
                    raise ComponentError(f"Document parser produced no extractable text for '{item_path.name}'. OCR is not enabled.")
                if suffix in {".csv", ".json"}:
                    raise ComponentError(f"Structured document '{item_path.name}' is empty.")
                continue
            doc_id = hashlib.sha256((str(item_path) + "\0" + raw_text).encode("utf-8")).hexdigest()
            yield Document(doc_id=doc_id, text=raw_text, source=str(item_path), metadata=metadata)

    def _read_document(self, stream, suffix, item_path, metadata):
        try:
            if suffix == ".pdf":
                try:
                    from pypdf import PdfReader
                except ImportError as exc:
                    raise ComponentError("PDF parsing requires the optional 'documents' dependency (pypdf).") from exc
                reader = PdfReader(stream, strict=True)
                pages = []
                page_numbers_with_text = []
                for page_number, page in enumerate(reader.pages, start=1):
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        pages.append(f"[Page {page_number}]\n{page_text.strip()}")
                        page_numbers_with_text.append(page_number)
                raw_text = "\n\n".join(pages)
                metadata["page_count"] = len(reader.pages)
                metadata["pages_with_text"] = len(page_numbers_with_text)
                metadata["page_numbers_with_text"] = page_numbers_with_text
                metadata["ocr"] = False
            elif suffix == ".docx":
                try:
                    from docx import Document as DocxDocument
                except ImportError as exc:
                    raise ComponentError("DOCX parsing requires the optional 'documents' dependency (python-docx).") from exc
                parsed = DocxDocument(stream)
                sections = [p.text.strip() for p in parsed.paragraphs if p.text.strip()]
                for table_index, table in enumerate(parsed.tables, start=1):
                    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
                    if rows:
                        sections.append(f"[Table {table_index}]\n" + "\n".join(" | ".join(row) for row in rows))
                raw_text = "\n\n".join(sections)
                metadata["paragraph_count"] = sum(1 for paragraph in parsed.paragraphs if paragraph.text.strip())
                metadata["table_count"] = len(parsed.tables)
            else:
                raw_bytes = stream.read(self.max_file_bytes + 1)
                if len(raw_bytes) > self.max_file_bytes:
                    raise ComponentError(f"File exceeds configured size limit during read: {item_path.name}")
                raw_text = raw_bytes.decode(self.encoding)
        except ComponentError:
            raise
        except Exception as exc:
            raise ComponentError(f"Failed to parse '{item_path.name}' ({suffix}): {type(exc).__name__}.") from exc
        return raw_text, metadata

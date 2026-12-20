"""Stage-local Processing Units for the ingestion family."""
from __future__ import annotations
from rcag.core import ComponentError, ConfigurationError
import re


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_local_files_impl = _make_component_adapter('local-files', 'ingestor', 'path', 'documents')
def _component_local_files(ports, config, ctx):
    """Stage-local wrapper around the trusted local-files component adapter."""
    return _component_local_files_impl(ports, config, ctx)


def _image_files(ports, config, ctx):
    """Ingest image files into a typed, header-validated ImageBatch."""
    from rcag.stages.ingestion.media import image_files
    return {"images": image_files(ports["path"], max_file_bytes=config.get("max_file_bytes", 20_000_000))}


def _blob_files(ports, config, ctx):
    """Ingest arbitrary binary files into a content-addressed BlobBatch."""
    from rcag.stages.ingestion.media import blob_files
    return {"blobs": blob_files(ports["path"], max_file_bytes=config.get("max_file_bytes", 20_000_000))}


def _table_files(ports, config, ctx):
    """Ingest CSV/TSV files into a typed TableBatch with column type inference."""
    from rcag.stages.ingestion.media import table_files
    return {"tables": table_files(
        ports["path"], max_file_bytes=config.get("max_file_bytes", 20_000_000),
        delimiter=config.get("delimiter", ""), has_header=config.get("has_header", True),
        max_rows=config.get("max_rows", 100_000),
    )}

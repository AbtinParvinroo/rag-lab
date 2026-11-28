"""Stage-local Processing Units for the ingestion family."""
from __future__ import annotations
from rcag.core import ComponentError, ConfigurationError
import re


from rcag.stages.component_adapters import make_component_adapter as _make_component_adapter


_component_local_files_impl = _make_component_adapter('local-files', 'ingestor', 'path', 'documents')
def _component_local_files(ports, config, ctx):
    """Stage-local wrapper around the trusted local-files component adapter."""
    return _component_local_files_impl(ports, config, ctx)

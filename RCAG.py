"""Windows-safe backwards-compatibility facade for the canonical ``rcag`` package.

The implementation lives in the lowercase ``rcag`` package.  This module
keeps legacy ``import RCAG; RCAG()`` usage without shipping a case-colliding
``RCAG/`` directory, which cannot be represented reliably on Windows.
"""
from __future__ import annotations
import sys
import types
import rcag as _rcag
from rcag.facade import RCAG, CompiledPipeline

__version__ = _rcag.__version__
__all__ = ["RCAG", "CompiledPipeline", "__version__"]
# Preserve package-style imports such as ``from RCAG.facade import RCAG``.
__path__ = list(_rcag.__path__)

class _CallableFacadeModule(types.ModuleType):
    def __call__(self, *args, **kwargs):
        return RCAG(*args, **kwargs)

sys.modules[__name__].__class__ = _CallableFacadeModule

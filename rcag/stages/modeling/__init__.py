"""Opt-in trusted supervised modeling stages.

This stage family is intentionally *not* part of the built-in method catalog.
A deployment opts in by calling :func:`register_modeling_methods` and passing the
resulting catalog to the compiler and runtime. Contracts remain explicit and
dependency-free: ``TableBatch`` in, ``TableBatch`` out.
"""
from .linear_regression import MODEL_VERSION, register_modeling_methods

__all__ = ["MODEL_VERSION", "register_modeling_methods"]

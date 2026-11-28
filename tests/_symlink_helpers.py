"""Symlink helpers that distinguish product failures from host capability limits."""
import os
import pytest


def symlink_or_skip(link, target, *, target_is_directory=False):
    """Create a symlink, skipping only when Windows denies the privilege.

    Security tests still run normally on Windows with Developer Mode or the
    required privilege enabled, and on POSIX. Other creation failures remain
    test failures rather than being silently skipped.
    """
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
            pytest.skip(
                "Creating symlinks requires Windows Developer Mode or "
                "SeCreateSymbolicLinkPrivilege; security behavior was not tested."
            )
        raise

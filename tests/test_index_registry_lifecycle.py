import pytest

from rcag.core import ComponentError
from rcag.index_handles import IndexRegistry


class Accessor:
    def __init__(self):
        self.closed = 0

    def retrieve(self, query):
        return []

    def close(self):
        self.closed += 1


def test_registry_close_closes_owned_accessors_once_and_revokes_handles():
    registry = IndexRegistry()
    owned = Accessor()
    external = Accessor()
    handle_a = registry.register(
        owner="owner", backend="sqlite", generation="g1",
        accessor=owned, close_on_revoke=True,
    )
    registry.register(
        owner="owner", backend="sqlite", generation="g2",
        accessor=owned, close_on_revoke=True,
    )
    registry.register(
        owner="owner", backend="external", generation="g1",
        accessor=external,
    )

    registry.close()
    registry.close()  # Closing an already-closed registry is safe.

    assert owned.closed == 1
    assert external.closed == 0
    with pytest.raises(ComponentError, match="missing, stale or inaccessible"):
        registry.resolve(handle_a, owner="owner")


def test_revoke_closes_owned_accessor_after_its_last_handle():
    registry = IndexRegistry()
    accessor = Accessor()
    first = registry.register(
        owner="owner", backend="sqlite", generation="g1",
        accessor=accessor, close_on_revoke=True,
    )
    second = registry.register(
        owner="owner", backend="sqlite", generation="g2",
        accessor=accessor, close_on_revoke=True,
    )

    registry.revoke(first, owner="owner")
    assert accessor.closed == 0
    registry.revoke(second, owner="owner")
    assert accessor.closed == 1

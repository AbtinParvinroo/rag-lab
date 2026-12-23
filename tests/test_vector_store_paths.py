"""Behavioral coverage for the SQLite vector store's validation and search paths."""
import json
import sqlite3
from pathlib import Path

import pytest

from rcag.core import Chunk, ComponentError
from rcag.vector_store import SQLiteVectorStore


def _chunk(chunk_id="c1", text="alpha", metadata=None):
    return Chunk(chunk_id, "d1", text, 0, len(text), metadata if metadata is not None else {"source": "a.txt"})


def _store(tmp_path, dim=2):
    return SQLiteVectorStore(str(tmp_path / "vectors.sqlite3"), dim)


def test_constructor_discovers_dimension_and_rejects_conflicts(tmp_path):
    path = str(tmp_path / "vectors.sqlite3")
    store = SQLiteVectorStore(path, 2)
    store.upsert([_chunk()], [[1.0, 0.0]])
    store.close()

    reopened = SQLiteVectorStore(path)
    assert reopened.vector_dim == 2
    reopened.close()

    with pytest.raises(ComponentError, match="does not match configured dimension"):
        SQLiteVectorStore(path, 3)

    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("c2", "d2", "beta", "b.txt", 0, 4, "{}", "[1.0, 0.0, 0.0]", 3),
        )
    with pytest.raises(ComponentError, match="inconsistent vector dimensions"):
        SQLiteVectorStore(path)


def test_upsert_rejects_bad_batches_and_keeps_previous_state(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="counts differ"):
        store.upsert([_chunk()], [])
    store.upsert([], [])
    with pytest.raises(ComponentError, match="inconsistent vector dimensions"):
        store.upsert([_chunk("a"), _chunk("b")], [[1.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ComponentError, match="dimension mismatch"):
        store.upsert([_chunk()], [[1.0, 0.0, 0.0]])
    with pytest.raises(ComponentError, match="finite"):
        store.upsert([_chunk()], [[float("nan"), 0.0]])
    assert store.count() == 0

    store.upsert([_chunk("c1", "one")], [[1.0, 0.0]])
    store.upsert([_chunk("c1", "updated", {"source": "new.txt"})], [[0.0, 1.0]])
    assert store.count() == 1
    result = store.search([0.0, 1.0])[0]
    assert result.text == "updated" and result.source == "new.txt"


def test_search_filters_scores_and_dimension_checks(tmp_path):
    store = _store(tmp_path)
    chunks = [
        _chunk("c1", "alpha", {"source": "a.txt", "group": "x"}),
        _chunk("c2", "beta", {"source": "b.txt", "group": "y"}),
        _chunk("c3", "zero", {"source": "c.txt", "group": "x"}),
    ]
    store.upsert(chunks, [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])

    assert [item.chunk_id for item in store.search([1.0, 0.0], 2)] == ["c1", "c2"]
    assert [item.chunk_id for item in store.search([1.0, 0.0], 2, {"group": "x"})] == ["c1", "c3"]
    assert [item.chunk_id for item in store.search([1.0, 0.0], 5, min_score=0.5)] == ["c1"]
    assert store.search([0.0, 0.0]) == []

    with pytest.raises(ValueError, match="top_k"):
        store.search([1.0, 0.0], 0)
    with pytest.raises(ComponentError, match="dimension mismatch"):
        store.search([1.0, 0.0, 0.0])
    with pytest.raises(ComponentError, match="finite"):
        store.search([float("inf"), 0.0])


def test_search_detects_stored_vector_dimension_drift(tmp_path):
    store = _store(tmp_path)
    store.upsert([_chunk()], [[1.0, 0.0]])
    with sqlite3.connect(store.path) as connection:
        connection.execute("UPDATE chunks SET vector_json = '[1.0, 0.0, 0.0]'")
    with pytest.raises(ComponentError, match="Stored vector dimension mismatch"):
        store.search([1.0, 0.0])


def test_replace_all_and_empty_replacement_reset_dimension(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="counts differ"):
        store.replace_all([_chunk()], [])
    store.replace_all([_chunk()], [[1.0, 0.0]])
    assert store.count() == 1

    store.replace_all([_chunk("c2")], [[1.0, 0.0, 0.0]])
    assert store.vector_dim == 3 and store.count() == 1

    store.replace_all([], [])
    assert store.count() == 0 and store.vector_dim is None
    with pytest.raises(ComponentError, match="inconsistent vector dimensions"):
        store.replace_all([_chunk("a"), _chunk("b")], [[1.0], [1.0, 2.0]])
    with pytest.raises(ComponentError, match="positive dimension"):
        store.replace_all([_chunk()], [[]])
    with pytest.raises(ComponentError, match="finite"):
        store.replace_all([_chunk()], [[float("nan")]])


def test_delete_count_close_and_context_manager(tmp_path):
    path = tmp_path / "vectors.sqlite3"
    with SQLiteVectorStore(str(path), 2) as store:
        store.upsert([_chunk("c1"), _chunk("c2")], [[1.0, 0.0], [0.0, 1.0]])
        store.delete(["c1", "missing"])
        assert store.count() == 1
    with SQLiteVectorStore(str(path), 2) as reopened:
        assert reopened.count() == 1


def test_sqlite_errors_are_wrapped_as_component_errors(tmp_path):
    store = _store(tmp_path)
    store.connection.close()
    with pytest.raises(ComponentError, match="SQLite vector write failed"):
        store.upsert([_chunk()], [[1.0, 0.0]])

    store = _store(tmp_path / "replace")
    store.connection.close()
    with pytest.raises(ComponentError, match="SQLite corpus replacement failed"):
        store.replace_all([_chunk()], [[1.0, 0.0]])


def test_constructor_cleanup_failure_is_annotated(tmp_path, monkeypatch):
    path = str(tmp_path / "vectors.sqlite3")
    SQLiteVectorStore(path, 2).close()

    class BrokenConnection:
        def execute(self, *args, **kwargs):
            raise RuntimeError("schema failure")

        def close(self):
            raise RuntimeError("close failure")

    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: BrokenConnection())
    with pytest.raises(RuntimeError, match="schema failure") as failure:
        SQLiteVectorStore(path, 2)
    if hasattr(failure.value, "add_note"):
        assert any("cleanup also failed" in note for note in failure.value.__notes__)
    else:
        # Python 3.10 has no BaseException.add_note; the original error must
        # still propagate unchanged instead of being masked by cleanup failure.
        assert str(failure.value) == "schema failure"

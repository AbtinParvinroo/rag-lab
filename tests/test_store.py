import tempfile
import unittest
from pathlib import Path
from rcag.core import Chunk, ComponentError
from rcag.vector_store import SQLiteVectorStore

class StoreTests(unittest.TestCase):
    def test_persistence_search_upsert_and_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "vectors.sqlite3")
            chunk = Chunk("c1", "d1", "orchard apples", 0, 14, {"source": "a.txt", "topic": "fruit"})
            store = SQLiteVectorStore(path, 2)
            store.upsert([chunk], [[1.0, 0.0]])
            self.assertEqual(store.count(), 1)
            self.assertEqual(store.search([1.0, 0.0], metadata_filter={"topic": "fruit"})[0].chunk_id, "c1")
            store.close()
            reopened = SQLiteVectorStore(path, 2)
            self.assertEqual(reopened.count(), 1)
            reopened.delete(["c1"])
            self.assertEqual(reopened.count(), 0)
            reopened.close()

    def test_dimension_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteVectorStore(str(Path(directory) / "db.sqlite3"), 2)
            with self.assertRaises(ComponentError):
                store.upsert([Chunk("c", "d", "text", 0, 4, {})], [[1.0, 2.0, 3.0]])
            store.close()

    def test_replace_all_replaces_corpus_and_dimension(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteVectorStore(str(Path(directory) / "db.sqlite3"))
            store.upsert([Chunk("old", "d1", "old", 0, 3, {})], [[1.0, 0.0]])
            store.replace_all([Chunk("new", "d2", "new", 0, 3, {})], [[0.0, 0.0, 1.0]])
            self.assertEqual(store.count(), 1)
            self.assertEqual(store.vector_dim, 3)
            self.assertEqual(store.search([0.0, 0.0, 1.0])[0].chunk_id, "new")
            store.close()

    def test_batch_count_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteVectorStore(str(Path(directory) / "db.sqlite3"))
            with self.assertRaises(ValueError):
                store.upsert([Chunk("c", "d", "text", 0, 4, {})], [])
            store.close()

if __name__ == "__main__":
    unittest.main()

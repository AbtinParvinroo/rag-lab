import json
import tempfile
import unittest
from pathlib import Path
from rcag.chunking import RecursiveChunker
from rcag.cleaning import TextCleaner
from rcag.core import Document, ComponentError, ConfigurationError
from rcag.embedding import TfidfEmbedder
from rcag.evaluation import precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k
from rcag.registry import ComponentRegistry

class CoreTests(unittest.TestCase):
    def test_chunk_overlap_and_offsets(self):
        doc = Document("d", "alpha beta gamma delta epsilon zeta eta theta", "memory.txt")
        chunks = RecursiveChunker(chunk_size=18, overlap=5).chunk(doc)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.text and doc.text[c.start_offset:c.end_offset].strip() == c.text for c in chunks))
        self.assertTrue(any(left.end_offset > right.start_offset for left, right in zip(chunks, chunks[1:])))

    def test_empty_chunk(self):
        self.assertEqual(RecursiveChunker().chunk(Document("d", "  ", "x.txt")), [])

    def test_chunk_validation(self):
        with self.assertRaises(ValueError):
            RecursiveChunker(10, 10)

    def test_unicode_cleaning(self):
        doc = TextCleaner().clean(Document("d", "Ａ  B\x00\n\n\nC", "x.txt"))
        self.assertNotIn("\x00", doc.text)
        self.assertIn("B", doc.text)

    def test_embedder_round_trip(self):
        embedder = TfidfEmbedder().fit(["apple orchard fruit", "car road vehicle"])
        vector = embedder.embed("apple fruit")
        self.assertEqual(len(vector), len(embedder.vocabulary))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "embedder.json"
            embedder.save(path)
            loaded = TfidfEmbedder.load(path)
            self.assertEqual(vector, loaded.embed("apple fruit"))

    def test_embedder_requires_fit(self):
        with self.assertRaises(ComponentError):
            TfidfEmbedder().embed("hello")

    def test_registry_duplicate_and_type(self):
        registry = ComponentRegistry()
        registry.register("example", "parser", lambda **kw: kw, {"text"}, config_schema={"value": int})
        self.assertEqual(registry.create("example", "parser", value=3), {"value": 3})
        with self.assertRaises(ConfigurationError):
            registry.register("example", "parser", lambda: None)
        with self.assertRaises(ConfigurationError):
            registry.create("example", "embedder")
        with self.assertRaises(ConfigurationError):
            registry.create("example", "parser", unknown=3)
        with self.assertRaises(ConfigurationError):
            registry.create("example", "parser", value=True)

    def test_evaluation_metrics(self):
        ranked = ["b", "a", "c"]
        relevant = {"a", "c"}
        self.assertAlmostEqual(precision_at_k(ranked, relevant, 2), .5)
        self.assertAlmostEqual(recall_at_k(ranked, relevant, 2), .5)
        self.assertAlmostEqual(reciprocal_rank(ranked, relevant), .5)
        self.assertGreater(ndcg_at_k(ranked, relevant, 3), 0)

    def test_retrieval_experiment_returns_machine_readable_metrics(self):
        from rcag.evaluation import run_retrieval_experiment
        report = run_retrieval_experiment(
            lambda query: {"alpha": ["a", "b"], "beta": ["z"]}[query],
            {"q1": "alpha", "q2": "beta"},
            {"q1": ["a"], "q2": ["b"]},
            top_k=2,
            experiment_id="fixture-v1",
            measure_memory=True,
        )
        self.assertEqual(report["status"], "succeeded")
        self.assertEqual(report["completed_count"], 2)
        self.assertEqual(report["summary"]["reciprocal_rank"], 0.5)
        self.assertEqual(len(report["dataset_sha256"]), 64)
        self.assertIn("tracemalloc", report["memory_method"])

if __name__ == "__main__":
    unittest.main()

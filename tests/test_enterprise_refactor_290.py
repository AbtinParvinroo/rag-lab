from __future__ import annotations
from types import SimpleNamespace
import json

import pytest

from rcag.core import ComponentError, ConfigurationError, Document, RetrievedChunk
from rcag.contracts.stage_io import DocumentBatch, ChunkBatch
from rcag.stage_catalog import standard_catalog
from rcag.stages.builtin_processors import BUILTIN_PROCESSORS
from rcag.stages.retrieval.strategies import HybridRetrievalStrategy, DenseRetrievalStrategy


def context(**kwargs):
    base = dict(execution_id="exec-refactor", stage_id="stage-refactor", rag=None, inputs={},
                index_registry=None, owner_id=None, agent=None, cancel_event=None)
    base.update(kwargs)
    return SimpleNamespace(**base)


class FakeEmbedder:
    model_name = "fixture-embedder"
    def embed_batch(self, texts):
        vectors = []
        for text in texts:
            lower = text.casefold()
            vectors.append([float("apple" in lower or "fruit" in lower),
                            float("ocean" in lower or "water" in lower),
                            float("system" in lower or "retrieval" in lower)])
        return vectors


class FakeGenerator:
    model = "fixture-generator"
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
    def generate_prompt(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0)


def test_catalog_registers_new_tree_graph_hyde_and_quality_methods():
    catalog = standard_catalog()
    assert len(catalog.methods()) == 86
    expected = {
        ("tree", "raptor"), ("graph", "extract-triples"), ("graph", "query-paths"),
        ("retrieval", "hyde"), ("evaluation", "rag-proxies"),
    }
    assert expected <= {(item.stage_type, item.method) for item in catalog.methods()}
    assert expected <= set(BUILTIN_PROCESSORS)


def test_raptor_tree_emits_leaf_and_summary_nodes_with_provenance():
    text = (
        "Apple fruit grows on trees. Fruit contains nutrients.\n\n"
        "Ocean water supports marine life. Water covers much of Earth.\n\n"
        "Retrieval systems rank relevant documents. Search systems use indexes."
    )
    document = Document("doc-1", text, "guide.md", {"tenant": "alpha"})
    rag = SimpleNamespace(embedder=FakeEmbedder(), generator=FakeGenerator(["Fruit summary.", "Ocean summary.", "Retrieval summary.", "Document overview."]))
    chunks = BUILTIN_PROCESSORS[("tree", "raptor")](
        {"documents": DocumentBatch((document,))},
        {"chunk_size": 64, "overlap": 8, "max_cluster_size": 2, "max_depth": 3},
        context(rag=rag))["chunks"].chunks
    assert isinstance(chunks, tuple) and chunks
    leaves = [chunk for chunk in chunks if chunk.metadata.get("node_type") == "leaf"]
    summaries = [chunk for chunk in chunks if chunk.metadata.get("node_type") == "summary"]
    assert leaves and summaries
    assert all(chunk.metadata["tree_method"] == "raptor_style_recursive_clustering" for chunk in chunks)
    assert all(chunk.metadata["summary_method"] == "abstractive_trusted_summarizer" for chunk in summaries)
    assert all(chunk.metadata["child_chunk_ids"] for chunk in summaries)
    assert all(chunk.metadata["offset_semantics"] == "enclosing_source_span_not_summary_text_offsets" for chunk in summaries)
    assert all(chunk.metadata["tenant"] == "alpha" for chunk in chunks)


def test_raptor_requires_embedder_and_can_require_abstractive_summary():
    doc = Document("d", "Some text. Another sentence.", "x")
    with pytest.raises(ConfigurationError):
        BUILTIN_PROCESSORS[("tree", "raptor")]({"documents": DocumentBatch((doc,))}, {}, context())
    rag = SimpleNamespace(embedder=FakeEmbedder(), generator=None)
    with pytest.raises(ConfigurationError):
        BUILTIN_PROCESSORS[("tree", "raptor")](
            {"documents": DocumentBatch((doc,))}, {"require_abstractive": True}, context(rag=rag))


def test_graph_extraction_and_bounded_query_paths_keep_document_provenance():
    doc = Document("doc-a", "Ada created the Analytical Engine.", "history.txt")
    generator = FakeGenerator(['{"triples":[{"subject":"Ada","predicate":"created","object":"Analytical Engine"}]}'])
    graph = BUILTIN_PROCESSORS[("graph", "extract-triples")](
        {"documents": DocumentBatch((doc,))}, {}, context(rag=SimpleNamespace(generator=generator)))["graph"]
    assert graph["extraction"]["accepted_triples"] == 1
    assert graph["extraction"]["edges_are_verified_facts"] is False
    paths = BUILTIN_PROCESSORS[("graph", "query-paths")](
        {"graph": graph, "query": "What did Ada create?"}, {}, context())["paths"]
    assert paths["paths"]
    assert "doc-a" in paths["paths"][0]["provenance_document_ids"]


def test_graph_extractor_rejects_invalid_model_json():
    doc = Document("d", "Text", "source")
    with pytest.raises(ComponentError):
        BUILTIN_PROCESSORS[("graph", "extract-triples")](
            {"documents": DocumentBatch((doc,))}, {},
            context(rag=SimpleNamespace(generator=FakeGenerator(["not json"]))))


def test_hyde_retrieval_fuses_original_and_hypothetical_rankings():
    a = RetrievedChunk("a", "d", "alpha", 0.9, "s1")
    b = RetrievedChunk("b", "d", "beta", 0.8, "s2")
    c = RetrievedChunk("c", "d", "gamma", 0.7, "s3")
    class FakeRag:
        generator = FakeGenerator(["Hypothetical answer about alpha and beta."])
        def __init__(self): self.queries = []
        def retrieve(self, query):
            self.queries.append(query)
            return [a, b] if query == "original question" else [b, c]
    rag = FakeRag()
    evidence = BUILTIN_PROCESSORS[("retrieval", "hyde")](
        {"query": "original question"}, {"top_k": 3}, context(rag=rag))["evidence"]
    assert rag.queries == ["Hypothetical answer about alpha and beta.", "original question"]
    assert [item.chunk_id for item in evidence] == ["b", "a", "c"]


def test_rag_proxy_metrics_are_explicitly_non_semantic():
    metrics = BUILTIN_PROCESSORS[("evaluation", "rag-proxies")](
        {"query": "retrieval quality", "answer": "retrieval quality is important", "context": "retrieval quality improves"},
        {}, context())["metrics"]
    assert metrics["context_relevance_lexical_proxy"] == 1.0
    assert metrics["answer_relevance_lexical_proxy"] == 1.0
    assert metrics["semantic_judgment_performed"] is False
    assert "not semantic relevance" in metrics["metric_semantics"]


def test_hybrid_fusion_does_not_reward_duplicate_ids_within_one_ranker():
    a = RetrievedChunk("a", "d", "alpha", 0.9, "s1")
    b = RetrievedChunk("b", "d", "beta", 0.8, "s2")
    c = RetrievedChunk("c", "d", "gamma", 0.7, "s3")
    strategy = HybridRetrievalStrategy()
    fused = strategy.combine([a, a, b], [b, c], top_k=3, candidate_k=3)
    assert [item.chunk_id for item in fused] == ["b", "a", "c"]
    assert len({item.chunk_id for item in fused}) == 3


def test_dense_strategy_deduplicates_and_validates_limits():
    a = RetrievedChunk("a", "d", "alpha", 0.9, "s1")
    strategy = DenseRetrievalStrategy()
    assert [item.chunk_id for item in strategy.combine([a, a], top_k=2, candidate_k=2)] == ["a"]
    with pytest.raises(ConfigurationError):
        strategy.combine([a], top_k=3, candidate_k=0)


def test_multifile_logger_sanitizes_ids_and_keeps_one_trace_timestamp(tmp_path):
    from rcag.observability import MultiFileExecutionLogger
    logger = MultiFileExecutionLogger(tmp_path / "central.jsonl", tmp_path / "details")
    record = logger.emit(event="stage_started", state="running", trace_id="trace-1",
                        stage_id="../../outside", method_id="../secret-method", prompt="must-not-log")
    central = json.loads((tmp_path / "central.jsonl").read_text().strip())
    stage = json.loads((tmp_path / "details" / "stages" / "outside.jsonl").read_text().strip())
    algorithm = json.loads((tmp_path / "details" / "algorithms" / "secret-method.jsonl").read_text().strip())
    assert record == central == stage == algorithm
    assert "prompt" not in central
    assert not (tmp_path.parent / "outside.jsonl").exists()


def test_source_export_supports_stage_method_ids_with_editable_source_and_opt_in_logs(tmp_path):
    import os
    import subprocess
    import sys
    from zipfile import ZipFile
    from rcag.source_export import export_source

    target = tmp_path / "stage-source.zip"
    export_source(["evaluation/rag-proxies"], target)
    with ZipFile(target) as archive:
        names = set(archive.namelist())
        assert "rcag/stages/builtin_processors.py" in names
        assert "rcag/stages/evaluation/rag_proxies.py" in names
        assert "schemas/stages/evaluation.json" in names
        assert "schemas/monitoring_policy.json" in names
        archive.extractall(tmp_path / "stage-source")

    code = (
        "from wiring import create_stage_processor\n"
        "processor=create_stage_processor('evaluation/rag-proxies', stage_id='quality', "
        "trace_id='trace-stage', monitoring_enabled=True)\n"
        "result=processor.process({'query':'retrieval quality','answer':'retrieval quality',"
        "'context':'retrieval quality'})\n"
        "assert result['metrics']['semantic_judgment_performed'] is False\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path / "stage-source",
                   env={**os.environ, "PYTHONPATH": str(tmp_path / "stage-source")},
                   check=True, timeout=20)
    assert (tmp_path / "stage-source" / "rcag_execution.jsonl").exists()
    assert (tmp_path / "stage-source" / "rcag_logs" / "stages" / "quality.jsonl").exists()
    assert (tmp_path / "stage-source" / "rcag_logs" / "algorithms" / "evaluation_rag-proxies.jsonl").exists()


def test_stage_source_export_excludes_proprietary_oracle_and_ships_license(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path
    from zipfile import ZipFile
    from rcag.source_export import export_source

    target = tmp_path / "media-source.zip"
    export_source([
        "ingestion/image-files", "ingestion/blob-files", "ingestion/table-files",
        "parsing/blob-text", "transform/table-to-documents",
    ], target)
    with ZipFile(target) as archive:
        names = set(archive.namelist())
        assert "License.md" in names
        assert "rcag/stages/ingestion/media.py" in names
        assert "rcag/stages/transform/tables.py" in names
        assert not any(Path(name).name.startswith("oracle") for name in names)
        pyproject = archive.read("pyproject.toml").decode("utf-8")
        assert "LicenseRef-Proprietary" in pyproject
        assert "oracle_constraints" not in pyproject
        assert "ocr" in pyproject and "image" in pyproject
        archive.extractall(tmp_path / "media-source")

    images = tmp_path / "images"
    images.mkdir()
    png = (b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + (2).to_bytes(4, "big")
           + (3).to_bytes(4, "big") + b"\x08\x02\x00\x00\x00" + b"\x00" * 4)
    (images / "tiny.png").write_bytes(png)
    code = (
        "from wiring import create_stage_processor\n"
        "processor = create_stage_processor('ingestion/image-files', stage_id='ingest', trace_id='export-media')\n"
        f"result = processor.process({{'path': {str(images)!r}}})\n"
        "record = result['images'].images[0]\n"
        "assert (record.width, record.height, record.mime) == (2, 3, 'image/png')\n"
        "assert record.data == " + repr(png) + "\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path / "media-source",
                   env={**os.environ, "PYTHONPATH": str(tmp_path / "media-source")},
                   check=True, timeout=30)

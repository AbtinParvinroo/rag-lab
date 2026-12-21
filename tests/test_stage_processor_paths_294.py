"""Behavioral tests for stage catalog validation, graph extraction and RAPTOR trees."""
import math

import pytest

import rcag.stage_processors as stage_processors
from rcag.contracts.dynamic import PortContract
from rcag.core import Chunk, ComponentError, ConfigurationError, Document
from rcag.stages.catalog import StageCatalog, StageMethod, standard_catalog
from rcag.stages.graph.extraction import extract_graph, query_graph_paths
from rcag.stages.tree.raptor import (
    RaptorTreeBuilder,
    _centroid,
    _cosine,
    _extractive_summary,
)


def _method(**overrides):
    base = dict(
        stage_type="transform",
        method="demo",
        inputs={"text": PortContract("Text")},
        outputs={"text": PortContract("Text")},
        config_schema={"suffix": str, "count": int, "ratio": (int, float)},
        required_config=frozenset({"suffix"}),
        processor=lambda ports, config, ctx: ports,
    )
    base.update(overrides)
    return StageMethod(**base)


def test_stage_method_validates_identity_ports_and_metadata():
    spec = _method()
    assert spec.capabilities == frozenset()
    invalid = [
        {"stage_type": " "}, {"method": ""}, {"outputs": {}},
        {"inputs": ["text"]}, {"inputs": {"bad-name": PortContract("Text")}},
        {"outputs": {"text": "Text"}}, {"processor": 5},
        {"required_config": frozenset({"missing"})},
        {"capabilities": [""]}, {"data_kinds": ["ok", 5]}, {"quality_metrics": "quality"},
        {"complexity_class": " "}, {"cost_model": ""}, {"built_in": "yes"},
    ]
    for overrides in invalid:
        with pytest.raises(ConfigurationError):
            _method(**overrides)


def test_stage_catalog_registers_retrieves_and_validates_configs(monkeypatch):
    catalog = StageCatalog()
    spec = _method()
    catalog.register(spec)
    assert catalog.get(("transform", "demo")) is spec
    assert catalog.methods() == (spec,) and catalog.methods("transform") == (spec,)
    assert catalog.methods("other") == ()
    with pytest.raises(ConfigurationError, match="Duplicate"):
        catalog.register(spec)
    with pytest.raises(ConfigurationError, match="Unsupported type/method"):
        catalog.get(("transform", "missing"))
    with pytest.raises(ConfigurationError, match="config must be an object"):
        catalog.validate_config(spec, [], "stage")
    with pytest.raises(ConfigurationError, match="unknown config"):
        catalog.validate_config(spec, {"suffix": "x", "extra": 1}, "stage")
    with pytest.raises(ConfigurationError, match="requires config"):
        catalog.validate_config(spec, {}, "stage")
    with pytest.raises(ConfigurationError, match="config.count must be int"):
        catalog.validate_config(spec, {"suffix": "x", "count": "1"}, "stage")
    with pytest.raises(ConfigurationError, match="config.ratio must be number"):
        catalog.validate_config(spec, {"suffix": "x", "ratio": True}, "stage")
    catalog.validate_config(spec, {"suffix": "x", "count": 2, "ratio": 0.5}, "stage")

    import importlib.util
    real_find_spec = importlib.util.find_spec

    def missing(name, *args, **kwargs):
        if name == "missing_optional_dep":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", missing)
    optional = _method(optional_dependency="missing_optional_dep")
    with pytest.raises(ConfigurationError, match="optional dependency missing_optional_dep"):
        catalog.validate_config(optional, {"suffix": "x"}, "stage")


def test_standard_catalog_rejects_invalid_definitions(monkeypatch):
    def install(definition, processors=None):
        monkeypatch.setattr("rcag.stages.catalog.load_builtin_definitions",
                            lambda: {"transform/demo": definition})
        if processors is not None:
            monkeypatch.setattr(stage_processors, "BUILTIN_PROCESSORS", processors)

    good = {
        "inputs": {"text": "Text"},
        "outputs": {"text": "Text"},
        "config": {"suffix": "str"},
        "required": [],
        "concurrent": False,
        "optional_dependency": None,
        "metadata": {"capabilities": ["normalization"], "complexity_class": "low",
                     "cost_model": "local", "data_kinds": ["text"], "quality_metrics": []},
    }
    install(good, {("transform", "demo"): lambda ports, config, ctx: ports})
    spec = standard_catalog().get(("transform", "demo"))
    assert spec.built_in is True and spec.capabilities == frozenset({"normalization"})

    bad_cases = [
        ({"transform/demo": {**good, "extra": 1}}, "Invalid stage definition"),
        ({"bad-key": good}, "type/method"),
        ({"transform/demo": {**good, "config": {"suffix": "object"}}}, "Unsupported config value type"),
        ({"transform/demo": {**good, "metadata": {}}}, "Invalid capability metadata"),
        ({"transform/demo": {**good, "metadata": {**good["metadata"], "capabilities": ["x", "x"]}}}, "unique list"),
        ({"transform/demo": {**good, "metadata": {**good["metadata"], "complexity_class": " "}}}, "complexity_class"),
        ({"transform/demo": {**good, "metadata": {**good["metadata"], "cost_model": ""}}}, "cost_model"),
    ]
    for definitions, message in bad_cases:
        monkeypatch.setattr("rcag.stages.catalog.load_builtin_definitions", lambda d=definitions: d)
        with pytest.raises(ConfigurationError, match=message):
            standard_catalog()

    monkeypatch.setattr("rcag.stages.catalog.load_builtin_definitions", lambda: {"transform/demo": good})
    monkeypatch.setattr(stage_processors, "BUILTIN_PROCESSORS", {})
    with pytest.raises(ConfigurationError, match="Missing trusted implementation"):
        standard_catalog()


class _Generator:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def generate_prompt(self, prompt):
        self.prompts.append(prompt)
        value = self.outputs.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


def test_extract_graph_validates_inputs_and_builds_provenanced_edges():
    docs = [Document("d1", "Ada built the Analytical Engine. " * 5, "facts.txt", {"k": "v"})]
    for kwargs in ({"max_documents": 0}, {"max_documents": 1001}, {"max_document_chars": 99},
                   {"max_triples": 0}, {"max_triples": 10001}):
        with pytest.raises(ConfigurationError):
            extract_graph(docs, _Generator([]), **kwargs)
    with pytest.raises(ConfigurationError, match="trusted generator"):
        extract_graph(docs, object())
    with pytest.raises(ConfigurationError, match="Document objects"):
        extract_graph(["not-a-document"], _Generator([]))

    generator = _Generator([
        '{"triples": ['
        '{"subject": "Ada", "predicate": "built", "object": "Engine"},'
        '{"subject": "Ada", "predicate": "built", "object": "Engine"},'
        '{"subject": " ", "predicate": "p", "object": "o"},'
        '{"subject": "bad", "predicate": "p"},'
        '"not-an-object",'
        '{"subject": "' + "x" * 400 + '", "predicate": "p", "object": "o"},'
        '{"subject": "Paris", "predicate": "is", "object": "Capital"}'
        ']}'
    ])
    payload = extract_graph(docs, generator, max_documents=5, max_document_chars=100, max_triples=1)
    assert payload["extraction"]["accepted_triples"] == 1
    assert payload["extraction"]["truncation_possible"] is True
    assert payload["extraction"]["edges_are_verified_facts"] is False
    assert "BEGIN UNTRUSTED DOCUMENT" in generator.prompts[0]

    for output, message in (
        ("not json", "invalid JSON"),
        ('{"triples": {}}', "object with a triples list"),
        (None, "invalid JSON"),
    ):
        with pytest.raises(ComponentError, match=message):
            extract_graph(docs, _Generator([output]))


def test_query_graph_paths_matches_exact_and_fuzzy_entities_and_validates():
    graph = extract_graph(
        [Document("d1", "Ada Lovelace built the Analytical Engine.", "facts.txt", {})],
        _Generator(['{"triples": [{"subject": "Ada Lovelace", "predicate": "built", "object": "Analytical Engine"}]}']),
    )
    with pytest.raises(ConfigurationError, match="object"):
        query_graph_paths([], "Ada")
    for query in ("", "   ", None):
        with pytest.raises(ConfigurationError, match="non-empty text"):
            query_graph_paths(graph, query)
    for kwargs in ({"max_depth": -1}, {"max_depth": 9}, {"max_branching": 0}, {"max_paths": 0},
                   {"direction": "sideways"}):
        with pytest.raises(ConfigurationError):
            query_graph_paths(graph, "Ada", **kwargs)

    exact = query_graph_paths(graph, "Ada Lovelace", direction="out")
    assert exact["matched_start_ids"] and exact["paths"]
    assert exact["paths"][0]["node_labels"] == ["Ada Lovelace", "Analytical Engine"]
    assert exact["paths"][0]["provenance_document_ids"] == ["d1"]
    assert exact["graph_is_ground_truth"] is False

    fuzzy = query_graph_paths(graph, "lovelace")
    assert fuzzy["matched_start_ids"] == exact["matched_start_ids"]
    missing = query_graph_paths(graph, "zzzz")
    assert missing == {"paths": [], "matched_start_ids": [], "message": "No graph entity matched the query terms."}


def test_raptor_helpers_cover_edge_cases():
    assert _cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert _cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert _centroid([]) == ()
    assert _centroid([[1.0, 3.0], [3.0, 5.0]]) == (2.0, 4.0)
    assert _extractive_summary(["  "], 10) == ""
    assert _extractive_summary(["alpha beta gamma delta"], 10) == "alpha beta"
    summary = _extractive_summary(["Alpha builds engines. Beta tests them.", "Alpha ships."], 120)
    assert "Alpha" in summary


def test_raptor_constructor_validates_arguments():
    embedder = type("Embedder", (), {"embed_batch": lambda self, texts: [[1.0] for _ in texts]})()
    with pytest.raises(ConfigurationError, match="injected embedder"):
        RaptorTreeBuilder(object())
    cases = [
        ({"chunk_size": 10}, "chunk_size"), ({"chunk_size": 10001}, "chunk_size"),
        ({"chunk_size": 64, "overlap": -1}, "overlap"), ({"chunk_size": 64, "overlap": 64}, "overlap"),
        ({"max_cluster_size": 1}, "max_cluster_size"), ({"max_depth": 0}, "max_depth"),
        ({"summary_max_chars": 50}, "summary_max_chars"),
        ({"require_abstractive": "yes"}, "require_abstractive"),
        ({"summarizer": "not-callable"}, "summarizer"),
        ({"require_abstractive": True}, "require_abstractive"),
    ]
    for kwargs, message in cases:
        with pytest.raises(ConfigurationError, match=message):
            RaptorTreeBuilder(embedder, **kwargs)


def test_raptor_embedding_validation_and_summary_failures():
    class BadEmbedder:
        def __init__(self, behavior):
            self.behavior = behavior

        def embed_batch(self, texts):
            return self.behavior(texts)

    builder = RaptorTreeBuilder(BadEmbedder(lambda texts: (_ for _ in ()).throw(RuntimeError("boom"))))
    with pytest.raises(ComponentError, match="Tree embedding failed: RuntimeError"):
        builder._embed(["alpha"])
    invalid_outputs = [
        ("not-a-list", "count mismatch"),
        ([], "count mismatch"),
        ([[]], "empty or invalid vector"),
        ([[1.0], [1.0, 2.0]], "inconsistent or non-finite"),
        ([[True]], "inconsistent or non-finite"),
        ([[float("nan")]], "inconsistent or non-finite"),
    ]
    for output, message in invalid_outputs:
        bad = RaptorTreeBuilder(BadEmbedder(lambda texts, value=output: value))
        with pytest.raises(ComponentError, match=message):
            bad._embed(["alpha", "beta"][:len(output)] if output else ["alpha"])

    failing_summary = RaptorTreeBuilder(BadEmbedder(lambda texts: [[1.0] for _ in texts]),
                                        summarizer=lambda text: (_ for _ in ()).throw(ValueError("bad")))
    with pytest.raises(ComponentError, match="Tree summarization failed: ValueError"):
        failing_summary._summary(["alpha"])
    empty_summary = RaptorTreeBuilder(BadEmbedder(lambda texts: [[1.0] for _ in texts]),
                                      summarizer=lambda text: "  ")
    with pytest.raises(ComponentError, match="empty/non-text summary"):
        empty_summary._summary(["alpha"])
    good_summary = RaptorTreeBuilder(BadEmbedder(lambda texts: [[1.0] for _ in texts]),
                                     summarizer=lambda text: "  trusted summary  ")
    assert good_summary._summary(["alpha"]) == ("trusted summary", "abstractive_trusted_summarizer")


def test_raptor_split_handles_single_identical_and_clustered_vectors():
    assert RaptorTreeBuilder._split([[1.0, 0.0]]) == ([0], [])
    assert RaptorTreeBuilder._split([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]) == ([0], [1, 2])
    left, right = RaptorTreeBuilder._split([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]])
    assert sorted(left + right) == [0, 1, 2, 3]
    assert len(left) == 2 and len(right) == 2


def test_raptor_build_document_produces_leaves_and_recursive_summaries():
    class Embedder:
        def embed_batch(self, texts):
            return [[1.0, 0.0] if "alpha" in text else [0.0, 1.0] for text in texts]

    text = " ".join(["alpha sentence about engines."] * 20 + ["beta sentence about orbits."] * 20)
    document = Document("d1", text, "facts.txt", {"source": "facts.txt", "topic": "science"})
    builder = RaptorTreeBuilder(Embedder(), summarizer=lambda combined: f"summary of {len(combined)} chars",
                                chunk_size=64, overlap=0, max_cluster_size=2, max_depth=3,
                                summary_max_chars=100)
    chunks = builder.build_document(document)
    leaves = [item for item in chunks if item.metadata.get("node_type") == "leaf"]
    summaries = [item for item in chunks if item.metadata.get("node_type") == "summary"]
    assert len(leaves) > 2 and summaries
    assert all(item.metadata["tree_method"] == "raptor_style_recursive_clustering" for item in chunks)
    assert all(item.metadata["summary_method"] == "abstractive_trusted_summarizer" for item in summaries)
    assert all(item.metadata["child_chunk_ids"] for item in summaries)
    assert all(item.metadata["leaf_chunk_ids"] for item in summaries)
    assert all(item.metadata["offset_semantics"] == "enclosing_source_span_not_summary_text_offsets"
               for item in summaries)
    assert all(0 <= item.start_offset <= item.end_offset for item in summaries)

    single = builder.build_document(Document("d2", "alpha only", "small.txt", {}))
    assert len(single) == 1 and single[0].metadata["node_type"] == "leaf"
    assert builder.build_document(Document("d3", "", "empty.txt", {})) == []
    assert builder.build([Document("d4", "alpha only", "small.txt", {})])
    with pytest.raises(ConfigurationError, match="Document objects"):
        builder.build(["bad"])

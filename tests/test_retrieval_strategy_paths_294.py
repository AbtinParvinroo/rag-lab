"""Behavioral tests for rerankers, context assembly and retrieval strategies."""
import builtins
import math

import pytest

from rcag.core import ComponentError, ConfigurationError, RetrievedChunk
from rcag.stages.retrieval.strategies import (
    ContextAssembler,
    CrossEncoderReranker,
    DenseRetrievalStrategy,
    HybridRetrievalStrategy,
    LexicalReranker,
)


def _chunk(chunk_id, text="alpha", score=1.0, source="a.txt"):
    return RetrievedChunk(chunk_id, "d1", text, score, source, {})


@pytest.mark.parametrize("kwargs", [
    {"query_weight": 0}, {"query_weight": True}, {"query_weight": float("inf")},
    {"k1": 0}, {"k1": -1}, {"k1": True}, {"k1": float("nan")},
    {"b": -0.1}, {"b": 1.1}, {"b": False}, {"b": float("inf")},
])
def test_lexical_reranker_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        LexicalReranker(**kwargs)


def test_lexical_reranker_handles_empty_and_irrelevant_candidates():
    reranker = LexicalReranker(query_weight=2.0, k1=1.2, b=0.5)
    assert reranker.rerank("alpha", []) == []
    empty_text = reranker.rerank("alpha", [_chunk("empty", "")])
    assert empty_text[0].score == 0.0
    irrelevant = reranker.rerank("omega", [_chunk("a", "alpha"), _chunk("b", "beta")])
    assert all(item.score == 0.0 for item in irrelevant)
    assert [item.chunk_id for item in irrelevant] == ["a", "b"]
    ranked = reranker.rerank("alpha alpha", [_chunk("b", "alpha"), _chunk("a", "alpha beta")], top_k=1)
    assert len(ranked) == 1 and ranked[0].score > 0


def test_context_assembler_validates_budget_configuration():
    with pytest.raises(ValueError, match="positive"):
        ContextAssembler(max_chars=0)
    with pytest.raises(ValueError, match="positive"):
        ContextAssembler(max_chars=10, max_tokens=0, tokenizer_encoding="cl100k_base")
    with pytest.raises(ValueError, match="configured together"):
        ContextAssembler(max_tokens=10)
    with pytest.raises(ValueError, match="configured together"):
        ContextAssembler(tokenizer_encoding="cl100k_base")


def test_context_assembler_reports_missing_tokenizer_dependency(monkeypatch):
    real_import = builtins.__import__

    def missing_tiktoken(name, *args, **kwargs):
        if name == "tiktoken":
            raise ImportError("simulated missing tiktoken")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_tiktoken)
    with pytest.raises(ComponentError, match="optional 'tiktoken' dependency"):
        ContextAssembler(max_chars=100, max_tokens=10, tokenizer_encoding="cl100k_base")


def test_context_assembler_truncates_partial_chunk_and_stops_when_prefix_cannot_fit():
    chunks = [
        _chunk("c1", "alpha " * 5, source="a.txt"),
        _chunk("c2", "beta " * 40, source="b.txt"),
        _chunk("c3", "gamma", source="c.txt"),
    ]
    context, sources = ContextAssembler(max_chars=120, separator="\n").assemble(chunks)
    assert [item.chunk_id for item in sources] == ["c1", "c2"]
    assert len(context) <= 120
    assert "c2" in context and "c3" not in context

    tiny, tiny_sources = ContextAssembler(max_chars=10).assemble([_chunk("c1", "alpha", source="long-source-name.txt")])
    assert tiny == "" and tiny_sources == []


def test_cross_encoder_reranker_validates_configuration_and_missing_dependency(monkeypatch):
    with pytest.raises(ValueError, match="model_name"):
        CrossEncoderReranker(" ")
    with pytest.raises(ValueError, match="model_name"):
        CrossEncoderReranker("model", batch_size=0)

    real_import = builtins.__import__

    def missing_sentence_transformers(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("simulated missing dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_sentence_transformers)
    with pytest.raises(ComponentError, match="optional 'sentence-transformers' dependency"):
        CrossEncoderReranker("model")

    import sys
    from types import SimpleNamespace

    class FailingCrossEncoder:
        def __init__(self, name, device):
            raise RuntimeError("private path /secret/model")

    monkeypatch.setattr(builtins, "__import__", real_import)
    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(CrossEncoder=FailingCrossEncoder))
    with pytest.raises(ComponentError, match="Failed to load cross-encoder model 'model': RuntimeError") as failure:
        CrossEncoderReranker("model")
    assert "private path" not in str(failure.value)
    with pytest.raises(ValueError, match="device"):
        CrossEncoderReranker("model", device=" ")


def test_cross_encoder_reranker_scores_sorts_and_reports_invalid_outputs():
    reranker = object.__new__(CrossEncoderReranker)
    reranker.model_name = "fake"
    reranker.batch_size = 4
    candidates = [_chunk("a", "first", 0.1), _chunk("b", "second", 0.9), _chunk("c", "third", 0.5)]

    class Model:
        def __init__(self, behavior):
            self.behavior = behavior
            self.calls = []

        def predict(self, pairs, batch_size, show_progress_bar):
            self.calls.append((pairs, batch_size, show_progress_bar))
            return self.behavior()

    reranker.model = Model(lambda: [0.2, 0.8, 0.8])
    output = reranker.rerank("query", candidates, top_k=2)
    assert [item.chunk_id for item in output] == ["b", "c"]
    assert output[0].score == 0.8 and output[1].score == 0.8
    assert reranker.rerank("query", []) == []

    reranker.model = Model(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(ComponentError, match="Cross-encoder reranking failed: RuntimeError"):
        reranker.rerank("query", candidates)

    reranker.model = Model(lambda: [0.1, 0.2])
    with pytest.raises(ComponentError, match="invalid scores"):
        reranker.rerank("query", candidates)

    reranker.model = Model(lambda: [0.1, math.nan, 0.2])
    with pytest.raises(ComponentError, match="invalid scores"):
        reranker.rerank("query", candidates)


def test_dense_strategy_validates_inputs_and_preserves_candidate_pool_for_reranker():
    strategy = DenseRetrievalStrategy()
    a = _chunk("a", score=0.9)
    b = _chunk("b", score=0.8)
    with pytest.raises(ComponentError, match="RetrievedChunk"):
        strategy.combine(["not-a-chunk"])
    for kwargs in ({"top_k": 0}, {"top_k": True}, {"candidate_k": 0}, {"candidate_k": 1001}):
        with pytest.raises(ConfigurationError):
            strategy.combine([a], **kwargs)
    assert [item.chunk_id for item in strategy.combine([a, a, b], top_k=1)] == ["a"]
    assert [item.chunk_id for item in strategy.combine([a, b], top_k=1, reranker_enabled=True)] == ["a", "b"]


def test_hybrid_strategy_validates_inputs_and_fuses_ranks():
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetrievalStrategy(0)
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetrievalStrategy(True)
    strategy = HybridRetrievalStrategy(rrf_k=10)
    a = _chunk("a", score=0.9)
    b = _chunk("b", score=0.8)
    with pytest.raises(ComponentError, match="candidate sequences"):
        strategy.combine("dense")
    with pytest.raises(ComponentError, match="candidate sequences"):
        strategy.combine([a], "sparse")
    with pytest.raises(ComponentError, match="RetrievedChunk"):
        strategy.combine([a], ["bad"])
    with pytest.raises(ValueError, match="rrf_k"):
        strategy.combine([a], [b], rrf_k=0)
    with pytest.raises(ConfigurationError):
        strategy.combine([a], [b], top_k=0)
    with pytest.raises(ConfigurationError):
        strategy.combine([a], [b], candidate_k=0)

    fused = strategy.combine([a, b], [b], top_k=1, candidate_k=2)
    assert [item.chunk_id for item in fused] == ["b"]
    assert fused[0].score == pytest.approx(1 / 12 + 1 / 11)
    pool = strategy.combine([a, b], [b], top_k=1, candidate_k=2, reranker_enabled=True)
    assert [item.chunk_id for item in pool] == ["b", "a"]
    assert pool[0].score == pytest.approx(1 / 12 + 1 / 11)
    assert pool[1].score == pytest.approx(1 / 11)
    assert [item.chunk_id for item in strategy.combine([a, b], [b], candidate_k=1)] == ["b"]

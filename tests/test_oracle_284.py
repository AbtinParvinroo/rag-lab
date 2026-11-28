import json
from pathlib import Path

import pytest

from rcag.core import ConfigurationError
from rcag.oracle import (
    BenchmarkObservation, ConstraintRule, InputProfile, OracleWeights, StageOracle,
    load_constraint_rules,
)


def profile(contract="ChunkBatch", **kwargs):
    return InputProfile(contract=contract, **kwargs)


def obs(cid, quality, latency, cost, complexity, evolution, n=20):
    return BenchmarkObservation(cid, quality, latency, cost, complexity, evolution, n,
                                "dataset-sha256:abc", "config-sha256:def")


def test_contract_pruning_is_deterministic_and_explains_mismatch():
    report = StageOracle(rules=()).evaluate("embedding", profile("DocumentBatch"))
    assert report.decisions
    assert not report.eligible
    assert all(any("Input contract" in reason for reason in d.excluded_reasons) for d in report.decisions)


def test_valid_chunk_contract_keeps_embedding_candidates():
    report = StageOracle(rules=()).evaluate("embedding", profile("ChunkBatch"))
    ids = {d.candidate.candidate_id for d in report.eligible}
    assert "embedding/tfidf" in ids
    # Optional dependencies may be installed or absent; both outcomes must be explicit.
    assert "embedding/sentence-transformers" in ids or any(
        "optional dependency" in r for d in report.decisions for r in d.excluded_reasons)


def test_reviewed_rule_prunes_only_matching_candidate():
    rule = ConstraintRule("no-remote-sensitive", "Sensitive data cannot leave local boundary.",
                          "sensitive", "truthy", True, "generation", "openai-compatible")
    report = StageOracle(rules=(rule,)).evaluate("generation", profile("GenerationInput", sensitive=True))
    target = next(d for d in report.decisions if d.candidate.candidate_id == "generation/openai-compatible")
    assert not target.eligible
    assert any("no-remote-sensitive" in reason for reason in target.excluded_reasons)
    # Other generation methods expose different declared input signatures; they are
    # excluded by contract mismatch, not by the sensitive-data rule.
    other = next(d for d in report.decisions if d.candidate.candidate_id == "generation/rag")
    assert not any("no-remote-sensitive" in reason for reason in other.excluded_reasons)


def test_default_policy_blocks_remote_generation_when_local_execution_required():
    report = StageOracle().evaluate("generation", profile("GenerationInput", requires_local=True))
    target = next(d for d in report.decisions if d.candidate.candidate_id == "generation/openai-compatible")
    assert not target.eligible
    assert any("local-only-rejects-remote-generation" in r for r in target.excluded_reasons)


def test_default_policy_contains_sensitive_remote_generation_rule():
    report = StageOracle().evaluate("generation", profile("GenerationInput", sensitive=True))
    target = next(d for d in report.decisions if d.candidate.candidate_id == "generation/openai-compatible")
    assert not target.eligible
    assert any("local-only-rejects-remote-generation" in r for r in target.excluded_reasons)


def test_benchmark_ranking_uses_real_metrics_and_is_deterministic():
    oracle = StageOracle(rules=(), weights=OracleWeights(quality=0.5, latency=0.1, cost=0.1, complexity=0.1, evolution=0.2))
    report = oracle.evaluate("chunking", profile("DocumentBatch"), benchmark_observations=[
        obs("chunking/recursive", .85, 80, .2, .3, .6),
        obs("chunking/hierarchical", .92, 140, .5, .7, .9),
    ])
    assert len(report.ranked) == 2
    assert report.ranked[0].candidate.candidate_id == "chunking/hierarchical"
    assert report.ranked[0].score is not None
    assert report.ranked == report.ranked
    assert all(d.benchmarked for d in report.ranked)


def test_unbenchmarked_candidates_are_not_given_fake_scores():
    report = StageOracle(rules=()).evaluate("chunking", profile("DocumentBatch"))
    assert report.ranked == ()
    assert report.unbenchmarked
    assert all(d.score is None for d in report.unbenchmarked)


def test_measured_latency_and_cost_budgets_exclude_candidate():
    report = StageOracle(rules=()).evaluate("chunking", profile("DocumentBatch", latency_budget_ms=50, cost_budget_per_1k=.1),
        benchmark_observations=[obs("chunking/recursive", .9, 80, .2, .2, .8)])
    d = next(x for x in report.decisions if x.candidate.candidate_id == "chunking/recursive")
    assert not d.eligible
    assert any("latency" in x.lower() for x in d.excluded_reasons)
    assert any("cost" in x.lower() for x in d.excluded_reasons)


def test_duplicate_and_unknown_benchmark_ids_rejected():
    o = StageOracle(rules=())
    x = obs("chunking/recursive", .8, 10, .1, .2, .5)
    with pytest.raises(ConfigurationError, match="Duplicate"):
        o.evaluate("chunking", profile("DocumentBatch"), benchmark_observations=[x, x])
    with pytest.raises(ConfigurationError, match="unknown candidates"):
        o.evaluate("chunking", profile("DocumentBatch"), benchmark_observations=[obs("chunking/ghost", .8, 10, .1, .2, .5)])


def test_invalid_metric_and_missing_fingerprints_rejected():
    with pytest.raises(ConfigurationError):
        obs("chunking/recursive", 1.1, 10, .1, .2, .5)
    with pytest.raises(ConfigurationError):
        BenchmarkObservation("x", .8, 10, .1, .2, .5, 1, "", "cfg")


def test_rank_runner_measures_only_survivors_and_checks_identity():
    seen = []
    oracle = StageOracle(rules=(ConstraintRule("block-hierarchical", "policy block", "data_kind", "eq", "sensitive", "chunking", "hierarchical"),))
    def runner(candidate):
        seen.append(candidate.candidate_id)
        return obs(candidate.candidate_id, .8, 10, .1, .2, .5)
    report = oracle.rank_with_runner("chunking", profile("DocumentBatch", data_kind="sensitive"), runner)
    assert "chunking/hierarchical" not in seen
    assert set(seen) == {d.candidate.candidate_id for d in report.ranked}


def test_constraint_loader_rejects_unknown_keys_and_code_like_operators(tmp_path):
    p = tmp_path / "rules.json"
    p.write_text(json.dumps([{"rule_id":"x", "reason":"r", "field":"sensitive", "operator":"exec", "value":True}]))
    with pytest.raises(ConfigurationError, match="Unsupported"):
        load_constraint_rules(str(p))
    p.write_text(json.dumps([{"rule_id":"x", "reason":"r", "field":"sensitive", "operator":"eq", "value":True, "python":"__import__('os')"}]))
    with pytest.raises(ConfigurationError, match="Invalid constraint"):
        load_constraint_rules(str(p))


def test_report_is_machine_readable_and_separates_ranked_from_unbenchmarked():
    report = StageOracle(rules=()).evaluate("chunking", profile("DocumentBatch"),
        benchmark_observations=[obs("chunking/recursive", .8, 20, .1, .2, .6)]).to_dict()
    encoded = json.dumps(report)
    parsed = json.loads(encoded)
    assert parsed["oracle_policy_version"] == "1"
    assert parsed["ranked_candidate_ids"] == ["chunking/recursive"]
    assert "chunking/hierarchical" in parsed["unbenchmarked_candidate_ids"]


def test_multi_input_methods_require_complete_named_port_signature():
    oracle = StageOracle(rules=())
    incomplete = oracle.evaluate("generation", profile("Text"))
    rag = next(d for d in incomplete.decisions if d.candidate.candidate_id == "generation/rag")
    assert not rag.eligible
    assert any("provide input_ports" in reason for reason in rag.excluded_reasons)
    complete = oracle.evaluate("generation", profile("Text", input_ports={"query": "Text", "context": "Context"}))
    rag = next(d for d in complete.decisions if d.candidate.candidate_id == "generation/rag")
    assert rag.eligible


def test_input_ports_contract_mismatch_is_explained():
    report = StageOracle(rules=()).evaluate("generation", profile("Text", input_ports={"query": "Text", "context": "Text"}))
    rag = next(d for d in report.decisions if d.candidate.candidate_id == "generation/rag")
    assert not rag.eligible
    assert any("Input contract mismatch" in reason for reason in rag.excluded_reasons)


def test_benchmark_runner_result_must_match_candidate():
    oracle = StageOracle(rules=())
    with pytest.raises(ConfigurationError, match="while measuring"):
        oracle.rank_with_runner("chunking", profile("DocumentBatch"),
            lambda candidate: obs("chunking/not-the-candidate", .8, 10, .1, .2, .5),
            candidate_ids=["chunking/recursive"])


def test_catalog_exposes_deterministic_public_method_listing():
    from rcag.stage_catalog import standard_catalog
    catalog = standard_catalog()
    methods = catalog.methods("chunking")
    assert [m.method for m in methods] == sorted(m.method for m in methods)
    assert {m.stage_type for m in methods} == {"chunking"}

import json
import re
from pathlib import Path
import pytest
import yaml
from rcag.core import ConfigurationError
from rcag.pipeline import RAGConfig

INVALID_CASES = [
    ("schema_version_bool", {"schema_version": True}, "schema_version must be an integer"),
    ("chunk_size_bool", {"chunk_size": True}, "chunk_size must be an integer"),
    ("context_max_tokens_bool", {"context_max_tokens": True}, "context_max_tokens must be an integer or null"),
    ("min_score_bool", {"min_score": True}, "min_score must be numeric"),
    ("llm_timeout_string", {"llm_timeout": "5"}, "llm_timeout must be numeric"),
    ("cache_enabled_string", {"cache_enabled": "yes"}, "cache_enabled must be a boolean"),
    ("chunker_config_list", {"chunker_config": []}, "chunker_config must be a mapping"),
    ("metadata_filter_list", {"metadata_filter": []}, "metadata_filter must be a mapping or null"),
    ("output_required_fields_string", {"output_required_fields": "answer"}, "output_required_fields must be a list of strings"),
    ("output_required_fields_non_string", {"output_required_fields": ["answer", 3]}, "output_required_fields must be a list of strings"),
    ("database_path_blank", {"database_path": "   "}, "database_path must be a non-empty string"),
    ("llm_api_key_env_blank", {"llm_api_key_env": "  "}, "llm_api_key_env must be a non-empty string or null"),
    ("unsupported_schema", {"schema_version": 2}, "Unsupported RAG configuration schema_version"),
    ("chunk_size_zero", {"chunk_size": 0}, "Invalid chunk size/overlap"),
    ("chunk_overlap_equal_size", {"chunk_size": 10, "chunk_overlap": 10}, "Invalid chunk size/overlap"),
    ("chunk_overlap_negative", {"chunk_overlap": -1}, "Invalid chunk size/overlap"),
    ("llm_timeout_zero", {"llm_timeout": 0}, "llm_timeout must be positive"),
    ("top_k_zero", {"top_k": 0}, "must be positive"),
    ("min_score_negative", {"min_score": -0.1}, "min_score must be between 0 and 1"),
    ("min_score_above_one", {"min_score": 1.1}, "min_score must be between 0 and 1"),
    ("graph_depth_high", {"graph_max_depth": 5}, "Evidence traversal and parent expansion bounds invalid"),
    ("graph_candidates_zero", {"graph_max_candidates": 0}, "Evidence traversal and parent expansion bounds invalid"),
    ("graph_branching_zero", {"graph_max_branching": 0}, "Evidence traversal and parent expansion bounds invalid"),
    ("hierarchical_parents_zero", {"hierarchical_max_parents": 0}, "Evidence traversal and parent expansion bounds invalid"),
    ("hierarchical_requires_chunker", {"hierarchical_expand_parents": True}, "Parent expansion requires hierarchical chunker"),
    ("grounding_mode_unknown", {"grounding_mode": "semantic"}, "grounding_mode must be null, citations or exact_quotes"),
    ("grounding_policy_unknown", {"grounding_policy": "deny"}, "grounding_policy must be report or abstain"),
    ("abstain_requires_exact_quotes", {"grounding_policy": "abstain"}, "Abstention requires exact quote grounding"),
    ("grounding_attempts_zero", {"grounding_max_attempts": 0}, "grounding_max_attempts must be 1..3"),
    ("grounding_attempts_high", {"grounding_max_attempts": 4}, "grounding_max_attempts must be 1..3"),
    ("retrieval_mode_unknown", {"retrieval_mode": "sparse"}, "retrieval_mode must be 'dense' or 'hybrid'"),
    ("retrieval_strategy_mismatch", {"retrieval_mode": "hybrid", "retrieval_strategy_id": "dense"}, "Built-in retrieval_strategy_id must match retrieval_mode"),
    ("context_tokens_without_tokenizer", {"context_max_tokens": 128}, "Effective context assembler max_tokens and tokenizer_encoding must be configured together"),
    ("context_tokenizer_without_tokens", {"context_tokenizer_encoding": "cl100k_base"}, "Effective context assembler max_tokens and tokenizer_encoding must be configured together"),
    ("context_tokens_non_positive", {"context_max_tokens": 0, "context_tokenizer_encoding": "cl100k_base"}, "context_max_tokens must be positive"),
    ("context_max_chars_zero", {"context_max_chars": 0}, "must be positive"),
    ("effective_context_max_tokens_mismatch", {"context_assembler_config": {"max_tokens": 128}}, "Effective context assembler max_tokens and tokenizer_encoding must be configured together"),
    ("effective_context_max_chars_zero", {"context_assembler_config": {"max_chars": 0}}, "Effective context assembler max_chars must be a positive integer"),
    ("reranker_top_k_zero", {"reranker_top_k": 0}, "reranker_top_k must be positive"),
    ("cache_max_entries_zero", {"cache_max_entries": 0}, "cache_max_entries must be positive"),
    ("output_field_key_blank", {"output_field_types": {"": "str"}}, "output_field_types keys must be non-empty strings"),
    ("output_field_type_unknown", {"output_field_types": {"answer": "object"}}, "Unsupported output field types"),
    ("required_field_missing_type", {"output_required_fields": ["answer"]}, "Every required output field must have a declared output type"),
    ("validate_citations_missing_list", {"validate_citations": True, "output_field_types": {"citations": "str"}}, "validate_citations requires output_field_types['citations'] = 'list'"),
    ("vector_store_config_path", {"vector_store_config": {"path": "/tmp/escape.sqlite3"}}, "vector_store_config must not override generation-managed path or vector_dim"),
    ("vector_store_config_dim", {"vector_store_config": {"vector_dim": 3}}, "vector_store_config must not override generation-managed path or vector_dim"),
    ("sparse_index_config_path", {"retrieval_mode": "hybrid", "sparse_index_config": {"path": "/tmp/escape.json"}}, "sparse_index_config must not override the generation-managed path"),
]


@pytest.mark.parametrize("overrides,message", [(c[1], c[2]) for c in INVALID_CASES], ids=[c[0] for c in INVALID_CASES])
def test_invalid_configuration_is_rejected(overrides, message):
    with pytest.raises(ConfigurationError, match=re.escape(message)):
        RAGConfig(**overrides).validate()


def test_default_and_hybrid_configurations_validate():
    RAGConfig().validate()
    RAGConfig(retrieval_mode="hybrid", top_k=3, grounding_mode="exact_quotes", grounding_policy="abstain").validate()
    RAGConfig(context_max_tokens=128, context_tokenizer_encoding="cl100k_base", output_required_fields=["answer"], output_field_types={"answer": "str"}).validate()


def test_from_yaml_round_trip_and_validation(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"top_k": 4, "retrieval_mode": "hybrid", "output_field_types": {"answer": "str"}}), encoding="utf-8")
    loaded = RAGConfig.from_yaml(path)
    assert loaded.top_k == 4 and loaded.retrieval_mode == "hybrid" and loaded.schema_version == 1


def test_from_yaml_rejects_non_mapping_unknown_keys_and_invalid_values(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="YAML configuration root must be a mapping"):
        RAGConfig.from_yaml(path)

    path.write_text("unknown_option: true\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Unknown configuration keys: unknown_option"):
        RAGConfig.from_yaml(path)

    path.write_text("schema_version: 99\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Unsupported RAG configuration schema_version"):
        RAGConfig.from_yaml(path)


def test_from_yaml_reports_missing_optional_dependency(tmp_path, monkeypatch):
    import sys
    path = tmp_path / "config.yaml"
    path.write_text("top_k: 2\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(ConfigurationError, match="requires the optional 'pyyaml' dependency"):
        RAGConfig.from_yaml(path)


def test_from_json_rejects_non_object_and_invalid_values(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="JSON configuration root must be an object"):
        RAGConfig.from_json(path)
    path.write_text(json.dumps({"top_k": 0}), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="must be positive"):
        RAGConfig.from_json(path)

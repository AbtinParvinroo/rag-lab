import pytest
from rcag import GraphStage, StageGraph
from rcag.core import ConfigurationError


def test_graph_branches_merges_and_deterministic_plan():
    graph = StageGraph([
        GraphStage("source", lambda ctx: 2, output_contract="Number"),
        GraphStage("left", lambda ctx: ctx["dependencies"]["source"] + 3,
                   ("source",), {"source": "Number"}, "Number"),
        GraphStage("right", lambda ctx: ctx["dependencies"]["source"] * 4,
                   ("source",), {"source": "Number"}, "Number"),
        GraphStage("merge", lambda ctx: sum(ctx["dependencies"].values()),
                   ("left", "right"), {"left": "Number", "right": "Number"}, "Number"),
    ], max_workers=2)
    assert graph.plan()["stage_order"] == ["source", "left", "right", "merge"]
    result = graph.run()
    assert result.status == "succeeded"
    assert result.outputs["merge"] == 13


def test_graph_rejects_cycles_and_contract_mismatch():
    with pytest.raises(ConfigurationError, match="cycle"):
        StageGraph([GraphStage("a", lambda c: 1, ("b",)), GraphStage("b", lambda c: 2, ("a",))])
    with pytest.raises(ConfigurationError, match="Contract mismatch"):
        StageGraph([GraphStage("a", lambda c: 1, output_contract="Text"),
                    GraphStage("b", lambda c: 2, ("a",), {"a": "Number"})])


def test_graph_failure_blocks_dependents_but_reports_failure():
    graph = StageGraph([GraphStage("bad", lambda c: 1 / 0),
                        GraphStage("after", lambda c: 1, ("bad",))])
    result = graph.run()
    assert result.status == "failed"
    assert "bad" in result.errors
    assert "after" in result.errors

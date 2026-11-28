import json
import pytest
from rcag.evaluation_suite import evaluate_evidence, run_dataset_evaluation, compare_experiments, write_evaluation
from rcag.core import RetrievedChunk, ConfigurationError

def test_evidence_provenance_and_reference_are_heuristics():
    chunk = RetrievedChunk('c1','d1','Mars has two moons',.9,'mars.txt')
    score = evaluate_evidence('Mars has moons', ['c1','missing','c1'], [chunk], reference_answer='Mars has two moons')
    assert score['citation_membership_rate'] == .5
    assert score['provenance_valid_rate'] == 1
    assert score['unknown_citations'] == ['missing']
    assert 0 < score['reference_token_recall'] < 1
    assert evaluate_evidence('x', [], [chunk])['citation_membership_rate'] is None

def test_dataset_reproducible_comparison_and_written_reports(tmp_path):
    data = {'schema_version':1,'version':'tiny-1', 'cases':[{'id':'one','query':'mars','relevant_ids':['c1']}]}
    def baseline(q): return ['bad','c1']
    a = run_dataset_evaluation(baseline, data, top_k=2, experiment_id='baseline')
    b = run_dataset_evaluation(lambda q: ['c1'], data, top_k=2, experiment_id='candidate')
    assert a['dataset_fingerprint'] == b['dataset_fingerprint']
    assert a['summary']['precision_at_k'] == b['summary']['precision_at_k'] == .5
    assert b['summary']['reciprocal_rank'] > a['summary']['reciprocal_rank']
    delta = compare_experiments(a,b)
    assert delta['changes']['reciprocal_rank']['delta'] == .5
    outputs = write_evaluation(b, tmp_path)
    assert all(p.exists() for p in outputs)
    assert json.loads(outputs[0].read_text())['dataset_version'] == 'tiny-1'
    with pytest.raises(ConfigurationError):
        compare_experiments(a, {**b, 'dataset_fingerprint': 'other'})

"""Regression cases for 2.8: observed fail_fast, real DAG, safe Agent failures."""
import threading
import time
import pytest
from rcag import GraphStage, StageGraph
from rcag.core import ConfigurationError, RetryableComponentError
from rcag.compiler import compile_definition
from rcag.compiler.dag_v2 import GraphCompiledDefinition
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.agent import AgentAction, BoundedAgent
from rcag.tools import ToolExecutor, ToolSpec
from rcag.evidence import EvidenceIndex, build_evidence
from rcag.core import Chunk


def _fails(_):
    raise ValueError('deliberate failure')


@pytest.mark.parametrize('fail_fast,expected', [(True, False), (False, True)])
def test_independent_branch_policy(fail_fast, expected):
    called = []
    def good(_):
        called.append('good')
        return 'ok'
    graph = StageGraph([GraphStage('a_bad', _fails), GraphStage('b_good', good)],
                       max_workers=1, fail_fast=fail_fast)
    result = graph.run()
    assert result.status == 'failed'
    assert ('b_good' in result.outputs) is expected
    assert (called == ['good']) is expected
    assert result.diagnostics['b_good']['state'] == ('succeeded' if expected else 'skipped')
    assert isinstance(result.causes['a_bad'], ValueError)
    assert 'a_bad' in result.errors['a_bad']
    assert graph.plan()['fail_fast'] == fail_fast


def test_non_fail_fast_blocks_descendants_but_runs_independent_branch():
    stages = [GraphStage('a_bad', _fails),
              GraphStage('b_blocked', lambda _: pytest.fail('must not run'), ('a_bad',)),
              GraphStage('c_blocked', lambda _: pytest.fail('must not run'), ('b_blocked',)),
              GraphStage('d_other', lambda _: 42)]
    result = StageGraph(stages, fail_fast=False).run()
    assert result.status == 'failed'
    assert result.outputs == {'d_other': 42}
    assert result.diagnostics['b_blocked']['blocked_by'] == ['a_bad']
    assert result.diagnostics['c_blocked']['blocked_by'] == ['b_blocked']
    assert all(result.diagnostics[s]['state'] == 'blocked' for s in ('b_blocked', 'c_blocked'))


def test_fail_fast_drains_already_running_jobs_and_releases_resources():
    running_started = threading.Event()
    cleaned = []
    def failing(_):
        assert running_started.wait(timeout=2)
        raise RuntimeError('boom')
    def running(_):
        running_started.set()
        try:
            time.sleep(.06)
            return 'finished'
        finally:
            cleaned.append('yes')
    for mode in (True, False):
        cleaned.clear()
        stages = [GraphStage('a_failing', failing), GraphStage('b_running', running),
                  GraphStage('c_pending', lambda _: 9)]
        result = StageGraph(stages, max_workers=2, fail_fast=mode).run()
        assert result.status == 'failed'
        assert result.outputs['b_running'] == 'finished'
        assert cleaned == ['yes']
        assert ('c_pending' in result.outputs) is (not mode)
        assert result.diagnostics['c_pending']['state'] == ('skipped' if mode else 'succeeded')


def test_optional_failure_blocks_required_dependent_and_triggers_failfast():
    graph = StageGraph([GraphStage('a_optional', _fails, optional=True),
                        GraphStage('b_needs_a', lambda _: 5, ('a_optional',)),
                        GraphStage('c_independent', lambda _: 6)], fail_fast=True)
    result = graph.run()
    assert result.status == 'failed'
    assert result.diagnostics['b_needs_a']['state'] == 'blocked'
    assert result.diagnostics['c_independent']['state'] == 'skipped'


def test_cancel_during_retry_backoff_prevents_additional_attempts():
    cancelled = threading.Event()
    attempts = []
    def failing(_):
        attempts.append(1)
        cancelled.set()
        raise RetryableComponentError('transient')
    result = StageGraph([GraphStage('flaky', failing, max_attempts=4, backoff_seconds=.5)]).run(cancel_event=cancelled)
    assert result.status == 'cancelled'
    assert len(attempts) == 1
    assert result.diagnostics['flaky']['state'] == 'cancelled'


YAML = '''schema_version: "2"
pipeline: {id: fast_demo, config: {max_workers: 1, fail_fast: FLAG}}
stages:
- {id: a_missing, type: input, method: external, config: {key: absent}}
- {id: b_literal, type: literal, method: value, config: {value: preserved}}
outputs: [{from: b_literal.value, name: answer}]
'''

@pytest.mark.parametrize('flag,expected', [('true', False), ('false', True)])
def test_fail_fast_yaml_compiler_runtime(flag, expected):
    definition = compile_definition(YAML.replace('FLAG', flag), from_text=True)
    assert definition.execution_plan['pipeline']['config']['fail_fast'] is (flag == 'true')
    result = GraphRuntime(definition).run({})
    assert result.status == 'failed'
    assert ('answer' in result.outputs) is expected
    assert (result.diagnostics['stages']['b_literal']['state'] == 'succeeded') is expected
    assert result.diagnostics['fail_fast'] is (flag == 'true')
    assert 'a_missing' in result.diagnostics['failed_stages']


def test_compiled_definition_rejects_forged_schema_version():
    definition = compile_definition(YAML.replace('FLAG', 'false'), from_text=True)
    payload = definition.to_dict()
    payload['schema_version'] = 999
    with pytest.raises(ConfigurationError, match='schema_version'):
        GraphCompiledDefinition.from_dict(payload)


def test_agent_failure_is_stage_failure_and_does_not_publish_invalid_output():
    yaml = '''schema_version: "2"
pipeline: {id: agent_fail}
stages:
- {id: task, type: input, method: external, config: {key: task}}
- {id: agent, type: agent, method: bounded-tools}
connections: [{from: task.value, to: agent.task}]
outputs: [{from: agent.result, name: result}]
'''
    with ToolExecutor() as executor:
        executor.register(ToolSpec('identity', lambda n: n, {'n': int}, 'allow'))
        denied = BoundedAgent(lambda *_: AgentAction('tool', 'identity', {'n':1}), executor)
        result = GraphRuntime(compile_definition(yaml, from_text=True), agent=denied).run({'task': 'help'})
        assert result.status == 'failed'
        assert not result.outputs
        assert 'Agent status failed' in result.diagnostics['errors']['agent']
        assert result.diagnostics['stages']['agent']['state'] == 'failed'


def test_graph_search_limits_are_validated_for_direct_callers():
    chunk = Chunk('1', 'doc1', 'Alpha | loves | Beta', 0, 20, {'source': 'test'})
    evidence = EvidenceIndex(build_evidence([chunk], graph_enabled=True))
    for bad in ({'depth': 0}, {'depth': -1}, {'branching': 0}, {'max_candidates': -1}, {'max_candidates': True}):
        with pytest.raises(ConfigurationError, match='graph_search'):
            evidence.graph_search('Alpha', **bad)


def test_agent_planner_overrunning_deadline_cannot_succeed():
    with ToolExecutor() as tools:
        def slow_planner(*_):
            time.sleep(.025)
            return AgentAction('finish', answer='late')
        agent = BoundedAgent(slow_planner, tools, deadline_seconds=.005)
        result = agent.run('task')
        assert result.status == 'timed_out' and result.answer is None
        cancelled = threading.Event()
        def planner_that_cancels(*_):
            cancelled.set()
            return AgentAction('finish', answer='must not return success')
        result = BoundedAgent(planner_that_cancels, tools).run('task', cancel_event=cancelled)
        assert result.status == 'cancelled' and result.answer is None


def test_graph_runtime_original_error_cause_is_preserved_in_process():
    definition = compile_definition(YAML.replace('FLAG', 'true'), from_text=True)
    result = GraphRuntime(definition).run({})
    assert isinstance(result.causes['a_missing'], ConfigurationError)
    assert 'a_missing' in str(result.causes['a_missing'])


def test_graph_hierarchy_and_generation_share_live_rag_pipeline(tmp_path):
    from rcag import RAGConfig, RAGPipeline
    kb = tmp_path/'kb'; kb.mkdir()
    (kb/'facts.txt').write_text(('Alpha | owns | Widget\n' +
        'Alpha Widget helps engineers verify this evidence.\n') * 12)
    class LocalGenerator:
        def generate(self, question, context):
            return context[:220]
    config = RAGConfig(database_path=str(tmp_path/'index.sqlite3'), embedder_path=str(tmp_path/'tfidf.json'),
                       chunker_id='hierarchical',
                       chunker_config={'parent_chunk_size':220,'child_chunk_size':70,'overlap':8},
                       retrieval_mode='hybrid', graph_enabled=True, graph_max_depth=1,
                       hierarchical_expand_parents=True, hierarchical_max_parents=2)
    definition = compile_definition('''schema_version: '2'
pipeline: {id: graph_hierarchy}
stages:
- {id: q, type: input, method: external, config: {key: q}}
- {id: retrieval, type: retrieval, method: rag}
- {id: context, type: context_assembly, method: rag}
- {id: gen, type: generation, method: rag}
connections:
- {from: q.value, to: retrieval.query}
- {from: retrieval.evidence, to: context.evidence}
- {from: q.value, to: gen.query}
- {from: context.context, to: gen.context}
outputs: [{from: gen.answer, name: answer}, {from: retrieval.evidence, name: evidence}]
''', from_text=True)
    with RAGPipeline(config, generator=LocalGenerator()) as rag:
        rag.index(kb)
        direct = rag.retrieve('Alpha Widget')
        assert any(x.metadata.get('node_type') == 'child' for x in direct)
        assert len({x.chunk_id for x in direct}) == len(direct)
        result = GraphRuntime(definition, rag=rag).run({'q':'Alpha Widget'})
        assert result.status == 'succeeded'
        assert 'Alpha' in result.outputs['answer']
        assert any(x.source.endswith('facts.txt') for x in result.outputs['evidence'])
        assert {x.chunk_id for x in result.outputs['evidence']} == {x.chunk_id for x in direct}
    with RAGPipeline(config, generator=LocalGenerator()) as restored:
        restored.load_index()
        assert {x.chunk_id for x in restored.retrieve('Alpha Widget')} == {x.chunk_id for x in direct}


def test_reproducible_evaluation_and_provenance_checks(tmp_path):
    from rcag.evaluation_suite import run_dataset_evaluation, compare_experiments, write_evaluation, evaluate_evidence
    from rcag.core import RetrievedChunk
    evidence = [RetrievedChunk('a', 'doc', 'planet Mars has moons', .8, 'knowledge.txt', {})]
    data = {'schema_version':1, 'version':'unit-280', 'cases':[
        {'id':'case', 'query':'Mars moons', 'relevant_ids':['a']}]}
    def retrieve(query):
        assert query == 'Mars moons'
        return evidence
    report = run_dataset_evaluation(retrieve, data, top_k=1, experiment_id='baseline')
    followup = run_dataset_evaluation(retrieve, data, top_k=1, experiment_id='candidate')
    assert report['dataset_fingerprint'] == followup['dataset_fingerprint']
    assert report['summary']['recall_at_k'] == 1.0
    assert compare_experiments(report, followup)['changes']['recall_at_k']['delta'] == 0.0
    valid = evaluate_evidence('Mars moons', ['a','unknown'], evidence, reference_answer='Mars moons')
    assert valid['citation_membership_rate'] == .5
    assert valid['unknown_citations'] == ['unknown']
    paths = write_evaluation(report, tmp_path/'reports')
    assert all(p.is_file() for p in paths)


def test_compiled_artifact_zip_keeps_dotted_directory_name(tmp_path):
    import zipfile
    from rcag.compiler import compile_pipeline
    target = tmp_path/'rcag_2.8.0.compiled'
    compiled = compile_pipeline('''schema_version: '2'
pipeline: {id: dotted}
stages: [{id: literal, type: literal, method: value, config: {value: hello}}]
outputs: [{from: literal.value, name: result}]
''', target, from_text=True)
    assert compiled['artifact_zip'] == str(target) + '.zip'
    with zipfile.ZipFile(compiled['artifact_zip']) as z:
        assert z.testzip() is None
        assert 'graph_plan.json' in z.namelist()
    from rcag.runtime.pipeline_runner import PipelineRunner
    assert PipelineRunner(target).run().outputs == {'result':'hello'}

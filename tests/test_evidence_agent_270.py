from pathlib import Path
import json
import threading
import time
import pytest
from rcag import RAGPipeline, RAGConfig, Document
from rcag.evidence import EvidenceIndex, build_evidence
from rcag.core import Chunk, ConfigurationError
from rcag.agent import AgentAction, BoundedAgent
from rcag.tools import ToolExecutor, ToolSpec
from rcag.compiler import compile_definition
from rcag.runtime.graph_runtime import GraphRuntime

class FakeModel:
    def generate(self, q, ctx):
        return ctx[:500]

def test_graph_retrieval_index_reload_provenance(tmp_path):
    knowledge = tmp_path / 'docs'; knowledge.mkdir()
    (knowledge / 'facts.txt').write_text('Acme | manufactures | Widget\nWidget | located-in | Paris\n')
    config = RAGConfig(database_path=str(tmp_path / 'idx.sqlite3'), embedder_path=str(tmp_path / 'embed.json'),
                       graph_enabled=True, graph_max_depth=2)
    with RAGPipeline(config, generator=FakeModel()) as p:
        p.index(knowledge)
        got = p.retrieve('Acme')
        assert any(x.metadata.get('evidence_type') == 'explicit_graph_relation' for x in got)
        assert any(x.source.endswith('facts.txt') for x in got)
        first = [(x.chunk_id, x.doc_id) for x in got]
    with RAGPipeline(config, generator=FakeModel()) as p:
        p.load_index()
        again = p.retrieve('Acme')
        assert [(x.chunk_id, x.doc_id) for x in again] == first
        assert p.invoke('Acme').sources

def test_graph_relevance_limits_and_empty():
    cs = [Chunk('1','d1','Alpha | owns | Beta',0,19,{'source':'a'}),
          Chunk('2','d2','Beta | serves | Gamma',0,21,{'source':'b'})]
    index = EvidenceIndex(build_evidence(cs, graph_enabled=True))
    assert index.graph_search('Unrelated') == []
    assert {x.chunk_id for x in index.graph_search('Alpha', depth=1)} == {'1'}
    assert {x.chunk_id for x in index.graph_search('Alpha', depth=2)} == {'1','2'}
    assert len(index.graph_search('Alpha', depth=2, max_candidates=1)) == 1
    assert index.merge(index.graph_search('Alpha'), index.graph_search('Alpha'), top_k=5)[0].chunk_id == '1'
    restored = EvidenceIndex(json.loads(json.dumps(build_evidence(cs, graph_enabled=True))))
    assert restored.graph.to_dict() == index.graph.to_dict()

def test_graph_multiple_provenance_dedup():
    cs = [Chunk('1','d1','Alpha | owns | Beta',0,19,{'source':'a'}),
          Chunk('2','d2','Alpha | owns | Beta',0,19,{'source':'b'})]
    index = EvidenceIndex(build_evidence(cs, graph_enabled=True))
    assert len(index.graph._edges) == 1
    assert {x.chunk_id for x in index.graph_search('Alpha')} == {'1','2'}

def test_hierarchical_parent_expansion_persists(tmp_path):
    kb = tmp_path / 'docs'; kb.mkdir()
    (kb / 'info.txt').write_text('Avalanche effects change the fragile alpine ecosystem. ' * 25)
    config = RAGConfig(database_path=str(tmp_path / 'idx.sqlite3'), embedder_path=str(tmp_path / 'tfidf.json'),
                       chunker_id='hierarchical', chunker_config={'parent_chunk_size': 360, 'child_chunk_size': 85, 'overlap': 8},
                       hierarchical_expand_parents=True, hierarchical_max_parents=1)
    with RAGPipeline(config, generator=FakeModel()) as p:
        p.index(kb)
        found = p.retrieve('fragile alpine ecosystem')
        assert sum(c.metadata.get('evidence_type') == 'parent_context' for c in found) <= 1
        assert len({c.chunk_id for c in found}) == len(found)
        assert any(c.metadata.get('node_type') == 'child' for c in found)
    with RAGPipeline(config, generator=FakeModel()) as p:
        p.load_index()
        assert p.retrieve('fragile alpine ecosystem')

def test_agent_success_denial_failure_limits_and_cancellation():
    def planner(task, observations):
        return AgentAction('finish', answer=str(observations[-1].value)) if observations else AgentAction('tool','double',{'n':3})
    with ToolExecutor(max_iterations=10) as executor:
        executor.register(ToolSpec('double', lambda n: n*2, {'n':int}, 'math'))
        agent = BoundedAgent(planner, executor, permissions={'math'})
        result = agent.run('multiply')
        assert result.status == 'succeeded' and result.answer == '6'
        denied = BoundedAgent(planner, executor).run('multiply')
        assert denied.status == 'failed' and denied.observations[0].status == 'failed'
        malformed = BoundedAgent(lambda *_: AgentAction('tool','double',{'n':'bad'}), executor, permissions={'math'}).run('multiply')
        assert malformed.status == 'failed'
        limited = BoundedAgent(lambda *_: AgentAction('tool','double',{'n':3}), executor,
                               permissions={'math'}, max_steps=2).run('multiply')
        assert limited.status == 'step_limit' and limited.steps == 2
        cancelled = threading.Event(); cancelled.set()
        assert agent.run('multiply', cancel_event=cancelled).status == 'cancelled'
        def slow_planner(task, observations):
            time.sleep(0.05)
            return AgentAction('finish', answer='too late')
        timed_out = BoundedAgent(slow_planner, executor, permissions={'math'}, deadline_seconds=0.01).run('multiply')
        assert timed_out.status == 'timed_out'

def test_agent_via_compiled_graph():
    yaml = '''schema_version: "2"
pipeline: {id: agent_test}
stages:
- {id: task, type: input, method: external, config: {key: task}}
- {id: agent, type: agent, method: bounded-tools}
connections: [{from: task.value, to: agent.task}]
outputs: [{from: agent.result, name: result}]
'''
    with ToolExecutor() as executor:
        agent = BoundedAgent(lambda *_: AgentAction('finish', answer='safe result'), executor)
        result = GraphRuntime(compile_definition(yaml, from_text=True), agent=agent).run({'task':'hello'})
        assert result.status == 'succeeded' and result.outputs['result'].answer == 'safe result'

def test_rag_retrieval_and_generation_in_compiled_dag(tmp_path):
    kb = tmp_path / 'kb'; kb.mkdir()
    (kb / 'evidence.txt').write_text('Phobos is a moon of Mars.')
    config = RAGConfig(database_path=str(tmp_path/'base.sqlite3'), embedder_path=str(tmp_path/'tfidf.json'))
    text = '''schema_version: "2"
pipeline: {id: rag_graph}
stages:
- {id: q, type: input, method: external, config: {key: question}}
- {id: retrieve, type: retrieval, method: rag}
- {id: context, type: context_assembly, method: rag}
- {id: generate, type: generation, method: rag}
connections:
- {from: q.value, to: retrieve.query}
- {from: retrieve.evidence, to: context.evidence}
- {from: q.value, to: generate.query}
- {from: context.context, to: generate.context}
outputs: [{from: generate.answer, name: answer}]
'''
    with RAGPipeline(config, generator=FakeModel()) as rag:
        rag.index(kb)
        result = GraphRuntime(compile_definition(text, from_text=True), rag=rag).run({'question':'Phobos moon Mars'})
        assert result.status == 'succeeded'
        assert 'Phobos' in result.outputs['answer']
        bad = GraphRuntime(compile_definition(text, from_text=True)).run({'question':'Phobos'})
        assert bad.status == 'failed'
        assert 'retrieve' in bad.diagnostics['errors']

def test_evidence_integrity_and_configuration_are_enforced(tmp_path):
    kb = tmp_path / 'kb'; kb.mkdir(); (kb/'x.txt').write_text('Alpha | knows | Beta')
    conf = RAGConfig(database_path=str(tmp_path/'idx.sqlite3'), embedder_path=str(tmp_path/'tfidf.json'), graph_enabled=True)
    with RAGPipeline(conf, generator=FakeModel()) as p:
        p.index(kb)
    manifest = json.loads((tmp_path/'idx.sqlite3.manifest.json').read_text())
    bad_conf = RAGConfig(database_path=conf.database_path, embedder_path=conf.embedder_path)
    with RAGPipeline(bad_conf, generator=FakeModel()) as p:
        with pytest.raises(ConfigurationError, match='graph extraction mode'):
            p.load_index()
    Path(manifest['evidence_path']).write_text('{"schema_version":1}')
    with RAGPipeline(conf, generator=FakeModel()) as p:
        with pytest.raises(ConfigurationError, match='SHA-256'):
            p.load_index()

def test_hierarchy_rejects_malformed_parent_and_graph_bounds():
    from rcag.knowledge_graph import KnowledgeGraph
    with pytest.raises(ConfigurationError, match='missing parent'):
        EvidenceIndex({'schema_version':1, 'chunks':[{'chunk_id':'c','doc_id':'d','text':'text',
            'start_offset':0,'end_offset':4,'metadata':{'parent_chunk_id':'nope'}}],
            'graph': KnowledgeGraph().to_dict()})
    graph = KnowledgeGraph()
    nodes = [graph.add_node('Entity'+str(i)) for i in range(25)]
    for node in nodes[1:]:
        graph.add_edge(nodes[0].node_id, node.node_id, 'connects', provenance=['c'])
    assert len(graph.traverse([nodes[0].node_id],max_depth=1,max_branching=25,max_paths=3)) <= 3

"""2.8.1 design regression: real injection, schema enforcement, logger and source export."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile
import pytest
from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.stage_catalog import StageCatalog, StageMethod, standard_catalog
from rcag.contracts.dynamic import PortContract
from rcag.core import ComponentError, ConfigurationError, RetrievedChunk
from rcag.observability import ExecutionLogger
from rcag.source_export import export_source


def graph(stages, connections, outputs, config=None):
    return {"schema_version": "2", "pipeline": {"id": "architecture281", "config": config or {}},
            "stages": stages, "connections": [{"from": x, "to": y} for x,y in connections],
            "outputs": [{"from": x, "name": y} for x,y in outputs]}


def literal(sid, value):
    return {"id": sid, "type": "literal", "method": "value", "config": {"value":value}}


def run_graph(definition, **runtime_kwargs):
    return GraphRuntime(compile_graph_definition(definition, stage_catalog=runtime_kwargs.get('stage_catalog')),
                        **runtime_kwargs).run()


def test_registered_processor_replaces_logic_without_core_edit():
    catalog = standard_catalog()
    catalog.register(StageMethod('transform', 'customer-uppercase', {'text': PortContract('Text')},
                  {'value': PortContract('Text')}, processor=lambda ports, config, ctx: {'value': ports['text'].upper()}, safe_concurrent=True))
    spec = graph([literal('inputdata', 'abc'), {'id':'custom', 'type':'transform', 'method':'customer-uppercase'}],
                 [('inputdata.value','custom.text')], [('custom.value','result')])
    compiled = compile_graph_definition(spec, stage_catalog=catalog)
    result = GraphRuntime(compiled, stage_catalog=catalog).run()
    assert (result.status, result.outputs['result']) == ('succeeded', 'ABC')
    with pytest.raises(ConfigurationError, match='unsupported|Unsupported'):
        compile_graph_definition(spec)
    with pytest.raises(ConfigurationError, match='Unsupported'):
        GraphRuntime(compiled)


def test_dynamic_json_schema_with_merge_and_custom_fields():
    schema = {'type':'object', 'properties':{'tenant':{'type':'string'}}, 'required':['tenant'], 'additionalProperties':True}
    spec = graph([
        {'id':'left', 'type':'input','method':'json','config':{'key':'one'},'schemas':{'outputs':{'value':schema}}},
        {'id':'right','type':'input','method':'json','config':{'key':'two'}},
        {'id':'merged','type':'merge','method':'json-objects','schemas':{'inputs':{'left':schema}}},
    ], [('left.value','merged.left'),('right.value','merged.right')], [('merged.value','data')])
    compiled = compile_graph_definition(spec)
    out=GraphRuntime(compiled).run({'one':{'tenant':'acme','foo':1},'two':{'bar':True}})
    assert out.status == 'succeeded'
    assert out.outputs['data'] == {'tenant':'acme','foo':1,'bar':True}
    bad=GraphRuntime(compiled).run({'one':{'tenant':4},'two':{'bar':True}})
    assert bad.status == 'failed' and 'left' in bad.diagnostics['failed_stages']
    assert 'merged' in bad.diagnostics['skipped_stages']


def test_contract_does_not_implicitly_cast_json_to_text():
    spec = graph([{'id':'object','type':'input','method':'json','config':{'key':'x'}},
                  {'id':'norm','type':'transform','method':'normalize'}],
                 [('object.value','norm.text')], [('norm.value','out')])
    with pytest.raises(ConfigurationError, match='incompatible'):
        compile_graph_definition(spec)


@pytest.mark.parametrize('bad', [
    {'type':'object', 'properties':{'id':{'type':'string'}}, 'required':['missing']},
    {'type':'object', 'properties':{}, 'pattern':'foo'},
    {'type':'array'},
])
def test_invalid_schema_rejected_early(bad):
    spec=graph([{'id':'i','type':'input','method':'json','config':{'key':'d'}, 'schemas':{'outputs':{'value':bad}}}], [], [('i.value','out')])
    with pytest.raises(ConfigurationError):
        compile_graph_definition(spec)


def test_custom_method_output_violation_causes_pipeline_failure():
    catalog = standard_catalog()
    catalog.register(StageMethod('customer','wrong',{}, {'value':PortContract('Text')}, processor=lambda p,c,x: {'value':123}, safe_concurrent=True))
    spec=graph([{'id':'wrong','type':'customer','method':'wrong'}], [], [('wrong.value','out')])
    result=run_graph(spec, stage_catalog=catalog)
    assert result.status=='failed'
    assert 'expected Text' in result.diagnostics['errors']['wrong']
    assert isinstance(result.causes['wrong'], ComponentError)


def test_new_prompt_verification_evolution_stages_in_real_graph():
    from rcag.core import RetrievedChunk
    # Trusted adapter exposes real evidence, not an empty placeholder.
    catalog=standard_catalog()
    chunk=RetrievedChunk('c01','doc', 'The warranty is two years.',1.0,'contract.txt')
    catalog.register(StageMethod('test','evidence',{}, {'chunks':PortContract('Evidence')},
                       processor=lambda p,c,x:{'chunks':[chunk]}, safe_concurrent=True))
    data=graph([literal('query','warranty'),literal('answer','Two years [cite:c01]'),
       {'id':'evidence','type':'test','method':'evidence'},
       {'id':'assemble','type':'verification','method':'citation-membership'},
       {'id':'evolve','type':'evolution','method':'abstain-on-uncited'}],
       [('answer.value','assemble.answer'),('evidence.chunks','assemble.evidence'),
        ('answer.value','evolve.answer'),('assemble.assessment','evolve.assessment')],
       [('evolve.answer','final'),('assemble.assessment','assessment')])
    result=run_graph(data, stage_catalog=catalog)
    assert result.status=='succeeded'
    assert result.outputs['final']=='Two years [cite:c01]'
    assert result.outputs['assessment']['semantic_entailment_verified'] is False
    assert result.outputs['assessment']['status']=='supported_reference_ids'


def test_verification_is_not_an_entailment_claim_and_abstains():
    catalog=standard_catalog()
    catalog.register(StageMethod('test','empty',{}, {'chunks':PortContract('Evidence')},
                       processor=lambda p,c,x:{'chunks':[]}, safe_concurrent=True))
    spec=graph([literal('a','Invented [cite:unknown]'),{'id':'e','type':'test','method':'empty'},
       {'id':'v','type':'verification','method':'citation-membership'},
       {'id':'r','type':'evolution','method':'abstain-on-uncited','config':{'message':'Cannot verify'}}],
       [('a.value','v.answer'),('e.chunks','v.evidence'),('a.value','r.answer'),('v.assessment','r.assessment')],
       [('r.answer','final'),('v.assessment','diagnostic')])
    outcome=run_graph(spec, stage_catalog=catalog)
    assert outcome.status=='succeeded'
    assert outcome.outputs['final']=='Cannot verify'
    assert outcome.outputs['diagnostic']['unknown_ids']==['unknown']


def test_logging_traces_failures_without_leaking_input(tmp_path):
    output=tmp_path/'events.jsonl'
    logger=ExecutionLogger(output)
    plan=graph([{'id':'private','type':'input','method':'external','config':{'key':'secret'}},
                {'id':'never','type':'transform','method':'normalize'}],
                [('private.value','never.text')],[('never.value','result')])
    outcome=GraphRuntime(compile_graph_definition(plan),logger=logger,user_id='tenant-alias').run()
    assert outcome.status=='failed'
    events=[json.loads(v) for v in output.read_text().splitlines()]
    assert len(events)>=3
    assert set(e['stage_id'] for e in events)=={'private','never'}
    assert {e['state'] for e in events if e['event']=='stage_finished'}=={'failed','blocked'}
    assert all(e['user_id']=='tenant-alias' for e in events)
    assert 'secret' not in output.read_text()
    assert 'trace_id' in events[0]


def test_logger_does_not_swallow_sink_failure():
    def error(_):
        raise OSError('unavailable audit sink')
    logger=ExecutionLogger(sink=error)
    spec=graph([literal('x','hello')],[],[('x.value','result')])
    with pytest.raises(OSError, match='unavailable audit sink'):
        GraphRuntime(compile_graph_definition(spec),logger=logger).run()


def test_source_export_only_code_schema_and_real_methods(tmp_path):
    archive=tmp_path/'export.zip'
    description=export_source(['recursive','tfidf','lexical'],archive)
    with ZipFile(archive) as zipfile:
        assert {'pyproject.toml','README.md','requirements.txt','export_manifest.json'}.issubset(zipfile.namelist())
        assert all(x.endswith(('.py','.json','.md','.txt','.toml','.yaml')) or x in {
            'Dockerfile','.dockerignore','.gitignore','.env.example','.env.production.example'
        } for x in zipfile.namelist())
        assert {'Dockerfile','.dockerignore','.gitignore','.env.example','.env.production.example','compose.yaml'}.issubset(zipfile.namelist())
        assert 'deploy/k8s/deployment.yaml' in zipfile.namelist()
        assert 'deploy/k8s/service.yaml' in zipfile.namelist()
        assert 'deploy/k8s/kustomization.yaml' in zipfile.namelist()
        assert 'rcag/chunking.py' in zipfile.namelist()
        assert 'rcag/observability.py' in zipfile.namelist()
        assert 'schemas/stages/chunking.json' in zipfile.namelist()
        assert 'schemas/monitoring_policy.json' in zipfile.namelist()
        assert 'Dockerfile' in zipfile.namelist()
        zipfile.extractall(tmp_path/'outside')
    code='''from wiring import create_method
from rcag.core import Document
chunks=create_method("recursive",chunk_size=12,overlap=2).chunk(Document("d","hello world thank you","source"))
assert chunks and chunks[0].doc_id=="d"
e=create_method("tfidf").fit(["one two","one three"])
assert len(e.embed("one"))==3
'''
    env={**os.environ,'PYTHONPATH':str(tmp_path/'outside')}
    proc=subprocess.run([sys.executable,'-c',code],cwd=tmp_path/'outside',env=env,capture_output=True,text=True,timeout=15)
    assert proc.returncode==0,proc.stderr


def test_classic_source_export_ships_runnable_contract_tests(tmp_path):
    import zipfile as zip_module
    archive = tmp_path / 'classic-source.zip'
    export_source(['recursive', 'tfidf', 'lexical'], archive)
    with ZipFile(archive) as zipfile:
        assert 'tests/test_export_contracts.py' in zipfile.namelist()
        zipfile.extractall(tmp_path / 'classic')
    source = tmp_path / 'classic'
    completed = subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=source,
        env={**os.environ, 'PYTHONPATH': str(source)}, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    wheel_dir = tmp_path / 'wheel'
    built = subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '--no-build-isolation',
                            str(source), '-w', str(wheel_dir)], capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stdout + built.stderr
    wheels = list(wheel_dir.glob('*.whl'))
    assert len(wheels) == 1
    with zip_module.ZipFile(wheels[0]) as wheel:
        assert 'wiring.py' in wheel.namelist()


def test_safe_concurrency_marking_prevents_unsynchronized_processors():
    catalog=standard_catalog()
    catalog.register(StageMethod('customer','stateful',{}, {'out':PortContract('Text')},
                                    processor=lambda p,c,x:{'out':'X'}, safe_concurrent=False))
    p=graph([{'id':'a','type':'customer','method':'stateful'}],[],[('a.out','answer')],{'max_workers':2})
    with pytest.raises(ConfigurationError,match='concurrency-safe'):
        compile_graph_definition(p,stage_catalog=catalog)


def test_prompt_template_keeps_user_braces_literal():
    catalog=standard_catalog()
    catalog.register(StageMethod('test','context',{}, {'context':PortContract('Context')},
                       processor=lambda p,c,x:{'context':{'text':'Data {query} is literal','evidence':[]}}, safe_concurrent=True))
    spec=graph([literal('q','question {context}'),{'id':'c','type':'test','method':'context'},
                {'id':'p','type':'prompt','method':'grounded','config':{'template':'Q={query}; C={context}'}}],
                [('q.value','p.query'),('c.context','p.context')],[('p.prompt','out')])
    out=run_graph(spec,stage_catalog=catalog)
    assert out.status=='succeeded'
    assert out.outputs['out']=='Q=question {context}; C=Data {query} is literal'


class FakePromptedGenerator:
    def __init__(self, result):
        self.result=result
        self.history=[]
    def generate_prompt(self, prompt):
        self.history.append(prompt)
        return self.result


def test_real_dag_query_prompt_generation_verification_and_abstention():
    from rcag.retrieval import ContextAssembler
    from rcag.core import RetrievedChunk
    class RAG:
        context_assembler=ContextAssembler()
        generator=FakePromptedGenerator('Supported answer [cite:c01]')
        def retrieve(self,q):
            return [RetrievedChunk('c01','d','The requested fact.',1,'doc.txt')]
    rag=RAG()
    stages=[{'id':'q','type':'input','method':'external','config':{'key':'query'}},
            {'id':'r','type':'retrieval','method':'rag'},
            {'id':'ctx','type':'context_assembly','method':'rag'},
            {'id':'p','type':'prompt','method':'grounded'},
            {'id':'g','type':'generation','method':'prompted'},
            {'id':'v','type':'verification','method':'citation-membership'},
            {'id':'repair','type':'evolution','method':'abstain-on-uncited'}]
    edges=[('q.value','r.query'),('r.evidence','ctx.evidence'),
           ('q.value','p.query'),('ctx.context','p.context'),('p.prompt','g.prompt'),
           ('g.answer','v.answer'),('r.evidence','v.evidence'),
           ('g.answer','repair.answer'),('v.assessment','repair.assessment')]
    compiled=compile_graph_definition(graph(stages,edges,[('repair.answer','answer'),('v.assessment','verification')]))
    out=GraphRuntime(compiled,rag=rag).run({'query':'What?'})
    assert out.status=='succeeded'
    assert out.outputs['answer']=='Supported answer [cite:c01]'
    assert out.outputs['verification']['semantic_entailment_verified'] is False
    assert '[Source: doc.txt | Chunk: c01]' in rag.generator.history[0]


def test_model_generated_structured_json_checks_object_type():
    from types import SimpleNamespace
    spec=graph([literal('q','JSON please'),{'id':'g','type':'generation','method':'json-object'}],
               [('q.value','g.prompt')],[('g.value','data')])
    compiled=compile_graph_definition(spec)
    good=GraphRuntime(compiled,rag=SimpleNamespace(generator=FakePromptedGenerator('{"ok":true}'))).run()
    assert good.outputs['data']=={'ok':True}
    for invalid in ['[1,2,3]','Not JSON']:
        out=GraphRuntime(compiled,rag=SimpleNamespace(generator=FakePromptedGenerator(invalid))).run()
        assert out.status=='failed' and 'g' in out.diagnostics['failed_stages']


def test_generated_json_schema_refuses_unexpected_fields():
    schema={'type':'object','properties':{'ok':{'type':'boolean'}},'required':['ok']}
    from types import SimpleNamespace
    spec=graph([literal('q','Return JSON'),
                {'id':'g','type':'generation','method':'json-object','schemas':{'outputs':{'value':schema}}}],
               [('q.value','g.prompt')],[('g.value','answer')])
    compiled=compile_graph_definition(spec)
    ok=GraphRuntime(compiled,rag=SimpleNamespace(generator=FakePromptedGenerator('{"ok":true}'))).run()
    assert ok.status=='succeeded'
    bad=GraphRuntime(compiled,rag=SimpleNamespace(generator=FakePromptedGenerator('{"ok":true,"extra":1}'))).run()
    assert bad.status=='failed'


def test_exported_code_creates_real_stage_and_structured_trace(tmp_path):
    target=tmp_path/'customer.zip'
    export_source(['recursive'], target)
    with ZipFile(target) as archive:
        archive.extractall(tmp_path/'project')
        assert 'schemas/available_stage_ports.json' in archive.namelist()
        assert 'rcag/agent.py' not in archive.namelist()
    code='''from wiring import create_method
from rcag.core import Document
p=create_method("recursive",chunk_size=8,overlap=1,user_id="tenant-x",trace_id="trace-123",monitoring_enabled=True)
out=p.chunk(Document("id","many words of text","src"))
assert out
'''
    subprocess.run([sys.executable,'-c',code],cwd=tmp_path/'project',
         env={**os.environ,'PYTHONPATH':str(tmp_path/'project')},check=True,timeout=15)
    log=(tmp_path/'project'/'rcag_execution.jsonl').read_text()
    entries=list(map(json.loads,log.strip().splitlines()))
    assert [e['state'] for e in entries]==['running','succeeded']
    assert all(e['trace_id']=='trace-123' and e['user_id']=='tenant-x' for e in entries)
    assert 'many words' not in log
    stage_log=(tmp_path/'project'/'rcag_logs'/'stages'/'recursive.jsonl').read_text()
    algorithm_log=(tmp_path/'project'/'rcag_logs'/'algorithms'/'recursive.jsonl').read_text()
    assert len(stage_log.strip().splitlines()) == len(algorithm_log.strip().splitlines()) == 2
    assert 'many words' not in stage_log and 'many words' not in algorithm_log


def test_source_export_monitoring_is_opt_in(tmp_path):
    target=tmp_path/'quiet.zip'
    export_source(['recursive'], target)
    with ZipFile(target) as archive:
        archive.extractall(tmp_path/'quiet')
    code = "from wiring import create_method\nfrom rcag.core import Document\nout=create_method('recursive',chunk_size=8,overlap=1).chunk(Document('d','a few words for a test','source'))\nassert out\n"
    subprocess.run([sys.executable,'-c',code],cwd=tmp_path/'quiet',
        env={**os.environ,'PYTHONPATH':str(tmp_path/'quiet')},check=True,timeout=15)
    assert not (tmp_path/'quiet'/'rcag_execution.jsonl').exists()
    assert not (tmp_path/'quiet'/'rcag_logs').exists()


def test_builtin_catalog_spec_file_matches_implementations():
    from rcag.stage_catalog import load_builtin_definitions
    from rcag.stage_processors import BUILTIN_PROCESSORS
    definition=load_builtin_definitions()
    assert set(definition)=={f'{kind}/{method}' for kind,method in BUILTIN_PROCESSORS}
    assert len(definition)>=15


def test_export_rejects_unknown_method_without_writing_archive(tmp_path):
    path=tmp_path/'bad.zip'
    with pytest.raises(ConfigurationError):
        export_source(['not-an-actual-component'],path)
    assert not path.exists()


def test_uniform_typed_stage_adapters_real_methods():
    from rcag.contracts.stage_io import (StageInput, StageContext, DocumentBatch,
        ChunkBatch, VectorBatch, QueryInput, RetrievalBatch, GenerationInput, GenerationOutput)
    from rcag.stage_adapters import ContractProcessor
    from rcag.cleaning import TextCleaner
    from rcag.chunking import RecursiveChunker
    from rcag.embedding import TfidfEmbedder
    from rcag.retrieval import ContextAssembler, LexicalReranker
    from rcag.core import Document, RetrievedChunk
    context=StageContext('pipeline','ex1','s1')
    docs=DocumentBatch((Document('d1','Hello   world. Hello   again!','source.txt'),))
    cleaned=ContractProcessor('cleaner',TextCleaner()).process(StageInput(docs,context))
    assert cleaned.value.documents[0].text=='Hello world. Hello again!'
    chunked=ContractProcessor('chunker',RecursiveChunker(30,2)).process(StageInput(cleaned.value,context))
    assert isinstance(chunked.value,ChunkBatch)
    embedded=ContractProcessor('embedder',TfidfEmbedder()).process(StageInput(chunked.value,context))
    assert isinstance(embedded.value, VectorBatch)
    assert len(embedded.value.vectors)==len(chunked.value.chunks)
    assert embedded.value.ids[0]==chunked.value.chunks[0].chunk_id
    evidence=RetrievalBatch('hello', (RetrievedChunk('id','d1','hello there',1.0,'source.txt'),))
    reranked=ContractProcessor('reranker',LexicalReranker()).process(StageInput(evidence,context))
    assert isinstance(reranked.value,RetrievalBatch)
    assembled=ContractProcessor('context_assembler',ContextAssembler()).process(StageInput(reranked.value,context))
    assert isinstance(assembled.value,GenerationInput)
    assert assembled.value.sources[0]['chunk_id']=='id'
    assert assembled.context is context


def test_uniform_stage_adapter_refuses_wrong_input_without_method_call():
    from rcag.contracts.stage_io import StageInput, StageContext, QueryInput
    from rcag.stage_adapters import ContractProcessor
    from rcag.chunking import RecursiveChunker
    with pytest.raises(ComponentError,match='DocumentBatch'):
        ContractProcessor('chunker',RecursiveChunker()).process(StageInput(QueryInput('hi'),StageContext('p','e','s')))


def test_exported_zip_uniform_stage_contracts_and_central_logging(tmp_path):
    from zipfile import ZipFile
    export_source(['text-cleaner','recursive','tfidf'],tmp_path/'sources.zip')
    with ZipFile(tmp_path/'sources.zip') as z:
        z.extractall(tmp_path/'payload')
    code='''from wiring import create_processor
from rcag.contracts.stage_io import StageContext,StageInput,DocumentBatch,ChunkBatch,VectorBatch
from rcag.core import Document
ctx=StageContext('p','exec','clean')
cleaner=create_processor('text-cleaner', trace_id='exec', monitoring_enabled=True)
chunks=create_processor('recursive', chunk_size=20, overlap=1, trace_id='exec', monitoring_enabled=True)
embedder=create_processor('tfidf',trace_id='exec',monitoring_enabled=True)
a=cleaner.process(StageInput(DocumentBatch((Document('d','cat cat dog dog','text.txt'),)),ctx))
b=chunks.process(StageInput(a.value,ctx))
c=embedder.process(StageInput(b.value,ctx))
assert isinstance(c.value,VectorBatch)
assert len(c.value.ids)>0
'''
    proc=subprocess.run([sys.executable,'-c',code],cwd=tmp_path/'payload',
          env={**os.environ,'PYTHONPATH':str(tmp_path/'payload')},capture_output=True,text=True,timeout=20)
    assert proc.returncode==0, proc.stderr
    lines=(tmp_path/'payload'/'rcag_execution.jsonl').read_text().splitlines()
    assert len(lines)==6
    assert all(json.loads(line)['trace_id']=='exec' for line in lines)


def test_real_ingestion_parsing_cleaning_chunk_embedding_dag(tmp_path):
    from rcag.contracts.stage_io import VectorBatch
    knowledge=tmp_path/'data';knowledge.mkdir()
    (knowledge/'knowledge.txt').write_text('Alpha Delta Epsilon. ' * 24,encoding='utf8')
    stages=[
       {'id':'p','type':'input','method':'external','config':{'key':'path'}},
       {'id':'read','type':'ingestion','method':'local-files'},
       {'id':'parse','type':'parsing','method':'default'},
       {'id':'clean','type':'cleaning','method':'text-cleaner'},
       {'id':'chunk','type':'chunking','method':'recursive','config':{'chunk_size':90,'overlap':10}},
       {'id':'embed','type':'embedding','method':'tfidf'}]
    edges=[('p.value','read.path'),('read.documents','parse.documents'),
           ('parse.documents','clean.documents'),('clean.documents','chunk.documents'),
           ('chunk.chunks','embed.chunks')]
    plan=compile_graph_definition(graph(stages,edges,[('embed.vectors','output'),('chunk.chunks','chunks')]))
    out=GraphRuntime(plan).run({'path':str(knowledge)})
    assert out.status=='succeeded',out.diagnostics
    assert isinstance(out.outputs['output'],VectorBatch)
    assert len(out.outputs['output'].vectors)==len(out.outputs['chunks'].chunks)>1
    assert all(len(vec)==len(out.outputs['output'].vectors[0]) for vec in out.outputs['output'].vectors)
    assert all('source' in m for m in out.outputs['output'].metadata)


def test_graph_compiler_accepts_customer_stage_from_yaml_without_dynamic_import(tmp_path):
    from rcag.compiler import validate_pipeline
    catalog=standard_catalog()
    catalog.register(StageMethod('customer','capitalize',{'text':PortContract('Text')},{'value':PortContract('Text')},
                                 processor=lambda p,c,ctx:{'value':p['text'].capitalize()},safe_concurrent=True))
    source=tmp_path/'client.yml'
    source.write_text('''schema_version: "2"
pipeline:
  id: client
stages:
  - id: data
    type: literal
    method: value
    config:
      value: "HELLO"
  - id: own
    type: customer
    method: capitalize
connections:
  - from: data.value
    to: own.text
outputs:
  - from: own.value
    name: answer
''')
    compiled=validate_pipeline(str(source),component_registry=catalog)
    out=GraphRuntime(compiled,stage_catalog=catalog).run()
    assert out.outputs['answer']=='Hello'


def test_optional_model_library_diagnostic_is_precise(monkeypatch):
    import importlib.util
    real_find_spec = importlib.util.find_spec

    def missing_model_library(name, *args, **kwargs):
        if name == "sentence_transformers":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", missing_model_library)
    spec=graph([{'id':'e','type':'embedding','method':'sentence-transformers','config':{'model_name':'offline-model'}}],
               [],[('e.vectors','output')])
    with pytest.raises(ConfigurationError,match='optional dependency sentence_transformers'):
        compile_graph_definition(spec)


def test_exported_document_methods_are_source_code_not_abstract_placeholders(tmp_path):
    archive=tmp_path/'onlycode.zip'
    out=export_source(['text-cleaner','recursive','tfidf'],archive)
    assert out['python_files']>=5
    with ZipFile(archive) as z:
        source=z.read('rcag/chunking.py').decode()
        assert 'def chunk(self, document: Document):' in source
        assert 'hashlib.sha256' in source
        assert {'pyproject.toml','README.md','requirements.txt','export_manifest.json'}.issubset(z.namelist())


def test_port_schema_compiler_rejects_different_required_extensions():
    schema_a={'type':'object','properties':{'customer':{'type':'string'}},'required':['customer']}
    schema_b={'type':'object','properties':{'order':{'type':'string'}},'required':['order']}
    stages=[{'id':'left','type':'input','method':'json','config':{'key':'x'},
             'schemas':{'outputs':{'value':schema_a}}},
            {'id':'right','type':'input','method':'json','config':{'key':'y'}},
            {'id':'merge','type':'merge','method':'json-objects',
             'schemas':{'inputs':{'left':schema_b}}}]
    spec=graph(stages,[('left.value','merge.left'),('right.value','merge.right')],[('merge.value','result')])
    with pytest.raises(ConfigurationError,match='incompatible contracts'):
        compile_graph_definition(spec)


def test_generate_prompt_sends_exact_prompt_to_existing_http_transport(monkeypatch):
    from rcag.generation import OpenAICompatibleGenerator
    import urllib.request
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): return False
        def read(self, size=-1): return b'{"choices":[{"message":{"content":"Verified?"}}],"usage":{"total_tokens":23}}'
    calls=[]
    class Opener:
        def open(self, request, timeout):
            calls.append((request.full_url, json.loads(request.data), timeout))
            return Response()
    monkeypatch.setattr(urllib.request,'build_opener',lambda *_:Opener())
    provider=OpenAICompatibleGenerator('https://example.org/v1','model-x',max_tokens=150)
    assert provider.generate_prompt('Exact prompt {content}')=='Verified?'
    assert calls[0][0]=='https://example.org/v1/chat/completions'
    assert calls[0][1]['messages'][1]['content']=='Exact prompt {content}'
    assert provider.last_usage['total_tokens']==23


def test_model_generation_rejects_missing_api_key_before_network(monkeypatch):
    from rcag.generation import OpenAICompatibleGenerator
    monkeypatch.delenv('RCAG_NONEXISTENT_KEY_281',raising=False)
    model=OpenAICompatibleGenerator('https://example.org/v1','m',api_key_env='RCAG_NONEXISTENT_KEY_281')
    with pytest.raises(ConfigurationError,match='API key environment variable'):
        model.generate_prompt('Hi')


def test_logger_refuses_sensitive_extra_event_fields(tmp_path):
    log=ExecutionLogger(tmp_path/'events.jsonl')
    log.emit(event='stage_finished',stage_id='s',token='secret123',prompt='sensitive private text',
             error_message='private credential',error_type='ValueError',state='failed')
    body=(tmp_path/'events.jsonl').read_text()
    assert 'secret123' not in body and 'sensitive private text' not in body
    assert 'credential' not in body and 'ValueError' in body


def test_cli_source_export_smoke(tmp_path):
    proc=subprocess.run([sys.executable,'-m','rcag.cli','export-source','--methods','recursive','tfidf',
                         '--output',str(tmp_path/'source.zip')],
                         cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,timeout=15)
    assert proc.returncode==0,proc.stderr
    assert (tmp_path/'source.zip').is_file()


def test_legacy_pipeline_shared_tracing_end_to_end(tmp_path):
    from rcag import RAGConfig, RAGPipeline
    class OfflineGenerator:
        def generate(self,query,context): return 'Local answer'
    data=tmp_path/'input';data.mkdir()
    (data/'doc.txt').write_text('provenance RCAG platform alpha beta gamma ' * 20,encoding='utf8')
    logfile=tmp_path/'events.jsonl'
    config=RAGConfig(database_path=str(tmp_path/'store.sqlite3'),retrieval_mode='hybrid')
    with RAGPipeline(config,generator=OfflineGenerator(),logger=ExecutionLogger(logfile),user_id='tenant-test') as rag:
        rag.index(data)
        result=rag.invoke('RCAG platform provenance')
    assert result.answer=='Local answer'
    items=list(map(json.loads, logfile.read_text().splitlines()))
    assert {e['stage_id'] for e in items}=={'indexing','retrieval','generation_pipeline'}
    assert len({e['trace_id'] for e in items if e['stage_id']!='indexing'})==1
    assert all(e['user_id']=='tenant-test' for e in items)
    assert 'provenance RCAG platform' not in logfile.read_text()


def test_compiled_plan_pins_stage_contract_version():
    p=graph([literal('a','hi')],[],[('a.value','out')])
    plan=compile_graph_definition(p)
    assert plan.normalized['stages'][0]['contract_version']=='1'
    from rcag.compiler.dag_v2 import GraphCompiledDefinition
    assert GraphCompiledDefinition.from_dict(plan.to_dict()).fingerprint==plan.fingerprint
    tampered=json.loads(json.dumps(plan.to_dict()))
    tampered['normalized']['stages'][0]['contract_version']='999'
    with pytest.raises(ConfigurationError,match='contract version'):
        GraphCompiledDefinition.from_dict(tampered)

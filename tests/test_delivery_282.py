"""Executable verification for service isolation, code export, grounding and index capability."""
import json
import threading
import tempfile
from pathlib import Path
from zipfile import ZipFile
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import subprocess
import sys
import pytest
from tests._symlink_helpers import symlink_or_skip

from rcag.core import ComponentError, ConfigurationError, RetrievedChunk
from rcag.grounding import EvidenceVerifier, BoundedAnswerRepair
from rcag.index_handles import IndexHandle, IndexRegistry
from rcag.managed_api import ManagedSettings, ManagedRAGService, make_handler
from rcag.source_export import export_source
from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.stage_catalog import standard_catalog


@pytest.fixture
def evidence():
    return [RetrievedChunk('chunk-A', 'doc-1', 'The service warranty is two years.', .9, 'contract.txt')]


def test_grounding_citation_is_attribution_not_entailment(evidence):
    report = EvidenceVerifier(mode='citations').assess('The warranty is ten years [cite:chunk-A]', evidence)
    assert report.status == 'attributed'
    assert 'no entailment' in report.method
    assert EvidenceVerifier().assess('Unsupported [cite:missing]', evidence).status == 'unsupported'
    assert EvidenceVerifier().assess('No reference at all', evidence).status == 'unverified'


def test_exact_quote_verification_and_bounded_repair(evidence):
    strict = EvidenceVerifier(mode='exact_quotes')
    valid = '"The service warranty is two years." [cite:chunk-A]'
    assert strict.assess(valid, evidence).status == 'grounded_quotes'
    assert strict.assess('"The warranty is twenty years" [cite:chunk-A]', evidence).status == 'unverified'
    outputs = iter(['wrong [cite:missing]', valid])
    result = BoundedAnswerRepair(strict, max_attempts=2).run('Warranty?', evidence, lambda q, ctx: next(outputs))
    assert result.status == 'verified_with_limitations' and result.attempts == 2
    assert 'chunk-A' in result.answer
    blocked = BoundedAnswerRepair(strict, max_attempts=1).run('x', evidence, lambda q,ctx: 'bad')
    assert blocked.status == 'abstained' and blocked.attempts == 1
    assert BoundedAnswerRepair(strict).run('x', [], lambda q,ctx: 'never').attempts == 0


def test_optional_judge_labels_checked(evidence):
    judge = EvidenceVerifier(mode='entailment', entailment=lambda source, claim: 'contradicts')
    assert judge.assess('Contradiction [cite:chunk-A]', evidence).status == 'unsupported'
    with pytest.raises(ConfigurationError):
        EvidenceVerifier(mode='entailment')
    bad = EvidenceVerifier(mode='entailment', entailment=lambda source, claim: 'maybe')
    with pytest.raises(ConfigurationError):
        bad.assess('A [cite:chunk-A]', evidence)


def test_index_capability_owner_and_revocation(evidence):
    class Fake:
        def retrieve(self, q):
            return evidence
    store = IndexRegistry()
    ref = store.register(owner='alice', backend='sqlite', generation='g1', accessor=Fake())
    assert store.resolve(ref, owner='alice').retrieve('warranty') == evidence
    with pytest.raises(ComponentError):
        store.resolve(ref, owner='bob')
    with pytest.raises(ComponentError):
        store.resolve(IndexHandle(ref.identifier, 'sqlite','g2'), owner='alice')
    store.revoke(ref, owner='alice')
    with pytest.raises(ComponentError):
        store.resolve(ref, owner='alice')


def test_dag_index_handle_contract_is_registered_and_nonretryable():
    catalog = standard_catalog()
    assert catalog.get(('indexing','rag-handle')).outputs['handle'].kind == 'IndexHandle'
    graph = {'schema_version':'2','pipeline':{'id':'capabilities'}, 'stages':[
        {'id':'source','type':'literal','method':'value','config':{'value':'a folder'}},
        {'id':'index','type':'indexing','method':'rag-handle','retry':{'max_attempts':2}},
    ],'connections':[{'from':'source.value','to':'index.path'}], 'outputs':[{'from':'index.handle','name':'handle'}]}
    with pytest.raises(ConfigurationError, match='retr'):  # retry prohibited for side effects
        compile_graph_definition(graph)


def test_custom_source_export_runs_without_developer_checkout(tmp_path):
    modules = tmp_path/'user_source'; modules.mkdir()
    (modules/'uppercase.py').write_text('''from rcag.contracts.stage_io import StageOutput
class Upper:
    def __init__(self, prefix=''):
        self.prefix = prefix
    def process(self, request):
        return StageOutput(value=self.prefix + request.value.upper(), context=request.context)
''')
    result = export_source([], tmp_path/'customer.zip', custom_root=modules,
        custom_sources={'upper':{'file':'uppercase.py','factory':'Upper',
                       'input_contract':'rcag.Text.v1','output_contract':'rcag.Text.v1'}})
    with ZipFile(result['zip']) as archive:
        files = archive.namelist()
        assert 'customer_modules/uppercase.py' in files
        assert 'wiring.py' in files
        assert {'README.md','pyproject.toml','requirements.txt','export_manifest.json'}.issubset(files)
        assert {'Dockerfile','.dockerignore','.gitignore','.env.example','.env.production.example','compose.yaml'}.issubset(files)
        assert 'deploy/k8s/deployment.yaml' in files
        assert 'deploy/k8s/service.yaml' in files
        dest = tmp_path/'exported'; archive.extractall(dest)
    code = '''from wiring import create_processor
from rcag.contracts.stage_io import StageContext, StageInput
p=create_processor('upper', prefix='hello ')
c=StageContext('p','e','s',{})
r=p.process(StageInput('world',c))
assert r.value=='hello WORLD'
'''
    completed = subprocess.run([sys.executable,'-I','-c',f'import sys; sys.path.insert(0,{str(dest)!r});\n'+code],
             cwd=tmp_path, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_custom_export_rejects_traversal_and_missing_factory(tmp_path):
    root = tmp_path/'src'; root.mkdir()
    (root/'ok.py').write_text('class Valid: pass\n')
    def go(filename, factory='Valid'):
        return export_source([], tmp_path/'bad.zip', custom_root=root,
          custom_sources={'custom':{'file':filename,'factory':factory,
                         'input_contract':'a','output_contract':'b'}})
    with pytest.raises(ConfigurationError):
        go('../ok.py')
    with pytest.raises(ConfigurationError):
        go('ok.py','Missing')
    with pytest.raises(ConfigurationError):
        go('/tmp/evil.py')


class FakeGenerator:
    def generate(self, query, context):
        return 'The service warranty is two years.'


@pytest.fixture
def server(tmp_path):
    key_a, key_b = 'a'*32, 'b'*32
    service = ManagedRAGService(ManagedSettings(root=tmp_path/'data',
         tokens={key_a:'a'*32, key_b:'b'*32}, max_document_chars=5000),
         generator_factory=FakeGenerator)
    instance = ThreadingHTTPServer(('127.0.0.1',0), make_handler(service))
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    try:
        yield instance.server_address[1], key_a, key_b, service
    finally:
        instance.shutdown(); instance.server_close(); thread.join(timeout=3)


def request(server, key, path, payload):
    port=server[0]
    data=json.dumps(payload).encode()
    req=Request(f'http://127.0.0.1:{port}{path}',data=data,method='POST',
         headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
    try:
        with urlopen(req,timeout=12) as r:
            return r.status, json.loads(r.read())
    except HTTPError as e:
        return e.code, json.loads(e.read())


def test_managed_http_isolation_index_and_real_retrieval(server):
    _, a, b, _=server
    code, kb = request(server,a,'/v1/knowledge-bases',{})
    assert code==201
    id=kb['id']
    assert request(server,b,f'/v1/knowledge-bases/{id}/documents',{'text':'theft'})[0]==404
    assert request(server,a,f'/v1/knowledge-bases/{id}/retrieve',{'query':'warranty'})[0]==409
    assert request(server,a,f'/v1/knowledge-bases/{id}/documents',{
        'text':'The service warranty is two years. Service warranty service support.'})[0]==201
    assert request(server,a,f'/v1/knowledge-bases/{id}/index',{})[0]==200
    status, result=request(server,a,f'/v1/knowledge-bases/{id}/retrieve',{'query':'service warranty'})
    assert status == 200 and result['results'] and 'warranty' in result['results'][0]['text']
    status, result=request(server,a,f'/v1/knowledge-bases/{id}/query',{'query':'service warranty'})
    assert status == 200 and result['answer']=='The service warranty is two years.'
    assert result['sources'] and all('/' not in item['source'] for item in result['sources'])
    assert request(server,b,f'/v1/knowledge-bases/{id}/query',{'query':'x'})[0]==404


def test_managed_http_rejects_injection_invalid_keys_and_limits(server):
    _, a, b, service = server
    assert request(server,'wrong'*10,'/v1/knowledge-bases',{})[0]==401
    assert request(server,a,'/v1/knowledge-bases',{'database_path':'/tmp/evil'})[0]==404
    _, kb=request(server,a,'/v1/knowledge-bases',{})
    id=kb['id']
    assert request(server,a,f'/v1/knowledge-bases/{id}/documents',{'text':'x'*6000})[0]==422
    assert request(server,a,f'/v1/knowledge-bases/{id}/documents',{'text':'../foo\x00'})[0]==422
    assert request(server,a,f'/v1/knowledge-bases/{id}/query',{'query':''})[0]==422
    assert request(server,a,f'/v1/knowledge-bases/../../{id}/documents',{'text':'hi'})[0]==404
    assert not any((service.root/'evil').glob('*')) if (service.root/'evil').exists() else True


def test_generation_grounding_report_and_abstention_are_real(tmp_path):
    from rcag import RAGPipeline, RAGConfig
    docs=tmp_path/'docs'; docs.mkdir()
    (docs/'warranty.txt').write_text('The service warranty is two years. Customer service warranty is valid.')
    class Unsupported:
        def generate(self, query, context):
            return 'A made-up answer [cite:fiction]'
    base = {'database_path': str(tmp_path/'index.sqlite'),
            'embedder_path':str(tmp_path/'tfidf.json'), 'retrieval_mode':'hybrid'}
    config = RAGConfig(**base, grounding_mode='exact_quotes', grounding_policy='abstain')
    with RAGPipeline(config, generator=Unsupported()) as rag:
        rag.index(docs)
        result = rag.invoke('warranty')
        assert 'cannot verify' in result.answer
        assert result.diagnostics['grounding']['status']=='abstained'
    config = RAGConfig(**base, grounding_mode='citations', grounding_policy='report')
    with RAGPipeline(config, generator=Unsupported()) as rag:
        rag.load_index()
        result = rag.invoke('warranty')
        assert result.answer.startswith('A made-up answer')
        assert result.diagnostics['grounding']['status']=='unsupported'


def test_real_graph_index_handle_then_retrieve(tmp_path):
    from rcag import RAGPipeline, RAGConfig
    docs=tmp_path/'docs'; docs.mkdir()
    (docs/'fact.txt').write_text('A violet satellite is launched by the agency. Satellite missions and violet orbits.')
    spec={'schema_version':'2','pipeline':{'id':'handleflow'},'stages':[
      {'id':'path','type':'literal','method':'value','config':{'value':str(docs)}},
      {'id':'q','type':'literal','method':'value','config':{'value':'violet satellite'}},
      {'id':'idx','type':'indexing','method':'rag-handle'},
      {'id':'ret','type':'retrieval','method':'index-handle'}],
      'connections':[{'from':'path.value','to':'idx.path'}, {'from':'idx.handle','to':'ret.handle'},
                     {'from':'q.value','to':'ret.query'}],
      'outputs':[{'from':'ret.evidence','name':'found'}, {'from':'idx.handle','name':'handle'}]}
    compiled=compile_graph_definition(spec)
    registry=IndexRegistry()
    class Gen:
        def generate(self, q, context):
            return context
    conf=RAGConfig(database_path=str(tmp_path/'index.sqlite'),embedder_path=str(tmp_path/'embed.json'))
    with RAGPipeline(conf,generator=Gen()) as rag:
        result=GraphRuntime(compiled,rag=rag,index_registry=registry,user_id='owner').run()
        assert result.status == 'succeeded', result.diagnostics
        assert result.outputs['found'] and 'satellite' in result.outputs['found'][0].text
        with pytest.raises(ComponentError):
            registry.resolve(result.outputs['handle'], owner='not-owner')


def test_managed_rate_limit_and_key_rejection(tmp_path):
    settings=ManagedSettings(root=tmp_path, tokens={'s'*32:'a'*32}, requests_per_minute=2)
    service=ManagedRAGService(settings)
    service.throttle('a'*32)
    service.throttle('a'*32)
    from rcag.managed_api import APIProblem
    with pytest.raises(APIProblem) as blocked:
        service.throttle('a'*32)
    assert blocked.value.status == 429
    with pytest.raises(APIProblem):
        service.authenticate('Bearer invalid')


def test_mmr_prefers_diversity_after_first_relevant_item():
    from rcag.stage_processors import _mmr
    from types import SimpleNamespace
    candidates=[RetrievedChunk('1','d','first',0.9,'src'),
                RetrievedChunk('2','d','near duplicate',0.85,'src'),
                RetrievedChunk('3','d','different',0.8,'src')]
    class Embedding:
        def embed_batch(self,texts):
            assert texts == ['query','first','near duplicate','different']
            return [[1,0], [1,0], [0.99,.01], [.4,.9]]
    ctx=SimpleNamespace(rag=SimpleNamespace(embedder=Embedding()))
    result=_mmr({'query':'query','evidence':candidates},{'relevance_weight':.35,'top_k':2},ctx)
    assert [item.chunk_id for item in result['evidence']]==['1','3']
    with pytest.raises(ConfigurationError):
        _mmr({'query':'query','evidence':candidates},{'top_k':-1},ctx)


def test_real_dag_exact_quote_verification():
    from rcag.stage_catalog import StageMethod
    from rcag.contracts.dynamic import PortContract
    catalog=standard_catalog()
    item=RetrievedChunk('first','d','My evidence is a blue lantern.',.8,'doc.txt')
    catalog.register(StageMethod('fixture','evidence',{}, {'chunks':PortContract('Evidence')},
                                  processor=lambda p,c,x: {'chunks':[item]},safe_concurrent=True))
    spec={'schema_version':'2','pipeline':{'id':'quotecheck'},'stages':[
        {'id':'answer','type':'literal','method':'value',
         'config':{'value':'"My evidence is a blue lantern." [cite:first]'}},
        {'id':'source','type':'fixture','method':'evidence'},
        {'id':'check','type':'verification','method':'exact-quotes'}],
         'connections':[{'from':'answer.value','to':'check.answer'},
                        {'from':'source.chunks','to':'check.evidence'}],
         'outputs':[{'from':'check.assessment','name':'verification'}]}
    compiled=compile_graph_definition(spec,stage_catalog=catalog)
    result=GraphRuntime(compiled,stage_catalog=catalog).run()
    assert result.status=='succeeded', result.diagnostics
    assert result.outputs['verification']['status']=='grounded_quotes'


def test_local_transformers_nli_uses_supplied_model_labels_without_network(monkeypatch):
    import types
    from rcag.nli_adapters import LocalTransformersNLI
    torch = pytest.importorskip("torch")
    captured=[]
    class Tokenizer:
        def __call__(self,premise,hypothesis,**kwargs):
            assert kwargs['max_length']==80
            return {'input_ids':torch.tensor([[1,2]])}
    class Model:
        config=types.SimpleNamespace(id2label={0:'CONTRADICTION',1:'NEUTRAL',2:'ENTAILMENT'})
        def eval(self): return self
        def __call__(self, **kwargs):
            return types.SimpleNamespace(logits=torch.tensor([[0.1,0.1,10.0]]))
    def load(path,**kwargs):
        captured.append(kwargs)
        return Tokenizer() if len(captured)==1 else Model()
    fake=types.ModuleType('transformers')
    fake.AutoTokenizer=types.SimpleNamespace(from_pretrained=load)
    fake.AutoModelForSequenceClassification=types.SimpleNamespace(from_pretrained=load)
    monkeypatch.setitem(sys.modules,'transformers',fake)
    adapter=LocalTransformersNLI('already-installed', max_length=80)
    assert adapter('premise','claim')=='entails'
    assert captured == [{'local_files_only':True}, {'local_files_only':True}]


def test_custom_code_export_includes_static_sibling_import(tmp_path):
    src=tmp_path/'owned';src.mkdir()
    (src/'helper.py').write_text('def make_upper(x): return x.upper()\n')
    (src/'stage.py').write_text('''from .helper import make_upper
from rcag.contracts.stage_io import StageOutput
class Custom:
    def process(self, request):
        return StageOutput(value=make_upper(request.value),context=request.context)
''')
    output=tmp_path/'modules.zip'
    export_source([], output, custom_root=src,
      custom_sources={'fancy':{'file':'stage.py','factory':'Custom',
                                'input_contract':'Text.v1','output_contract':'Text.v1'}})
    with ZipFile(output) as archive:
        assert 'customer_modules/helper.py' in archive.namelist()
        archive.extractall(tmp_path/'isolated')
    script='''from wiring import create_processor
from rcag.contracts.stage_io import StageInput,StageContext
p=create_processor('fancy')
assert p.process(StageInput('hi',StageContext('p','e','s',{}))).value=='HI'
'''
    isolation = str(tmp_path/'isolated')
    outcome=subprocess.run([sys.executable,'-I','-c',f'import sys;sys.path.insert(0,{isolation!r});\n'+script],
         cwd=tmp_path, capture_output=True,text=True)
    assert outcome.returncode==0, outcome.stderr


def test_export_does_not_execute_custom_module(tmp_path):
    folder=tmp_path/'owned';folder.mkdir()
    sentinel=tmp_path/'do-not-create'
    (folder/'stage.py').write_text(f'''from pathlib import Path
Path({str(sentinel)!r}).write_text('EXECUTED')
class Custom:
    def process(self, request): return request
''')
    export_source([],tmp_path/'custom.zip',custom_root=folder,
          custom_sources={'custom':{'file':'stage.py','factory':'Custom',
                                   'input_contract':'X.v1','output_contract':'X.v1'}})
    assert not sentinel.exists()


def test_http_api_uses_real_openai_compatible_local_transport(tmp_path):
    from http.server import BaseHTTPRequestHandler
    from rcag.managed_api import ManagedSettings, ManagedRAGService, make_handler
    hits=[]
    class LLM(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            content=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            hits.append((self.path,content))
            body=json.dumps({'choices':[{'message':{'content':'"The service warranty is two years."'}}],
                             'usage':{'prompt_tokens':12,'completion_tokens':9}}).encode()
            self.send_response(200);self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
    llm=ThreadingHTTPServer(('127.0.0.1',0),LLM)
    t1=threading.Thread(target=llm.serve_forever,daemon=True);t1.start()
    token='t'*32;owner='d'*32
    settings=ManagedSettings(root=tmp_path/'root',tokens={token:owner},
                   llm_base_url=f'http://127.0.0.1:{llm.server_address[1]}/v1')
    api=ThreadingHTTPServer(('127.0.0.1',0),make_handler(ManagedRAGService(settings)))
    t2=threading.Thread(target=api.serve_forever,daemon=True);t2.start()
    srv=(api.server_address[1],token,None,None)
    try:
        _,kb=request(srv,token,'/v1/knowledge-bases',{})
        assert request(srv,token,f'/v1/knowledge-bases/{kb["id"]}/documents',
                       {'text':'The service warranty is two years. Warranty coverage includes service.'})[0]==201
        assert request(srv,token,f'/v1/knowledge-bases/{kb["id"]}/index',{})[0]==200
        status,response=request(srv,token,f'/v1/knowledge-bases/{kb["id"]}/query',{'query':'warranty'})
        assert status==200 and response['answer']=='"The service warranty is two years."'
        assert response['grounding']['status']=='unverified'  # no citation; no false verified claim
        assert hits and hits[0][0]=='/v1/chat/completions'
        assert 'warranty' in hits[0][1]['messages'][1]['content']
    finally:
        api.shutdown();api.server_close();t2.join(timeout=3)
        llm.shutdown();llm.server_close();t1.join(timeout=3)


def test_managed_service_rejects_tenant_and_index_symlinks(tmp_path):
    from rcag.managed_api import APIProblem
    key, tenant = 'c' * 32, 'c' * 32
    root = tmp_path / 'managed'
    outside = tmp_path / 'outside'
    outside.mkdir()
    service = ManagedRAGService(ManagedSettings(root=root, tokens={key: tenant}))
    tenant_path = root / tenant
    symlink_or_skip(tenant_path, outside, target_is_directory=True)
    with pytest.raises(APIProblem) as error:
        service.create_kb(tenant)
    assert error.value.code == 'unsafe_storage'
    assert list(outside.iterdir()) == []


def test_managed_service_rejects_symlinked_index_file(tmp_path):
    from rcag.managed_api import APIProblem
    key, tenant = 'd' * 32, 'd' * 32
    root = tmp_path / 'managed'
    outside = tmp_path / 'outside.sqlite3'
    outside.write_text('not a database', encoding='utf-8')
    service = ManagedRAGService(ManagedSettings(root=root, tokens={key: tenant}))
    kb = service.create_kb(tenant)['id']
    service.upload_document(tenant, kb, 'A document with sufficient words to be indexed.')
    symlink_or_skip(root / tenant / kb / 'index.sqlite3', outside)
    with pytest.raises(APIProblem) as error:
        service.index(tenant, kb)
    assert error.value.code == 'unsafe_storage'
    assert outside.read_text(encoding='utf-8') == 'not a database'


def test_managed_settings_rejects_symlink_root(tmp_path):
    from rcag.managed_api import ManagedSettings
    from rcag.core import ConfigurationError
    actual = tmp_path / 'actual'
    actual.mkdir()
    link = tmp_path / 'link'
    symlink_or_skip(link, actual, target_is_directory=True)
    with pytest.raises(ConfigurationError, match='symbolic link'):
        ManagedSettings(root=link, tokens={'e' * 32: 'e' * 32})


def test_managed_http_returns_sanitized_500_for_unexpected_errors(server):
    _, key, _, service = server
    status, created = request(server, key, '/v1/knowledge-bases', {})
    assert status == 201
    kb = created['id']
    service._pipeline = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError('secret filesystem path'))
    status, body = request(server, key, f'/v1/knowledge-bases/{kb}/retrieve', {'query': 'warranty'})
    assert status == 500
    assert body == {'error': 'internal_error'}
    assert 'secret filesystem path' not in json.dumps(body)


def test_bounded_server_has_explicit_thread_and_socket_limits():
    from rcag.managed_api import BoundedThreadingHTTPServer, make_handler
    from rcag.core import ConfigurationError
    key = 'f' * 32
    tenant = 'f' * 32
    service = ManagedRAGService(ManagedSettings(root=Path(tempfile.mkdtemp())/'data', tokens={key: tenant}))
    with pytest.raises(ConfigurationError, match='max_concurrent_requests'):
        BoundedThreadingHTTPServer(('127.0.0.1', 0), make_handler(service), max_concurrent_requests=0)
    server_instance = BoundedThreadingHTTPServer(('127.0.0.1', 0), make_handler(service), max_concurrent_requests=2)
    try:
        assert server_instance.request_queue_size == 64
        assert server_instance.daemon_threads is True
        assert server_instance._socket_timeout_seconds == 15.0
    finally:
        server_instance.server_close()


def test_managed_settings_do_not_expose_or_allow_mutation_of_bearer_tokens(tmp_path):
    token, tenant = 'a1' * 16, 'b2' * 16
    settings = ManagedSettings(root=tmp_path / 'managed', tokens={token: tenant})
    assert token not in repr(settings)
    with pytest.raises(TypeError):
        settings.tokens[token] = 'c3' * 16


def test_managed_settings_production_environment_requires_strong_tokens(tmp_path):
    with pytest.raises(ConfigurationError, match='32\\+ character'):
        ManagedSettings(root=tmp_path, tokens={'a' * 24: 'b' * 32}, environment='production')
    with pytest.raises(ConfigurationError, match='environment'):
        ManagedSettings(root=tmp_path, tokens={'a' * 32: 'b' * 32}, environment='staging')
    settings = ManagedSettings(root=tmp_path, tokens={'a' * 32: 'b' * 32}, environment='production')
    assert settings.environment == 'production'


def test_managed_storage_directories_and_uploaded_documents_are_private_on_posix(tmp_path):
    import os
    import stat
    if os.name == 'nt':
        pytest.skip('POSIX mode-bit assertion is not meaningful on Windows')
    key, tenant = 'ab' * 16, 'cd' * 16
    root = tmp_path / 'managed'
    service = ManagedRAGService(ManagedSettings(root=root, tokens={key: tenant}))
    kb = service.create_kb(tenant)['id']
    doc = service.upload_document(tenant, kb, 'A private managed document for permission tests.')
    tenant_dir = root / tenant
    kb_dir = tenant_dir / kb
    document_path = next((kb_dir / 'documents').glob('*.txt'))
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE(tenant_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(kb_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(document_path.stat().st_mode) == 0o600
    assert doc['id'] in document_path.name


def test_managed_service_rejects_symlinked_document_entries_and_generation_root(tmp_path):
    from rcag.managed_api import APIProblem
    key, tenant = 'de' * 16, 'ef' * 16
    root = tmp_path / 'managed'
    outside = tmp_path / 'outside'
    outside.mkdir()
    outside_file = outside / 'secret.txt'
    outside_file.write_text('do not ingest', encoding='utf-8')
    service = ManagedRAGService(ManagedSettings(root=root, tokens={key: tenant}))
    kb = service.create_kb(tenant)['id']
    docs = root / tenant / kb / 'documents'
    symlink_or_skip(docs / 'external.txt', outside_file)
    with pytest.raises(APIProblem) as error:
        service.upload_document(tenant, kb, 'another document')
    assert error.value.code == 'unsafe_storage'
    (docs / 'external.txt').unlink()
    service.upload_document(tenant, kb, 'A valid document with enough content to index.')
    generation_root = root / tenant / kb / 'index.sqlite3.generations'
    symlink_or_skip(generation_root, outside, target_is_directory=True)
    with pytest.raises(APIProblem) as error:
        service.index(tenant, kb)
    assert error.value.code == 'unsafe_storage'
    assert outside_file.read_text(encoding='utf-8') == 'do not ingest'


def test_managed_api_fails_closed_when_audit_sink_is_unavailable(server):
    from rcag.observability import ExecutionLogger
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError
    port, _key, _other, service = server
    def broken_sink(_record):
        raise OSError('audit storage unavailable')
    service.logger = ExecutionLogger(sink=broken_sink)
    req = Request(f'http://127.0.0.1:{port}/healthz', method='GET')
    try:
        with urlopen(req, timeout=5) as response:
            status, payload = response.status, json.loads(response.read())
    except HTTPError as exc:
        status, payload = exc.code, json.loads(exc.read())
    assert status == 503
    assert payload == {'error': 'audit_unavailable'}


def test_bounded_server_returns_503_when_concurrency_limit_is_reached(tmp_path):
    import socket
    from rcag.managed_api import BoundedThreadingHTTPServer
    key, tenant = '91' * 16, '92' * 16
    service = ManagedRAGService(ManagedSettings(root=tmp_path / 'bounded', tokens={key: tenant}))
    server = BoundedThreadingHTTPServer(('127.0.0.1', 0), make_handler(service), max_concurrent_requests=1)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    assert server._request_slots.acquire(blocking=False)
    try:
        with socket.create_connection(server.server_address, timeout=5) as client:
            client.sendall(b'GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n')
            response = client.recv(1024)
        assert b'503 Service Unavailable' in response
        assert b'Retry-After: 1' in response
    finally:
        server._request_slots.release()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
